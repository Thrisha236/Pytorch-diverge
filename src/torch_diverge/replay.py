"""One-step replay from a checkpoint (SPEC.md §6.5).

The step's code lives in the user's script, so a replay re-runs the script twice in "replay
mode" (environment variables set by `replay_step`). In each process, `td.step` restores the
latest checkpoint at or before the target step from run A (model, optimizer, RNG), lets the
steps up to the target run, records the fine log for the target step, writes it, and exits.
Both processes start from identical state and batch, so any difference between the two logs
comes from non-determinism inside that step.
"""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel

from torch_diverge.capabilities import Capability, unsupported
from torch_diverge.causal import CausalAnalysis, analyze
from torch_diverge.checkpoint import CHECKPOINT_FORMAT, UnsafeStateError
from torch_diverge.context import StepContext
from torch_diverge.fingerprint import (
    HASH_VERSION,
    UnsupportedValueError,
    hash_nested,
    is_unhashable,
    unhashable_marker,
)
from torch_diverge.fixes import ENV_FIX, startup_applied
from torch_diverge.recorder.coarse import restore_rng_states
from torch_diverge.recorder.fine import FineEntry, FineLog, FineRecorder
from torch_diverge.state import StateError, StateRegistry, default_registry
from torch_diverge.store import RunStore

ENV_REPLAY_RUN = "TORCH_DIVERGE_REPLAY_RUN"
ENV_REPLAY_STEP = "TORCH_DIVERGE_REPLAY_STEP"
ENV_REPLAY_LOG = "TORCH_DIVERGE_REPLAY_LOG"
ENV_REPLAY_STACK_SEQ = "TORCH_DIVERGE_REPLAY_STACK_SEQ"
# Set to "1" to let a replay read pickled (trusted) custom state from the recording.
ENV_TRUST_CHECKPOINTS = "TORCH_DIVERGE_TRUST_CHECKPOINTS"
# "auto", "module" or "tensor": how the fine recorder attributes backward operations to modules.
ENV_BACKWARD_HOOKS = "TORCH_DIVERGE_BACKWARD_HOOKS"

PreStepState = Literal[
    "matches_recording", "differs_from_recording", "differs_between_replays", "unknown"
]

_NONDETERMINISTIC = re.compile(r"(\w+) does not have a deterministic implementation")


class ReplayError(RuntimeError):
    pass


class UnsupportedConfigurationError(ReplayError):
    """The run's recorded configuration cannot be replayed (see capabilities.py)."""


class InplaceHookConflict(ReplayError):
    """The replayed step failed because an in-place op met a module backward hook."""


def explain_failure(stderr: str, reached_step: bool = True) -> str | None:
    """A sentence the user can act on for a replay failure we recognise, else None."""
    if not reached_step:
        return (
            "make sure the script calls td.auto(model=..., optimizer=...) once and wraps each "
            "training step in `with td.step(step, batch=batch):`, and that it runs far enough to "
            "reach the step"
        )
    if "does not have a deterministic implementation" in stderr:
        return None  # handled separately (NondeterministicOpError)
    if "BackwardHook" in stderr and "inplace" in stderr:
        return (
            "an in-place operation (for example `x += y` or F.relu(x, inplace=True) written "
            "inside forward) conflicts with module backward hooks. torch-diverge repeats the "
            "replay with tensor hooks automatically; if it still fails, set "
            "TORCH_DIVERGE_BACKWARD_HOOKS=tensor"
        )
    if "KeyboardInterrupt" in stderr:
        return (
            "the training script was interrupted (KeyboardInterrupt) while it was being replayed; "
            "nothing was recorded"
        )
    if "out of memory" in stderr.lower():
        return (
            "the replay ran out of memory; tracing keeps a fingerprint of every tensor of the "
            "step, so use a smaller batch or replay on a smaller model"
        )
    missing = re.search(r"(?:ModuleNotFoundError|ImportError): .*?'([^']+)'", stderr)
    if missing:
        return (
            f"the script could not import {missing.group(1)!r}: replay runs it from the current "
            "directory in the current environment, so run `replay` where the script normally runs"
        )
    return None


def write_atomic(path: Path, text: str) -> None:
    """Publish `text` at `path` all at once: written to a temporary file, flushed and fsynced, then
    renamed over the target. A reader (or a process that dies next) sees the old file or the whole
    new one, never half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _finish_process() -> None:
    """End the replay process now. The step is logged; nothing the script does after this point
    (its `finally` blocks, `atexit` handlers, final checkpoint saves, log flushes) may run, because
    it could overwrite files from the original run."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(0)


_TAG = re.compile(r"[A-Za-z0-9._-]*")
_RESERVED_ENV = ("TORCH_DIVERGE_REPLAY_", ENV_TRUST_CHECKPOINTS, "TORCH_DIVERGE_OUT")


def _inside(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
    except (ValueError, OSError):
        return False
    return True


def validate_command(command: object, run_dir: Path) -> list[str]:
    """The training command to run, checked.

    It must be written by the person running the replay. Whatever a run directory stores about
    how it was recorded is information only (a directory can come from anyone), so nothing here
    reads it. The command is run as an argument list, never through a shell.
    """
    if not isinstance(command, (list, tuple)) or not command:
        raise ReplayError("the training command must be a non-empty list of arguments")
    argv = list(command)
    for arg in argv:
        if not isinstance(arg, str) or not arg or "\x00" in arg:
            raise ReplayError("every argument of the training command must be a non-empty string")
    for arg in argv:
        candidate = Path(arg)
        if candidate.exists() and _inside(candidate, run_dir):
            raise ReplayError(
                f"{arg!r} lives inside the run directory. A run directory is data, not code: "
                "replay only runs a script you supply from outside it."
            )
    return argv


def validate_env(env: dict[str, str] | None) -> dict[str, str]:
    """Extra environment variables for the replay processes (fixes), checked."""
    out: dict[str, str] = {}
    for key, value in (env or {}).items():
        if not key or "=" in key or "\x00" in key or "\x00" in str(value):
            raise ReplayError(f"invalid environment variable {key!r}")
        if key.startswith(_RESERVED_ENV):
            raise ReplayError(f"environment variable {key} is set by torch-diverge itself")
        out[key] = str(value)
    return out


class NondeterministicOpError(ReplayError):
    """PyTorch refused to run an op in deterministic mode; `op` is the name it reported."""

    def __init__(self, op: str, message: str) -> None:
        super().__init__(message)
        self.op = op


class Divergence(BaseModel):
    seq: int
    kind: Literal["op", "module"]
    phase: str
    module: str | None
    name: str
    # True when the two logs differ in shape (different op/module at this position, or one log
    # ended early) rather than in values.
    structural: bool = False
    # Magnitude, from the two runs' output statistics (raw tensors are not kept).
    l2_delta: float | None = None
    max_abs_a: float | None = None
    max_abs_b: float | None = None


class ReplayResult(BaseModel):
    step: int
    restore_step: int
    diverged: bool
    first_divergent_op: Divergence | None = None
    first_divergent_module: Divergence | None = None
    # Set when op-level logging was unavailable and only module-level results exist.
    fallback_reason: str | None = None
    # Operation outputs that could not be fingerprinted: a difference there is not detected.
    unhashable_outputs: int = 0
    # Did the replayed step start from the state the recording had before it? Steps between the
    # restored checkpoint and the target run unlogged, so non-determinism there would otherwise
    # be blamed on the target step.
    pre_step_state: PreStepState = "unknown"
    # Which operation introduced the difference and which only carried it (causal.py).
    causal: CausalAnalysis | None = None
    # Restrictions that applied to this replay (limited or untested capabilities, tracing limits).
    capability_notes: list[str] = []
    # What the pre-step check does and does not establish about the restored state.
    restoration_notes: list[str] = []


def hash_or_marker(obj: object) -> str:
    """Hash `obj`, or an 'unhashable:' marker if it has no fingerprint."""
    try:
        return hash_nested(obj)
    except UnsupportedValueError as exc:
        return unhashable_marker(exc)


def verify_batch(step: int, batch: object, expected: str | None) -> None:
    """Check that the batch reached during replay is the recorded one.

    Nothing can be checked when the recording has no hash for it (the batch could not be
    fingerprinted when it was recorded); that is skipped, not reported as a mismatch.
    """
    if expected is None or is_unhashable(expected):
        return
    actual = hash_or_marker(batch)
    if is_unhashable(actual):
        raise ReplayError(
            f"the batch at step {step} cannot be fingerprinted now, so it cannot be checked "
            "against the recording; make sure the data pipeline is the same as when recording"
        )
    if actual != expected:
        raise ReplayError(
            f"batch at step {step} differs from the recorded one, so the replay would not "
            "start from the same inputs. Make the data order reproducible and record again."
        )


def count_unhashable(entries: list[FineEntry]) -> int:
    return sum(1 for e in entries for o in e.outputs if is_unhashable(o.hash))


def find_divergence(
    a: list[FineEntry], b: list[FineEntry], kind: Literal["op", "module"]
) -> Divergence | None:
    """First entry of `kind` whose output hashes (or position in the log) differ."""
    la = [e for e in a if e.kind == kind]
    lb = [e for e in b if e.kind == kind]
    for x, y in zip(la, lb, strict=False):
        if (x.name, x.phase, x.module) != (y.name, y.phase, y.module) or len(x.outputs) != len(
            y.outputs
        ):
            return _divergence(x, structural=True)
        for ox, oy in zip(x.outputs, y.outputs, strict=True):
            if is_unhashable(ox.hash) or is_unhashable(oy.hash):
                continue  # no fingerprint on one side: neither a match nor a difference
            if ox.hash != oy.hash:
                return _divergence(
                    x, l2_delta=abs(ox.l2 - oy.l2), max_abs_a=ox.max_abs, max_abs_b=oy.max_abs
                )
    if len(la) != len(lb):
        longer = la if len(la) > len(lb) else lb
        return _divergence(longer[min(len(la), len(lb))], structural=True)
    return None


def _divergence(e: FineEntry, **extra: Any) -> Divergence:
    return Divergence(
        seq=e.seq, kind=e.kind, phase=e.phase, module=e.module, name=e.name, **extra
    )


class ReplayRecorder:
    """Stands in for CoarseRecorder when the process runs in replay mode."""

    def __init__(
        self,
        run_dir: str | Path,
        target: int,
        log_path: str | Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        stack_seq: int | None = None,
        registry: StateRegistry | None = None,
        trust_checkpoints: bool | None = None,
        exit_fn: Callable[[], None] | None = None,
    ) -> None:
        self._exit = exit_fn if exit_fn is not None else _finish_process
        self.store = RunStore(run_dir)
        self.target = target
        self.log_path = Path(log_path)
        self.model, self.optimizer = model, optimizer
        self.registry = registry if registry is not None else default_registry
        self.trust = (
            trust_checkpoints
            if trust_checkpoints is not None
            else os.environ.get(ENV_TRUST_CHECKPOINTS) == "1"
        )
        self.restore_step = _restore_step(self.store, target)
        self.fine = FineRecorder(
            model,
            optimizer,
            stack_seq=stack_seq,
            backward_hooks=os.environ.get(ENV_BACKWARD_HOOKS, "auto"),  # type: ignore[arg-type]
        )

    def _check_batch(self, step: int, batch: object, expected: str | None) -> None:
        verify_batch(step, batch, expected)

    def _restore(self, batch: object) -> None:
        try:
            ckpt = self.store.load_checkpoint(self.restore_step, trust=self.trust)
        except UnsafeStateError as exc:
            raise ReplayError(str(exc)) from exc
        missing = [k for k in ("model", "optimizer", "rng") if k not in ckpt]
        if missing:
            raise ReplayError(
                f"the checkpoint at step {self.restore_step} lacks {missing}: "
                f"{ckpt.get('dropped', 'it was not saved')}"
            )
        expected = ckpt.get("batch_hash")
        if expected is None and "batch" in ckpt:
            expected = hash_or_marker(ckpt["batch"])
        self._check_batch(self.restore_step, batch, expected)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        try:
            self.registry.restore(
                ckpt.get("state", {}),
                ckpt.get("trusted_state", {}),
                trusted_names=ckpt.get("trusted_names", ()),
                allow_trusted=self.trust,
                skipped=ckpt.get("state_skipped"),
            )
        except StateError as exc:
            raise ReplayError(str(exc)) from exc
        if "grads" in ckpt:  # gradients carried in from earlier micro-steps
            for p, g in zip(self.model.parameters(), ckpt["grads"], strict=True):
                p.grad = None if g is None else g.clone()
        restore_rng_states(ckpt["rng"])  # last, so nothing above can consume random numbers

    def _pre_state(self, step: int) -> tuple[str, bool | None]:
        """Fingerprint of the model now, and whether it equals the recorded state after the
        previous recorded step (None when there is nothing to compare with)."""
        now = hash_or_marker(self.model.state_dict())
        earlier = [r for r in self.store.read_steps() if r.step < step]
        if not earlier or is_unhashable(now):
            return now, None
        expected = max(earlier, key=lambda r: r.step).param_hash
        return now, None if is_unhashable(expected) else now == expected

    @contextmanager
    def step(self, step: int, batch: object = None) -> Iterator[StepContext]:
        ctx = StepContext()  # disabled: replay records the step itself, whatever the script reports
        if step < self.restore_step:
            yield ctx
            return
        if step == self.restore_step:
            self._restore(batch)
        if step != self.target:
            yield ctx
            return
        if step > self.restore_step:
            recorded = {r.step: r for r in self.store.read_steps()}.get(step)
            self._check_batch(step, batch, recorded.batch_hash if recorded else None)
        pre_hash, pre_matches = self._pre_state(step)
        with self.fine.record():
            yield ctx
        log = self.fine.log(step).model_copy(
            update={
                "pre_state_hash": pre_hash,
                "pre_state_matches_record": pre_matches,
                "fix_applied": startup_applied(),
            }
        )
        write_atomic(self.log_path, log.model_dump_json())  # complete on disk before we may exit
        self._exit()  # the step is recorded; skip the rest of the script, cleanup code included


def _restore_step(store: RunStore, target: int) -> int:
    usable = [s for s in store.checkpoint_steps() if s <= target]
    if not usable:
        raise ReplayError(f"no checkpoint at or before step {target} in {store.path}")
    return max(usable)


def _restoration_notes(
    store: RunStore, restore: int, step: int, first: FineLog, second: FineLog
) -> list[str]:
    """Say what was actually verified about the state the replay started from."""
    state = _pre_step_state(first, second)
    notes = []
    if state == "matches_recording":
        notes.append(
            "Model parameters and buffers matched the recording before the step. Optimizer "
            "state, random-number state and registered state are restored from the checkpoint "
            "but were not compared against the recording."
        )
    elif state == "unknown":
        notes.append(
            "The restored state could not be verified: there is no recorded state for the "
            "previous step, or it could not be fingerprinted. Nothing here confirms that the "
            "replay started where the original step did."
        )
    try:
        outside = [s for s in store.read_meta().get("outside_step_changes", []) if restore < s <= step]
    except FileNotFoundError:
        outside = []
    if outside:
        notes.append(
            f"Model state changed outside td.step before step(s) {outside}, between the restored "
            "checkpoint and the replayed step. The script re-runs that code, but a change made "
            "through a path the recorder cannot see (.data, NumPy views) is not checked."
        )
    return notes


def _capabilities(store: RunStore) -> list[Capability]:
    """The capabilities recorded with the run (none for runs recorded before they existed)."""
    try:
        raw = store.read_meta().get("capabilities", [])
    except FileNotFoundError:
        return []
    return [Capability.model_validate(item) for item in raw]


def _run_with_retry(
    store: RunStore,
    step: int,
    command: list[str],
    log_path: Path,
    env: dict[str, str] | None,
    cwd: str | Path | None,
    timeout: float | None,
    stack_seq: int | None = None,
) -> tuple[FineLog, bool]:
    """Run once; if an in-place op met a module backward hook, run again with tensor hooks."""
    try:
        return _run_once(store, step, command, log_path, env, cwd, timeout, stack_seq), False
    except InplaceHookConflict:
        tensor_env = {**(env or {}), ENV_BACKWARD_HOOKS: "tensor"}
        return _run_once(store, step, command, log_path, tensor_env, cwd, timeout, stack_seq), True


def _pre_step_state(first: FineLog, second: FineLog) -> PreStepState:
    a, b = first.pre_state_hash, second.pre_state_hash
    if a and b and not is_unhashable(a) and not is_unhashable(b) and a != b:
        return "differs_between_replays"
    flags = [first.pre_state_matches_record, second.pre_state_matches_record]
    if any(f is False for f in flags):
        return "differs_from_recording"
    if all(f is True for f in flags):
        return "matches_recording"
    return "unknown"


def _run_once(
    store: RunStore,
    step: int,
    command: list[str],
    log_path: Path,
    env: dict[str, str] | None,
    cwd: str | Path | None,
    timeout: float | None,
    stack_seq: int | None = None,
) -> FineLog:
    log_path.unlink(missing_ok=True)
    full_env = {
        **os.environ,
        **(env or {}),
        ENV_REPLAY_RUN: str(store.path),
        ENV_REPLAY_STEP: str(step),
        ENV_REPLAY_LOG: str(log_path),
    }
    if stack_seq is not None:
        full_env[ENV_REPLAY_STACK_SEQ] = str(stack_seq)
    try:
        proc = subprocess.run(
            command, check=False, env=full_env, cwd=cwd, timeout=timeout, capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired as exc:
        log_path.unlink(missing_ok=True)
        raise ReplayError(
            f"the replay timed out after {timeout:g} s and was stopped; raise --timeout, or replay "
            "a step that is cheaper to re-run"
        ) from exc
    except OSError as exc:
        raise ReplayError(f"could not start the training command {command[0]!r}: {exc}") from exc
    except BaseException:  # KeyboardInterrupt in this process: subprocess.run has stopped the child
        log_path.unlink(missing_ok=True)
        raise
    if proc.returncode != 0:
        match = _NONDETERMINISTIC.search(proc.stderr)
        if match:
            raise NondeterministicOpError(match.group(1), proc.stderr[-2000:])
        hint = explain_failure(proc.stderr)
        if hint and "BackwardHook" in proc.stderr and ENV_BACKWARD_HOOKS not in (env or {}):
            raise InplaceHookConflict(
                f"{hint[0].upper()}{hint[1:]}.\n\nreplay process failed (exit {proc.returncode}):\n"
                f"{proc.stderr[-2000:]}"
            )
        raise ReplayError(
            (f"{hint[0].upper()}{hint[1:]}.\n\n" if hint else "")
            + f"replay process failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}"
        )
    if not log_path.exists():
        how = explain_failure("", reached_step=False) or ""
        raise ReplayError(
            f"the script never reached step {step}; nothing was recorded. "
            f"{how[:1].upper()}{how[1:]}."
        )
    return FineLog.model_validate_json(log_path.read_text(encoding="utf8"))


def replay_step(
    run_dir: str | Path,
    step: int,
    command: list[str],
    cwd: str | Path | None = None,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
    tag: str = "",
    trust_checkpoints: bool | None = None,
) -> ReplayResult:
    """Replay `step` of run `run_dir` twice by re-running `command`, and compare the logs.

    `env` adds environment variables to both processes (used to apply a fix); `tag` keeps the
    output files of such variants apart from the plain replay. `trust_checkpoints` lets the
    replay read pickled custom state from the recording (default: the environment variable
    TORCH_DIVERGE_TRUST_CHECKPOINTS); only use it for recordings you made yourself.
    """
    store = RunStore(run_dir)
    if not store.path.is_dir():
        raise ReplayError(f"{store.path} is not a run directory")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ReplayError("the step must be a non-negative integer")
    if not _TAG.fullmatch(tag):
        raise ReplayError(f"invalid tag {tag!r}")
    command = validate_command(command, store.path)
    env = validate_env(env)
    version = store.fingerprint_version()
    # Only a directory that holds a recording can be "old": an empty or missing one has nothing
    # to refuse, and falls through to the clearer "no checkpoint" error below.
    if (store.path / "meta.json").exists() and version != HASH_VERSION:
        raise ReplayError(
            f"this run was recorded with fingerprint format v{version}, but this torch-diverge "
            f"uses v{HASH_VERSION}, so its recorded hashes cannot be checked; record the run again"
        )
    if (store.path / "meta.json").exists() and store.checkpoint_format() != CHECKPOINT_FORMAT:
        raise ReplayError(
            f"this run was recorded with checkpoint format v{store.checkpoint_format()}, but this "
            f"torch-diverge uses v{CHECKPOINT_FORMAT}; old checkpoints are never loaded because "
            "that needs unrestricted unpickling. Record the run again."
        )
    caps = _capabilities(store)
    blocked = unsupported(caps)
    if blocked:
        raise UnsupportedConfigurationError(
            "this run cannot be replayed: "
            + "; ".join(f"{c.name}: {c.detail}" for c in blocked)
        )
    notes = [f"{c.name}: {c.detail}" for c in caps if c.status in ("limited", "untested")]
    restore = _restore_step(store, step)
    out_dir = store.path / "replay"
    out_dir.mkdir(exist_ok=True)
    if trust_checkpoints is None:
        trust_checkpoints = os.environ.get(ENV_TRUST_CHECKPOINTS) == "1"
    run_env = {**(env or {}), **({ENV_TRUST_CHECKPOINTS: "1"} if trust_checkpoints else {})}

    retried = False
    logs = []
    for i in (1, 2):
        log, again = _run_with_retry(
            store, step, command, out_dir / f"step_{step:06d}{tag}_run{i}.json", run_env, cwd,
            timeout,
        )
        retried = retried or again
        logs.append(log)
    if ENV_FIX in run_env and not all(log.fix_applied for log in logs):
        raise ReplayError(
            "the candidate fix was not applied in the replay process (torch_diverge could not "
            "be imported at interpreter startup, so the fix flags never ran); a replay without "
            "the fix cannot verify it"
        )
    if retried:
        notes.append(
            "backward_hooks: the first replay failed on an in-place operation inside forward(), so "
            "it was repeated with tensor hooks (module-level backward entries are not recorded)"
        )
    first, second = logs
    op = find_divergence(first.entries, second.entries, "op")
    module = find_divergence(first.entries, second.entries, "module")
    result = ReplayResult(
        step=step,
        restore_step=restore,
        diverged=op is not None or module is not None,
        first_divergent_op=op,
        first_divergent_module=module,
        fallback_reason=first.fallback_reason or second.fallback_reason,
        unhashable_outputs=max(count_unhashable(first.entries), count_unhashable(second.entries)),
        pre_step_state=_pre_step_state(first, second),
        causal=analyze(first.entries, second.entries),
        capability_notes=list(dict.fromkeys([*notes, *first.limits, *second.limits])),
        restoration_notes=_restoration_notes(store, restore, step, first, second),
    )
    write_atomic(out_dir / f"step_{step:06d}{tag}.json", result.model_dump_json(indent=2))
    return result


def capture_stack(
    run_dir: str | Path,
    step: int,
    seq: int,
    command: list[str],
    cwd: str | Path | None = None,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
) -> list[str] | None:
    """Python stack of the op with sequence number `seq` during a replay of `step`."""
    store = RunStore(run_dir)
    command = validate_command(command, store.path)
    env = validate_env(env)
    out = store.path / "replay"
    out.mkdir(exist_ok=True)
    log, _ = _run_with_retry(
        store, step, command, out / f"step_{step:06d}_stack.json", env, cwd, timeout, seq
    )
    return log.stack
