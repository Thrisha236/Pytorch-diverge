"""One-step replay from a checkpoint (SPEC.md §6.5).

The step's code lives in the user's script, so a replay re-runs the script twice in "replay
mode" (environment variables set by `replay_step`). In each process, `td.step` restores the
latest checkpoint at or before the target step from run A (model, optimizer, RNG), lets the
steps up to the target run, records the fine log for the target step, writes it, and exits.
Both processes start from identical state and batch, so any difference between the two logs
comes from non-determinism inside that step.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel

from torch_diverge.causal import CausalAnalysis, analyze
from torch_diverge.checkpoint import CHECKPOINT_FORMAT, UnsafeStateError
from torch_diverge.fingerprint import (
    HASH_VERSION,
    UnsupportedValueError,
    hash_nested,
    is_unhashable,
    unhashable_marker,
)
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

PreStepState = Literal[
    "matches_recording", "differs_from_recording", "differs_between_replays", "unknown"
]

_NONDETERMINISTIC = re.compile(r"(\w+) does not have a deterministic implementation")


class ReplayError(RuntimeError):
    pass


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
    ) -> None:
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
        self.fine = FineRecorder(model, optimizer, stack_seq=stack_seq)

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
    def step(self, step: int, batch: object = None) -> Iterator[None]:
        if step < self.restore_step:
            yield
            return
        if step == self.restore_step:
            self._restore(batch)
        if step != self.target:
            yield
            return
        if step > self.restore_step:
            recorded = {r.step: r for r in self.store.read_steps()}.get(step)
            self._check_batch(step, batch, recorded.batch_hash if recorded else None)
        pre_hash, pre_matches = self._pre_state(step)
        with self.fine.record():
            yield
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.fine.log(step).model_copy(
            update={"pre_state_hash": pre_hash, "pre_state_matches_record": pre_matches}
        )
        self.log_path.write_text(log.model_dump_json(), encoding="utf8")
        sys.exit(0)  # the step is recorded; skip the rest of the script


def _restore_step(store: RunStore, target: int) -> int:
    usable = [s for s in store.checkpoint_steps() if s <= target]
    if not usable:
        raise ReplayError(f"no checkpoint at or before step {target} in {store.path}")
    return max(usable)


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
    proc = subprocess.run(
        command, check=False, env=full_env, cwd=cwd, timeout=timeout, capture_output=True, text=True
    )
    if proc.returncode != 0:
        match = _NONDETERMINISTIC.search(proc.stderr)
        if match:
            raise NondeterministicOpError(match.group(1), proc.stderr[-2000:])
        raise ReplayError(f"replay process failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
    if not log_path.exists():
        raise ReplayError(f"the script never reached step {step}; nothing was recorded")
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
    restore = _restore_step(store, step)
    out_dir = store.path / "replay"
    out_dir.mkdir(exist_ok=True)
    if trust_checkpoints is None:
        trust_checkpoints = os.environ.get(ENV_TRUST_CHECKPOINTS) == "1"
    run_env = {**(env or {}), **({ENV_TRUST_CHECKPOINTS: "1"} if trust_checkpoints else {})}

    logs = [
        _run_once(
            store, step, command, out_dir / f"step_{step:06d}{tag}_run{i}.json", run_env, cwd, timeout
        )
        for i in (1, 2)
    ]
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
    )
    (out_dir / f"step_{step:06d}{tag}.json").write_text(
        result.model_dump_json(indent=2), encoding="utf8"
    )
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
    log = _run_once(
        store, step, command, out / f"step_{step:06d}_stack.json", env, cwd, timeout, seq
    )
    return log.stack
