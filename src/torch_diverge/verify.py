"""Fix verification by rerunning, and the end-to-end diagnosis (SPEC.md §7, §6.4-6.5).

Data and seeding fixes are verified by recording both runs again with the fix applied and
checking that the field behind the cause now matches at every step. Op-level fixes are verified
by replaying the divergent step twice with the fix applied: the outputs must match, or (for
ATOMIC_ACCUM) PyTorch must raise its "no deterministic implementation" error, which confirms
the op.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from pydantic import BaseModel

from torch_diverge.causes import Cause
from torch_diverge.classify import Classification, ProbeResult, classify
from torch_diverge.compare import CompareResult, compare_runs
from torch_diverge.fixes import Fix, fix_env
from torch_diverge.recorder.coarse import ENV_CKPT_EVERY, ENV_MAX_STEPS, ENV_OUT
from torch_diverge.replay import (
    ENV_REPLAY_RUN,
    NondeterministicOpError,
    ReplayResult,
    UnsupportedConfigurationError,
    capture_stack,
    replay_step,
)
from torch_diverge.store import RunStore

# Which recorded field must now match at every step for each data/seeding fix.
_FIELD_BEHIND = {
    Cause.DATA_WORKERS: "batch_hash",
    Cause.DATA_SHUFFLE: "batch_hash",
    Cause.SEEDING: "rng_hash",
}
_DETERMINISTIC_MODE = Fix(deterministic_algorithms=True)


class Verification(BaseModel):
    verified: bool | None  # None: nothing to verify (reported-only causes)
    method: str
    detail: str


class _Context(BaseModel):
    run_a: str
    run_b: str
    command: list[str]


class Diagnosis(BaseModel):
    compare: CompareResult
    replay: ReplayResult | None = None
    classification: Classification | None = None
    verification: Verification | None = None
    note: str | None = None
    run_a: str | None = None
    run_b: str | None = None
    command: list[str] | None = None


def record_run(
    command: list[str],
    out_dir: str | Path,
    fix: Fix | None = None,
    ckpt_every: int = 1,
    cwd: str | Path | None = None,
    timeout: float | None = None,
    max_steps: int | None = None,
) -> Path:
    """Run `command` once with recording on (and `fix` applied, if given)."""
    out = Path(out_dir)
    env = {k: v for k, v in os.environ.items() if k != ENV_REPLAY_RUN}
    env.update({ENV_OUT: str(out), ENV_CKPT_EVERY: str(ckpt_every)})
    env.pop(ENV_MAX_STEPS, None)
    if max_steps is not None:
        env[ENV_MAX_STEPS] = str(max_steps)
    if fix is not None:
        env.update(fix_env(fix, env))
    proc = subprocess.run(
        command, check=False, env=env, cwd=cwd, timeout=timeout, capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise RuntimeError(f"training command failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}")
    if fix is not None:
        try:
            applied = RunStore(out).read_meta().get("fix_applied")
        except FileNotFoundError:
            applied = None
        if applied is not True:
            raise RuntimeError(
                "the candidate fix was not applied in the training process (torch_diverge could "
                "not be imported at interpreter startup, or the script never called td.auto), so "
                "a run with it cannot verify it"
            )
    RunStore(out).update_meta({"command": command})
    return out


def _probe(
    run_a: Path, step: int, command: list[str], cwd: str | Path | None
) -> ProbeResult:
    """Replay the step with deterministic algorithms on (the empirical test of SPEC.md §7)."""
    try:
        result = replay_step(
            run_a, step, command, cwd=cwd, env=fix_env(_DETERMINISTIC_MODE), tag=".probe"
        )
    except NondeterministicOpError as exc:
        return ProbeResult(outcome="error", error_op=exc.op, message=str(exc))
    return ProbeResult(outcome="diverges" if result.diverged else "matches")


def verify_fix(
    c: Classification,
    run_a: str | Path,
    command: list[str],
    cwd: str | Path | None = None,
    ckpt_every: int = 1,
    max_steps: int | None = None,
) -> Verification:
    if c.cause == Cause.ENV:
        return Verification(verified=None, method="n/a", detail="Environment causes are reported only.")
    if c.fix is None or c.step is None:
        return Verification(verified=None, method="n/a", detail="No automatic fix for this cause.")
    run_a = Path(run_a)

    if c.cause in _FIELD_BEHIND:
        field = _FIELD_BEHIND[c.cause]
        a = record_run(command, run_a / "verify" / "A", c.fix, ckpt_every, cwd, max_steps=max_steps)
        b = record_run(command, run_a / "verify" / "B", c.fix, ckpt_every, cwd, max_steps=max_steps)
        steps_a = {r.step: r for r in RunStore(a).read_steps()}
        steps_b = {r.step: r for r in RunStore(b).read_steps()}
        common = sorted(steps_a.keys() & steps_b.keys())
        bad = [s for s in common if getattr(steps_a[s], field) != getattr(steps_b[s], field)]
        return Verification(
            verified=bool(common) and not bad,
            method=f"rerun both runs with the fix (compared {field} only)",
            detail=(
                f"{field} matches at all {len(common)} steps. Parameters, gradients and the other "
                "recorded fields were not required to match, so this does not by itself show "
                "that the runs are reproducible."
                if common and not bad
                else f"{field} still differs at steps {bad[:5]}."
            ),
        )

    probe = c.probe if c.fix == _DETERMINISTIC_MODE else None
    if probe is None:
        try:
            result = replay_step(
                run_a, c.step, command, cwd=cwd, env=fix_env(c.fix), tag=".fixed"
            )
            probe = ProbeResult(outcome="diverges" if result.diverged else "matches")
        except NondeterministicOpError as exc:
            probe = ProbeResult(outcome="error", error_op=exc.op, message=str(exc))
    method = "replay the step twice with the fix (one step, not a full run)"
    if probe.outcome == "matches":
        return Verification(
            verified=True,
            method=method,
            detail="The two replays of this step are bitwise identical. A full run was not "
            "re-checked.",
        )
    if probe.outcome == "error":
        confirmed = c.cause == Cause.ATOMIC_ACCUM
        return Verification(
            verified=confirmed,
            method=method,
            detail=f"PyTorch raised: {probe.error_op} does not have a deterministic implementation"
            + (
                ", which confirms the op as non-deterministic. This does not show the suggested "
                "fix works: with it enabled, training raises for this op."
                if confirmed
                else "."
            ),
        )
    return Verification(
        verified=False,
        method=method,
        detail="The replays still differ with the fix applied.",
    )


def diagnose(
    run_a: str | Path,
    run_b: str | Path,
    command: list[str],
    verify: bool = True,
    cwd: str | Path | None = None,
    max_steps: int | None = None,
) -> Diagnosis:
    """Compare two recorded runs, replay the divergent step if needed, classify and verify."""
    run_a = Path(run_a)
    cmp = compare_runs(run_a, run_b)
    ctx = _Context(run_a=str(run_a), run_b=str(run_b), command=command)
    if not cmp.diverged:
        return Diagnosis(compare=cmp, **ctx.model_dump())
    assert cmp.step is not None

    replay = None
    if cmp.needs_replay:
        try:
            replay = replay_step(run_a, cmp.step, command, cwd=cwd)
        except UnsupportedConfigurationError as exc:
            # The runs diverge, and that is worth reporting even though the step cannot be traced.
            return Diagnosis(**ctx.model_dump(), compare=cmp, note=f"{exc}.")
        if not replay.diverged:
            return Diagnosis(
                **ctx.model_dump(),
                compare=cmp,
                replay=replay,
                note=f"The divergence at step {cmp.step} did not reproduce when the step was "
                "replayed; it may depend on state from earlier steps or on the hardware.",
            )

    store = RunStore(run_a)
    step = cmp.step
    classification = classify(
        cmp,
        store.read_env(),
        store.read_loaders(),
        replay,
        probe=lambda: _probe(run_a, step, command, cwd),
        stack_probe=lambda seq: capture_stack(run_a, step, seq, command, cwd=cwd),
    )
    verification = verify_fix(classification, run_a, command, cwd, max_steps=max_steps) if verify else None
    note = None
    if replay is not None and replay.pre_step_state == "differs_between_replays":
        note = (
            f"The two replays already differed before step {cmp.step} began (steps between the "
            f"checkpoint at step {replay.restore_step} and the target run unrecorded), so the "
            "operation named here may only be where an earlier difference shows up. Record with "
            "--ckpt-every 1 to replay from the step itself."
        )
    elif replay is not None and replay.pre_step_state == "differs_from_recording":
        note = (
            f"The replayed state before step {cmp.step} does not equal the recorded state after "
            "the previous step: something outside the registered state differs (or changes "
            "parameters between steps). Register it with td.register_state."
        )
    return Diagnosis(
        **ctx.model_dump(),
        compare=cmp,
        replay=replay,
        classification=classification,
        verification=verification,
        note=note,
    )
