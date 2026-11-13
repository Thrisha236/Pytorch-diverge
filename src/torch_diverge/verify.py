"""Fix verification by rerunning, and the end-to-end diagnosis (SPEC.md §7, §6.4-6.5).

A candidate fix is a hypothesis, tested in its own processes and reported as a record of what was
actually established, not as one flag:

    cause_confirmed        did the experiment support the cause (not just the rule that guessed it)?
    candidate_fix_applied  did the fix really run in the training process?
    replay_match           do two replays of the divergent step agree with the fix applied?
    full_run_match         do two complete recordings with the fix agree on EVERY recorded field?
    fix_verified           all of the above that apply: the only field that may be called "verified"

A fix is not verified because one recorded field matches, and PyTorch raising "no deterministic
implementation" confirms the operation as the problem but is not a repair: training with the fix
raises, so nothing was fixed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from torch_diverge.causes import Cause
from torch_diverge.classify import Classification, ProbeResult, classify
from torch_diverge.compare import CompareResult, compare_runs
from torch_diverge.fixes import Fix, fix_env
from torch_diverge.recorder.coarse import ENV_CKPT_EVERY, ENV_MAX_STEPS, ENV_OUT
from torch_diverge.replay import (
    ENV_REPLAY_RUN,
    NondeterministicOpError,
    ReplayError,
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
_SAFE_NAME = re.compile(r"[A-Za-z0-9._-]+")


CauseConfirmed = Literal["confirmed", "not_confirmed", "unknown"]
ReplayResultKind = Literal["matches", "diverges", "raised", "failed", "not_run"]
FullRunResult = Literal[
    "identical", "diverged", "incomparable", "step_mismatch", "raised", "not_run"
]


class Hypothesis(BaseModel):
    """One candidate explanation and the independent test of its proposed change."""

    name: str
    cause: str | None = None
    explanation: str = ""  # why this cause is suspected
    evidence: str = ""  # what supports it
    proposed_change: str = ""  # what would be changed
    fix: Fix | None = None
    cause_confirmed: CauseConfirmed = "unknown"
    candidate_fix_applied: bool | None = None
    replay_result: ReplayResultKind = "not_run"
    field_match: bool | None = None  # data/seeding: the field behind the cause now matches
    full_run_result: FullRunResult = "not_run"
    full_run_match: bool | None = None
    fix_verified: bool | None = None
    detail: str = ""
    notes: list[str] = []


class Verification(BaseModel):
    verified: bool | None  # = fix_verified; None: nothing to verify (reported-only causes)
    method: str
    detail: str
    # The record behind `verified` (defaults keep older diagnosis.json files loadable).
    cause_confirmed: CauseConfirmed = "unknown"
    candidate_fix_applied: bool | None = None
    replay_match: bool | None = None
    full_run_match: bool | None = None
    fix_verified: bool | None = None
    hypotheses: list[Hypothesis] = []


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


def _full_runs(
    name: str, fix: Fix, run_a: Path, command: list[str], cwd: str | Path | None, ckpt_every: int,
    max_steps: int | None,
) -> tuple[FullRunResult, CompareResult | None, str]:
    """Record two complete runs with the fix applied and compare them on every field."""
    base = run_a / "verify" / name
    for side in ("A", "B"):  # never mix these runs with ones left by an earlier diagnosis
        shutil.rmtree(base / side, ignore_errors=True)
    try:
        a = record_run(command, base / "A", fix, ckpt_every, cwd, max_steps=max_steps)
        b = record_run(command, base / "B", fix, ckpt_every, cwd, max_steps=max_steps)
        cmp = compare_runs(a, b)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        text = str(exc).strip() or type(exc).__name__
        return "raised", None, text if len(text) <= 600 else text[:300] + " ... " + text[-300:]
    if cmp.status == "identical":
        return "identical", cmp, ""
    if cmp.diverged:
        where = ", ".join(cmp.differing_fields)
        return "diverged", cmp, f"the runs still differ at step {cmp.step} ({where})"
    if cmp.status == "incomparable":
        return "incomparable", cmp, cmp.reason or "the runs could not be compared"
    return "step_mismatch", cmp, "the runs recorded different steps"


def run_hypothesis(
    *,
    name: str,
    fix: Fix,
    run_a: str | Path,
    step: int | None,
    command: list[str],
    cause: Cause | None = None,
    explanation: str = "",
    evidence: str = "",
    proposed_change: str = "",
    cwd: str | Path | None = None,
    ckpt_every: int = 1,
    max_steps: int | None = None,
    field: str | None = None,
    probe: ProbeResult | None = None,
    replay: bool = True,
    workdir: str | None = None,
) -> Hypothesis:
    """Test one candidate fix in its own processes and report what was established.

    `field` (data and seeding causes): the recorded field behind the cause, which must now match.
    Otherwise, with `replay` and a `step`, the divergent step is replayed twice with the fix first.
    The fix then has to make two complete recordings agree on every field to count as verified.
    """
    run_a = Path(run_a)
    folder = workdir or name
    if any(not _SAFE_NAME.fullmatch(part) or part in (".", "..") for part in (name, folder)):
        raise ValueError(
            f"invalid hypothesis name {name!r}: use letters, digits, '.', '_' and '-' only"
        )
    h = Hypothesis(
        name=name, cause=cause.value if cause else None, explanation=explanation,
        evidence=evidence, proposed_change=proposed_change, fix=fix,
    )
    # -- stage 1: replay the divergent step with the fix (op-level causes)
    if field is None and replay and step is not None:
        if probe is None:
            try:
                result = replay_step(
                    run_a, step, command, cwd=cwd, env=fix_env(fix), tag=f".{folder}"
                )
                h.replay_result = "diverges" if result.diverged else "matches"
                h.candidate_fix_applied = True
            except NondeterministicOpError as exc:
                probe = ProbeResult(outcome="error", error_op=exc.op, message=str(exc))
            except ReplayError as exc:
                h.replay_result = "failed"
                h.candidate_fix_applied = False if "was not applied" in str(exc) else None
                h.detail = str(exc).splitlines()[0]
                h.fix_verified = False
                return h
        if probe is not None:
            h.candidate_fix_applied = True
            outcomes: dict[str, ReplayResultKind] = {
                "matches": "matches", "diverges": "diverges", "error": "raised",
            }
            h.replay_result = outcomes[probe.outcome]
            if probe.outcome == "error":
                h.cause_confirmed = "confirmed" if cause == Cause.ATOMIC_ACCUM else "unknown"
                h.fix_verified = False
                h.detail = (
                    f"PyTorch raised: {probe.error_op} does not have a deterministic "
                    "implementation, which confirms the op as non-deterministic. It is not a repair: "
                    "with the fix enabled, training raises for this op."
                )
                h.notes.append("full runs were not attempted: the fix makes training raise")
                return h
        if h.replay_result == "diverges":
            h.cause_confirmed = "not_confirmed"
            h.fix_verified = False
            h.detail = "The replays still differ with the fix applied."
            h.notes.append("full runs were not attempted: the fix does not remove the difference")
            return h
        h.cause_confirmed = "confirmed"

    # -- stage 2: two complete runs with the fix, compared on every field
    result_kind, cmp, why = _full_runs(folder, fix, run_a, command, cwd, ckpt_every, max_steps)
    h.full_run_result = result_kind
    h.full_run_match = result_kind == "identical"
    if result_kind == "raised":
        h.candidate_fix_applied = False if "was not applied" in why else h.candidate_fix_applied
        h.fix_verified = False
        h.detail = f"A run with the fix failed: {why}"
        return h
    h.candidate_fix_applied = True
    if field is not None and cmp is not None:
        sa = {r.step: r for r in RunStore(run_a / "verify" / folder / "A").read_steps()}
        sb = {r.step: r for r in RunStore(run_a / "verify" / folder / "B").read_steps()}
        common = sorted(sa.keys() & sb.keys())
        bad = [x for x in common if getattr(sa[x], field) != getattr(sb[x], field)]
        h.field_match = bool(common) and not bad
        h.cause_confirmed = "confirmed" if h.field_match else "not_confirmed"
        if not h.field_match:
            h.fix_verified = False
            h.detail = f"{field} still differs at steps {bad[:5]}."
            return h
    h.fix_verified = bool(h.full_run_match)
    if h.full_run_match:
        h.detail = (
            "Two complete runs with the fix are bitwise identical on every recorded field"
            + (", and the two replays of the divergent step agree." if h.replay_result == "matches" else ".")
        )
    else:
        h.detail = (
            (
                f"{field} now matches, but " if field
                else "The step now replays identically, but " if h.replay_result == "matches"
                else "No replay of the step was run, and "
            )
            + f"{why}: "
            + (
                "the fix removed this cause but the runs are not yet reproducible."
                if field or h.replay_result == "matches"
                else "the fix did not make the runs reproducible."
            )
        )
    return h


def verify_hypotheses(
    run_a: str | Path,
    command: list[str],
    candidates: dict[str, Fix],
    step: int | None = None,
    cwd: str | Path | None = None,
    ckpt_every: int = 1,
    max_steps: int | None = None,
    replay: bool = False,
) -> list[Hypothesis]:
    """The Hypothesis Verification Lab: test several candidate fixes independently, each in its own
    processes and directory, and return one record per candidate (nothing is shared between them,
    and nothing is marked verified before its own complete-run comparison exists)."""
    return [
        run_hypothesis(
            name=name, fix=fix, run_a=run_a, step=step, command=command, cwd=cwd,
            ckpt_every=ckpt_every, max_steps=max_steps, replay=replay,
            proposed_change=fix.model_dump_json(exclude_defaults=True),
            workdir=f"lab-{name}",  # never the primary diagnosis's directory
        )
        for name, fix in candidates.items()
    ]


def _summarise(c: Classification, h: Hypothesis) -> Verification:
    if c.cause in _FIELD_BEHIND:
        method = (
            f"rerun both runs with the fix (compared {_FIELD_BEHIND[c.cause]} and then every field)"
        )
    elif h.replay_result in ("matches", "diverges", "raised", "failed"):
        method = (
            "replay the step twice with the fix"
            + (", then two complete runs compared on every field" if h.full_run_result != "not_run" else "")
        )
    else:
        method = "two complete runs with the fix compared on every field"
    return Verification(
        verified=h.fix_verified, method=method, detail=h.detail,
        cause_confirmed=h.cause_confirmed, candidate_fix_applied=h.candidate_fix_applied,
        replay_match={"matches": True, "diverges": False}.get(h.replay_result),
        full_run_match=h.full_run_match if h.full_run_result != "not_run" else None,
        fix_verified=h.fix_verified, hypotheses=[h],
    )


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
    h = run_hypothesis(
        name="fix", fix=c.fix, run_a=run_a, step=c.step, command=command, cause=c.cause,
        explanation=c.evidence, evidence=c.evidence, proposed_change=c.suggested_fix, cwd=cwd,
        ckpt_every=ckpt_every, max_steps=max_steps, field=_FIELD_BEHIND.get(c.cause),
        probe=c.probe if c.fix == _DETERMINISTIC_MODE else None,
    )
    return _summarise(c, h)


def diagnose(
    run_a: str | Path,
    run_b: str | Path,
    command: list[str],
    verify: bool = True,
    cwd: str | Path | None = None,
    max_steps: int | None = None,
    ckpt_every: int = 1,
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
    verification = (
        verify_fix(classification, run_a, command, cwd, ckpt_every=ckpt_every, max_steps=max_steps)
        if verify
        else None
    )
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
