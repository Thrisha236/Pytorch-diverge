"""Alignment, first-divergence search and triage (SPEC.md §6.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, model_validator

from torch_diverge.causes import Cause
from torch_diverge.env import diff_env
from torch_diverge.store import RunStore, StepRecord

# Fields that mark a step as divergent, in reporting order.
COMPARED_FIELDS = ("batch_hash", "rng_hash", "param_hash", "grad_hash")

Status = Literal["identical", "diverged", "incomparable", "step_mismatch"]

# Process exit codes. "step_mismatch" is not identical, so it must not look like success.
_EXIT_CODES: dict[str, int] = {"identical": 0, "diverged": 1, "step_mismatch": 1, "incomparable": 2}


class CompareResult(BaseModel):
    diverged: bool
    step: int | None = None
    differing_fields: list[str] = []
    # ENV / DATA / SEEDING when triage settles it; None means in-step non-determinism.
    cause: Cause | None = None
    needs_replay: bool = False
    env_diff: dict[str, tuple[Any, Any]] = {}
    steps_compared: int = 0
    length_mismatch: tuple[int, int] | None = None
    # What the comparison can actually claim:
    #   identical     same steps, no field differs
    #   diverged      a field differs at `step`
    #   incomparable  no step numbers in common, so nothing could be compared (see `reason`)
    #   step_mismatch no divergence in the common steps, but the runs recorded different steps
    # Derived from `diverged` when not given, so older diagnosis.json files still load.
    status: Status | None = None
    reason: str | None = None
    steps_only_in_a: int = 0
    steps_only_in_b: int = 0

    @model_validator(mode="after")
    def _derive_status(self) -> CompareResult:
        if self.status is None:
            self.status = "diverged" if self.diverged else "identical"
        return self


def exit_code(result: CompareResult) -> int:
    """0 identical, 1 diverged or different steps, 2 not comparable (or an unknown status)."""
    return _EXIT_CODES.get(result.status or ("diverged" if result.diverged else "identical"), 2)


def first_divergence(a: list[StepRecord], b: list[StepRecord]) -> tuple[int, list[str]] | None:
    """First step (aligned by step number) where any compared field differs."""
    by_a = {r.step: r for r in a}
    by_b = {r.step: r for r in b}
    for step in sorted(by_a.keys() & by_b.keys()):
        fields = [f for f in COMPARED_FIELDS if getattr(by_a[step], f) != getattr(by_b[step], f)]
        if fields:
            return step, fields
    return None


class StepRow(BaseModel):
    step: int
    loss_a: float | None
    loss_b: float | None
    differing: list[str]  # compared fields that differ at this step (empty: bitwise equal)


def step_table(a: list[StepRecord], b: list[StepRecord]) -> list[StepRow]:
    """One row per step present in both runs, for reports."""
    by_a = {r.step: r for r in a}
    by_b = {r.step: r for r in b}
    return [
        StepRow(
            step=s,
            loss_a=by_a[s].loss,
            loss_b=by_b[s].loss,
            differing=[f for f in COMPARED_FIELDS if getattr(by_a[s], f) != getattr(by_b[s], f)],
        )
        for s in sorted(by_a.keys() & by_b.keys())
    ]


def _no_overlap_reason(set_a: set[int], set_b: set[int]) -> str:
    if not set_a and not set_b:
        return "neither run recorded any steps"
    if not set_a:
        return "run A recorded no steps"
    if not set_b:
        return "run B recorded no steps"
    return (
        f"the runs have no step numbers in common (A: {min(set_a)}..{max(set_a)}, "
        f"B: {min(set_b)}..{max(set_b)})"
    )


def compare_runs(run_a: str | Path, run_b: str | Path) -> CompareResult:
    sa, sb = RunStore(run_a), RunStore(run_b)
    steps_a, steps_b = sa.read_steps(), sb.read_steps()
    env_diff = diff_env(sa.read_env(), sb.read_env())
    set_a, set_b = {r.step for r in steps_a}, {r.step for r in steps_b}
    common = set_a & set_b
    result = CompareResult(
        diverged=False,
        env_diff=env_diff,
        steps_compared=len(common),
        length_mismatch=(len(steps_a), len(steps_b)) if len(steps_a) != len(steps_b) else None,
        steps_only_in_a=len(set_a - set_b),
        steps_only_in_b=len(set_b - set_a),
    )
    if not common:
        result.status, result.reason = "incomparable", _no_overlap_reason(set_a, set_b)
        return result
    found = first_divergence(steps_a, steps_b)
    if found is None:
        result.status = "step_mismatch" if set_a != set_b else "identical"
        return result

    step, fields = found
    result.status = "diverged"
    result.diverged, result.step, result.differing_fields = True, step, fields
    # Triage order from the spec: environment, then data, then seeding, else replay.
    if env_diff:
        result.cause = Cause.ENV
    elif "batch_hash" in fields:
        result.cause = Cause.DATA
    elif "rng_hash" in fields:
        result.cause = Cause.SEEDING
    else:
        result.needs_replay = True
    return result
