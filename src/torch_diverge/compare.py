"""Alignment, first-divergence search and triage (SPEC.md §6.4)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, model_validator

from torch_diverge.causes import Cause
from torch_diverge.env import diff_env
from torch_diverge.fingerprint import UNHASHABLE_PREFIX, is_unhashable
from torch_diverge.store import RunStore, StepRecord

# Fields that mark a step as divergent, in reporting order. The optimizer state, the registered
# extra state and the loss are compared too: they can differ before any parameter does.
COMPARED_FIELDS = (
    "batch_hash", "rng_hash", "param_hash", "grad_hash",
    "optimizer_state_hash", "extra_state_hash", "loss",
)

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
    # Things the comparison could not see, e.g. a field that could not be fingerprinted.
    warnings: list[str] = []

    @model_validator(mode="after")
    def _derive_status(self) -> CompareResult:
        if self.status is None:
            self.status = "diverged" if self.diverged else "identical"
        return self


def exit_code(result: CompareResult) -> int:
    """0 identical, 1 diverged or different steps, 2 not comparable (or an unknown status)."""
    return _EXIT_CODES.get(result.status or ("diverged" if result.diverged else "identical"), 2)


def _differs(x: str | None, y: str | None) -> bool:
    """Do two recorded hashes differ? A field that could not be fingerprinted on either side is
    unknown, not different: it never claims a divergence (it is reported as a warning instead)."""
    if is_unhashable(x) or is_unhashable(y):
        return False
    return x != y


def _loss_differs(x: float | None, y: float | None) -> bool:
    """Bitwise: 0.0 and -0.0 differ, two NaNs of the same bits do not; a loss on one side only
    is a difference."""
    if x is None or y is None:
        return (x is None) != (y is None)
    return struct.pack("<d", x) != struct.pack("<d", y)


def _differing_fields(ra: StepRecord, rb: StepRecord) -> list[str]:
    return [
        f
        for f in COMPARED_FIELDS
        if (_loss_differs(ra.loss, rb.loss) if f == "loss" else _differs(getattr(ra, f), getattr(rb, f)))
    ]


def first_divergence(a: list[StepRecord], b: list[StepRecord]) -> tuple[int, list[str]] | None:
    """First step (aligned by step number) where any compared field differs."""
    by_a = {r.step: r for r in a}
    by_b = {r.step: r for r in b}
    for step in sorted(by_a.keys() & by_b.keys()):
        fields = _differing_fields(by_a[step], by_b[step])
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
            differing=_differing_fields(by_a[s], by_b[s]),
        )
        for s in sorted(by_a.keys() & by_b.keys())
    ]


_HASH_FIELDS = (
    "batch_hash", "rng_hash", "param_hash", "grad_hash", "optimizer_state_hash", "extra_state_hash"
)


def _unhashable_warnings(label: str, steps: list[StepRecord]) -> list[str]:
    """One warning per field that held an 'unhashable:' marker: equal markers hide differences."""
    out = []
    for field in _HASH_FIELDS:
        values = [v for r in steps if (v := getattr(r, field)) and v.startswith(UNHASHABLE_PREFIX)]
        if values:
            kinds = ", ".join(sorted({v.removeprefix(UNHASHABLE_PREFIX) for v in values}))
            out.append(
                f"run {label}: {field} could not be fingerprinted at {len(values)} step(s) "
                f"({kinds}); differences there are not detected."
            )
    return out


def _outside_changes(label: str, store: RunStore) -> list[str]:
    try:
        steps = store.read_meta().get("outside_step_changes", [])
    except FileNotFoundError:
        return []
    if not steps:
        return []
    return [(
        f"run {label} changed model state outside td.step before step(s) {list(steps)}. "
        "Operations outside td.step are not traced, so a divergence caused there cannot be "
        "localised by replay (a common cause: optimizer.step() called after the `with td.step` "
        "block)"
    )]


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
        warnings=(
            _unhashable_warnings("A", steps_a) + _unhashable_warnings("B", steps_b)
            + _outside_changes("A", sa) + _outside_changes("B", sb)
        ),
    )
    version_a, version_b = sa.fingerprint_version(), sb.fingerprint_version()
    if version_a != version_b:
        result.status = "incomparable"
        result.reason = (
            f"the runs were recorded with different fingerprint formats (A: v{version_a}, "
            f"B: v{version_b}), so their hashes cannot be compared; record both again"
        )
        return result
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
