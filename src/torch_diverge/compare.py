"""Alignment, first-divergence search and triage (SPEC.md §6.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from torch_diverge.causes import Cause
from torch_diverge.env import diff_env
from torch_diverge.store import RunStore, StepRecord

# Fields that mark a step as divergent, in reporting order.
COMPARED_FIELDS = ("batch_hash", "rng_hash", "param_hash", "grad_hash")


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


def compare_runs(run_a: str | Path, run_b: str | Path) -> CompareResult:
    sa, sb = RunStore(run_a), RunStore(run_b)
    steps_a, steps_b = sa.read_steps(), sb.read_steps()
    env_diff = diff_env(sa.read_env(), sb.read_env())
    common = {r.step for r in steps_a} & {r.step for r in steps_b}
    result = CompareResult(
        diverged=False,
        env_diff=env_diff,
        steps_compared=len(common),
        length_mismatch=(len(steps_a), len(steps_b)) if len(steps_a) != len(steps_b) else None,
    )
    found = first_divergence(steps_a, steps_b)
    if found is None:
        return result

    step, fields = found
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
