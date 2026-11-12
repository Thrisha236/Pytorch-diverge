"""Cause taxonomy and classification rules (SPEC.md §7).

The rules prefer an empirical test over a list of "known bad ops". The name lists below are
hints only: the decisive evidence for op-level causes is the probe, a replay of the divergent
step with torch.use_deterministic_algorithms(True). If PyTorch itself raises "X does not have a
deterministic implementation", that name is ground truth.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from torch_diverge.causes import Cause
from torch_diverge.compare import CompareResult
from torch_diverge.env import EnvInfo
from torch_diverge.fixes import Fix, fix_for
from torch_diverge.replay import ReplayResult
from torch_diverge.store import LoaderInfo

# Hints only (see module docstring). Matched as substrings of the op name.
CONV_RNN_HINTS = ("conv", "rnn", "lstm", "gru")
ACCUM_HINTS = (
    "index_add", "scatter_add", "scatter_reduce", "index_put", "embedding_dense_backward",
    "embedding_bag",
)
MATMUL_OPS = {"mm", "addmm", "bmm", "baddbmm", "addbmm", "matmul", "linear", "mv", "addmv",
              "_addmm_activation"}

SUGGESTED_FIX = {
    Cause.ENV: "Pin the same PyTorch/CUDA/cuDNN versions and use the same GPU type for both runs.",
    Cause.DATA: "Make the data pipeline reproducible (seeded sampler, workers and augmentation).",
    Cause.DATA_WORKERS: "Seed the DataLoader workers (worker_init_fn) and pass a seeded "
    "torch.Generator.",
    Cause.DATA_SHUFFLE: "Pass a seeded torch.Generator to the DataLoader / sampler.",
    Cause.SEEDING: "Call a seed-everything helper (random, numpy, torch) at startup.",
    Cause.CUDNN_ALGO: "Set torch.backends.cudnn.benchmark = False and "
    "torch.backends.cudnn.deterministic = True.",
    Cause.ATOMIC_ACCUM: "Call torch.use_deterministic_algorithms(True), or use a deterministic "
    "alternative for the accumulating op.",
    Cause.CUBLAS: "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before the first CUDA call.",
    Cause.UNKNOWN_OP: "Inspect the op, its module and the stack trace; try "
    "torch.use_deterministic_algorithms(True) as a generic test.",
}


__all__ = ["Cause", "Classification", "ProbeResult", "classify", "parse_nondeterministic_error"]


class ProbeResult(BaseModel):
    """Outcome of replaying the divergent step with deterministic algorithms enabled."""

    outcome: Literal["matches", "diverges", "error"]
    error_op: str | None = None  # op named by PyTorch's "no deterministic implementation" error
    message: str = ""


class Classification(BaseModel):
    cause: Cause
    evidence: str
    suggested_fix: str
    fix: Fix | None = None
    step: int | None = None
    module: str | None = None
    op: str | None = None
    stack: list[str] | None = None
    probe: ProbeResult | None = None
    # How the operation was chosen. "introducer_candidate": the causal analysis found an operation
    # whose inputs matched and outputs differed. "first_difference": the first operation with a
    # differing output, which may only be carrying a difference that entered elsewhere (or the
    # trace could not tell). None: no operation was named.
    attribution: str | None = None
    attribution_confidence: str | None = None
    attribution_note: str | None = None


_NONDETERMINISTIC = re.compile(r"(\w+) does not have a deterministic implementation")


def parse_nondeterministic_error(message: str) -> str | None:
    match = _NONDETERMINISTIC.search(message)
    return match.group(1) if match else None


def _base(op: str) -> str:
    return op.split("::")[-1]


def _is_conv_or_rnn(op: str) -> bool:
    return any(h in op.lower() for h in CONV_RNN_HINTS)


def _is_accumulation(op: str) -> bool:
    return any(h in op.lower() for h in ACCUM_HINTS)


def _is_matmul(op: str) -> bool:
    return _base(op) in MATMUL_OPS


def _make(cause: Cause, evidence: str, cmp: CompareResult, **kw: object) -> Classification:
    return Classification(
        cause=cause,
        evidence=evidence,
        suggested_fix=SUGGESTED_FIX[cause],
        fix=fix_for(cause),
        step=cmp.step,
        **kw,  # type: ignore[arg-type]
    )


def _classify_data(cmp: CompareResult, loaders: list[LoaderInfo]) -> Classification:
    known = "; ".join(f"DataLoader {i}: {li.describe()}" for i, li in enumerate(loaders))
    unseeded_workers = [
        li for li in loaders if li.num_workers > 0 and not li.has_worker_init_fn and not li.has_generator
    ]
    if unseeded_workers:
        return _make(
            Cause.DATA_WORKERS,
            f"Batches differ at step {cmp.step} and a DataLoader uses "
            f"{unseeded_workers[0].num_workers} workers with no worker_init_fn or generator. "
            f"Recorded: {known}.",
            cmp,
        )
    if cmp.step == 0 and any(li.shuffle and not li.has_generator for li in loaders):
        return _make(
            Cause.DATA_SHUFFLE,
            "Batches differ from step 0 and the DataLoader shuffles without a generator. "
            f"Recorded: {known}.",
            cmp,
        )
    return _make(
        Cause.DATA,
        f"Batches differ at step {cmp.step}, but the recorded DataLoader settings don't show an "
        "unseeded worker or shuffle. A generator or worker_init_fn that is present may still not "
        f"seed anything. Recorded: {known or 'no DataLoader was seen'}.",
        cmp,
    )


def classify(
    cmp: CompareResult,
    env_a: EnvInfo,
    loaders: list[LoaderInfo],
    replay: ReplayResult | None = None,
    probe: Callable[[], ProbeResult] | None = None,
    stack_probe: Callable[[int], list[str] | None] | None = None,
) -> Classification:
    """Name the cause of the divergence found by `cmp` (and `replay`, for in-step causes)."""
    if cmp.cause == Cause.ENV:
        return _make(Cause.ENV, f"Environments differ: {', '.join(cmp.env_diff)}.", cmp)
    if cmp.cause == Cause.DATA:
        return _classify_data(cmp, loaders)
    if cmp.cause == Cause.SEEDING:
        return _make(Cause.SEEDING, "RNG state differs at the start of the step.", cmp)

    module = replay.first_divergent_module.module if replay and replay.first_divergent_module else None
    div = replay.first_divergent_op if replay else None
    if div is None:
        return _make(
            Cause.UNKNOWN_OP,
            "Only module-level results are available, so the exact op is unknown.",
            cmp,
            module=module,
        )
    op, module, seq = div.name, div.module, div.seq
    attribution, confidence, attribution_note = _attribution(replay)
    candidate = replay.causal.first_candidate if replay and replay.causal else None
    if candidate is not None and confidence in ("high", "medium"):
        # The operation whose inputs matched is a better answer than the first one whose output
        # merely differs. At low confidence the pairing may be shifted, so it stays a note.
        op, module = candidate.name, candidate.module
        seq = candidate.seq_a if candidate.seq_a is not None else seq
    elif candidate is not None:
        attribution = "first_difference"
        attribution_note = (
            f"the causal analysis found a candidate ({candidate.name} in "
            f"{candidate.module or 'no module'}) but with low confidence ({attribution_note}); "
            "the operation named is the first whose output differs"
        )
    where = {
        "module": module, "op": op, "attribution": attribution,
        "attribution_confidence": confidence, "attribution_note": attribution_note,
    }

    if _is_conv_or_rnn(op) and env_a.cudnn_benchmark:
        return _make(
            Cause.CUDNN_ALGO, f"{op} diverged and torch.backends.cudnn.benchmark is True.", cmp, **where
        )
    if _is_matmul(op) and env_a.deterministic_algorithms and env_a.cublas_workspace_config is None:
        return _make(
            Cause.CUBLAS,
            f"{op} diverged with deterministic mode on and CUBLAS_WORKSPACE_CONFIG unset.",
            cmp,
            **where,
        )

    result = probe() if probe else None
    if result is None:
        if _is_accumulation(op):
            return _make(Cause.ATOMIC_ACCUM, f"{op} is a scatter/index accumulation (name hint).", cmp, **where)
        return _make(Cause.UNKNOWN_OP, f"{op} diverged; no rule matched.", cmp, **where)

    if result.outcome == "error":
        named = result.error_op or "?"
        if _is_accumulation(named) or _is_accumulation(op):
            return _make(
                Cause.ATOMIC_ACCUM,
                f"PyTorch reports that {named} has no deterministic implementation.",
                cmp, probe=result, **where,
            )
        return _make(
            Cause.UNKNOWN_OP,
            f"PyTorch reports that {named} has no deterministic implementation, but it is not "
            "a known accumulation op.",
            cmp, probe=result, stack=_stack(stack_probe, seq), **where,
        )
    if result.outcome == "matches" and _is_accumulation(op):
        return _make(
            Cause.ATOMIC_ACCUM,
            f"{op} is an accumulation op and the replay is bitwise identical in deterministic mode.",
            cmp, probe=result, **where,
        )
    note = (
        "deterministic mode makes the replay bitwise identical"
        if result.outcome == "matches"
        else "deterministic mode does not remove the divergence"
    )
    return _make(
        Cause.UNKNOWN_OP,
        f"{op} diverged and matched no specific rule; {note}.",
        cmp, probe=result, stack=_stack(stack_probe, seq), **where,
    )


def _attribution(replay: ReplayResult | None) -> tuple[str | None, str | None, str | None]:
    """How trustworthy the named operation is, from the causal analysis."""
    causal = replay.causal if replay else None
    if causal is None or causal.outcome == "NOT_COMPARABLE":
        return "first_difference", None, "no input evidence: the first operation whose output differs"
    if causal.first_candidate is not None:
        return "introducer_candidate", causal.confidence, "; ".join(causal.notes) or None
    if causal.outcome == "INCONCLUSIVE":
        return (
            "first_difference",
            None,
            ("no operation could be shown to introduce the difference; the operation named is the "
             "first whose output differs and it may only carry a difference that entered elsewhere"),
        )
    return "first_difference", None, None


def _stack(stack_probe: Callable[[int], list[str] | None] | None, seq: int) -> list[str] | None:
    return stack_probe(seq) if stack_probe else None
