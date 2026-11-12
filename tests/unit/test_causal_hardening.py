"""P3 semantic hardening: invocation mismatches, random-number state, separate outcomes, and reads of
memory that was never completely written. Focused regression tests only."""

from __future__ import annotations

from collections.abc import Callable

import noisy_op
import torch
import torch.nn.functional as F
from test_causal import chain_with_noise_at, op
from test_causal_arguments import trace_pair

from torch_diverge.causal import (
    INTRODUCER,
    INVOCATION_MISMATCH,
    MATCHING,
    PROPAGATED,
    UNRESOLVED,
    CausalAnalysis,
    analyze,
)
from torch_diverge.recorder.fine import FineEntry, FineRecorder

SQUARE = torch.arange(9.0).reshape(3, 3) / 7


def with_args(entry: FineEntry, **arguments: str) -> FineEntry:
    return entry.model_copy(update={"arguments": arguments, "arguments_captured": True})


def run_pair(a: Callable[[], None], b: Callable[[], None]) -> CausalAnalysis:
    la, lb = trace_pair(a, b)
    return analyze(la.entries, lb.entries)


# ------------------------------------------------------------------ 1. invocation mismatch


def test_matching_tensors_with_different_arguments_is_an_invocation_mismatch() -> None:
    r = run_pair(lambda: torch.sum(SQUARE, dim=1), lambda: torch.sum(SQUARE, dim=0))
    e = r.invocation_mismatches[0]
    assert e.classification == INVOCATION_MISMATCH and e.name == "aten::sum"
    assert r.counts[INVOCATION_MISMATCH] == 1 and r.counts[PROPAGATED] == 0 and r.counts[INTRODUCER] == 0
    assert r.invocation_mismatch_total == 1 and r.first_candidate is None
    assert r.outcome == "INCONCLUSIVE" and any("not introducers" in n for n in r.notes)


def test_different_tensors_and_different_arguments_is_still_propagation() -> None:
    a = [with_args(op(0, "aten::sum", ["x"], ["s"], "m"), dim="seq:[i:1]")]
    b = [with_args(op(0, "aten::sum", ["x2"], ["t"], "m"), dim="seq:[i:0]")]
    r = analyze(a, b)
    assert r.counts[PROPAGATED] == 1 and r.counts[INVOCATION_MISMATCH] == 0
    assert "non-tensor arguments also differ" in (r.propagated[0].reason or "")


def test_an_invocation_mismatch_does_not_hide_a_real_introducer_elsewhere() -> None:
    a = [with_args(op(0, "aten::sum", ["x"], ["s"], "m0"), dim="i:1"), op(1, "tdtest::noisy_add", ["y"], ["n"], "m1")]
    b = [with_args(op(0, "aten::sum", ["x"], ["t"], "m0"), dim="i:0"), op(1, "tdtest::noisy_add", ["y"], ["n2"], "m1")]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.name == "tdtest::noisy_add"
    assert r.invocation_mismatches[0].name == "aten::sum"


def test_equal_outputs_despite_different_arguments_are_matching_with_a_note() -> None:
    a = [with_args(op(0, "aten::foo", ["x"], ["s"], "m"), dim="i:1")]
    b = [with_args(op(0, "aten::foo", ["x"], ["s"], "m"), dim="i:0")]
    r = analyze(a, b)
    assert r.counts[MATCHING] == 1 and r.counts[INVOCATION_MISMATCH] == 0
    assert r.outcome == "IDENTICAL" and any("absorbed" in n for n in r.notes)


def test_the_mismatch_is_listed_in_the_text_chain() -> None:
    from torch_diverge.causal import format_chain

    r = run_pair(lambda: torch.sum(SQUARE, dim=1), lambda: torch.sum(SQUARE, dim=0))
    text = "\n".join(format_chain(r))
    assert "Called differently (1), not introducers: aten::sum" in text


# ------------------------------------------------------------------ 2. generator state


def seeded(seed: int) -> Callable[[], None]:
    def run() -> None:
        g = torch.Generator().manual_seed(seed)
        torch.randn(4, generator=g)

    return run


def test_the_state_of_an_explicit_generator_is_recorded_before_the_op() -> None:
    la, _ = trace_pair(seeded(3), seeded(3))
    randn = next(e for e in la.entries if e.name == "aten::randn")
    state = randn.arguments["generator_state"]
    assert state.startswith("gen:") and len(state) == 4 + 32
    g = torch.Generator().manual_seed(3)
    fresh = next(e for e in trace_pair(seeded(3), seeded(3))[0].entries if e.name == "aten::randn")
    assert fresh.arguments["generator_state"] == state and g is not None


def test_equal_generator_states_give_equal_runs() -> None:
    r = run_pair(seeded(5), seeded(5))
    assert r.outcome == "IDENTICAL" and r.counts[MATCHING] >= 1


def test_different_generator_states_are_an_input_difference_not_an_introducer() -> None:
    r = run_pair(seeded(1), seeded(2))
    assert r.first_candidate is None and r.counts[INTRODUCER] == 0
    e = r.propagated[0]
    assert e.name == "aten::randn" and "generator state differs" in (e.reason or "")
    assert r.outcome == "INCONCLUSIVE"


def test_the_default_generator_is_covered_too() -> None:
    def default(seed: int) -> Callable[[], None]:
        def run() -> None:
            torch.manual_seed(seed)
            torch.rand(3)

        return run

    assert run_pair(default(1), default(1)).outcome == "IDENTICAL"
    r = run_pair(default(1), default(2))
    assert r.first_candidate is None and r.propagated and "generator state" in (r.propagated[0].reason or "")


def test_dropout_which_has_no_generator_argument_is_covered() -> None:
    def dropout(seed: int) -> Callable[[], None]:
        def run() -> None:
            torch.manual_seed(seed)
            F.dropout(torch.ones(16), p=0.5, training=True)

        return run

    assert run_pair(dropout(0), dropout(0)).outcome == "IDENTICAL"
    r = run_pair(dropout(0), dropout(1))
    assert r.first_candidate is None and r.counts[INTRODUCER] == 0 and r.counts[PROPAGATED] >= 1


def test_a_non_random_op_records_no_generator_state() -> None:
    la, _ = trace_pair(lambda: torch.add(SQUARE, 1), lambda: torch.add(SQUARE, 1))
    assert all("generator_state" not in e.arguments for e in la.entries)


def test_a_random_op_on_an_unsupported_device_is_unresolved_not_excluded() -> None:
    a = [with_args(op(0, "aten::rand", [], ["r"], "m"), generator_state="unsupported:generator_state:cuda")]
    b = [with_args(op(0, "aten::rand", [], ["r2"], "m"), generator_state="unsupported:generator_state:cuda")]
    r = analyze(a, b)
    assert r.counts[UNRESOLVED] == 1 and r.first_candidate is None
    assert "generator state could not be captured" in (r.unresolved[0].reason or "")
    assert any("generator state cannot be captured" in m for m in r.missing_evidence)
    assert r.outcome == "INCONCLUSIVE"


def test_a_cuda_device_request_is_recorded_as_unsupported_without_a_gpu() -> None:
    from torch_diverge.recorder.fine import _generator_state

    assert _generator_state((), {"device": "cuda"}, []) == "unsupported:generator_state:cuda"
    assert _generator_state((), {}, []).startswith("gen:")


def test_a_nondeterministic_kernel_with_equal_random_state_is_still_an_introducer() -> None:
    r = run_pair(lambda: noisy_op.noisy_add(SQUARE), lambda: noisy_op.noisy_add(SQUARE))
    assert r.first_candidate is not None and r.first_candidate.name == "tdtest::noisy_add"
    assert r.outcome == "DIVERGENCE_FOUND" and r.confidence == "high"


# ------------------------------------------------------------------ 3. outcomes are not confidences


def test_each_outcome_is_distinct_and_confidence_only_belongs_to_a_finding() -> None:
    identical = analyze(*[[op(0, "aten::mm", ["x"], ["y"], "m")]] * 2)
    found = analyze(*chain_with_noise_at(1, length=3))
    inconclusive = analyze(
        [op(0, "aten::add", ["u"], ["v"], "m")], [op(0, "aten::add", ["u2"], ["v2"], "m")]
    )
    nothing = analyze([], [])
    assert (identical.outcome, found.outcome, inconclusive.outcome, nothing.outcome) == (
        "IDENTICAL", "DIVERGENCE_FOUND", "INCONCLUSIVE", "NOT_COMPARABLE",
    )
    assert found.confidence == "high"
    assert identical.confidence is None and inconclusive.confidence is None and nothing.confidence is None


def test_no_outcome_carries_a_confidence_of_none() -> None:
    for r in (analyze([], []), analyze(*[[op(0, "aten::mm", ["x"], ["y"], "m")]] * 2)):
        assert r.confidence is None
        assert '"confidence":"none"' not in r.model_dump_json().replace(" ", "")


def test_runs_with_nothing_in_common_are_not_comparable() -> None:
    r = analyze([op(0, "aten::mm", ["x"], ["y"], "left")], [op(0, "aten::relu", ["x"], ["y"], "right")])
    assert r.outcome == "NOT_COMPARABLE" and r.aligned == 0
    assert any("no operation could be aligned" in n for n in r.notes)
    assert r.counts[UNRESOLVED] == 2


def test_missing_evidence_makes_a_run_inconclusive_never_identical() -> None:
    a = [op(0, "aten::mm", ["x"], ["y"], "m"), op(1, "aten::relu", ["y"], ["z"], "m2")]
    b = [op(0, "aten::mm", ["x"], ["y"], "m")]  # the second operation never ran in run B
    assert analyze(a, b).outcome == "INCONCLUSIVE"


def test_the_outcome_survives_json() -> None:
    r = analyze(*chain_with_noise_at(1, length=3))
    again = CausalAnalysis.model_validate_json(r.model_dump_json())
    assert again.outcome == "DIVERGENCE_FOUND" and again == r


# ------------------------------------------------------------------ 4. undefined memory is insufficient evidence


def test_reading_an_uninitialised_buffer_is_insufficient_evidence_even_if_runs_agree() -> None:
    def read() -> None:
        torch.add(torch.empty(8), 1.0)

    r = run_pair(read, read)
    assert r.outcome == "INCONCLUSIVE" and r.counts[UNRESOLVED] == 1
    assert "never completely written" in (r.unresolved[0].reason or "")


def test_a_read_of_garbage_cannot_become_an_introducer() -> None:
    def junk(value: float) -> Callable[[], None]:
        def run() -> None:
            buf = torch.empty(8)
            buf.numpy()[:] = value  # allocator junk the tracer cannot see
            torch.add(buf, 1.0)

        return run

    r = run_pair(junk(1.0), junk(2.0))
    assert r.counts[INTRODUCER] == 0 and r.first_candidate is None
    assert r.outcome == "INCONCLUSIVE"


def test_overwriting_an_uninitialised_buffer_is_not_a_read() -> None:
    def fill() -> None:
        a = torch.empty(4)
        a.copy_(SQUARE.reshape(-1)[:4])
        b = torch.empty(4)
        b.fill_(2.0)
        c = torch.empty(4)
        c.zero_()
        d = torch.empty(4)
        torch.add(a, b, out=d)

    r = run_pair(fill, fill)
    assert r.outcome == "IDENTICAL", [(u.name, u.reason) for u in r.unresolved]


def test_views_of_uninitialised_memory_are_not_reads() -> None:
    def views() -> None:
        buf = torch.empty(8)
        buf.view(2, 4)
        buf[2:6]
        buf.t() if buf.dim() > 1 else buf.unsqueeze(0)

    r = run_pair(views, views)
    assert r.counts[UNRESOLVED] == 0 and r.outcome == "IDENTICAL"


def test_a_partly_written_buffer_that_is_read_is_insufficient_evidence() -> None:
    def partial() -> None:
        buf = torch.empty(8)
        buf[:4] = SQUARE.reshape(-1)[:4]
        buf.sum()

    r = run_pair(partial, partial)
    assert r.outcome == "INCONCLUSIVE" and r.counts[UNRESOLVED] >= 1


def test_a_complete_write_makes_the_read_evidence_again() -> None:
    def completed() -> None:
        buf = torch.empty(8)
        buf[:4] = SQUARE.reshape(-1)[:4]
        buf[4:] = SQUARE.reshape(-1)[4:8]
        buf.sum()

    assert run_pair(completed, completed).outcome == "IDENTICAL"


def test_tracing_an_uninitialised_read_does_not_crash_a_recorder() -> None:
    rec = FineRecorder(torch.nn.Linear(1, 1))
    with rec.record():
        torch.add(torch.empty(3), 1)
    assert any(e.kind == "op" and e.name == "aten::add" for e in rec.entries)
