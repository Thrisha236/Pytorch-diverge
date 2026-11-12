"""P3: causal divergence analysis on hand-built operation logs.

Each test builds two logs of operations (name, module, phase, call, input and output fingerprints)
and checks which operation is called the introducer candidate, which are propagated, and which
cannot be aligned. Hand-built logs make the intended answer unambiguous; the same questions are
asked of real traced models in test_causal_traced.py.
"""

from __future__ import annotations

from typing import Any

import pytest

from torch_diverge.causal import (
    INTRODUCER,
    MATCHING,
    PROPAGATED,
    UNRESOLVED,
    CausalAnalysis,
    analyze,
)
from torch_diverge.fingerprint import TensorFingerprint, UnsupportedTensorError, unhashable_marker
from torch_diverge.recorder.fine import FineEntry


def fp(h: str, shape: tuple[int, ...] = (2,), dtype: str = "torch.float32") -> TensorFingerprint:
    return TensorFingerprint(
        shape=shape, dtype=dtype, device="cpu", hash=h, sum=0.0, abs_sum=0.0,
        l2=float(len(h)), max_abs=1.0, nan_count=0, inf_count=0,
    )


def op(
    seq: int, name: str, ins: list[str] | None, outs: list[str], module: str | None = "m",
    phase: str = "forward", call: int | None = 0, schema: str | None = None,
) -> FineEntry:
    return FineEntry(
        seq=seq, kind="op", phase=phase, module=module, name=name,  # type: ignore[arg-type]
        outputs=[fp(h) for h in outs],
        inputs=[fp(h) for h in ins] if ins is not None else [],
        inputs_captured=ins is not None, module_call=call,
        overload=schema or f"{name}.default",
    )


def pair(*specs: tuple[Any, ...]) -> tuple[list[FineEntry], list[FineEntry]]:
    """specs: (name, module, ins_a, outs_a, ins_b, outs_b) in execution order for both runs."""
    a, b = [], []
    for i, (name, module, ia, oa, ib, ob) in enumerate(specs):
        a.append(op(i, name, ia, oa, module))
        b.append(op(i, name, ib, ob, module))
    return a, b


def chain_with_noise_at(index: int, length: int = 5) -> tuple[list[FineEntry], list[FineEntry]]:
    """x -> op0 -> op1 -> ... ; the run B output of op `index` differs, so everything after it does."""
    specs = []
    for i in range(length):
        ia = ["x"] if i == 0 else [f"a{i - 1}"]
        ib = ["x"] if i == 0 else [f"b{i - 1}" if i - 1 >= index else f"a{i - 1}"]
        out_a = f"a{i}"
        out_b = f"b{i}" if i >= index else f"a{i}"
        specs.append((f"aten::op{i}", f"mod{i}", ia, [out_a], ib, [out_b]))
    return pair(*specs)


# ------------------------------------------------------------------ the basic distinctions


def test_identical_logs_have_no_divergence() -> None:
    a, b = pair(("aten::mm", "fc", ["x"], ["y"], ["x"], ["y"]), ("aten::relu", "act", ["y"], ["z"], ["y"], ["z"]))
    r = analyze(a, b)
    assert r.outcome == "IDENTICAL" and r.first_candidate is None
    assert r.last_matching is not None and r.last_matching.name == "aten::relu"
    assert r.counts[MATCHING] == 2 and r.confidence is None


def test_one_introducer_then_propagation() -> None:
    a, b = chain_with_noise_at(2, length=6)
    r = analyze(a, b)
    assert r.outcome == "DIVERGENCE_FOUND"
    assert r.first_candidate is not None and r.first_candidate.name == "aten::op2"
    assert r.first_candidate.classification == INTRODUCER
    assert r.last_matching is not None and r.last_matching.name == "aten::op1"
    assert [p.name for p in r.propagated] == ["aten::op3", "aten::op4", "aten::op5"]
    assert all(p.classification == PROPAGATED for p in r.propagated)
    assert r.confidence == "high" and r.propagated_total == 3


def test_propagated_operations_are_never_introducers() -> None:
    a, b = chain_with_noise_at(1, length=8)
    r = analyze(a, b)
    assert r.counts[INTRODUCER] == 1 and r.counts[PROPAGATED] == 6
    assert {c.name for c in [r.first_candidate, *r.other_candidates] if c} == {"aten::op1"}


def test_the_candidate_shows_input_and_output_comparison_without_raw_values() -> None:
    a, b = chain_with_noise_at(1, length=3)
    r = analyze(a, b)
    c = r.first_candidate
    assert c is not None
    assert [i.equal for i in c.inputs] == [True] and [o.equal for o in c.outputs] == [False]
    assert c.outputs[0].hash_a == "a1" and c.outputs[0].hash_b == "b1"
    text = r.model_dump_json()
    assert "tensor(" not in text and "values" not in text


def test_inputs_that_differ_but_outputs_that_match_are_matching_with_a_note() -> None:
    a, b = pair(("aten::sign", "m", ["u"], ["s"], ["v"], ["s"]))  # the difference was absorbed
    r = analyze(a, b)
    assert r.outcome == "IDENTICAL"
    assert "absorbed" in " ".join(r.notes)


# ------------------------------------------------------------------ alignment by identity


def test_a_module_called_several_times_is_aligned_call_by_call() -> None:
    a, b = [], []
    for call in range(3):
        same = call < 2
        a.append(op(call, "aten::mm", [f"in{call}"], [f"out{call}"], "block", call=call))
        b.append(op(call, "aten::mm", [f"in{call}"], [f"out{call}" if same else "bad"], "block", call=call))
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.module_call == 2
    assert r.last_matching is not None and r.last_matching.module_call == 1


def test_repeated_op_in_one_call_is_aligned_by_occurrence() -> None:
    a = [op(i, "aten::add", [f"i{i}"], [f"o{i}"], "m") for i in range(3)]
    b = [op(i, "aten::add", [f"i{i}"], [f"o{i}" if i < 1 else "x"], "m") for i in range(3)]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.invocation == 1


def test_branching_model_blames_the_diverging_branch_and_propagates_through_the_join() -> None:
    a = [
        op(0, "aten::mm", ["x"], ["l"], "left"),
        op(1, "aten::mm", ["x"], ["r"], "right"),
        op(2, "aten::add", ["l", "r"], ["j"], "join"),
        op(3, "aten::relu", ["j"], ["o"], "head"),
    ]
    b = [
        op(0, "aten::mm", ["x"], ["l"], "left"),
        op(1, "aten::mm", ["x"], ["r2"], "right"),
        op(2, "aten::add", ["l", "r2"], ["j2"], "join"),
        op(3, "aten::relu", ["j2"], ["o2"], "head"),
    ]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.module == "right"
    assert [p.module for p in r.propagated] == ["join", "head"]
    assert r.last_matching is not None and r.last_matching.module == "left"


def test_execution_order_of_independent_branches_may_differ_without_a_false_divergence() -> None:
    a = [op(0, "aten::mm", ["x"], ["l"], "left"), op(1, "aten::mm", ["x"], ["r"], "right")]
    b = [op(0, "aten::mm", ["x"], ["r"], "right"), op(1, "aten::mm", ["x"], ["l"], "left")]
    r = analyze(a, b)
    assert r.outcome == "IDENTICAL" and r.first_candidate is None
    assert any("order" in n for n in r.notes)


def test_a_reordered_run_still_finds_the_real_introducer_but_with_less_confidence() -> None:
    a = [op(0, "aten::mm", ["x"], ["l"], "left"), op(1, "aten::mm", ["x"], ["r"], "right")]
    b = [op(0, "aten::mm", ["x"], ["r2"], "right"), op(1, "aten::mm", ["x"], ["l"], "left")]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.module == "right"
    assert r.confidence in {"medium", "low"} and any("order" in n for n in r.notes)


def test_swapped_calls_of_the_same_module_are_ambiguous_and_stay_unresolved() -> None:
    a = [op(0, "aten::mm", ["p"], ["P"], "shared", call=0), op(1, "aten::mm", ["q"], ["Q"], "shared", call=1)]
    b = [op(0, "aten::mm", ["q"], ["Q"], "shared", call=0), op(1, "aten::mm", ["p"], ["P"], "shared", call=1)]
    r = analyze(a, b)
    assert r.first_candidate is None and r.outcome == "INCONCLUSIVE"
    assert r.counts[UNRESOLVED] == 2
    assert all("order" in (u.reason or "") for u in r.unresolved)


# ------------------------------------------------------------------ phases


def test_a_backward_divergence_is_attributed_to_the_backward_pass() -> None:
    a = [
        op(0, "aten::mm", ["x"], ["y"], "fc", "forward"),
        op(1, "aten::mm", ["g"], ["gw"], "fc", "backward"),
        op(2, "aten::sum", ["gw"], ["gs"], "fc", "backward"),
    ]
    b = [
        op(0, "aten::mm", ["x"], ["y"], "fc", "forward"),
        op(1, "aten::mm", ["g"], ["gw2"], "fc", "backward"),
        op(2, "aten::sum", ["gw2"], ["gs2"], "fc", "backward"),
    ]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.phase == "backward"
    assert r.last_matching is not None and r.last_matching.phase == "forward"
    assert [p.phase for p in r.propagated] == ["backward"]


def test_the_same_op_in_forward_and_backward_is_not_mixed_up() -> None:
    a = [op(0, "aten::mm", ["x"], ["y"], "fc", "forward"), op(1, "aten::mm", ["g"], ["h"], "fc", "backward")]
    b = [op(0, "aten::mm", ["x"], ["y"], "fc", "forward"), op(1, "aten::mm", ["g"], ["h2"], "fc", "backward")]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.phase == "backward"


# ------------------------------------------------------------------ several tensors per op


def test_an_op_with_two_outputs_reports_which_one_differs() -> None:
    a = [op(0, "aten::split", ["x"], ["s0", "s1"], "m")]
    b = [op(0, "aten::split", ["x"], ["s0", "s1b"], "m")]
    r = analyze(a, b)
    c = r.first_candidate
    assert c is not None and [o.equal for o in c.outputs] == [True, False]


def test_an_op_with_two_inputs_is_propagated_if_either_input_differs() -> None:
    a = [op(0, "aten::add", ["u", "v"], ["w"], "m")]
    b = [op(0, "aten::add", ["u", "v2"], ["w2"], "m")]
    r = analyze(a, b)
    assert r.first_candidate is None and r.counts[PROPAGATED] == 1
    assert r.outcome == "INCONCLUSIVE" and "outside the traced operations" in " ".join(r.notes)


# ------------------------------------------------------------------ insufficient evidence


def test_an_output_that_could_not_be_fingerprinted_is_unresolved_not_a_candidate() -> None:
    a = [op(0, "aten::to_nested", ["x"], ["n"], "m")]
    b = [op(0, "aten::to_nested", ["x"], ["n"], "m")]
    a[0].outputs[0] = fp(unhashable_marker(UnsupportedTensorError("nested", "x")))
    r = analyze(a, b)
    assert r.first_candidate is None and r.counts[UNRESOLVED] == 1
    assert "could not be fingerprinted" in (r.unresolved[0].reason or "")
    assert any("fingerprint" in m for m in r.missing_evidence)


def test_an_input_that_could_not_be_fingerprinted_blocks_a_candidate() -> None:
    a = [op(0, "aten::mm", ["x"], ["y"], "m")]
    b = [op(0, "aten::mm", ["x"], ["y2"], "m")]
    b[0].inputs[0] = fp(unhashable_marker(UnsupportedTensorError("meta", "x")))
    r = analyze(a, b)
    assert r.first_candidate is None and r.outcome == "INCONCLUSIVE"


def test_a_difference_in_a_supported_output_is_still_found_next_to_an_unsupported_one() -> None:
    a = [op(0, "aten::split", ["x"], ["s0", "s1"], "m")]
    b = [op(0, "aten::split", ["x"], ["s0b", "s1"], "m")]
    a[0].outputs[1] = fp(unhashable_marker(UnsupportedTensorError("nested", "x")))
    r = analyze(a, b)
    assert r.first_candidate is not None  # one output definitely differs, whatever the other is


def test_a_missing_operation_in_one_run_is_unresolved_and_later_ops_still_align() -> None:
    a = [op(i, "aten::mm", [f"i{i}"], [f"o{i}"], f"m{i}") for i in range(4)]
    b = [op(i, "aten::mm", [f"i{i}"], [f"o{i}"], f"m{i}") for i in (0, 1, 3)]
    r = analyze(a, b)
    assert r.counts[UNRESOLVED] == 1 and r.counts[MATCHING] == 3
    assert "missing" in (r.unresolved[0].reason or "") and r.unresolved[0].module == "m2"
    assert r.outcome == "INCONCLUSIVE" and r.first_candidate is None


def test_an_operation_that_appears_only_in_the_other_run_is_unresolved() -> None:
    a = [op(0, "aten::mm", ["x"], ["y"], "m")]
    b = [op(0, "aten::mm", ["x"], ["y"], "m"), op(1, "aten::extra", ["y"], ["z"], "m2")]
    r = analyze(a, b)
    assert r.counts[UNRESOLVED] == 1 and "run A" in (r.unresolved[0].reason or "")


def test_the_same_position_with_different_shapes_is_not_aligned() -> None:
    a = [op(0, "aten::mm", ["x"], ["y"], "m")]
    b = [op(0, "aten::mm", ["x"], ["y"], "m")]
    b[0].outputs[0] = fp("y", shape=(3,))
    r = analyze(a, b)
    assert r.first_candidate is None and r.counts[UNRESOLVED] == 1
    assert "shape" in (r.unresolved[0].reason or "") or "dtype" in (r.unresolved[0].reason or "")


def test_different_overloads_are_not_aligned() -> None:
    a = [op(0, "aten::add", ["x"], ["y"], "m", schema="aten::add.Tensor")]
    b = [op(0, "aten::add", ["x"], ["y2"], "m", schema="aten::add.Scalar")]
    r = analyze(a, b)
    assert r.first_candidate is None and "overload" in (r.unresolved[0].reason or "")


def test_logs_without_recorded_inputs_cannot_separate_an_introducer_from_propagation() -> None:
    a = [op(0, "aten::mm", None, ["y"], "m"), op(1, "aten::relu", None, ["z"], "m2")]
    b = [op(0, "aten::mm", None, ["y"], "m"), op(1, "aten::relu", None, ["z2"], "m2")]
    r = analyze(a, b)
    assert r.first_candidate is None and r.counts[UNRESOLVED] == 1 and r.counts[MATCHING] == 1
    assert "inputs were not recorded" in (r.unresolved[0].reason or "")


def test_no_operation_trace_is_reported_as_such() -> None:
    r = analyze([], [])
    assert r.outcome == "NOT_COMPARABLE" and r.confidence is None
    assert any("no operations" in m for m in r.missing_evidence)


def test_an_unresolved_operation_before_the_candidate_lowers_the_confidence() -> None:
    a = [op(0, "aten::mm", ["x"], ["y"], "m0"), op(1, "aten::relu", ["y"], ["z"], "m1")]
    b = [op(1, "aten::relu", ["y"], ["z2"], "m1")]  # the first op is missing from run B
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.name == "aten::relu"
    assert r.confidence == "low"


def test_two_independent_introducers_are_both_listed_in_execution_order() -> None:
    a = [op(0, "aten::mm", ["x"], ["l"], "left"), op(1, "aten::mm", ["x"], ["r"], "right")]
    b = [op(0, "aten::mm", ["x"], ["l2"], "left"), op(1, "aten::mm", ["x"], ["r2"], "right")]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.module == "left"
    assert [c.module for c in r.other_candidates] == ["right"]


def test_module_entries_are_ignored() -> None:
    a = [FineEntry(seq=0, kind="module", phase="forward", module="m", name="Linear", call_index=0, outputs=[fp("a")])]
    b = [FineEntry(seq=0, kind="module", phase="forward", module="m", name="Linear", call_index=0, outputs=[fp("b")])]
    assert analyze(a, b).outcome == "NOT_COMPARABLE"


def test_the_analysis_round_trips_through_json() -> None:
    a, b = chain_with_noise_at(1, length=4)
    r = analyze(a, b)
    again = CausalAnalysis.model_validate_json(r.model_dump_json())
    assert again == r


@pytest.mark.parametrize("length", [10, 200])
def test_long_logs_are_analysed_in_linear_time_and_list_is_capped(length: int) -> None:
    a, b = chain_with_noise_at(1, length=length)
    r = analyze(a, b)
    assert r.propagated_total == length - 2 and len(r.propagated) <= 25


# ------------------------------------------------------------------ found by the independent reviews


def test_an_operation_with_a_different_number_of_outputs_is_unresolved_not_a_crash() -> None:
    a = [op(0, "aten::split", ["x"], ["a", "b"], "m")]
    b = [op(0, "aten::split", ["x"], ["a"], "m")]
    r = analyze(a, b)
    assert r.first_candidate is None and r.counts[UNRESOLVED] == 1
    assert "number of outputs" in (r.unresolved[0].reason or "")


def test_a_repeated_call_with_identical_evidence_does_not_make_the_pairing_ambiguous() -> None:
    a = [op(i, "aten::relu", ["x"], ["y"], "m", call=i) for i in range(2)]
    b = [op(0, "aten::relu", ["x"], ["y2"], "m", call=0), op(1, "aten::relu", ["x"], ["y"], "m", call=1)]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.module_call == 0
    assert r.counts[UNRESOLVED] == 0


def test_a_dropped_call_does_not_turn_its_neighbour_into_a_false_introducer() -> None:
    a = [op(0, "aten::relu", ["x"], ["a"], None, call=None), op(1, "aten::relu", ["x"], ["b"], None, call=None)]
    b = [op(0, "aten::relu", ["x"], ["b"], None, call=None)]
    r = analyze(a, b)
    assert r.first_candidate is None and r.outcome == "INCONCLUSIVE"
    assert r.counts[MATCHING] == 1 and r.counts[UNRESOLVED] == 1
    assert r.unresolved[0].seq_a == 0 and "missing in run B" in (r.unresolved[0].reason or "")
    assert any("paired by matching evidence" in n for n in r.notes)


def test_scalar_only_differences_between_calls_do_not_shift_the_pairing() -> None:
    a = [op(i, "aten::mul", ["x"], [f"x*{i}"], "m") for i in range(2, 7)]
    b = [op(i, "aten::mul", ["x"], [f"x*{i}"], "m") for i in range(3, 7)]  # the first call is missing
    r = analyze(a, b)
    assert r.first_candidate is None and r.counts[MATCHING] == 4 and r.counts[UNRESOLVED] == 1


def test_an_extra_call_in_one_run_does_not_cascade_through_the_group() -> None:
    a = [op(i, "aten::relu", [f"i{i}"], [f"o{i}"], "m") for i in range(3)]
    b = [
        op(0, "aten::relu", ["i0"], ["o0"], "m"), op(1, "aten::relu", ["extra"], ["extra!"], "m"),
        op(2, "aten::relu", ["i1"], ["o1"], "m"), op(3, "aten::relu", ["i2"], ["o2"], "m"),
    ]
    r = analyze(a, b)
    assert r.counts[MATCHING] == 3 and r.counts[UNRESOLVED] == 1
    assert r.counts[PROPAGATED] == 0 and r.counts[INTRODUCER] == 0
    assert "missing in run A" in (r.unresolved[0].reason or "")


def test_an_unaligned_call_in_the_candidates_group_lowers_the_confidence() -> None:
    a = [op(0, "aten::mul", ["x"], ["m0"], "m"), op(1, "aten::mul", ["y"], ["m1"], "m"), op(2, "aten::mul", ["z"], ["m2"], "m")]
    b = [op(0, "aten::mul", ["x"], ["m0*"], "m"), op(1, "aten::mul", ["y"], ["m1"], "m")]  # last call missing
    r = analyze(a, b)
    assert r.first_candidate is not None and r.confidence == "low"
    assert any("may be shifted" in n for n in r.notes)


def test_a_difference_present_before_the_candidate_lowers_the_confidence() -> None:
    a = [op(0, "aten::add", ["u"], ["v"], "early"), op(1, "aten::randn", [], ["n"], "noise")]
    b = [op(0, "aten::add", ["u2"], ["v2"], "early"), op(1, "aten::randn", [], ["n2"], "noise")]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.first_candidate.name == "aten::randn"
    assert r.confidence == "low" and any("second source" in n for n in r.notes)


def test_a_reordered_run_with_an_operation_only_in_the_other_run_is_low_confidence() -> None:
    a = [op(0, "aten::mm", ["x"], ["l"], "left"), op(1, "aten::mm", ["x"], ["r"], "right")]
    b = [op(0, "aten::mm", ["x"], ["r2"], "right"), op(1, "aten::extra", ["x"], ["e"], "other"),
         op(2, "aten::mm", ["x"], ["l"], "left")]
    r = analyze(a, b)
    assert r.first_candidate is not None and r.confidence == "low"


def test_the_exact_confidence_after_a_reorder_without_other_problems_is_medium() -> None:
    a = [op(0, "aten::mm", ["x"], ["l"], "left"), op(1, "aten::mm", ["x"], ["r"], "right")]
    b = [op(0, "aten::mm", ["x"], ["r2"], "right"), op(1, "aten::mm", ["x"], ["l"], "left")]
    assert analyze(a, b).confidence == "medium"


def test_an_operation_with_no_recorded_outputs_cannot_hide_a_divergence() -> None:
    a = [op(0, "aten::zero_", ["x"], [], "m")]
    b = [op(0, "aten::zero_", ["x2"], [], "m")]
    r = analyze(a, b)
    assert r.outcome == "INCONCLUSIVE" and "no output tensors" in (r.unresolved[0].reason or "")


def test_an_operation_recorded_with_inputs_in_one_run_only_is_not_compared_by_inputs() -> None:
    a = [op(0, "aten::mm", ["x"], ["y"], "m")]
    b = [op(0, "aten::mm", None, ["y2"], "m")]
    r = analyze(a, b)
    assert r.first_candidate is None and "inputs were not recorded" in (r.unresolved[0].reason or "")


def test_a_placeholder_on_one_side_only_does_not_hide_a_difference_in_another_tensor() -> None:
    a = [op(0, "aten::split", ["x"], ["s0", "s1"], "m")]
    b = [op(0, "aten::split", ["x"], ["s0", "s1b"], "m")]
    b[0].outputs[0] = fp(unhashable_marker(UnsupportedTensorError("nested", "x")))
    assert analyze(a, b).first_candidate is not None  # s1 definitely differs


def test_lists_are_capped_but_totals_are_exact() -> None:
    n = 60
    a = [op(i, "aten::randn", [], [f"a{i}"], f"m{i}") for i in range(n)]
    b = [op(i, "aten::randn", [], [f"b{i}"], f"m{i}") for i in range(n)]
    r = analyze(a, b)
    assert r.counts[INTRODUCER] == n and len(r.other_candidates) == 25
    r2 = analyze(*chain_with_noise_at(1, length=40))
    assert r2.propagated_total == 38 and len(r2.propagated) == 25


def test_the_analysis_is_fast_on_long_logs_with_many_identical_calls() -> None:
    import time

    n = 20_000
    a = [op(i, "aten::relu", ["x"], ["y"], "m", call=0) for i in range(n)]
    b = [op(i, "aten::relu", ["x"], ["y" if i % 2 else "z"], "m", call=0) for i in range(n)]
    t0 = time.perf_counter()
    r = analyze(a, b)
    assert time.perf_counter() - t0 < 5.0  # was 26 s at 32,000 before the scan was bounded
    assert r.counts[MATCHING] == n // 2


def test_backward_operations_are_labelled_as_visits_not_calls() -> None:
    from torch_diverge.causal import format_chain

    a = [op(0, "aten::mm", ["x"], ["y"], "fc", "backward", call=1)]
    b = [op(0, "aten::mm", ["x"], ["y2"], "fc", "backward", call=1)]
    text = "\n".join(format_chain(analyze(a, b)))
    assert "backward visit 1" in text and "call 1" not in text
