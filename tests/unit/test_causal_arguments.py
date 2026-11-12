"""P3 follow-up: non-tensor arguments (dimensions, flags, scalars, dtypes) are part of an operation's
identity. Two calls with the same tensors but different arguments are not one operation that
"introduced" a difference."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from test_causal import fp, op

from torch_diverge.causal import INTRODUCER, MATCHING, PROPAGATED, UNRESOLVED, analyze
from torch_diverge.recorder.arguments import (
    GENERATOR,
    UNSUPPORTED,
    canonical,
    canonical_arguments,
    is_unsupported,
)
from torch_diverge.recorder.fine import FineEntry, FineLog, FineRecorder


def trace_pair(run_a: Callable[[], None], run_b: Callable[[], None]) -> tuple[FineLog, FineLog]:
    logs = []
    for run in (run_a, run_b):
        rec = FineRecorder(torch.nn.Linear(1, 1))
        with rec.record():
            run()
        logs.append(rec.log(0))
    return logs[0], logs[1]


X = torch.arange(12.0).reshape(3, 4) / 7
SQUARE = torch.arange(9.0).reshape(3, 3) / 7  # sums over either dimension have the same shape


# ------------------------------------------------------------------ the dimension example


def test_sum_over_a_different_dimension_of_the_same_tensor_is_not_an_introducer() -> None:
    a, b = trace_pair(lambda: torch.sum(SQUARE, dim=1), lambda: torch.sum(SQUARE, dim=0))
    r = analyze(a.entries, b.entries)
    assert r.first_candidate is None and r.counts[INTRODUCER] == 0
    s = r.propagated[0]
    assert s.name == "aten::sum" and s.classification == PROPAGATED
    assert [i.equal for i in s.inputs] == [True]  # the tensor was identical
    assert [(c.name, c.equal) for c in s.arguments if c.equal is False] == [("dim", False)]
    assert "non-tensor arguments differ (dim)" in (s.reason or "")
    assert r.status == "unresolved" and "outside the traced operations" in " ".join(r.notes)


def test_sum_over_a_dimension_that_changes_the_output_shape_names_the_argument() -> None:
    a, b = trace_pair(lambda: torch.sum(X, dim=1), lambda: torch.sum(X, dim=0))  # (3,) vs (4,)
    r = analyze(a.entries, b.entries)
    assert r.first_candidate is None and r.counts[UNRESOLVED] == 1
    assert "non-tensor arguments also differ (dim)" in (r.unresolved[0].reason or "")


@pytest.mark.parametrize(
    "name, call_a, call_b",
    [
        ("keepdim", lambda: X.sum(dim=1, keepdim=True), lambda: X.sum(dim=1, keepdim=False)),
        ("softmax dim", lambda: torch.softmax(X, dim=0), lambda: torch.softmax(X, dim=1)),
        ("clamp min", lambda: torch.clamp(X, min=0.0), lambda: torch.clamp(X, min=0.5)),
        ("add alpha", lambda: torch.add(X, X, alpha=1), lambda: torch.add(X, X, alpha=2)),
        ("transpose dims", lambda: X.transpose(0, 1).contiguous(), lambda: X.transpose(0, 1).clone()),
        ("sum dtype", lambda: X.sum(dtype=torch.float32), lambda: X.sum(dtype=torch.float64)),
        ("cumsum dim", lambda: torch.cumsum(X, dim=0), lambda: torch.cumsum(X, dim=1)),
        ("norm p", lambda: torch.linalg.vector_norm(X, ord=1), lambda: torch.linalg.vector_norm(X, ord=2)),
        ("flip dims", lambda: torch.flip(X, [0]), lambda: torch.flip(X, [1])),
    ],
)
def test_other_operator_arguments_are_not_mistaken_for_an_introducer(
    name: str, call_a: Callable[[], Any], call_b: Callable[[], Any]
) -> None:
    a, b = trace_pair(call_a, call_b)
    r = analyze(a.entries, b.entries)
    if name == "transpose dims":
        assert r.status == "identical"  # contiguous() vs clone(): different ops, same values
        return
    assert r.first_candidate is None, name
    assert r.counts[INTRODUCER] == 0


def test_the_same_arguments_and_a_differing_output_is_still_an_introducer() -> None:
    def noisy() -> None:
        g = torch.Generator().manual_seed(int.from_bytes(__import__("os").urandom(4), "little"))
        torch.randn(4, generator=g)

    a, b = trace_pair(noisy, noisy)
    r = analyze(a.entries, b.entries)
    assert r.first_candidate is not None and r.first_candidate.name == "aten::randn"
    assert r.first_candidate.arguments and all(c.equal is True for c in r.first_candidate.arguments)
    assert any("generator" in m for m in r.missing_evidence)


def test_identical_arguments_are_recorded_and_matching() -> None:
    a, b = trace_pair(lambda: torch.sum(X, dim=1), lambda: torch.sum(X, dim=1, keepdim=True))
    assert analyze(a.entries, b.entries).first_candidate is None  # (3,) vs (3, 1): other path
    a, b = trace_pair(lambda: torch.sum(X, dim=1, keepdim=True), lambda: torch.sum(X, dim=1, keepdim=True))
    assert analyze(a.entries, b.entries).status == "identical"
    total = next(e for e in a.entries if e.name == "aten::sum")
    assert total.arguments_captured and total.arguments["dim"] == "seq:[i:1]"
    assert total.arguments["keepdim"] == "b:1"


# ------------------------------------------------------------------ comparable or not


def _with_args(entry: FineEntry, **arguments: str) -> FineEntry:
    return entry.model_copy(update={"arguments": arguments, "arguments_captured": True})


def test_arguments_that_differ_make_the_call_propagated_not_an_introducer() -> None:
    a = [_with_args(op(0, "aten::sum", ["x"], ["s"], "m"), dim="seq:[i:1]")]
    b = [_with_args(op(0, "aten::sum", ["x"], ["t"], "m"), dim="seq:[i:0]")]
    r = analyze(a, b)
    assert r.counts[PROPAGATED] == 1 and r.first_candidate is None


def test_an_argument_without_a_canonical_form_is_unresolved_never_equal() -> None:
    odd = f"{UNSUPPORTED}Mystery"
    a = [_with_args(op(0, "aten::foo", ["x"], ["s"], "m"), thing=odd)]
    b = [_with_args(op(0, "aten::foo", ["x"], ["t"], "m"), thing=odd)]  # same text on both sides
    r = analyze(a, b)
    assert r.counts[UNRESOLVED] == 1 and r.first_candidate is None
    assert "no canonical form" in (r.unresolved[0].reason or "")
    assert any("canonical form" in m for m in r.missing_evidence)


def test_a_missing_argument_is_a_difference() -> None:
    a = [_with_args(op(0, "aten::foo", ["x"], ["s"], "m"), dim="i:1")]
    b = [_with_args(op(0, "aten::foo", ["x"], ["t"], "m"))]
    assert analyze(a, b).counts[PROPAGATED] == 1


def test_arguments_that_differ_but_leave_the_output_equal_are_absorbed() -> None:
    a = [_with_args(op(0, "aten::foo", ["x"], ["s"], "m"), dim="i:1")]
    b = [_with_args(op(0, "aten::foo", ["x"], ["s"], "m"), dim="i:0")]
    r = analyze(a, b)
    assert r.counts[MATCHING] == 1 and any("absorbed" in n for n in r.notes)


def test_logs_without_recorded_arguments_say_so_and_still_work() -> None:
    a = [op(0, "aten::randn", [], ["n"], "m")]
    b = [op(0, "aten::randn", [], ["n2"], "m")]
    r = analyze(a, b)
    assert r.first_candidate is not None
    assert any("non-tensor arguments were not recorded" in m for m in r.missing_evidence)


def test_arguments_take_part_in_the_evidence_pairing_of_a_group() -> None:
    """Same tensors in every call, only a scalar differs: with the arguments in the signature a
    dropped first call is found instead of shifting every later pairing."""
    def calls(scales: list[int]) -> list[FineEntry]:
        return [
            _with_args(op(i, "aten::mul", ["x"], [f"x*{s}"], "m"), other=f"i:{s}")
            for i, s in enumerate(scales)
        ]

    r = analyze(calls([2, 3, 4, 5]), calls([3, 4, 5]))
    assert r.first_candidate is None and r.counts[MATCHING] == 3 and r.counts[UNRESOLVED] == 1


# ------------------------------------------------------------------ canonical forms


@pytest.mark.parametrize(
    "a, b",
    [(True, 1), (1, 1.0), (0.0, -0.0), (0.1, 0.1 + 1e-17 * 3e1), ("1", 1), (None, 0), ((1, 2), (2, 1)),
     (torch.float32, torch.float64), ([1], 1), ((), (0,))],
)
def test_distinct_values_have_distinct_canonical_forms(a: object, b: object) -> None:
    assert canonical(a) != canonical(b)


@pytest.mark.parametrize(
    "value", [True, 3, 2.5, float("nan"), float("inf"), "dim", None, torch.float16, torch.device("cpu"),
              torch.strided, torch.contiguous_format, [1, 2, 3], (1.0, None), torch.Size([2, 3]), 1 + 2j]
)
def test_supported_values_are_stable_and_exact(value: object) -> None:
    text = canonical(value)
    assert text is not None and not is_unsupported(text)
    assert canonical(value) == text


def test_float_forms_are_the_exact_bits_and_nan_is_equal_to_nan() -> None:
    assert canonical(0.1) == "f:" + (0.1).hex()
    assert canonical(float("nan")) == canonical(float("nan"))


def test_arbitrary_objects_are_never_compared_by_their_repr() -> None:
    class Same:
        def __repr__(self) -> str:
            return "same"

    text = canonical(Same())
    assert text is not None and text == f"{UNSUPPORTED}test_arbitrary_objects_are_never_compared_by_their_repr.<locals>.Same"
    assert is_unsupported(text)
    assert canonical(IntEnumLike(3)) is not None and is_unsupported(canonical(IntEnumLike(3)) or "")


class IntEnumLike(int):
    pass


def test_tensors_and_tensor_sequences_are_not_arguments_and_generators_are_marked() -> None:
    assert canonical(torch.ones(2)) is None
    assert canonical([torch.ones(1), torch.ones(1)]) is None
    assert canonical(torch.Generator()) == GENERATOR
    out = canonical_arguments((torch.ones(2), 3, [torch.ones(1)]), {"dim": 1, "g": torch.Generator()},
                              ["self", "k", "tensors"])
    assert out == {"k": "i:3", "dim": "i:1", "g": GENERATOR}


def test_long_sequences_are_replaced_by_a_digest_that_still_distinguishes() -> None:
    a, b = canonical(list(range(500))), canonical(list(range(499)) + [999])
    assert a is not None and b is not None and a.startswith("h:") and a != b


def test_positional_arguments_past_the_schema_get_generic_names() -> None:
    assert canonical_arguments((1, 2, 3), {}, ["only"]) == {"only": "i:1", "arg1": "i:2", "arg2": "i:3"}


def test_the_evidence_serialises_without_tensor_values() -> None:
    a, b = trace_pair(lambda: torch.sum(SQUARE, dim=1), lambda: torch.sum(SQUARE, dim=0))
    text = analyze(a.entries, b.entries).model_dump_json()
    assert "tensor(" not in text and '"values"' not in text and "seq:[i:1]" in text
    assert fp("x").hash == "x"  # helper import is exercised


def test_a_python_scalar_operand_is_an_argument_not_a_tensor() -> None:
    v = torch.arange(6.0)
    a, b = trace_pair(lambda: v * 2.0, lambda: v * 3.0)
    mul = next(e for e in a.entries if e.name == "aten::mul")
    assert len(mul.inputs) == 1 and mul.arguments == {"other": "f:" + (2.0).hex()}
    r = analyze(a.entries, b.entries)
    assert r.first_candidate is None and r.counts[PROPAGATED] == 1
    assert "(other)" in (r.propagated[0].reason or "")
