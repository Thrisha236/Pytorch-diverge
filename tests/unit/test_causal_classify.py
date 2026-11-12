"""P3: how the classifier uses the causal analysis (only a trustworthy candidate replaces the first
operation whose output differs; otherwise the candidate is a caution, never the answer)."""

from __future__ import annotations

from test_causal import op

from torch_diverge.causal import CausalAnalysis, analyze
from torch_diverge.classify import classify
from torch_diverge.compare import CompareResult
from torch_diverge.env import capture_env
from torch_diverge.replay import Divergence, ReplayResult


def _replay(causal: CausalAnalysis | None, first_op: str = "aten::add", module: str = "m") -> ReplayResult:
    return ReplayResult(
        step=3, restore_step=3, diverged=True,
        first_divergent_op=Divergence(seq=1, kind="op", phase="forward", module=module, name=first_op),
        first_divergent_module=Divergence(seq=0, kind="module", phase="forward", module=module, name="M"),
        causal=causal,
    )


def _classify(replay: ReplayResult):  # type: ignore[no-untyped-def]
    cmp = CompareResult(diverged=True, step=3, differing_fields=["param_hash"], needs_replay=True)
    return classify(cmp, capture_env(), [], replay)


def test_a_high_confidence_candidate_replaces_the_first_difference() -> None:
    a = [op(0, "aten::mm", ["x"], ["y"], "fc"), op(1, "aten::randn", [], ["n"], "noise"),
         op(2, "aten::add", ["y", "n"], ["z"], "noise")]
    b = [op(0, "aten::mm", ["x"], ["y"], "fc"), op(1, "aten::randn", [], ["n2"], "noise"),
         op(2, "aten::add", ["y", "n2"], ["z2"], "noise")]
    causal = analyze(a, b)
    assert causal.confidence == "high"
    c = _classify(_replay(causal))
    assert (c.op, c.module) == ("aten::randn", "noise")
    assert c.attribution == "introducer_candidate" and c.attribution_confidence == "high"


def test_a_low_confidence_candidate_stays_a_caution_and_the_first_difference_is_named() -> None:
    a = [op(0, "aten::mul", ["x"], ["m0"], "m"), op(1, "aten::mul", ["y"], ["m1"], "m"),
         op(2, "aten::mul", ["z"], ["m2"], "m")]
    b = [op(0, "aten::mul", ["x"], ["m0*"], "m"), op(1, "aten::mul", ["y"], ["m1"], "m")]
    causal = analyze(a, b)
    assert causal.first_candidate is not None and causal.confidence == "low"
    c = _classify(_replay(causal, first_op="aten::mul"))
    assert c.attribution == "first_difference"
    assert c.attribution_note and "low confidence" in c.attribution_note


def test_without_an_introducer_the_first_difference_is_named_with_a_warning() -> None:
    a = [op(0, "aten::add", ["u"], ["v"], "m")]
    b = [op(0, "aten::add", ["u2"], ["v2"], "m")]
    causal = analyze(a, b)
    assert causal.outcome == "INCONCLUSIVE"
    c = _classify(_replay(causal))
    assert c.op == "aten::add" and c.attribution == "first_difference"
    assert c.attribution_confidence is None and "may only carry" in (c.attribution_note or "")


def test_a_replay_without_a_causal_analysis_behaves_as_before() -> None:
    c = _classify(_replay(None))
    assert c.op == "aten::add" and c.attribution == "first_difference"
