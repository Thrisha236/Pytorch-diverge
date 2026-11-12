"""P3: the causal analysis on real traced models.

Each test traces a small model twice in one process with `FineRecorder` and analyses the two logs.
The source of non-determinism is `tdtest::noisy_add`, a custom operator whose kernel adds noise
from OS entropy: its tensor inputs, arguments and generator state are identical in the two runs
while its output differs, like a racing GPU kernel. Everything after it only carries the
difference. (A `torch.randn` seeded from OS entropy would not do: the generator state is an input,
and the analysis compares it.)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import noisy_op
import pytest
import torch

from torch_diverge.causal import INTRODUCER, MATCHING, PROPAGATED, UNRESOLVED, analyze
from torch_diverge.fingerprint import fingerprint
from torch_diverge.recorder.fine import FineLog, FineRecorder


class Noise(torch.nn.Module):
    """Passes x through the non-deterministic custom op when `active`."""

    def __init__(self, active: bool = True) -> None:
        super().__init__()
        self.active = active

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return noisy_op.noisy_add(x) if self.active else x


def trace(model_fn: Callable[[], torch.nn.Module], run: Callable[[Any], None], runs: int = 2) -> list[FineLog]:
    logs = []
    for _ in range(runs):
        torch.manual_seed(0)
        model = model_fn()
        rec = FineRecorder(model)
        with rec.record():
            run(model)
        logs.append(rec.log(0))
    return logs


def forward_backward(model: Any) -> None:
    x = torch.arange(24.0).reshape(6, 4) / 24
    model(x).pow(2).mean().backward()


def forward_only(model: Any) -> None:
    model(torch.arange(24.0).reshape(6, 4) / 24)


class Chain(torch.nn.Module):
    def __init__(self, noisy: bool = True) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8)
        self.noise = Noise(noisy)
        self.act = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.noise(self.fc1(x))))


# ------------------------------------------------------------------ the basic case


def test_the_noisy_op_is_the_candidate_and_what_follows_only_propagates_it() -> None:
    a, b = trace(Chain, forward_only)
    r = analyze(a.entries, b.entries)
    assert r.outcome == "DIVERGENCE_FOUND"
    c = r.first_candidate
    assert c is not None and c.name == "tdtest::noisy_add" and c.module == "noise"
    assert c.classification == INTRODUCER and c.phase == "forward"
    assert [i.equal for i in c.inputs] == [True]  # the layer before it fed both runs the same tensor
    assert c.module_call == 0 and c.site is not None and "test_causal_traced.py" in c.site
    # Operations before it matched; the last of them belongs to the layer before the noise.
    # Everything before the noise matched, including the first layer's matrix multiply.
    assert r.last_matching is not None and r.last_matching.position < c.position
    assert r.counts[MATCHING] >= 6
    names = [p.name for p in r.propagated]
    assert "aten::relu" in names and "aten::addmm" in names
    assert {p.module for p in r.propagated} >= {"act", "fc2"}
    assert r.counts[INTRODUCER] == 1 and r.confidence == "high"


def test_forward_and_backward_propagation_keeps_a_single_introducer() -> None:
    a, b = trace(Chain, forward_backward)
    r = analyze(a.entries, b.entries)
    assert r.first_candidate is not None and r.first_candidate.name == "tdtest::noisy_add"
    assert r.counts[INTRODUCER] == 1
    assert any(p.phase == "backward" for p in r.propagated)  # the gradients carry it on
    assert r.counts[PROPAGATED] >= 5


def test_a_deterministic_model_gives_identical_logs_and_no_candidate() -> None:
    a, b = trace(lambda: Chain(noisy=False), forward_backward)
    r = analyze(a.entries, b.entries)
    assert r.outcome == "IDENTICAL" and r.first_candidate is None
    assert r.counts[PROPAGATED] == 0 and r.counts[INTRODUCER] == 0 and r.counts[UNRESOLVED] == 0
    assert r.counts[MATCHING] > 10 and r.last_matching is not None


# ------------------------------------------------------------------ structure


class Block(torch.nn.Module):
    """A layer plus a noise source that is only switched on during its second call."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 4)
        self.noise = Noise(active=False)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc(x)
        self.noise.active = self.calls == 1
        self.calls += 1
        return self.noise(out)


class Twice(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = Block()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(torch.relu(self.block(x))).sum()


def test_a_module_called_twice_is_blamed_on_the_right_call() -> None:
    a, b = trace(Twice, forward_only)
    r = analyze(a.entries, b.entries)
    c = r.first_candidate
    assert c is not None and c.name == "tdtest::noisy_add" and c.module == "block.noise"
    assert c.module_call == 1  # the second call of the shared block, not the first
    # The first call of the block, noise module included, matched in both runs.
    assert r.last_matching is not None and r.last_matching.position < c.position
    assert r.counts[INTRODUCER] == 1 and r.confidence == "high"


class Branching(torch.nn.Module):
    def __init__(self, noisy_branch: str = "right") -> None:
        super().__init__()
        self.left = torch.nn.Linear(4, 4)
        self.right = torch.nn.Linear(4, 4)
        self.left_noise = Noise(noisy_branch == "left")
        self.right_noise = Noise(noisy_branch == "right")
        self.head = torch.nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = self.left_noise(self.left(x))
        right = self.right_noise(self.right(x))
        return self.head(left + right)


def test_branching_model_blames_the_noisy_branch_not_the_join() -> None:
    a, b = trace(Branching, forward_only)
    r = analyze(a.entries, b.entries)
    c = r.first_candidate
    assert c is not None and c.module == "right_noise"
    joined = [p for p in r.propagated if p.name == "aten::add" and p.module == "<root>"]
    assert joined, "the join of the two branches only carries the difference"
    assert len(joined[0].inputs) == 2
    assert [i.equal for i in joined[0].inputs].count(False) == 1  # one branch matched
    assert r.counts[INTRODUCER] == 1


class SwapOrder(torch.nn.Module):
    """Two independent branches; `swap` changes which one runs first."""

    def __init__(self, swap: bool = False, noisy: bool = False) -> None:
        super().__init__()
        self.a = torch.nn.Linear(4, 4)
        self.b = torch.nn.Linear(4, 4)
        self.noise = Noise(noisy)
        self.swap = swap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.swap:
            hb = self.noise(self.b(x))
            ha = self.a(x)
        else:
            ha = self.a(x)
            hb = self.noise(self.b(x))
        return (ha + hb).sum()


def _trace_swapped(noisy: bool) -> list[FineLog]:
    logs = []
    for swap in (False, True):
        torch.manual_seed(0)
        model = SwapOrder(swap=swap, noisy=noisy)
        rec = FineRecorder(model)
        with rec.record():
            forward_only(model)
        logs.append(rec.log(0))
    return logs


def test_a_different_execution_order_is_not_a_divergence() -> None:
    a, b = _trace_swapped(noisy=False)
    r = analyze(a.entries, b.entries)
    # Nothing is called an introducer or propagation. The two generic `view` ops of the parent
    # module cannot be told apart by identity, so they are reported as unresolved (with the
    # reason), not guessed; everything with a distinct identity matched.
    assert r.first_candidate is None and r.counts[INTRODUCER] == 0 and r.counts[PROPAGATED] == 0
    assert r.outcome in {"IDENTICAL", "INCONCLUSIVE"}
    assert any("order" in n for n in r.notes)
    assert all("order" in (u.reason or "") for u in r.unresolved)
    assert r.counts[MATCHING] >= 10


def test_a_different_execution_order_still_finds_the_noisy_op_with_lower_confidence() -> None:
    a, b = _trace_swapped(noisy=True)
    r = analyze(a.entries, b.entries)
    assert r.first_candidate is not None and r.first_candidate.name == "tdtest::noisy_add"
    assert r.confidence in {"medium", "low"}


# ------------------------------------------------------------------ backward, several tensors


class BackwardNoise(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        return noisy_op.noisy_add(grad)


class BackwardNoisy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 6)
        self.fc2 = torch.nn.Linear(6, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(BackwardNoise.apply(self.fc1(x)))


def test_a_divergence_born_in_the_backward_pass_is_attributed_to_it() -> None:
    a, b = trace(BackwardNoisy, forward_backward)
    r = analyze(a.entries, b.entries)
    c = r.first_candidate
    assert c is not None and c.phase == "backward" and c.name == "tdtest::noisy_add"
    assert c.site is None  # backward ops have no Python source line
    assert any("backward operations have no Python source" in m for m in r.missing_evidence)
    assert r.last_matching is not None  # the whole forward pass and the first gradients matched
    assert all(p.phase == "backward" for p in r.propagated)


class MultiTensor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 6)
        self.noise = Noise(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left, right = torch.chunk(self.fc(x), 2, dim=-1)
        return torch.cat([left, self.noise(right)], dim=-1).sum()


def test_ops_with_several_inputs_and_outputs_are_compared_tensor_by_tensor() -> None:
    a, b = trace(MultiTensor, forward_only)
    r = analyze(a.entries, b.entries)
    assert r.first_candidate is not None and r.first_candidate.name == "tdtest::noisy_add"
    split = next(e for e in a.entries if e.kind == "op" and e.name in {"aten::chunk", "aten::split", "aten::split_with_sizes"})
    assert len(split.outputs) == 2
    cat = next(p for p in r.propagated if p.name == "aten::cat")
    assert [i.equal for i in cat.inputs] == [True, False]  # the untouched half matched


# ------------------------------------------------------------------ evidence and mechanics


def test_inputs_are_fingerprinted_before_an_in_place_op_changes_them() -> None:
    def run(_: Any) -> None:
        x = torch.arange(4.0)
        x.add_(1.0)

    model = torch.nn.Linear(1, 1)
    rec = FineRecorder(model)
    before = fingerprint(torch.arange(4.0)).hash
    after = fingerprint(torch.arange(4.0) + 1.0).hash
    with rec.record():
        run(None)
    add = next(e for e in rec.entries if e.kind == "op" and e.name == "aten::add_")
    assert add.inputs[0].hash == before and add.outputs[0].hash == after


def test_the_fingerprint_cache_does_not_change_the_log() -> None:
    def signature(cache: bool) -> list[Any]:
        torch.manual_seed(0)
        model = Chain(noisy=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        rec = FineRecorder(model, opt, cache_fingerprints=cache)
        with rec.record():
            forward_backward(model)
            opt.step()
        return [
            (e.name, e.phase, e.module, [t.hash for t in e.inputs], [t.hash for t in e.outputs])
            for e in rec.entries if e.kind == "op"
        ]

    assert signature(True) == signature(False)


def test_uninitialised_memory_never_causes_a_difference() -> None:
    def run(_: Any) -> None:
        for _ in range(5):
            torch.empty(64)
            torch.empty_like(torch.ones(7, 3))

    a, b = trace(lambda: torch.nn.Linear(1, 1), run)
    r = analyze(a.entries, b.entries)
    assert r.outcome == "IDENTICAL"
    assert all(o.hash == "uninitialized" for e in a.entries if e.name.startswith("aten::empty") for o in e.outputs)


def test_an_empty_tensor_that_was_then_written_is_compared_by_its_contents() -> None:
    def run(_: Any) -> None:
        t = torch.empty(4)
        t.copy_(noisy_op.noisy_add(torch.zeros(4)))
        t.mul_(2.0)

    a, b = trace(lambda: torch.nn.Linear(1, 1), run)
    r = analyze(a.entries, b.entries)
    assert r.first_candidate is not None and r.first_candidate.name == "tdtest::noisy_add"
    copy = next(p for p in r.propagated if p.name == "aten::copy_")
    assert copy.inputs[0].equal is True  # the destination was uninitialised: equal by construction


def test_unsupported_tensors_do_not_break_tracing_or_create_a_candidate() -> None:
    def run(_: Any) -> None:
        try:
            torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
        except Exception:  # noqa: BLE001
            pytest.skip("nested tensors cannot be built under tracing in this torch")

    a, b = trace(lambda: torch.nn.Linear(1, 1), run)
    r = analyze(a.entries, b.entries)
    assert r.first_candidate is None
    assert r.outcome in {"IDENTICAL", "INCONCLUSIVE"}


def test_forward_ops_carry_their_source_line_and_call_identity() -> None:
    a, _ = trace(Chain, forward_only)
    ops = [e for e in a.entries if e.kind == "op" and e.phase == "forward"]
    assert ops and all(e.site and "test_causal_traced.py" in e.site for e in ops)
    assert all(e.inputs_captured and e.overload for e in ops)
    assert {e.module_call for e in ops if e.module} == {0}


def test_the_report_holds_fingerprints_only() -> None:
    a, b = trace(Chain, forward_only)
    text = analyze(a.entries, b.entries).model_dump_json()
    assert "tensor(" not in text and '"values"' not in text


# ------------------------------------------------------------------ tracer semantics (reviewed)


def _entries(run: Callable[[], None], model: torch.nn.Module | None = None, opt: Any = None) -> list[Any]:
    rec = FineRecorder(model or torch.nn.Linear(1, 1), opt)
    with rec.record():
        run()
    return [e for e in rec.entries if e.kind == "op"]


def test_foreach_optimizer_writes_are_not_hidden_by_the_fingerprint_cache() -> None:
    torch.manual_seed(0)
    m = torch.nn.Linear(2, 2)
    opt = torch.optim.Adam(m.parameters(), foreach=True)
    x = torch.ones(3, 2)

    def run() -> None:
        m(x).sum().backward()
        opt.step()
        m(x)

    before = fingerprint(m.weight.detach()).hash
    ops = _entries(run, m, opt)
    after = fingerprint(m.weight.detach()).hash
    assert before != after
    last_t = [e for e in ops if e.name == "aten::t" and e.phase == "forward"][-1]
    assert last_t.inputs[0].hash == after  # the updated weight, not the cached old one
    assert any(e.name.startswith("aten::_foreach") for e in ops if e.phase == "optimizer")


def test_batch_norm_running_statistics_are_seen_as_written() -> None:
    torch.manual_seed(0)
    bn = torch.nn.BatchNorm1d(3)

    def run() -> None:
        bn(torch.arange(12.0).reshape(4, 3))
        bn(torch.arange(12.0).reshape(4, 3) * 2)

    calls = [e for e in _entries(run, bn) if e.name == "aten::native_batch_norm"]
    assert len(calls) == 2
    first, second = calls
    assert first.inputs[3].hash != second.inputs[3].hash  # running_mean moved between the calls
    assert len(first.outputs) > 3  # the written statistics are part of the op's effect


def test_out_variants_record_the_value_they_wrote() -> None:
    def run() -> None:
        c = torch.zeros(3)
        torch.add(torch.ones(3), torch.ones(3), out=c)
        e = torch.empty(4)
        torch.add(torch.ones(4), 1, out=e)

    ops = [e for e in _entries(run) if e.name == "aten::add"]
    assert ops[0].outputs[0].hash == fingerprint(torch.full((3,), 2.0)).hash
    assert ops[1].outputs[0].hash == fingerprint(torch.full((4,), 2.0)).hash  # not "uninitialized"


def test_metadata_only_in_place_ops_keep_an_uninitialised_tensor_uninitialised() -> None:
    def run() -> None:
        torch.empty(2, 3).t_()

    t_ = next(e for e in _entries(run) if e.name == "aten::t_")
    assert t_.outputs[0].hash == "uninitialized"


def test_a_write_through_data_makes_an_uninitialised_tensor_initialised() -> None:
    def run() -> None:
        e = torch.empty(4)
        e.data.zero_()
        torch.add(e, 0)

    add = next(e for e in _entries(run) if e.name == "aten::add")
    assert add.inputs[0].hash == fingerprint(torch.zeros(4)).hash


class Recursive(torch.nn.Module):
    def forward(self, x: torch.Tensor, depth: int = 1) -> torch.Tensor:
        x = x * 2
        if depth:
            x = self(x, depth - 1)
        return x + 1


def test_recursive_modules_get_the_call_index_of_their_own_frame() -> None:
    m = Recursive()
    rec = FineRecorder(m)
    with rec.record():
        m(torch.ones(2), 1)
    ops = [e for e in rec.entries if e.kind == "op"]
    assert [(e.name, e.module_call) for e in ops if e.module == "<root>"] == [
        ("aten::mul", 0), ("aten::mul", 1), ("aten::add", 1), ("aten::add", 0),
    ]


def test_a_second_backward_pass_does_not_inherit_the_first_ones_module() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    rec = FineRecorder(model)
    x = torch.ones(3, 2)
    with rec.record():
        model(x).sum().backward()
        model(x).sum().backward()
    backward = [e for e in rec.entries if e.kind == "op" and e.phase == "backward"]
    half = len(backward) // 2
    assert backward[half].module is None  # first ops of the second pass, before any hook fires
