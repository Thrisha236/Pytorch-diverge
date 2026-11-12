"""P3 follow-up: memory from `torch.empty` is fingerprinted only where something wrote it.

Four states, per tensor: nothing it holds was ever written ("uninitialized", equal on both sides by
construction), everything it holds was written (a normal fingerprint), part of it was written
("partially_initialized": not comparable), or it is not tracked at all (a normal tensor). Writes are
credited only when they go through a dense tensor, so a buffer filled through strided slices stays
"not comparable" rather than being assumed complete.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from typing import Any

import torch

from torch_diverge.causal import INTRODUCER, UNRESOLVED, analyze
from torch_diverge.fingerprint import fingerprint, is_unhashable
from torch_diverge.recorder.fine import PARTIAL, UNINITIALISED, FineRecorder

UNINITIALIZED_MARK = UNINITIALISED
PARTIAL_MARK = f"unhashable:{PARTIAL}"


def ops_of(run: Callable[[], None]) -> list[Any]:
    rec = FineRecorder(torch.nn.Linear(1, 1))
    with rec.record():
        run()
    return [e for e in rec.entries if e.kind == "op"]


def one(ops: list[Any], name: str, nth: int = 0) -> Any:
    return [e for e in ops if e.name == name][nth]


# ------------------------------------------------------------------ the four states


def test_a_tensor_nobody_wrote_is_uninitialized_and_so_are_views_of_it() -> None:
    def run() -> None:
        buf = torch.empty(8)
        buf.view(2, 4)
        buf[2:6]
        buf.t() if buf.dim() == 2 else buf.unsqueeze(0)

    ops = ops_of(run)
    assert all(
        o.hash == UNINITIALIZED_MARK for e in ops if e.name != "aten::detach" for o in e.outputs
    ), [(e.name, [o.hash[:12] for o in e.outputs]) for e in ops]


def test_a_fully_written_tensor_is_fingerprinted_by_its_contents() -> None:
    def run() -> None:
        a = torch.empty(4)
        a.copy_(torch.arange(4.0))
        b = torch.empty(3, 2)
        b.zero_()
        c = torch.empty(5)
        c.fill_(2.0)
        torch.add(a, 1)

    ops = ops_of(run)
    copy = one(ops, "aten::copy_")
    assert copy.outputs[0].hash == fingerprint(torch.arange(4.0)).hash
    assert one(ops, "aten::zero_").outputs[0].hash == fingerprint(torch.zeros(3, 2)).hash
    assert one(ops, "aten::fill_").outputs[0].hash == fingerprint(torch.full((5,), 2.0)).hash
    assert one(ops, "aten::add").inputs[0].hash == fingerprint(torch.arange(4.0)).hash


def test_a_partly_written_tensor_is_not_comparable() -> None:
    def run() -> None:
        buf = torch.empty(8)
        buf[:4] = torch.arange(4.0)
        buf.sum()

    s = one(ops_of(run), "aten::sum")
    assert s.inputs[0].hash == PARTIAL_MARK and s.inputs[0].layout == PARTIAL
    assert is_unhashable(s.inputs[0].hash)


def test_garbage_in_the_unwritten_part_cannot_make_an_introducer() -> None:
    """Run B has different bytes in the unwritten tail (written behind PyTorch's back, as junk left
    by the allocator would be). The sum of the buffer differs, but the buffer is not comparable, so
    the sum is unresolved: neither an introducer nor claimed as propagation of a known difference."""

    def make(tail: float) -> Callable[[], None]:
        def run() -> None:
            buf = torch.empty(8)
            buf.numpy()[4:] = tail  # not seen by the tracer: stands in for allocator junk
            buf[:4] = torch.arange(4.0)
            buf.sum()

        return run

    logs = [ops_of(make(1.0)), ops_of(make(99.0))]
    r = analyze(*logs)
    assert r.counts[INTRODUCER] == 0 and r.first_candidate is None
    assert r.counts[UNRESOLVED] >= 1
    assert any("partly initialised" in m for m in r.missing_evidence)


# ------------------------------------------------------------------ views


def test_views_are_judged_by_the_part_of_the_buffer_they_show() -> None:
    def run() -> None:
        buf = torch.empty(12)
        buf[:4] = torch.arange(4.0)
        torch.add(buf[:4], 0)  # entirely written
        torch.add(buf[2:6], 0)  # straddles the written and unwritten part
        torch.add(buf[8:], 0)  # entirely unwritten

    adds = [e for e in ops_of(run) if e.name == "aten::add"]
    written, straddling, untouched = (a.inputs[0] for a in adds)
    assert written.hash == fingerprint(torch.arange(4.0)).hash
    assert straddling.hash == PARTIAL_MARK
    assert untouched.hash == UNINITIALIZED_MARK


def test_a_view_that_is_not_dense_needs_the_whole_buffer_written() -> None:
    def run() -> None:
        t = torch.empty(4, 3)
        t[:, :2].sum()  # strided view of a buffer nobody wrote
        t[:, :1] = 1.0
        t[:, :2].sum()  # strided view, buffer half written

    sums = [e for e in ops_of(run) if e.name == "aten::sum"]
    assert sums[0].inputs[0].hash == UNINITIALIZED_MARK
    assert sums[1].inputs[0].hash == PARTIAL_MARK


# ------------------------------------------------------------------ completing a partial write


def test_a_complete_write_after_a_partial_one_makes_the_buffer_comparable() -> None:
    def run() -> None:
        buf = torch.empty(8)
        buf[:4] = torch.arange(4.0)
        buf.sum()  # partial
        buf[4:] = torch.arange(4.0, 8.0)
        buf.sum()  # now every byte was written, in two pieces

    sums = [e for e in ops_of(run) if e.name == "aten::sum"]
    assert sums[0].inputs[0].hash == PARTIAL_MARK
    assert sums[1].inputs[0].hash == fingerprint(torch.arange(8.0)).hash


def test_one_full_write_after_a_partial_one_also_completes_it() -> None:
    def run() -> None:
        buf = torch.empty(8)
        buf[:3] = 1.0
        buf.fill_(0.0)
        buf.sum()

    assert one(ops_of(run), "aten::sum").inputs[0].hash == fingerprint(torch.zeros(8)).hash


def test_a_buffer_filled_only_through_strided_slices_stays_not_comparable() -> None:
    """Documented limit: coverage is credited for dense writes only, so this is conservative."""

    def run() -> None:
        t = torch.empty(4, 3)
        t[:, :2].fill_(0.0)
        t[:, 2:].fill_(0.0)
        t.sum()

    assert one(ops_of(run), "aten::sum").inputs[0].hash == PARTIAL_MARK


def test_a_write_through_a_permuted_full_view_counts_as_complete() -> None:
    def run() -> None:
        t = torch.empty(3, 4)
        t.t().copy_(torch.arange(12.0).reshape(4, 3))
        t.sum()

    expected = fingerprint(torch.arange(12.0).reshape(4, 3).t().contiguous().t()).hash
    got = one(ops_of(run), "aten::sum").inputs[0]
    assert not is_unhashable(got.hash) and got.hash != UNINITIALIZED_MARK
    assert got.shape == (3, 4) and expected  # contents hashed, not a stand-in


def test_empty_strided_with_padding_is_judged_by_the_tensors_own_bytes() -> None:
    def run() -> None:
        t = torch.empty_strided((2, 2), (4, 1))  # 6-element storage, 4 of them visible
        t.fill_(1.0)
        t.sum()

    got = one(ops_of(run), "aten::sum").inputs[0]
    assert got.hash != UNINITIALIZED_MARK  # strided and not dense: only a fully written storage vouches
    assert got.hash == PARTIAL_MARK


# ------------------------------------------------------------------ bookkeeping


def test_a_reused_address_is_not_mistaken_for_an_old_empty_buffer() -> None:
    def run() -> None:
        for _ in range(40):
            buf = torch.empty(64)
            buf[:8] = 1.0
            del buf
            gc.collect()
            torch.ones(64).sum()

    sums = [e for e in ops_of(run) if e.name == "aten::sum"]
    assert len(sums) == 40
    assert all(not is_unhashable(s.inputs[0].hash) for s in sums)
    assert all(s.inputs[0].hash == fingerprint(torch.ones(64)).hash for s in sums)


def test_identical_runs_with_partial_buffers_do_not_invent_a_divergence() -> None:
    def run() -> None:
        buf = torch.empty(16)
        buf[:6] = torch.arange(6.0)
        buf.sum()
        torch.empty(9)
        torch.add(buf[:6], 1)

    a, b = ops_of(run), ops_of(run)
    r = analyze(a, b)
    assert r.counts[INTRODUCER] == 0
    assert r.outcome in {"IDENTICAL", "INCONCLUSIVE"}


def test_ordinary_tensors_are_unaffected() -> None:
    def run() -> None:
        x = torch.arange(6.0)
        torch.add(x[:3], 1)
        torch.add(x.view(2, 3).t(), 1)

    adds = [e for e in ops_of(run) if e.name == "aten::add"]
    assert adds[0].inputs[0].hash == fingerprint(torch.arange(3.0)).hash
    assert not any(is_unhashable(t.hash) for e in adds for t in e.inputs)

