import pytest
import torch

from torch_diverge.recorder import dispatch
from torch_diverge.recorder.fine import FineEntry, FineRecorder


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8)
        self.act = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _record() -> tuple[Net, FineRecorder]:
    torch.manual_seed(0)
    model = Net()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = FineRecorder(model, opt)
    x = torch.randn(5, 4, generator=torch.Generator().manual_seed(1))
    with rec.record():
        model(x).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    return model, rec


def _sig(entries: list[FineEntry]) -> list[tuple[object, ...]]:
    return [(e.kind, e.phase, e.module, e.name, [o.hash for o in e.outputs]) for e in entries]


def test_module_entries_keyed_by_phase_module_call() -> None:
    _, rec = _record()
    mods = {(e.phase, e.module, e.call_index) for e in rec.entries if e.kind == "module"}
    for name in ("fc1", "act", "fc2", "<root>"):
        assert ("forward", name, 0) in mods
        assert ("backward", name, 0) in mods


def test_op_attribution_and_phases() -> None:
    _, rec = _record()
    ops = [e for e in rec.entries if e.kind == "op"]
    assert any(e.phase == "forward" and e.module == "fc1" for e in ops)
    assert any(e.phase == "forward" and e.module == "fc2" for e in ops)
    assert any(e.phase == "backward" and e.module == "fc1" for e in ops)
    assert any(e.phase == "optimizer" and e.module is None for e in ops)
    assert all(e.name.startswith("aten::") for e in ops)


def test_sequence_numbers_strictly_increase() -> None:
    _, rec = _record()
    seqs = [e.seq for e in rec.entries]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs) and seqs[0] == 0


def test_hooks_removed_after_record() -> None:
    model, _ = _record()
    for m in model.modules():
        assert not m._forward_hooks and not m._forward_pre_hooks
        assert not m._backward_hooks and not m._backward_pre_hooks


def test_identical_runs_give_identical_logs() -> None:
    _, a = _record()
    _, b = _record()
    assert _sig(a.entries) == _sig(b.entries)


def test_fallback_to_module_level_when_dispatch_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dispatch, "available", lambda: False)
    _, rec = _record()
    assert rec.entries and all(e.kind == "module" for e in rec.entries)
    assert rec.fallback_reason is not None
