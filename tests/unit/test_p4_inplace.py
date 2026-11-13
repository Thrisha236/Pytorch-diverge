"""P4: in-place activations (`ReLU(inplace=True)`) work with the fine recorder, or the limit is stated.

Full module backward hooks wrap a module's outputs in a view, so a later in-place op raises. For
models that contain in-place modules the recorder attributes backward operations through tensor
hooks instead, and says that module-level backward entries are not available.
"""

from __future__ import annotations

import noisy_op
import pytest
import torch
from test_causal import chain_with_noise_at  # noqa: F401  (keeps the shared helpers importable)

from torch_diverge.causal import analyze
from torch_diverge.recorder.fine import FineRecorder


class Residual(torch.nn.Module):
    """A ResNet-style block: in-place ReLU after a batch norm and after the residual add."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv2d(2, 2, 3, padding=1)
        self.bn1 = torch.nn.BatchNorm2d(2)
        self.relu = torch.nn.ReLU(inplace=True)
        self.conv2 = torch.nn.Conv2d(2, 2, 3, padding=1)
        self.bn2 = torch.nn.BatchNorm2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += x  # in-place add on a module output
        return self.relu(out)


def sequential(inplace: bool) -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.ReLU(inplace=inplace), torch.nn.Linear(8, 1)
    )


def trace(model: torch.nn.Module, x: torch.Tensor) -> FineRecorder:
    rec = FineRecorder(model)
    with rec.record():
        model(x).sum().backward()
    return rec


def test_the_old_behaviour_is_a_clear_failure_without_the_fix() -> None:
    """Documents why a special mode exists: forcing full backward hooks on such a model raises."""
    model = sequential(inplace=True)
    rec = FineRecorder(model, backward_hooks="module")
    with pytest.raises(RuntimeError, match="view"), rec.record():
        model(torch.ones(3, 4)).sum().backward()


def test_an_inplace_activation_traces_without_error() -> None:
    rec = trace(sequential(inplace=True), torch.ones(3, 4))
    ops = [e for e in rec.entries if e.kind == "op"]
    assert any(e.phase == "forward" for e in ops) and any(e.phase == "backward" for e in ops)
    assert any(e.name.startswith("aten::relu") or "relu" in e.name for e in ops)


def test_backward_operations_are_still_attributed_to_modules() -> None:
    rec = trace(sequential(inplace=True), torch.ones(3, 4))
    backward_modules = {e.module for e in rec.entries if e.kind == "op" and e.phase == "backward"}
    assert {"2", "0"} <= backward_modules  # both linear layers own backward work


def test_the_limit_is_stated_in_the_log() -> None:
    rec = trace(sequential(inplace=True), torch.ones(3, 4))
    log = rec.log(0)
    assert any("in-place" in note for note in log.limits)
    assert not any(e.kind == "module" and e.phase == "backward" for e in log.entries)


def test_a_model_without_inplace_modules_keeps_module_level_backward_entries() -> None:
    rec = trace(sequential(inplace=False), torch.ones(3, 4))
    log = rec.log(0)
    assert log.limits == []
    assert any(e.kind == "module" and e.phase == "backward" for e in log.entries)


def test_a_residual_block_with_inplace_ops_traces_forward_and_backward() -> None:
    torch.manual_seed(0)
    model = Residual()
    rec = FineRecorder(model)
    with rec.record():
        model(torch.randn(2, 2, 5, 5)).sum().backward()
    ops = [e for e in rec.entries if e.kind == "op"]
    assert {e.phase for e in ops} == {"forward", "backward"}
    assert {"conv1", "conv2"} <= {e.module for e in ops if e.phase == "backward"}


def test_identical_runs_of_an_inplace_model_are_identical() -> None:
    def run() -> list:  # type: ignore[type-arg]
        torch.manual_seed(1)
        model = Residual()
        rec = FineRecorder(model)
        with rec.record():
            model(torch.ones(2, 2, 4, 4)).sum().backward()
        return rec.entries

    r = analyze(run(), run())
    assert r.outcome == "IDENTICAL", [(u.name, u.reason) for u in r.unresolved]


def test_a_nondeterministic_kernel_in_an_inplace_model_is_still_found() -> None:
    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = torch.nn.Linear(4, 8)
            self.act = torch.nn.ReLU(inplace=True)
            self.fc2 = torch.nn.Linear(8, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.act(noisy_op.noisy_add(self.fc1(x))))

    def run() -> list:  # type: ignore[type-arg]
        torch.manual_seed(0)
        model = Net()
        rec = FineRecorder(model)
        with rec.record():
            model(torch.ones(3, 4)).sum().backward()
        return rec.entries

    r = analyze(run(), run())
    assert r.outcome == "DIVERGENCE_FOUND"
    assert r.first_candidate is not None and r.first_candidate.name == "tdtest::noisy_add"


def test_the_backward_mode_can_be_chosen_and_an_unknown_one_is_refused() -> None:
    model = sequential(inplace=False)
    FineRecorder(model, backward_hooks="tensor")
    with pytest.raises(ValueError, match="backward_hooks"):
        FineRecorder(model, backward_hooks="magic")  # type: ignore[arg-type]


def test_tensor_hooks_are_removed_after_the_step() -> None:
    model = sequential(inplace=True)
    x = torch.ones(3, 4, requires_grad=True)
    rec = FineRecorder(model)
    with rec.record():
        out = model(x)
    visits, module = dict(rec._bwd_visits), rec._bwd_module
    out.sum().backward()  # after the recording: no leftover tensor hook may run
    assert rec._bwd_visits == visits and rec._bwd_module == module
    assert rec._tensor_handles == [] and all(m._forward_hooks == {} for m in model.modules())
