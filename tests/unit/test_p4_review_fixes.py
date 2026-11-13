"""P4: regression tests for what the independent PyTorch-semantics and QA reviews found."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from typer.testing import CliRunner

import torch_diverge as td
from torch_diverge.capabilities import check_capabilities
from torch_diverge.cli import app
from torch_diverge.context import loss_as_float
from torch_diverge.recorder.coarse import ENV_CKPT_EVERY, ENV_OUT, CoarseRecorder
from torch_diverge.recorder.fine import FineRecorder
from torch_diverge.replay import ENV_BACKWARD_HOOKS, UnsupportedConfigurationError, replay_step
from torch_diverge.store import RunStore
from torch_diverge.verify import diagnose

FIXTURES = Path(__file__).parent.parent / "fixtures"


def backward_owners(model: torch.nn.Module, x: torch.Tensor) -> list[tuple[str, str | None]]:
    rec = FineRecorder(model)
    with rec.record():
        model(x).sum().backward()
    return [(e.name, e.module) for e in rec.entries if e.kind == "op" and e.phase == "backward"]


# ------------------------------------------------------------------ in-place module owns its backward


def test_an_inplace_activation_owns_its_own_backward_operation() -> None:
    torch.manual_seed(0)
    inplace = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(inplace=True), torch.nn.Linear(8, 1))
    plain = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
    x = torch.ones(3, 4)
    got = dict(backward_owners(inplace, x))
    want = dict(backward_owners(plain, x))
    assert got["aten::threshold_backward"] == want["aten::threshold_backward"] == "1"


def test_a_residual_block_attributes_both_inplace_relus_to_the_relu_module() -> None:
    class Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = torch.nn.Conv2d(2, 2, 3, padding=1)
            self.bn1 = torch.nn.BatchNorm2d(2)
            self.relu = torch.nn.ReLU(inplace=True)
            self.conv2 = torch.nn.Conv2d(2, 2, 3, padding=1)
            self.bn2 = torch.nn.BatchNorm2d(2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            o = self.relu(self.bn1(self.conv1(x)))
            o = self.bn2(self.conv2(o))
            o += x
            return self.relu(o)

    torch.manual_seed(0)
    owners = [m for name, m in backward_owners(Block(), torch.randn(2, 2, 4, 4)) if name == "aten::threshold_backward"]
    assert owners == ["relu", "relu"]


def test_a_module_with_several_outputs_owns_the_backward_of_each() -> None:
    class Two(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x * 2, x * 3

    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pre = torch.nn.Linear(3, 3)
            self.two = Two()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _a, b = self.two(self.pre(x))
            return b  # only the second output is used

    rec = FineRecorder(Net(), backward_hooks="tensor")
    with rec.record():
        Net.forward  # noqa: B018
        model = rec.model
        model(torch.ones(2, 3)).sum().backward()
    owners = [(e.name, e.module) for e in rec.entries if e.kind == "op" and e.phase == "backward"]
    assert ("aten::mul", "two") in owners
    assert rec._bwd_visits.get("two") == 1  # one call of the module is one visit


def test_one_recorder_can_be_used_for_several_recordings_with_a_persistent_output() -> None:
    class P(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w  # a persistent tensor, returned as is

    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = P()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (self.p(x) * x).sum()

    model = Net()
    rec = FineRecorder(model, backward_hooks="tensor")
    first = None
    for i in range(2):
        with rec.record():
            model(torch.ones(3)).backward()
        modules = {e.module for e in rec.entries if e.kind == "op" and e.phase == "backward"}
        first = modules if first is None else first
        assert modules == first, (i, modules, first)
    assert not hasattr(model.p.w, "_td_hooked")  # nothing is left on the user's tensors


# ------------------------------------------------------------------ functional in-place ops


def test_functional_inplace_ops_are_not_visible_to_the_capability_check() -> None:
    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(2, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.fc(x), inplace=True)

    caps = {c.name: c for c in check_capabilities(Net(), torch.optim.SGD(Net().parameters(), lr=0.1))}
    assert caps["inplace_activations"].status == "supported"
    assert "cannot be detected in advance" in caps["inplace_activations"].detail


def test_a_replay_with_functional_inplace_ops_is_repeated_with_tensor_hooks(tmp_path: Path) -> None:
    out = tmp_path / "A"
    script = FIXTURES / "functional_inplace_train.py"
    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: "1"}
    subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True)
    result = replay_step(out, 1, [sys.executable, str(script)])
    assert not result.diverged
    assert any("repeated with tensor hooks" in n for n in result.capability_notes)


def test_the_backward_hook_mode_can_be_forced_from_the_environment(tmp_path: Path) -> None:
    out = tmp_path / "A"
    script = FIXTURES / "functional_inplace_train.py"
    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: "1"}
    subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True)
    result = replay_step(out, 1, [sys.executable, str(script)], env={ENV_BACKWARD_HOOKS: "tensor"})
    assert not result.diverged
    assert not any("repeated with tensor hooks" in n for n in result.capability_notes)  # no retry needed


# ------------------------------------------------------------------ the pytest plugin and td.auto


def test_the_pytest_plugin_does_not_leak_optimizer_hooks() -> None:
    from torch_diverge import pytest_plugin

    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    before = len(opt._optimizer_step_pre_hooks)

    def train() -> None:
        td.auto(model=model, optimizer=opt)
        with td.step(0, batch=torch.ones(1, 2)):
            model(torch.ones(1, 2)).sum().backward()
            opt.step()

    import tempfile

    for _ in range(2):
        with tempfile.TemporaryDirectory() as d:
            pytest_plugin._run_once(train, {}, Path(d), None, 1)
    assert len(opt._optimizer_step_pre_hooks) == before

    def interrupted() -> None:
        td.auto(model=model, optimizer=opt)
        raise KeyboardInterrupt

    with tempfile.TemporaryDirectory() as d, pytest.raises(KeyboardInterrupt):
        pytest_plugin._run_once(interrupted, {}, Path(d), None, 1)
    assert len(opt._optimizer_step_pre_hooks) == before


# ------------------------------------------------------------------ refusals keep the comparison


def test_a_refused_replay_still_reports_that_the_runs_diverge(tmp_path: Path) -> None:
    def record(path: Path, scale: float) -> Path:
        model = torch.nn.Linear(2, 1)
        compiled = torch.compile(model)
        torch.manual_seed(0)
        with torch.no_grad():
            model.weight.fill_(scale)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        rec = CoarseRecorder(path, compiled, opt)
        with rec.step(0, batch=torch.ones(1, 2)):
            pass
        with rec.step(1, batch=torch.ones(1, 2)), torch.no_grad():
            model.weight.add_(scale)
        rec.close()
        return path

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a, b = record(tmp_path / "A", 1.0), record(tmp_path / "B", 2.0)
    caps = RunStore(a).read_meta()["capabilities"]
    assert any(c["name"] == "compiled_model" and c["status"] == "unsupported" for c in caps)
    d = diagnose(a, b, [sys.executable, "-c", "pass"], verify=False)
    assert d.compare.diverged and d.replay is None and d.classification is None
    assert d.note is not None and "cannot be replayed" in d.note
    with pytest.raises(UnsupportedConfigurationError):
        replay_step(a, 1, [sys.executable, "-c", "pass"])


def test_recording_an_unreplayable_model_warns_at_record_time(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    with pytest.warns(UserWarning, match="cannot be replayed"):
        CoarseRecorder(tmp_path, torch.compile(model), torch.optim.SGD(model.parameters(), lr=0.1)).close()


def test_an_in_place_compile_is_also_detected() -> None:
    model = torch.nn.Linear(2, 1)
    model.compile()
    caps = {c.name: c for c in check_capabilities(model, torch.optim.SGD(model.parameters(), lr=0.1))}
    assert caps["compiled_model"].status == "unsupported"


# ------------------------------------------------------------------ loss values


@pytest.mark.parametrize("value", [np.float32(1.5), np.float64(1.5), np.array(1.5), np.array([1.5]), 1.5, 3])
def test_numpy_numbers_are_accepted_as_a_loss(value: Any) -> None:
    assert loss_as_float(value) == float(np.asarray(value).reshape(()))


@pytest.mark.parametrize("bad", [True, 1j, torch.tensor(1 + 2j), np.array([1.0, 2.0]), "1", None])
def test_other_losses_are_refused_with_a_clear_message(bad: Any) -> None:
    with pytest.raises(ValueError, match="record_loss expects"):
        loss_as_float(bad)


# ------------------------------------------------------------------ outside-step changes


def test_a_step_that_failed_and_was_caught_is_not_reported_as_an_outside_change(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = CoarseRecorder(tmp_path, model, opt)
    for i in range(3):
        try:
            with rec.step(i, batch=torch.ones(1, 2)):
                model(torch.ones(1, 2)).sum().backward()
                opt.step()
                if i == 1:
                    raise ValueError("a bad batch")
        except ValueError:
            pass
    assert RunStore(tmp_path).read_meta().get("outside_step_changes", []) == []


def test_optimizer_step_after_the_block_is_reported_with_the_likely_cause(tmp_path: Path) -> None:
    def run(path: Path) -> Path:
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        rec = CoarseRecorder(path, model, opt)
        for i in range(3):
            with rec.step(i, batch=torch.ones(1, 2)):
                model(torch.ones(1, 2)).sum().backward()
            opt.step()  # outside td.step
            opt.zero_grad()
        return path

    from torch_diverge.compare import compare_runs

    a, b = run(tmp_path / "A"), run(tmp_path / "B")
    assert RunStore(a).read_meta()["outside_step_changes"] == [1, 2]
    warning = next(w for w in compare_runs(a, b).warnings if "run A" in w)
    assert "optimizer.step() called after" in warning and "cannot be localised" in warning


# ------------------------------------------------------------------ explanations stay honest


def test_a_plain_view_modified_inplace_error_is_not_blamed_on_the_hooks() -> None:
    from torch_diverge.replay import explain_failure

    assert explain_failure("RuntimeError: a view of a leaf Variable that requires grad is being "
                           "used in an in-place operation. is a view and is being modified inplace") is None


def test_the_cli_run_command_reports_a_refusal_instead_of_losing_the_comparison(tmp_path: Path) -> None:
    script = tmp_path / "compiled_train.py"
    script.write_text(
        "import torch, torch_diverge as td\n"
        "import random, numpy as np; random.seed(0); np.random.seed(0); torch.manual_seed(0)\n"
        "m = torch.nn.Linear(2, 1); c = torch.compile(m)\n"
        "o = torch.optim.SGD(m.parameters(), lr=0.1)\n"
        "td.auto(model=c, optimizer=o)\n"
        "import os\n"
        "for i in range(2):\n"
        "    with td.step(i, batch=torch.ones(1, 2)):\n"
        "        with torch.no_grad():\n"
        "            m.weight.add_(float(os.urandom(1)[0]))\n",
        encoding="utf8",
    )
    out = tmp_path / "runs"
    res = CliRunner().invoke(app, ["run", str(script), "--steps", "2", "--out", str(out)])
    assert res.exit_code == 1, res.output  # diverged, not an error
    assert "cannot be replayed" in res.output
    assert (out / "diagnosis.json").exists() and (out / "report.html").exists()
