"""P4: capability checks before replay, and clear failures for what cannot be replayed."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from typer.testing import CliRunner

from torch_diverge import replay as replay_module
from torch_diverge.capabilities import Capability, check_capabilities, unsupported
from torch_diverge.checkpoint import CHECKPOINT_FORMAT
from torch_diverge.cli import app
from torch_diverge.fingerprint import HASH_VERSION
from torch_diverge.recorder.coarse import ENV_CKPT_EVERY, ENV_OUT, CoarseRecorder
from torch_diverge.replay import ReplayError, replay_step
from torch_diverge.store import RunStore

FIXTURES = Path(__file__).parent.parent / "fixtures"


def plain() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    m = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Tanh(), torch.nn.Linear(2, 1))
    return m, torch.optim.SGD(m.parameters(), lr=0.1)


def by_name(caps: list[Capability]) -> dict[str, Capability]:
    return {c.name: c for c in caps}


# ------------------------------------------------------------------ the checks themselves


def test_an_ordinary_model_is_supported_and_names_what_it_checked() -> None:
    model, opt = plain()
    caps = by_name(check_capabilities(model, opt))
    assert {"operation_tracing", "inplace_activations", "compiled_model", "parallel_wrapper",
            "device", "parameters"} <= set(caps)
    assert all(c.status == "supported" for c in caps.values()), caps
    assert unsupported(list(caps.values())) == []


def test_inplace_activations_are_limited_not_refused() -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.ReLU(inplace=True))
    c = by_name(check_capabilities(model, torch.optim.SGD(model.parameters(), lr=0.1)))
    assert c["inplace_activations"].status == "limited"
    assert "module-level backward" in c["inplace_activations"].detail


def test_a_compiled_model_is_unsupported() -> None:
    model, opt = plain()
    compiled = torch.compile(model)
    c = by_name(check_capabilities(compiled, opt))
    assert c["compiled_model"].status == "unsupported" and "torch.compile" in c["compiled_model"].detail


def test_parallel_wrappers_are_unsupported() -> None:
    class DistributedDataParallel(torch.nn.Module):  # same class name as the real wrapper
        def __init__(self, module: torch.nn.Module) -> None:
            super().__init__()
            self.module = module

    model, opt = plain()
    c = by_name(check_capabilities(DistributedDataParallel(model), opt))
    assert c["parallel_wrapper"].status == "unsupported"
    dp = torch.nn.DataParallel(model)
    assert by_name(check_capabilities(dp, opt))["parallel_wrapper"].status == "unsupported"


def test_meta_parameters_are_unsupported_and_sparse_ones_limited() -> None:
    with torch.device("meta"):
        meta_model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
    assert by_name(check_capabilities(meta_model, opt))["parameters"].status == "unsupported"
    sparse = torch.nn.Module()
    sparse.p = torch.nn.Parameter(torch.sparse_coo_tensor(torch.tensor([[0]]), torch.ones(1), (2,)))
    assert by_name(check_capabilities(sparse, opt))["parameters"].status == "limited"


def test_devices_other_than_the_cpu_are_untested(monkeypatch: pytest.MonkeyPatch) -> None:
    model, opt = plain()
    monkeypatch.setattr("torch_diverge.capabilities._device_types", lambda m: {"cuda"})
    c = by_name(check_capabilities(model, opt))["device"]
    assert c.status == "untested" and "no GPU" in c.detail
    monkeypatch.setattr("torch_diverge.capabilities._device_types", lambda m: {"xla"})
    assert by_name(check_capabilities(model, opt))["device"].status == "unsupported"


def test_tracing_unavailable_is_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    model, opt = plain()
    monkeypatch.setattr("torch_diverge.recorder.dispatch.available", lambda: False)
    assert by_name(check_capabilities(model, opt))["operation_tracing"].status == "limited"


# ------------------------------------------------------------------ recorded with the run


def test_the_recorder_stores_the_capabilities_in_the_run(tmp_path: Path) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.ReLU(inplace=True))
    CoarseRecorder(tmp_path, model, torch.optim.SGD(model.parameters(), lr=0.1))
    stored = RunStore(tmp_path).read_meta()["capabilities"]
    assert {c["name"]: c["status"] for c in stored}["inplace_activations"] == "limited"


# ------------------------------------------------------------------ before replay


def _run_with_capabilities(tmp_path: Path, caps: list[dict[str, str]]) -> Path:
    run = tmp_path / "run"
    store = RunStore(run)
    store.write_meta({"fingerprint_version": HASH_VERSION, "checkpoint_format": CHECKPOINT_FORMAT,
                      "capabilities": caps})
    store.save_checkpoint(0, {"step": 0})
    return run


def test_replay_refuses_an_unsupported_configuration_before_starting_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_with_capabilities(tmp_path, [
        {"name": "compiled_model", "status": "unsupported", "detail": "torch.compile is not supported"},
    ])
    started: list[Any] = []
    monkeypatch.setattr(replay_module.subprocess, "run", lambda *a, **k: started.append(1))
    with pytest.raises(ReplayError, match="cannot be replayed.*compiled_model.*torch.compile"):
        replay_step(run, 0, [sys.executable, "-c", "pass"])
    assert started == []


def test_the_cli_reports_the_refusal_and_exits_with_an_error(tmp_path: Path) -> None:
    run = _run_with_capabilities(tmp_path, [
        {"name": "parallel_wrapper", "status": "unsupported", "detail": "DistributedDataParallel"},
    ])
    script = tmp_path / "s.py"
    script.write_text("pass\n", encoding="utf8")
    res = CliRunner().invoke(app, ["replay", str(run), "--step", "0", "--script", str(script)])
    assert res.exit_code == 2 and "cannot be replayed" in res.output and "parallel_wrapper" in res.output


def test_limited_and_untested_capabilities_do_not_block_and_are_carried_into_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_with_capabilities(tmp_path, [
        {"name": "inplace_activations", "status": "limited", "detail": "module-level backward off"},
        {"name": "device", "status": "untested", "detail": "no GPU run"},
    ])

    def fake(command: Any, **kwargs: Any) -> Any:
        return subprocess.CompletedProcess(command, 1, "", "stopped")

    monkeypatch.setattr(replay_module.subprocess, "run", fake)
    with pytest.raises(ReplayError, match="stopped"):  # it got as far as running the script
        replay_step(run, 0, [sys.executable, "-c", "pass"])


def test_an_old_run_without_capabilities_is_not_blocked(tmp_path: Path) -> None:
    run = tmp_path / "run"
    RunStore(run).write_meta({"fingerprint_version": HASH_VERSION, "checkpoint_format": CHECKPOINT_FORMAT})
    RunStore(run).save_checkpoint(0, {"step": 0})
    with pytest.raises(ReplayError) as err:
        replay_step(run, 0, [sys.executable, "-c", "pass"])
    assert "cannot be replayed" not in str(err.value)


# ------------------------------------------------------------------ a real run


def test_a_replay_of_an_inplace_model_reports_the_limit(tmp_path: Path) -> None:
    out = tmp_path / "A"
    script = FIXTURES / "inplace_train.py"
    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: "1"}
    subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True)
    result = replay_step(out, 1, [sys.executable, str(script)])
    assert not result.diverged
    assert any("in-place" in n for n in result.capability_notes)
    res = CliRunner().invoke(app, ["replay", str(out), "--step", "1", "--script", str(script)])
    assert res.exit_code == 0 and "in-place" in res.output
