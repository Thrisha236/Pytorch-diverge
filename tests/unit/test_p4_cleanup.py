"""P4: instrumentation never outlives the step, whatever happens inside it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from typer.testing import CliRunner

import torch_diverge as td
from torch_diverge.cli import app
from torch_diverge.recorder import dispatch
from torch_diverge.recorder.coarse import ENV_CKPT_EVERY, ENV_OUT, CoarseRecorder
from torch_diverge.recorder.fine import FineRecorder
from torch_diverge.replay import ReplayRecorder
from torch_diverge.store import RunStore

FIXTURES = Path(__file__).parent.parent / "fixtures"

INTERRUPTS = [ValueError("boom"), KeyboardInterrupt(), SystemExit(3), RuntimeError("x")]


def _model() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1))
    return m, torch.optim.SGD(m.parameters(), lr=0.1)


def _no_hooks(model: torch.nn.Module) -> bool:
    return not any(
        m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
        for m in model.modules()
    )


def _ops_are_not_traced() -> bool:
    seen: list[str] = []
    with dispatch.op_logging(lambda name, out: seen.append(name)):
        pass
    torch.ones(1) + 1
    return seen == []


# ------------------------------------------------------------------ the coarse recorder


@pytest.mark.parametrize("error", INTERRUPTS, ids=lambda e: type(e).__name__)
def test_a_failing_step_restores_backward_and_the_recorder_keeps_working(
    tmp_path: Path, error: BaseException
) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt)
    original = torch.Tensor.backward
    with pytest.raises(type(error)), rec.step(0, batch=torch.ones(2, 3)):
        model(torch.ones(2, 3)).sum().backward()
        raise error
    assert torch.Tensor.backward is original
    assert not rec._in_step
    assert RunStore(tmp_path).read_steps() == []  # an aborted step leaves no record
    with rec.step(1, batch=torch.ones(2, 3)):
        model(torch.ones(2, 3)).sum().backward()
    assert [r.step for r in RunStore(tmp_path).read_steps()] == [1]


def test_close_removes_the_optimizer_hook_and_is_idempotent(tmp_path: Path) -> None:
    model, opt = _model()
    before = len(opt._optimizer_step_pre_hooks)
    rec = CoarseRecorder(tmp_path, model, opt)
    rec.close()
    rec.close()
    assert len(opt._optimizer_step_pre_hooks) == before


def test_td_close_resets_the_global_recorder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_OUT, str(tmp_path / "r"))
    monkeypatch.setattr(td, "_recorder", None)
    model, opt = _model()
    before = len(opt._optimizer_step_pre_hooks)
    td.auto(model=model, optimizer=opt)
    assert td._recorder is not None
    td.close()
    td.close()
    assert td._recorder is None and len(opt._optimizer_step_pre_hooks) == before


def test_td_close_without_a_recorder_is_harmless(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(td, "_recorder", None)
    td.close()


# ------------------------------------------------------------------ the fine recorder


@pytest.mark.parametrize("error", INTERRUPTS, ids=lambda e: type(e).__name__)
def test_a_failing_traced_step_removes_every_hook_and_the_dispatch_mode(error: BaseException) -> None:
    model, opt = _model()
    pre, post = len(opt._optimizer_step_pre_hooks), len(opt._optimizer_step_post_hooks)
    rec = FineRecorder(model, opt)
    with pytest.raises(type(error)), rec.record():
        model(torch.ones(2, 3)).sum().backward()
        raise error
    assert _no_hooks(model)
    assert len(opt._optimizer_step_pre_hooks) == pre and len(opt._optimizer_step_post_hooks) == post
    assert _ops_are_not_traced()
    assert not rec._busy
    # and the recorder can be used again
    with rec.record():
        model(torch.ones(2, 3))
    assert rec.entries


def test_an_exception_inside_a_fingerprint_does_not_leave_the_recorder_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, _ = _model()
    rec = FineRecorder(model)

    def explode(t: torch.Tensor) -> Any:
        raise RuntimeError("cannot fingerprint")

    monkeypatch.setattr("torch_diverge.recorder.fine.fingerprint", explode)
    with rec.record():
        model(torch.ones(2, 3))  # tracing must not break the step
    assert not rec._busy and _no_hooks(model)
    assert all(t.unsupported for e in rec.entries for t in e.outputs)


# ------------------------------------------------------------------ the replay recorder


class Exited(BaseException):
    """Stands in for the process exit that a real replay performs."""


def _replay_recorder(tmp_path: Path, exits: list[int]) -> tuple[ReplayRecorder, torch.nn.Module]:
    model, opt = _model()
    run = tmp_path / "run"
    rec_dir = CoarseRecorder(run, model, opt)
    with rec_dir.step(0, batch=torch.ones(2, 3)):
        model(torch.ones(2, 3)).sum().backward()
        opt.step()
        opt.zero_grad()
    rec_dir.close()

    def fake_exit() -> None:
        exits.append(1)
        raise Exited

    model2, opt2 = _model()
    replayer = ReplayRecorder(run, 0, tmp_path / "log.json", model2, opt2, exit_fn=fake_exit)
    return replayer, model2


def test_a_replayed_step_writes_its_log_and_then_exits(tmp_path: Path) -> None:
    exits: list[int] = []
    replayer, model = _replay_recorder(tmp_path, exits)
    with pytest.raises(Exited), replayer.step(0, batch=torch.ones(2, 3)) as ctx:
        ctx.record_loss(1.0)  # the same API in replay mode: ignored
        model(torch.ones(2, 3)).sum().backward()
    assert exits == [1] and (tmp_path / "log.json").exists()
    assert _no_hooks(model) and _ops_are_not_traced()


@pytest.mark.parametrize("error", INTERRUPTS, ids=lambda e: type(e).__name__)
def test_a_failing_replayed_step_cleans_up_and_does_not_pretend_to_be_done(
    tmp_path: Path, error: BaseException
) -> None:
    exits: list[int] = []
    replayer, model = _replay_recorder(tmp_path, exits)
    with pytest.raises(type(error)), replayer.step(0, batch=torch.ones(2, 3)):
        model(torch.ones(2, 3)).sum().backward()
        raise error
    assert exits == [] and not (tmp_path / "log.json").exists()
    assert _no_hooks(model) and _ops_are_not_traced()


# ------------------------------------------------------------------ a real replay process


def _record(out: Path, script: Path) -> list[str]:
    import os

    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: "1"}
    cmd = [sys.executable, str(script)]
    subprocess.run(cmd, env=env, check=True, capture_output=True)
    return cmd


def test_user_cleanup_code_cannot_overwrite_files_during_a_replay(tmp_path: Path) -> None:
    """The training script's `finally` and `atexit` handlers write a marker (as a real script
    flushes logs or saves a final checkpoint). They run when the script is recorded, and must not
    run when one step is replayed: the replay process ends as soon as the step is logged."""
    marker = tmp_path / "marker.txt"
    script = FIXTURES / "cleanup_train.py"
    out = tmp_path / "A"
    cmd = [sys.executable, str(script), "--marker", str(marker)]
    import os

    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: "1"}
    subprocess.run(cmd, env=env, check=True, capture_output=True)
    assert marker.read_text() == "finally+atexit"  # the script's own cleanup ran when recording
    marker.unlink()

    res = CliRunner().invoke(app, ["replay", str(out), "--step", "1", "--script", str(script), "--",
                                   "--marker", str(marker)])
    assert res.exit_code in (0, 1), res.output
    assert (out / "replay" / "step_000001.json").exists(), res.output  # the replay ran to the end
    assert not marker.exists(), "the script's cleanup ran during a replay"
