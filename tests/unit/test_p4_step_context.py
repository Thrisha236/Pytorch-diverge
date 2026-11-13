"""P4: explicit loss recording through the step context, and the guarantees around `td.step`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import torch

import torch_diverge as td
from torch_diverge.recorder.coarse import ENV_OUT, CoarseRecorder
from torch_diverge.store import RunStore


def _model() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 1)
    return m, torch.optim.SGD(m.parameters(), lr=0.1)


def _train(rec: CoarseRecorder, model: torch.nn.Module, opt: torch.optim.Optimizer, steps: int = 2,
           record: Any = None) -> None:
    for i in range(steps):
        batch = torch.ones(4, 3) * (i + 1)
        with rec.step(i, batch=batch) as ctx:
            loss = model(batch).pow(2).mean()
            if record is not None:
                record(ctx, loss)
            loss.backward()
            opt.step()
            opt.zero_grad()


# ------------------------------------------------------------------ record_loss


def test_a_recorded_loss_is_stored_exactly(tmp_path: Path) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt)
    seen: list[float] = []

    def record(ctx: td.StepContext, loss: torch.Tensor) -> None:
        seen.append(float(loss.detach()))
        ctx.record_loss(loss)

    _train(rec, model, opt, record=record)
    assert [r.loss for r in RunStore(tmp_path).read_steps()] == seen


def test_the_explicit_loss_wins_over_the_backward_heuristic(tmp_path: Path) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt)

    def record(ctx: td.StepContext, loss: torch.Tensor) -> None:
        ctx.record_loss(123.5)  # not what backward() will run on

    _train(rec, model, opt, steps=1, record=record)
    assert RunStore(tmp_path).read_steps()[0].loss == 123.5


def test_plain_numbers_are_accepted_and_the_last_call_wins(tmp_path: Path) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt)

    def record(ctx: td.StepContext, loss: torch.Tensor) -> None:
        ctx.record_loss(1)
        ctx.record_loss(2.5)

    _train(rec, model, opt, steps=1, record=record)
    assert RunStore(tmp_path).read_steps()[0].loss == 2.5


@pytest.mark.parametrize("bad", [torch.ones(2), "0.5", None, [0.5], torch.ones(2, 2)])
def test_a_loss_that_is_not_a_single_number_is_refused_clearly(tmp_path: Path, bad: Any) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt)
    with pytest.raises(ValueError, match="single number"), rec.step(0) as ctx:
        ctx.record_loss(bad)


def test_nan_and_inf_losses_are_kept_not_dropped(tmp_path: Path) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt)
    for i, value in enumerate((float("nan"), float("inf"))):
        with rec.step(i) as ctx:
            ctx.record_loss(value)
    losses = [r.loss for r in RunStore(tmp_path).read_steps()]
    assert losses[0] != losses[0] and losses[1] == float("inf")


def test_with_a_grad_scaler_the_recorded_loss_is_the_one_the_caller_passes(tmp_path: Path) -> None:
    model, opt = _model()
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    rec = CoarseRecorder(tmp_path, model, opt, capture_loss="explicit")
    with rec.step(0, batch=torch.ones(1, 3)) as ctx:
        loss = model(torch.ones(1, 3)).sum()
        ctx.record_loss(loss)  # unscaled
        scaler.scale(loss)
    assert RunStore(tmp_path).read_steps()[0].loss == pytest.approx(float(loss.detach()))


# ------------------------------------------------------------------ explicit mode


def test_explicit_mode_does_not_patch_tensor_backward(tmp_path: Path) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt, capture_loss="explicit")
    original = torch.Tensor.backward
    inside: list[Any] = []

    with rec.step(0, batch=torch.ones(1, 3)) as ctx:
        inside.append(torch.Tensor.backward)
        loss = model(torch.ones(1, 3)).sum()
        loss.backward()
        ctx.record_loss(loss)
    assert inside[0] is original and torch.Tensor.backward is original
    assert RunStore(tmp_path).read_steps()[0].loss == pytest.approx(float(loss.detach()))


def test_explicit_mode_without_a_recorded_loss_stores_none(tmp_path: Path) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt, capture_loss="explicit")
    _train(rec, model, opt, steps=1)
    assert RunStore(tmp_path).read_steps()[0].loss is None


def test_an_unknown_capture_mode_is_refused(tmp_path: Path) -> None:
    model, opt = _model()
    with pytest.raises(ValueError, match="capture_loss"):
        CoarseRecorder(tmp_path, model, opt, capture_loss="sometimes")  # type: ignore[arg-type]


def test_auto_passes_the_capture_mode_through(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_OUT, str(tmp_path / "r"))
    monkeypatch.setattr(td, "_recorder", None)
    model, opt = _model()
    td.auto(model=model, optimizer=opt, capture_loss="explicit")
    assert isinstance(td._recorder, CoarseRecorder) and td._recorder.capture_loss == "explicit"
    td.close()


# ------------------------------------------------------------------ the public step API


def test_td_step_yields_a_context_that_is_a_noop_when_nothing_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_OUT, raising=False)
    monkeypatch.setattr(td, "_recorder", None)

    class NoDetach:
        def detach(self) -> None:
            raise AssertionError("a disabled context must not touch the loss")

    with td.step(0, batch=torch.ones(1)) as ctx:
        assert isinstance(ctx, td.StepContext)
        ctx.record_loss(NoDetach())  # type: ignore[arg-type]  # no recorder: ignored, no GPU sync
        ctx.record_loss("not even a number")  # type: ignore[arg-type]


def test_the_old_form_without_as_still_works(tmp_path: Path) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt)
    with rec.step(0, batch=torch.ones(1, 3)):
        model(torch.ones(1, 3)).sum().backward()
    assert RunStore(tmp_path).read_steps()[0].loss is not None  # still found by the heuristic


def test_td_step_with_a_recorder_returns_the_recording_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_OUT, str(tmp_path / "r"))
    monkeypatch.setattr(td, "_recorder", None)
    model, opt = _model()
    td.auto(model=model, optimizer=opt)
    with td.step(0, batch=torch.ones(1, 3)) as ctx:
        ctx.record_loss(7.0)
    td.close()
    assert RunStore(tmp_path / "r").read_steps()[0].loss == 7.0


def test_nested_steps_are_refused_and_leave_nothing_behind(tmp_path: Path) -> None:
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt)
    original = torch.Tensor.backward
    with pytest.raises(RuntimeError, match="not re-entrant"), rec.step(0), rec.step(1):
        pass
    assert torch.Tensor.backward is original
    with rec.step(2):  # the recorder is usable again
        pass
    assert [r.step for r in RunStore(tmp_path).read_steps()] == [2]


def test_the_environment_is_untouched(tmp_path: Path) -> None:
    before = dict(os.environ)
    model, opt = _model()
    rec = CoarseRecorder(tmp_path, model, opt)
    _train(rec, model, opt)
    assert dict(os.environ) == before
