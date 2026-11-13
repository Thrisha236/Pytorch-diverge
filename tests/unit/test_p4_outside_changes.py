"""P4: model state that changes outside `td.step` is noticed, because a replay restores a checkpoint
taken inside the step and cannot reproduce what happened between steps."""

from __future__ import annotations

from pathlib import Path

import torch

from torch_diverge.compare import compare_runs
from torch_diverge.env import capture_env
from torch_diverge.fingerprint import HASH_VERSION
from torch_diverge.recorder.coarse import CoarseRecorder
from torch_diverge.store import RunStore, StepRecord


def _run(path: Path, between: dict[int, object] | None = None, steps: int = 4) -> Path:
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3), torch.nn.Linear(3, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = CoarseRecorder(path, model, opt)
    for i in range(steps):
        if between and i in between:
            action = between[i]
            assert callable(action)
            action(model)
        with rec.step(i, batch=torch.ones(4, 3) * (i + 1)):
            model(torch.ones(4, 3) * (i + 1)).sum().backward()
            opt.step()
            opt.zero_grad()
    rec.close()
    return path


def test_ordinary_training_reports_no_outside_changes(tmp_path: Path) -> None:
    _run(tmp_path / "A")
    meta = RunStore(tmp_path / "A").read_meta()
    assert meta.get("outside_step_changes", []) == []


def test_a_parameter_edited_between_steps_is_recorded(tmp_path: Path) -> None:
    def tweak(model: torch.nn.Module) -> None:
        with torch.no_grad():
            model[0].weight.mul_(1.01)  # e.g. a manual weight decay or an EMA swap

    _run(tmp_path / "A", between={2: tweak})
    assert RunStore(tmp_path / "A").read_meta()["outside_step_changes"] == [2]


def test_a_buffer_changed_by_a_forward_outside_the_step_is_recorded(tmp_path: Path) -> None:
    def extra_forward(model: torch.nn.Module) -> None:
        model.train()
        model(torch.randn(4, 3))  # updates BatchNorm running statistics

    _run(tmp_path / "A", between={1: extra_forward})
    assert RunStore(tmp_path / "A").read_meta()["outside_step_changes"] == [1]


def test_evaluation_and_zero_grad_between_steps_are_not_changes(tmp_path: Path) -> None:
    def evaluate(model: torch.nn.Module) -> None:
        model.eval()
        with torch.no_grad():
            model(torch.ones(4, 3))
        model.train()
        model.zero_grad()

    _run(tmp_path / "A", between={1: evaluate, 3: evaluate})
    assert RunStore(tmp_path / "A").read_meta().get("outside_step_changes", []) == []


def test_several_changes_are_listed_in_order(tmp_path: Path) -> None:
    def tweak(model: torch.nn.Module) -> None:
        with torch.no_grad():
            model[2].bias.add_(1.0)

    _run(tmp_path / "A", between={1: tweak, 3: tweak})
    assert RunStore(tmp_path / "A").read_meta()["outside_step_changes"] == [1, 3]


def test_the_comparison_warns_that_replay_may_not_reproduce_those_steps(tmp_path: Path) -> None:
    def tweak(model: torch.nn.Module) -> None:
        with torch.no_grad():
            model[0].weight.mul_(1.01)

    a = _run(tmp_path / "A", between={2: tweak})
    b = _run(tmp_path / "B")
    r = compare_runs(a, b)
    assert any("outside td.step" in w and "run A" in w and "[2]" in w for w in r.warnings)
    assert not any("run B" in w and "outside td.step" in w for w in r.warnings)


def test_a_hand_made_run_without_the_field_gives_no_warning(tmp_path: Path) -> None:
    def hand(path: Path) -> Path:
        store = RunStore(path)
        store.write_env(capture_env())
        store.write_meta({"fingerprint_version": HASH_VERSION})
        for s in range(2):
            store.append_step(StepRecord(
                step=s, loss=1.0, batch_hash="b", rng_hash="r", param_hash="p", grad_hash="g",
                optimizer_state_hash="o", wall_time=0.0,
            ))
        return path

    assert compare_runs(hand(tmp_path / "A"), hand(tmp_path / "B")).warnings == []
