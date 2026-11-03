from pathlib import Path

import toy
from typer.testing import CliRunner

from torch_diverge.classify import Cause
from torch_diverge.cli import app
from torch_diverge.compare import compare_runs, first_divergence
from torch_diverge.store import RunStore, StepRecord


def _rec(step: int, **kw: str) -> StepRecord:
    base = {"batch_hash": "b", "rng_hash": "r", "param_hash": "p", "grad_hash": "g"}
    base.update(kw)
    return StepRecord(step=step, loss=1.0, optimizer_state_hash="o", wall_time=0.0, **base)


def test_first_divergence_none_for_identical() -> None:
    a = [_rec(0), _rec(1)]
    assert first_divergence(a, list(a)) is None


def test_first_divergence_reports_step_and_fields() -> None:
    a = [_rec(0), _rec(1), _rec(2)]
    b = [_rec(0), _rec(1, param_hash="x", grad_hash="y"), _rec(2, param_hash="z")]
    assert first_divergence(a, b) == (1, ["param_hash", "grad_hash"])


def test_first_divergence_aligns_by_step_number() -> None:
    a = [_rec(0), _rec(2), _rec(3, param_hash="x")]
    b = [_rec(2), _rec(3), _rec(4)]
    assert first_divergence(a, b) == (3, ["param_hash"])


def test_identical_runs(tmp_path: Path) -> None:
    toy.run(tmp_path / "A")
    toy.run(tmp_path / "B")
    r = compare_runs(tmp_path / "A", tmp_path / "B")
    assert not r.diverged and r.step is None and r.cause is None and not r.needs_replay
    assert r.steps_compared == 6


def test_data_fault_from_step_zero(tmp_path: Path) -> None:
    toy.run(tmp_path / "A", data_seed=1)
    toy.run(tmp_path / "B", data_seed=2)
    r = compare_runs(tmp_path / "A", tmp_path / "B")
    assert (r.diverged, r.step, r.cause, r.needs_replay) == (True, 0, Cause.DATA, False)
    assert "batch_hash" in r.differing_fields


def test_data_fault_mid_run(tmp_path: Path) -> None:
    toy.run(tmp_path / "A")
    toy.run(tmp_path / "B", data_flip_step=3)
    r = compare_runs(tmp_path / "A", tmp_path / "B")
    assert (r.step, r.cause) == (3, Cause.DATA)


def test_seeding_fault(tmp_path: Path) -> None:
    toy.run(tmp_path / "A", seed=0)
    toy.run(tmp_path / "B", seed=1)
    r = compare_runs(tmp_path / "A", tmp_path / "B")
    assert (r.step, r.cause, r.needs_replay) == (0, Cause.SEEDING, False)
    assert "rng_hash" in r.differing_fields


def test_in_step_noise_needs_replay(tmp_path: Path) -> None:
    toy.run(tmp_path / "A", noise_step=4, noise_seed=1)
    toy.run(tmp_path / "B", noise_step=4, noise_seed=2)
    r = compare_runs(tmp_path / "A", tmp_path / "B")
    assert (r.diverged, r.step, r.cause, r.needs_replay) == (True, 4, None, True)
    assert "batch_hash" not in r.differing_fields and "rng_hash" not in r.differing_fields


def test_env_difference_wins(tmp_path: Path) -> None:
    toy.run(tmp_path / "A", data_seed=1)
    toy.run(tmp_path / "B", data_seed=2)
    sb = RunStore(tmp_path / "B")
    sb.write_env(sb.read_env().model_copy(update={"torch": "0.0.0"}))
    r = compare_runs(tmp_path / "A", tmp_path / "B")
    assert r.cause == Cause.ENV and not r.needs_replay
    assert "torch" in r.env_diff


def test_env_difference_without_divergence_is_only_reported(tmp_path: Path) -> None:
    toy.run(tmp_path / "A")
    toy.run(tmp_path / "B")
    sb = RunStore(tmp_path / "B")
    sb.write_env(sb.read_env().model_copy(update={"torch": "0.0.0"}))
    r = compare_runs(tmp_path / "A", tmp_path / "B")
    assert not r.diverged and "torch" in r.env_diff


def test_length_mismatch(tmp_path: Path) -> None:
    toy.run(tmp_path / "A", steps=6)
    toy.run(tmp_path / "B", steps=4)
    r = compare_runs(tmp_path / "A", tmp_path / "B")
    assert not r.diverged and r.steps_compared == 4 and r.length_mismatch == (6, 4)


def test_cli_compare(tmp_path: Path) -> None:
    toy.run(tmp_path / "A", seed=0)
    toy.run(tmp_path / "B", seed=1)
    res = CliRunner().invoke(app, ["compare", str(tmp_path / "A"), str(tmp_path / "B")])
    assert res.exit_code == 1
    assert "step 0" in res.output and "SEEDING" in res.output


def test_cli_compare_identical_exit_zero(tmp_path: Path) -> None:
    toy.run(tmp_path / "A")
    toy.run(tmp_path / "B")
    res = CliRunner().invoke(app, ["compare", str(tmp_path / "A"), str(tmp_path / "B")])
    assert res.exit_code == 0
    assert "identical" in res.output.lower()
