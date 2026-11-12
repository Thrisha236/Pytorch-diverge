import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from torch_diverge.cli import app, resolve_run_dir
from torch_diverge.store import RunStore

FIXTURES = Path(__file__).parents[1] / "fixtures"
CAUSE = str(FIXTURES / "cause_train.py")
NOISY = str(FIXTURES / "noisy_train.py")


def test_resolve_run_dir(tmp_path: Path) -> None:
    (tmp_path / "A").mkdir()
    (tmp_path / "A" / "steps.jsonl").write_text("")
    assert resolve_run_dir(tmp_path) == tmp_path / "A"
    assert resolve_run_dir(tmp_path / "A") == tmp_path / "A"
    assert resolve_run_dir(tmp_path / "nope") == tmp_path / "nope"


@pytest.fixture(scope="module")
def seeding(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out = tmp_path_factory.mktemp("seeding") / "runs"
    res = CliRunner().invoke(
        app, ["run", CAUSE, "--steps", "2", "--out", str(out), "--", "--cause", "seeding"]
    )
    return out, res


def test_run_produces_summary_json_and_html(seeding) -> None:  # type: ignore[no-untyped-def]
    out, res = seeding
    assert res.exit_code == 1, res.output  # the runs diverge
    assert "SEEDING" in res.output and "verified" in res.output.lower()
    data = json.loads((out / "diagnosis.json").read_text(encoding="utf8"))
    assert data["classification"]["cause"] == "SEEDING"
    assert data["verification"]["verified"] is True
    html = (out / "report.html").read_text(encoding="utf8")
    assert "SEEDING" in html


def test_steps_option_limits_each_run(seeding) -> None:  # type: ignore[no-untyped-def]
    out, _ = seeding
    for name in ("A", "B"):
        assert len(RunStore(out / name).read_steps()) == 2  # the script itself runs 3 steps


def test_report_command_rerenders(seeding, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    out, _ = seeding
    html = tmp_path / "again.html"
    res = CliRunner().invoke(app, ["report", str(out), "--html", str(html)])
    assert res.exit_code == 0, res.output
    assert "SEEDING" in res.output and "SEEDING" in html.read_text(encoding="utf8")


@pytest.fixture(scope="module")
def noisy(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out = tmp_path_factory.mktemp("noisy") / "runs"
    res = CliRunner().invoke(
        app, ["run", NOISY, "--steps", "3", "--out", str(out), "--", "--noise-step", "1"]
    )
    return out, res


def test_run_localises_op_level_divergence(noisy) -> None:  # type: ignore[no-untyped-def]
    out, res = noisy
    assert res.exit_code == 1, res.output
    assert "step 1" in res.output and "aten::add" in res.output and "noise" in res.output
    data = json.loads((out / "diagnosis.json").read_text(encoding="utf8"))
    assert data["compare"]["step"] == 1
    assert data["classification"]["op"] == "aten::add" and data["classification"]["module"] == "noise"


def test_replay_runs_the_supplied_script_and_resolves_runs_dir(noisy) -> None:  # type: ignore[no-untyped-def]
    # The script is now supplied by the user: the command stored in a run directory is never run.
    out, _ = noisy
    res = CliRunner().invoke(
        app, ["replay", str(out), "--step", "1", "--script", NOISY, "--", "--noise-step", "1"]
    )  # parent dir of run A
    assert res.exit_code == 1, res.output
    assert "aten::add" in res.output


def test_run_identical_runs_exit_zero(tmp_path: Path) -> None:
    out = tmp_path / "runs"
    res = CliRunner().invoke(app, ["run", NOISY, "--steps", "2", "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert "identical" in res.output.lower()
    assert (out / "report.html").exists() and (out / "diagnosis.json").exists()


def test_run_rerun_replaces_old_runs(tmp_path: Path) -> None:
    out = tmp_path / "runs"
    for _ in range(2):  # a second run must not append to the first one's records
        CliRunner().invoke(app, ["run", NOISY, "--steps", "2", "--out", str(out)])
    assert len(RunStore(out / "A").read_steps()) == 2


def test_run_refuses_to_clear_foreign_directory(tmp_path: Path) -> None:
    out = tmp_path / "runs"
    (out / "A").mkdir(parents=True)
    (out / "A" / "precious.txt").write_text("keep me")
    res = CliRunner().invoke(app, ["run", NOISY, "--steps", "2", "--out", str(out)])
    assert res.exit_code == 2
    assert (out / "A" / "precious.txt").exists()
