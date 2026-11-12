"""P3 end to end: `torch-diverge run` and `replay` on a script with a non-deterministic operation,
through real subprocesses, the JSON diagnosis and the HTML and terminal reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from torch_diverge.causal import CausalAnalysis
from torch_diverge.cli import app

SCRIPT = str(Path(__file__).parent.parent / "fixtures" / "entropy_train.py")
NOISY_OLD = str(Path(__file__).parent.parent / "fixtures" / "noisy_train.py")


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    out = tmp_path_factory.mktemp("entropy") / "runs"
    res = CliRunner().invoke(
        app, ["run", SCRIPT, "--steps", "3", "--out", str(out), "--", "--noise-step", "1"]
    )
    assert res.exit_code == 1, res.output
    return out, res.output


def test_run_names_the_introducer_and_separates_it_from_propagation(
    run_dir: tuple[Path, str],
) -> None:
    out, _ = run_dir
    data = json.loads((out / "diagnosis.json").read_text(encoding="utf8"))
    causal = CausalAnalysis.model_validate(data["replay"]["causal"])
    assert causal.outcome == "DIVERGENCE_FOUND" and causal.confidence == "high"
    assert causal.first_candidate is not None
    assert (causal.first_candidate.name, causal.first_candidate.module) == ("tdtest::noisy_add", "noise")
    assert causal.counts["DIVERGENCE_INTRODUCER_CANDIDATE"] == 1
    assert {p.name for p in causal.propagated} >= {"aten::relu", "aten::addmm"}
    c = data["classification"]
    assert (c["op"], c["module"]) == ("tdtest::noisy_add", "noise")
    assert c["attribution"] == "introducer_candidate" and c["attribution_confidence"] == "high"


def test_the_terminal_output_shows_the_evidence_chain(run_dir: tuple[Path, str]) -> None:
    _, text = run_dir
    assert "Last matching operation" in text
    assert "First candidate introducer" in text and "tdtest::noisy_add" in text
    assert "Propagated differences" in text


def test_the_html_report_shows_the_evidence_chain_and_no_tensor_values(
    run_dir: tuple[Path, str],
) -> None:
    out, _ = run_dir
    html = (out / "report.html").read_text(encoding="utf8")
    for needle in ("Evidence chain", "First candidate introducer", "Last matching operation",
                   "Propagated differences", "tdtest::noisy_add", "evidence, not proof"):
        assert needle in html, needle
    assert "tensor(" not in html


def test_replay_prints_the_chain_for_a_supplied_script(run_dir: tuple[Path, str]) -> None:
    out, _ = run_dir
    res = CliRunner().invoke(
        app, ["replay", str(out), "--step", "1", "--script", SCRIPT, "--", "--noise-step", "1"]
    )
    assert res.exit_code == 1, res.output
    assert "First candidate introducer" in res.output and "tdtest::noisy_add" in res.output


def test_a_difference_that_enters_outside_the_traced_ops_is_not_called_an_introducer(
    tmp_path: Path,
) -> None:
    """noisy_train.py adds a constant tensor made by NumPy: the traced add only receives it."""
    out = tmp_path / "runs"
    res = CliRunner().invoke(
        app, ["run", NOISY_OLD, "--steps", "3", "--out", str(out), "--", "--noise-step", "1"]
    )
    assert res.exit_code == 1, res.output
    data = json.loads((out / "diagnosis.json").read_text(encoding="utf8"))
    causal = CausalAnalysis.model_validate(data["replay"]["causal"])
    assert causal.first_candidate is None and causal.outcome == "INCONCLUSIVE"
    assert "outside the traced operations" in " ".join(causal.notes)
    c = data["classification"]
    assert c["attribution"] == "first_difference" and c["attribution_confidence"] is None
    assert (c["op"], c["module"]) == ("aten::add", "noise")  # still where it first shows up
    assert "Caution" in res.output
