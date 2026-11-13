"""The CI reproducibility gate: reports from the pytest plugin, and the difference between a genuine
divergence (exit 1) and an infrastructure error (exit 70). Real pytest subprocesses via pytester."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from torch_diverge.report import load_diagnosis

pytest_plugins = ["pytester"]

HEADER = """
import numpy as np
import pytest
import torch
import torch_diverge as td


def train(steps, seed=True, noise_step=None):
    if seed:
        np.random.seed(0)
        torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    td.auto(model=model, optimizer=opt)
    private = np.random.default_rng()
    for step in range(steps):
        batch = torch.randn(5, 4, generator=torch.Generator().manual_seed(step))
        with td.step(step, batch=batch):
            loss = model(batch).pow(2).mean()
            loss.backward()
            if noise_step == step:
                model.weight.grad += 1e-3 * torch.from_numpy(
                    private.standard_normal((1, 4)).astype(np.float32))
            opt.step()
            opt.zero_grad()
"""

PASSING = """
@pytest.mark.reproducible(steps=3)
def test_stable():
    train(3)
"""

DIVERGING = """
@pytest.mark.reproducible(steps=4)
def test_regression():
    train(4, noise_step=2)
"""

BROKEN = """
@pytest.mark.reproducible(steps=3)
def test_broken_setup():
    raise RuntimeError("the dataset could not be downloaded")
"""

NO_STEPS = """
@pytest.mark.reproducible(steps=3)
def test_forgot_td_step():
    pass
"""


def run(pytester: pytest.Pytester, body: str, *extra: str) -> tuple[pytest.RunResult, Path]:
    pytester.makepyfile(HEADER + body)
    reports = pytester.path / "td-reports"
    result = pytester.runpytest_subprocess(
        "-p", "no:cacheprovider", "--td-report-dir", str(reports), *extra
    )
    return result, reports


def summary(reports: Path) -> dict[str, dict[str, object]]:
    data = json.loads((reports / "summary.json").read_text(encoding="utf8"))
    return {t["test"].split("::")[-1]: t for t in data["tests"]}


def test_a_passing_test_writes_reports_and_exits_zero(pytester: pytest.Pytester) -> None:
    result, reports = run(pytester, PASSING)
    assert result.ret == 0
    entry = summary(reports)["test_stable"]
    assert entry["outcome"] == "reproducible"
    folder = reports / str(entry["report_dir"])
    assert (folder / "report.html").is_file()
    diagnosis = load_diagnosis(folder / "diagnosis.json")
    assert diagnosis.compare.diverged is False


def test_a_genuine_divergence_fails_with_exit_one_and_a_report(pytester: pytest.Pytester) -> None:
    result, reports = run(pytester, DIVERGING)
    assert result.ret == 1
    entry = summary(reports)["test_regression"]
    assert entry["outcome"] == "diverged" and entry["step"] == 2
    folder = reports / str(entry["report_dir"])
    diagnosis = load_diagnosis(folder / "diagnosis.json")
    assert diagnosis.compare.diverged and diagnosis.compare.step == 2
    html = (folder / "report.html").read_text(encoding="utf8")
    assert "step 2" in html.lower() or ">2<" in html
    assert diagnosis.run_a is None and diagnosis.run_b is None  # no temporary paths in the file


def test_an_exception_in_the_test_is_an_infrastructure_error_not_a_divergence(
    pytester: pytest.Pytester,
) -> None:
    result, reports = run(pytester, BROKEN)
    assert result.ret == 70
    entry = summary(reports)["test_broken_setup"]
    assert entry["outcome"] == "infrastructure_error"
    assert "dataset could not be downloaded" in str(entry["detail"])
    assert not entry.get("report_dir") and not list(reports.rglob("report.html"))


def test_a_test_that_records_no_steps_is_an_infrastructure_error(pytester: pytest.Pytester) -> None:
    result, reports = run(pytester, NO_STEPS)
    assert result.ret == 70
    assert summary(reports)["test_forgot_td_step"]["outcome"] == "infrastructure_error"


def test_a_divergence_wins_over_an_infrastructure_error(pytester: pytest.Pytester) -> None:
    result, reports = run(pytester, DIVERGING + BROKEN)
    assert result.ret == 1
    outcomes = {k: v["outcome"] for k, v in summary(reports).items()}
    assert outcomes == {"test_regression": "diverged", "test_broken_setup": "infrastructure_error"}


def test_without_a_report_dir_nothing_changes(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(HEADER + DIVERGING + BROKEN)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    assert result.ret == 1
    assert not (pytester.path / "td-reports").exists()
    pytester.makepyfile(test_only_broken=HEADER + BROKEN)
    only = pytester.runpytest_subprocess("-p", "no:cacheprovider", "test_only_broken.py")
    assert only.ret == 1  # the plugin changes the exit code only when asked to produce reports


def test_the_report_dir_can_come_from_the_environment(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TORCH_DIVERGE_REPORT_DIR", str(pytester.path / "from-env"))
    pytester.makepyfile(HEADER + PASSING)
    assert pytester.runpytest_subprocess("-p", "no:cacheprovider").ret == 0
    assert (pytester.path / "from-env" / "summary.json").is_file()


def test_reports_contain_no_weights_data_or_checkpoints(pytester: pytest.Pytester) -> None:
    _, reports = run(pytester, DIVERGING)
    files = sorted(p.suffix for p in reports.rglob("*") if p.is_file())
    assert set(files) <= {".json", ".html"}, files
    text = "".join(p.read_text(encoding="utf8") for p in reports.rglob("*") if p.is_file())
    assert str(pytester.path) not in text  # no absolute workspace paths


def test_the_github_step_summary_is_written_when_available(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = pytester.path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(target))
    run(pytester, DIVERGING + BROKEN)
    text = target.read_text(encoding="utf8")
    assert "test_regression" in text and "diverged" in text
    assert "infrastructure_error" in text or "infrastructure error" in text.lower()


def test_the_summary_says_what_it_is_and_is_not(pytester: pytest.Pytester) -> None:
    _, reports = run(pytester, PASSING)
    data = json.loads((reports / "summary.json").read_text(encoding="utf8"))
    assert data["gpu"] is False and data["torch_diverge"]
    assert data["exit_codes"] == {"divergence": 1, "infrastructure_error": 70}
