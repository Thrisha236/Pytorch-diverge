"""The shipped GitHub Actions workflow is valid and safe, and the shipped examples behave as the
workflow expects (pass / exit 1 / exit 70), with reports. Real pytest subprocesses."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parent.parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "reproducibility.yml"
EXAMPLES = ROOT / "examples" / "ci"


@pytest.fixture(scope="module")
def workflow() -> dict[str, Any]:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf8"))
    assert isinstance(data, dict)
    return data


def steps(workflow: dict[str, Any], job: str) -> list[dict[str, Any]]:
    return list(workflow["jobs"][job]["steps"])


def test_the_workflow_is_valid_yaml_with_the_expected_shape(workflow: dict[str, Any]) -> None:
    assert set(workflow["jobs"]) == {"gate", "gate-self-check"}
    triggers = workflow.get(True) or workflow["on"]  # YAML 1.1 reads `on` as True
    assert "push" in triggers and "pull_request" in triggers
    for job in workflow["jobs"].values():
        assert job["runs-on"] == "ubuntu-latest"  # no GPU runner is claimed


def test_it_installs_in_a_clean_virtualenv_and_runs_only_designated_tests(
    workflow: dict[str, Any],
) -> None:
    text = json.dumps(steps(workflow, "gate"))
    assert "python -m venv .venv" in text and "pip install --quiet . pytest" in text
    assert "-m reproducible" in text and "--td-report-dir td-reports" in text


def test_reports_are_uploaded_even_when_the_gate_fails_and_nothing_else_is(
    workflow: dict[str, Any],
) -> None:
    for job in workflow["jobs"]:
        uploads = [s for s in steps(workflow, job) if "upload-artifact" in str(s.get("uses"))]
        assert len(uploads) == 1
        upload = uploads[0]
        assert upload["if"] == "always()"
        paths = [p.strip() for p in upload["with"]["path"].splitlines() if p.strip()]
        assert paths and all(p.endswith(("summary.json", "diagnosis.json", "report.html"))
                             for p in paths), paths
        forbidden = (".pt", "runs", "checkpoint", "dataset", "weights")
        assert not any(w in p for p in paths for w in forbidden)


def test_the_workflow_is_read_only_and_uses_pinned_action_versions(workflow: dict[str, Any]) -> None:
    assert workflow["permissions"] == {"contents": "read"}
    for job in workflow["jobs"]:
        for step in steps(workflow, job):
            if "uses" in step:
                assert "@v" in step["uses"], step["uses"]
    assert "secrets" not in WORKFLOW.read_text(encoding="utf8")


def test_the_self_check_requires_exit_1_for_divergence_and_70_for_infrastructure(
    workflow: dict[str, Any],
) -> None:
    text = json.dumps(steps(workflow, "gate-self-check"))
    assert '-eq 1' in text and '-eq 70' in text
    assert "regression_demo.py" in text and "infrastructure_demo.py" in text


def test_the_workflow_makes_no_gpu_claim() -> None:
    text = WORKFLOW.read_text(encoding="utf8").lower()
    assert "cuda" not in text and "gpu" in text and "does not test gpu" in text


def run_example(target: str, reports: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", target, "-q", "-p", "no:cacheprovider",
         "--td-report-dir", str(reports)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )


def test_the_passing_example_passes_and_writes_reports(tmp_path: Path) -> None:
    done = run_example("examples/ci/test_reproducibility.py", tmp_path)
    assert done.returncode == 0, done.stdout[-1500:]
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf8"))
    assert [t["outcome"] for t in summary["tests"]] == ["reproducible"] * 2
    assert len(list(tmp_path.glob("*/report.html"))) == 2
    assert len(list(tmp_path.glob("*/diagnosis.json"))) == 2


def test_the_controlled_regression_exits_one_with_a_report_at_the_injected_step(
    tmp_path: Path,
) -> None:
    done = run_example("examples/ci/regression_demo.py", tmp_path)
    assert done.returncode == 1, done.stdout[-1500:]
    (entry,) = json.loads((tmp_path / "summary.json").read_text(encoding="utf8"))["tests"]
    assert entry["outcome"] == "diverged" and entry["step"] == 2
    assert (tmp_path / entry["report_dir"] / "report.html").is_file()


def test_the_controlled_infrastructure_error_exits_70_and_is_not_a_divergence(
    tmp_path: Path,
) -> None:
    done = run_example("examples/ci/infrastructure_demo.py", tmp_path)
    assert done.returncode == 70, done.stdout[-1500:]
    (entry,) = json.loads((tmp_path / "summary.json").read_text(encoding="utf8"))["tests"]
    assert entry["outcome"] == "infrastructure_error"
    assert not list(tmp_path.rglob("report.html"))


def test_the_failing_examples_are_not_collected_by_a_normal_run() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "examples/ci", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert "regression_demo" not in done.stdout and "infrastructure_demo" not in done.stdout
    assert "test_training_is_bitwise_reproducible" in done.stdout


def test_the_sdist_ships_an_explicit_list_not_whatever_is_lying_around() -> None:
    try:
        import tomllib
    except ImportError:  # Python 3.10: pytest depends on tomli there
        import tomli as tomllib  # type: ignore[no-redef]

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))
    include = config["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    assert "/src" in include and "/README.md" in include
    assert all(not item.endswith((".docx", "*")) for item in include)
    assert "/CLAUDE.md" not in include  # agent instructions are not part of the package
