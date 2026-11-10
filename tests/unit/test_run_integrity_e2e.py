"""P0.5 end-to-end regressions (use subprocesses): the pytest plugin and `torch-diverge run`
when the two runs are not complete recordings of the same steps (audit C-03, H-12)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from torch_diverge.cli import app

pytest_plugins = ["pytester"]

HEADER = """
import numpy as np
import pytest
import torch
import torch_diverge as td

calls = []


def _train(steps):
    np.random.seed(0)
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    td.auto(model=model, optimizer=opt)
    for step in range(steps):
        batch = torch.randn(5, 4, generator=torch.Generator().manual_seed(step))
        with td.step(step, batch=batch):
            model(batch).pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
"""


def _run(pytester: pytest.Pytester, body: str) -> pytest.RunResult:
    pytester.makepyfile(HEADER + body)
    return pytester.runpytest_subprocess("-p", "no:cacheprovider")  # torch cannot be re-imported


def test_plugin_fails_when_the_second_run_stops_early(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
@pytest.mark.reproducible()
def test_training():
    calls.append(1)
    _train(4 if len(calls) == 1 else 2)
""")
    result.assert_outcomes(failed=1)
    out = result.stdout.str()
    assert "not reproducible" in out and "different steps" in out


def test_plugin_fails_when_the_second_run_records_nothing(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
@pytest.mark.reproducible()
def test_training():
    calls.append(1)
    if len(calls) == 1:
        _train(3)
""")
    result.assert_outcomes(failed=1)
    out = result.stdout.str()
    assert "No training steps were recorded" in out and "second run" in out


def test_plugin_fails_when_the_first_run_records_nothing(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
@pytest.mark.reproducible()
def test_training():
    calls.append(1)
    if len(calls) == 2:
        _train(3)
""")
    result.assert_outcomes(failed=1)
    out = result.stdout.str()
    assert "No training steps were recorded" in out and "first run" in out


def test_plugin_still_passes_when_both_runs_are_identical(pytester: pytest.Pytester) -> None:
    result = _run(pytester, """
@pytest.mark.reproducible()
def test_training():
    _train(3)
""")
    result.assert_outcomes(passed=1)


def test_run_on_a_script_that_never_records_exits_2_cleanly(tmp_path: Path) -> None:
    script = tmp_path / "noop.py"
    script.write_text("print('training without torch-diverge')\n", encoding="utf8")
    out = tmp_path / "runs"
    first = CliRunner().invoke(app, ["run", str(script), "--out", str(out)])
    assert first.exit_code == 2, first.output
    assert "td.auto" in first.output
    assert isinstance(first.exception, SystemExit)  # a clean exit, not a traceback

    # The half-written run directories must be recognised as ours, so a second try works.
    second = CliRunner().invoke(app, ["run", str(script), "--out", str(out)])
    assert second.exit_code == 2 and "refusing" not in second.output
