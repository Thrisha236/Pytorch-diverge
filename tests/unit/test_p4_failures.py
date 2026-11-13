"""P4: a replay that cannot work says why, in terms the user can act on."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from cli_text import plain_output
from typer.testing import CliRunner

from torch_diverge import replay as replay_module
from torch_diverge.checkpoint import CHECKPOINT_FORMAT
from torch_diverge.cli import app
from torch_diverge.fingerprint import HASH_VERSION
from torch_diverge.replay import ReplayError, explain_failure, replay_step
from torch_diverge.store import RunStore


def _run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    store = RunStore(run)
    store.write_meta({"fingerprint_version": HASH_VERSION, "checkpoint_format": CHECKPOINT_FORMAT})
    store.save_checkpoint(0, {"step": 0})
    return run


def _fail_with(monkeypatch: pytest.MonkeyPatch, stderr: str, code: int = 1) -> None:
    monkeypatch.setattr(
        replay_module.subprocess, "run",
        lambda command, **kw: subprocess.CompletedProcess(command, code, "", stderr),
    )


# ------------------------------------------------------------------ explaining known failures


def test_the_inplace_hook_error_is_explained() -> None:
    text = explain_failure(
        "RuntimeError: Output 0 of BackwardHookFunctionBackward is a view and is being modified "
        "inplace. This view was created inside a custom Function"
    )
    assert text is not None and "in-place" in text and "BACKWARD_HOOKS" in text


def test_a_nondeterministic_op_error_is_left_to_its_own_handler() -> None:
    assert explain_failure("RuntimeError: cumsum does not have a deterministic implementation") is None


def test_an_out_of_memory_error_is_explained() -> None:
    text = explain_failure("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
    assert text is not None and "memory" in text


def test_a_missing_td_auto_is_explained() -> None:
    text = explain_failure("", reached_step=False)
    assert text is not None and "td.auto" in text and "td.step" in text


def test_an_import_error_in_the_script_is_surfaced() -> None:
    text = explain_failure("ModuleNotFoundError: No module named 'mydata'")
    assert text is not None and "mydata" in text and "import" in text


def test_an_unknown_failure_has_no_explanation_but_keeps_the_stderr() -> None:
    assert explain_failure("ZeroDivisionError: division by zero") is None


# ------------------------------------------------------------------ what the user sees


def test_a_crashing_script_shows_the_exit_code_and_the_end_of_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_with(monkeypatch, "Traceback (most recent call last):\n  ...\nZeroDivisionError: division by zero", 1)
    with pytest.raises(ReplayError) as err:
        replay_step(_run(tmp_path), 0, [sys.executable, "train.py"])
    assert "exit 1" in str(err.value) and "ZeroDivisionError" in str(err.value)


def test_a_known_failure_gets_a_hint_and_still_shows_the_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_with(monkeypatch, "RuntimeError: Output 0 of BackwardHookFunctionBackward is a view and is being modified inplace")
    with pytest.raises(ReplayError) as err:
        replay_step(_run(tmp_path), 0, [sys.executable, "train.py"])
    text = str(err.value)
    assert "in-place" in text and "BackwardHookFunctionBackward" in text


def test_a_script_that_never_reaches_the_step_explains_how_to_fix_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fail_with(monkeypatch, "", 0)
    with pytest.raises(ReplayError, match="never reached step 0.*td.auto"):
        replay_step(_run(tmp_path), 0, [sys.executable, "train.py"])


def test_a_timeout_is_reported_as_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(command: Any, **kw: Any) -> Any:
        raise subprocess.TimeoutExpired(command, kw.get("timeout") or 1)

    monkeypatch.setattr(replay_module.subprocess, "run", hang)
    with pytest.raises(ReplayError, match="timed out after 5"):
        replay_step(_run(tmp_path), 0, [sys.executable, "train.py"], timeout=5)


def test_a_missing_interpreter_or_script_command_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ReplayError, match="could not start"):
        replay_step(_run(tmp_path), 0, ["definitely-not-a-program-xyz"])


def test_the_cli_exposes_a_timeout_and_reports_failures_with_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "s.py"
    script.write_text("pass\n", encoding="utf8")
    _fail_with(monkeypatch, "boom", 3)
    res = CliRunner().invoke(app, ["replay", str(_run(tmp_path)), "--step", "0", "--script", str(script),
                                   "--timeout", "30"])
    assert res.exit_code == 2 and "Replay failed" in res.output and "exit 3" in res.output
    assert "--timeout" in plain_output("replay", "--help")


def test_no_checkpoint_before_the_step_is_a_clear_error(tmp_path: Path) -> None:
    run = tmp_path / "run"
    RunStore(run).write_meta({"fingerprint_version": HASH_VERSION, "checkpoint_format": CHECKPOINT_FORMAT})
    with pytest.raises(ReplayError, match="no checkpoint at or before step 0"):
        replay_step(run, 0, [sys.executable, "-c", "pass"])
