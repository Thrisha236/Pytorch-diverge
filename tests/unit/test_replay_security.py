"""P2 security: a run directory is data. Replay never executes what the directory says to run.

A recording can come from anyone. These tests attack the replay entry points with a hostile run
directory (a stored command, a script inside it, hostile paths, tags and environment variables) and
check that nothing is executed and that the command that *is* run is built and launched safely.
"""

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
from torch_diverge.replay import (
    ReplayError,
    capture_stack,
    replay_step,
    validate_command,
    validate_env,
)
from torch_diverge.store import RunStore


def _hostile_run(tmp_path: Path) -> tuple[Path, Path]:
    """A run directory whose meta.json asks to run a command that would write `marker`."""
    marker = tmp_path / "pwned.txt"
    run = tmp_path / "run"
    RunStore(run).write_meta(
        {
            "fingerprint_version": HASH_VERSION,
            "checkpoint_format": CHECKPOINT_FORMAT,
            "command": [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"],
        }
    )
    RunStore(run).save_checkpoint(0, {"step": 0})
    return run, marker


# ------------------------------------------------------------------ the stored command


def test_a_stored_command_is_never_executed_and_is_only_shown(tmp_path: Path) -> None:
    run, marker = _hostile_run(tmp_path)
    res = CliRunner().invoke(app, ["replay", str(run), "--step", "0"])
    assert res.exit_code == 2
    assert "never executed" in res.output and "--script" in res.output
    assert "information only" in res.output and "pwned" in res.output  # shown, not run
    assert not marker.exists()


def test_the_old_yes_flag_does_not_bring_the_stored_command_back(tmp_path: Path) -> None:
    run, marker = _hostile_run(tmp_path)
    res = CliRunner().invoke(app, ["replay", str(run), "--step", "0", "--yes"])
    assert res.exit_code == 2  # no such option
    assert not marker.exists()


def test_replay_runs_only_the_script_the_user_supplies(tmp_path: Path) -> None:
    run, marker = _hostile_run(tmp_path)
    script = tmp_path / "mine.py"
    script.write_text("print('mine')\n", encoding="utf8")
    res = CliRunner().invoke(app, ["replay", str(run), "--step", "0", "--script", str(script)])
    assert not marker.exists()
    assert "Replay failed" in res.output  # no usable checkpoint: it stops, but never ran the stored one


def test_a_missing_script_is_an_error_not_a_fallback(tmp_path: Path) -> None:
    run, marker = _hostile_run(tmp_path)
    res = CliRunner().invoke(app, ["replay", str(run), "--step", "0", "--script", "nope.py"])
    assert res.exit_code == 2 and "does not exist" in res.output
    assert not marker.exists()


def test_the_python_api_has_no_way_to_use_the_stored_command(tmp_path: Path) -> None:
    run, marker = _hostile_run(tmp_path)
    with pytest.raises(TypeError):
        replay_step(run, 0)  # type: ignore[call-arg]  # the command is a required argument
    assert not marker.exists()


# ------------------------------------------------------------------ a script inside the run dir


def test_a_script_inside_the_run_directory_is_refused(tmp_path: Path) -> None:
    run, marker = _hostile_run(tmp_path)
    evil = run / "train.py"
    evil.write_text(f"open({str(marker)!r}, 'w').write('x')\n", encoding="utf8")
    with pytest.raises(ReplayError, match="inside the run directory"):
        replay_step(run, 0, [sys.executable, str(evil)])
    res = CliRunner().invoke(app, ["replay", str(run), "--step", "0", "--script", str(evil)])
    assert res.exit_code == 2 and "inside the run directory" in res.output
    assert not marker.exists()


def test_a_path_that_leads_back_into_the_run_directory_is_refused(tmp_path: Path) -> None:
    run, _ = _hostile_run(tmp_path)
    evil = run / "train.py"
    evil.write_text("pass\n", encoding="utf8")
    sneaky = run / "ckpt" / ".." / "train.py"
    with pytest.raises(ReplayError, match="inside the run directory"):
        replay_step(run, 0, [sys.executable, str(sneaky)])


# ------------------------------------------------------------------ the command and environment


@pytest.mark.parametrize(
    "bad", [[], "python train.py", None, [""], ["python", None], ["python", "a\x00b"], [3]]
)
def test_malformed_commands_are_refused(bad: Any, tmp_path: Path) -> None:
    with pytest.raises(ReplayError):
        validate_command(bad, tmp_path)


def test_shell_metacharacters_are_ordinary_arguments_and_no_shell_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    RunStore(run).save_checkpoint(0, {"step": 0})
    RunStore(run).write_meta({"fingerprint_version": HASH_VERSION, "checkpoint_format": CHECKPOINT_FORMAT})
    seen: dict[str, Any] = {}

    def fake_run(command: Any, **kwargs: Any) -> Any:
        seen["command"], seen["kwargs"] = command, kwargs
        return subprocess.CompletedProcess(command, 1, "", "stopped")

    monkeypatch.setattr(replay_module.subprocess, "run", fake_run)
    hostile = ["--out", "x; touch pwned && $(id)", "`id`", "a b", "*"]
    with pytest.raises(ReplayError, match="stopped"):
        replay_step(run, 0, [sys.executable, "train.py", *hostile])
    assert seen["command"] == [sys.executable, "train.py", *hostile]  # an argument list, verbatim
    assert not seen["kwargs"].get("shell")


@pytest.mark.parametrize(
    "key, value",
    [
        ("", "x"),
        ("A=B", "x"),
        ("A\x00B", "x"),
        ("OK", "a\x00b"),
        ("TORCH_DIVERGE_REPLAY_RUN", "/elsewhere"),
        ("TORCH_DIVERGE_REPLAY_LOG", "/etc/passwd"),
        ("TORCH_DIVERGE_TRUST_CHECKPOINTS", "1"),
        ("TORCH_DIVERGE_OUT", "/elsewhere"),
    ],
)
def test_environment_injection_is_refused(key: str, value: str) -> None:
    with pytest.raises(ReplayError):
        validate_env({key: value})


def test_ordinary_fix_variables_pass_through() -> None:
    assert validate_env({"PYTHONPATH": "/x", "TORCH_DIVERGE_FIX": "{}", "N": 3}) == {  # type: ignore[dict-item]
        "PYTHONPATH": "/x", "TORCH_DIVERGE_FIX": "{}", "N": "3"}
    assert validate_env(None) == {}


def test_trust_is_not_inherited_from_a_hostile_env_argument(tmp_path: Path) -> None:
    run = tmp_path / "run"
    RunStore(run).save_checkpoint(0, {"step": 0})
    RunStore(run).write_meta({"fingerprint_version": HASH_VERSION, "checkpoint_format": CHECKPOINT_FORMAT})
    with pytest.raises(ReplayError, match="set by torch-diverge itself"):
        replay_step(run, 0, [sys.executable, "-c", "pass"], env={"TORCH_DIVERGE_TRUST_CHECKPOINTS": "1"})


# ------------------------------------------------------------------ paths, steps, tags


@pytest.mark.parametrize("step", [-1, True, 1.5, "0"])
def test_steps_must_be_non_negative_integers(step: Any, tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(ReplayError, match="non-negative integer"):
        replay_step(run, step, [sys.executable, "-c", "pass"])


@pytest.mark.parametrize("tag", ["../escape", "a/b", "a\\b", ".probe\x00", "x y"])
def test_tags_cannot_escape_the_replay_directory(tag: str, tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(ReplayError, match="invalid tag"):
        replay_step(run, 0, [sys.executable, "-c", "pass"], tag=tag)


def test_the_run_directory_must_be_a_directory(tmp_path: Path) -> None:
    f = tmp_path / "file"
    f.write_text("x", encoding="utf8")
    with pytest.raises(ReplayError, match="not a run directory"):
        replay_step(f, 0, [sys.executable, "-c", "pass"])
    with pytest.raises(ReplayError, match="not a run directory"):
        replay_step(tmp_path / "missing", 0, [sys.executable, "-c", "pass"])


def test_stray_files_in_the_checkpoint_directory_cannot_crash_or_redirect_replay(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "run")
    store.save_checkpoint(2, {"step": 2})
    for name in ("ckpt_evil.pt", "ckpt_.pt", "ckpt_1_2.pt", "ckpt_../x.pt", "ckpt_٣.pt"):
        try:
            (store.ckpt_dir / name).write_bytes(b"junk")
        except OSError:
            pass  # not every name is creatable on every file system
    (store.ckpt_dir / "ckpt_000009.pt").mkdir()  # a directory with a checkpoint's name
    assert store.checkpoint_steps() == [2]


def test_capture_stack_validates_like_replay(tmp_path: Path) -> None:
    run, marker = _hostile_run(tmp_path)
    evil = run / "train.py"
    evil.write_text("pass\n", encoding="utf8")
    with pytest.raises(ReplayError, match="inside the run directory"):
        capture_stack(run, 0, 0, [sys.executable, str(evil)])
    assert not marker.exists()


def test_the_trust_option_is_explicit_and_there_is_no_yes_shortcut() -> None:
    text = plain_output("replay", "--help")
    assert "--trust-checkpoints" in text and "--script" in text
    assert "--yes" not in text
