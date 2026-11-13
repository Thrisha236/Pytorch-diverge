"""P4 final reliability review: atomic replay output, conservative capabilities, hung and interrupted
replays, what a restored state does and does not prove, report redaction (H-07) and the
sitecustomize chain (M-02)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from test_p4_cleanup import Exited, _replay_recorder
from typer.testing import CliRunner

from torch_diverge import replay as replay_module
from torch_diverge.capabilities import check_capabilities
from torch_diverge.causes import Cause
from torch_diverge.classify import Classification
from torch_diverge.cli import app
from torch_diverge.compare import CompareResult
from torch_diverge.fixes import SITE_DIR, Fix, fix_env
from torch_diverge.recorder.coarse import ENV_CKPT_EVERY, ENV_OUT
from torch_diverge.recorder.fine import FineLog
from torch_diverge.replay import (
    ReplayError,
    _restoration_notes,
    replay_step,
    write_atomic,
)
from torch_diverge.report import render_html, save_diagnosis
from torch_diverge.report.redact import display_command, redact_text
from torch_diverge.report.terminal import print_diagnosis
from torch_diverge.store import RunStore
from torch_diverge.verify import Diagnosis, record_run

FIXTURES = Path(__file__).parent.parent / "fixtures"


def plain() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    m = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Tanh(), torch.nn.Linear(2, 1))
    return m, torch.optim.SGD(m.parameters(), lr=0.1)


def status(model: torch.nn.Module, name: str) -> str:
    caps = {c.name: c for c in check_capabilities(model, torch.optim.SGD(model.parameters(), lr=0.1))}
    return caps[name].status


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout  # noqa: PLW1510
        return str(pid) in out
    return subprocess.run(["ps", "-p", str(pid)], capture_output=True).returncode == 0  # noqa: PLW1510


# ------------------------------------------------------------------ 1. the result is complete before exit


def test_the_step_log_is_complete_and_readable_before_the_process_may_exit(tmp_path: Path) -> None:
    replayer, model = _replay_recorder(tmp_path, [])
    seen: dict[str, Any] = {}

    def check_then_exit() -> None:
        path = tmp_path / "log.json"
        seen["log"] = FineLog.model_validate_json(path.read_text(encoding="utf8"))
        seen["leftovers"] = sorted(p.name for p in tmp_path.glob("*.tmp"))
        raise Exited

    replayer._exit = check_then_exit
    with pytest.raises(Exited), replayer.step(0, batch=torch.ones(2, 3)):
        model(torch.ones(2, 3)).sum().backward()
    assert seen["log"].step == 0 and seen["log"].entries and seen["leftovers"] == []
    assert seen["log"].pre_state_hash is not None


def test_write_atomic_publishes_the_whole_file_or_nothing(tmp_path: Path) -> None:
    target = tmp_path / "out" / "log.json"
    write_atomic(target, '{"a": 1}')
    assert target.read_text(encoding="utf8") == '{"a": 1}' and list(target.parent.glob("*.tmp")) == []
    write_atomic(target, '{"a": 2}')
    assert target.read_text(encoding="utf8") == '{"a": 2}'


def test_a_failed_write_leaves_the_previous_file_and_no_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "log.json"
    write_atomic(target, "old")

    def broken_fsync(fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(replay_module.os, "fsync", broken_fsync)
    with pytest.raises(OSError, match="disk full"):
        write_atomic(target, "new and longer")
    assert target.read_text(encoding="utf8") == "old" and list(tmp_path.glob("*.tmp")) == []


def test_a_real_replay_leaves_only_complete_readable_files(tmp_path: Path) -> None:
    script = FIXTURES / "inplace_train.py"
    out = tmp_path / "A"
    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: "1"}
    subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True)
    replay_step(out, 1, [sys.executable, str(script)])
    folder = out / "replay"
    assert list(folder.glob("*.tmp")) == []
    logs = sorted(folder.glob("step_000001_run*.json"))
    assert len(logs) == 2
    for path in logs:
        assert FineLog.model_validate_json(path.read_text(encoding="utf8")).entries
    assert (folder / "step_000001.json").read_text(encoding="utf8").rstrip().endswith("}")


# ------------------------------------------------------------------ 2. conservative capabilities


def test_a_scripted_model_is_unsupported() -> None:
    model, _ = plain()
    assert status(torch.jit.script(model), "scripted_model") == "unsupported"


def test_a_traced_model_is_unsupported() -> None:
    model, _ = plain()
    traced = torch.jit.trace(model, torch.ones(1, 2))
    assert status(traced, "scripted_model") == "unsupported"


def test_a_scripted_submodule_is_found_too() -> None:
    outer = torch.nn.Sequential(torch.jit.script(torch.nn.Linear(2, 2)), torch.nn.Tanh())
    assert status(outer, "scripted_model") == "unsupported"


def test_a_compiled_forward_method_is_unsupported() -> None:
    model, _ = plain()
    model.forward = torch.compile(model.forward)  # type: ignore[method-assign]
    assert status(model, "compiled_model") == "unsupported"


def test_a_subclass_of_a_real_wrapper_with_another_name_is_unsupported() -> None:
    class MyTrainer(torch.nn.DataParallel):
        pass

    model, _ = plain()
    assert status(MyTrainer(model), "parallel_wrapper") == "unsupported"


def test_an_unknown_wrapper_is_untested_not_supported() -> None:
    class ShardedWrapper(torch.nn.Module):
        def __init__(self, module: torch.nn.Module) -> None:
            super().__init__()
            self.module = module

    class DeepSpeedEngine(torch.nn.Module):
        def __init__(self, module: torch.nn.Module) -> None:
            super().__init__()
            self.module = module

    model, _ = plain()
    for wrapper in (ShardedWrapper(model), DeepSpeedEngine(model)):
        assert status(wrapper, "parallel_wrapper") == "untested"


def test_an_ordinary_model_is_still_fully_supported() -> None:
    model, opt = plain()
    assert {c.status for c in check_capabilities(model, opt)} == {"supported"}


# ------------------------------------------------------------------ 3. hung and interrupted replays


def _recorded(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    out = tmp_path / "A"
    script = FIXTURES / "hang_train.py"
    pid, reached = tmp_path / "pid.txt", tmp_path / "reached.txt"
    base = [sys.executable, str(script), "--pidfile", str(pid), "--reached", str(reached)]
    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: "1"}
    subprocess.run(base, env=env, check=True, capture_output=True)
    return out, pid, base


def test_a_hung_replay_is_stopped_by_the_timeout_and_the_process_is_gone(tmp_path: Path) -> None:
    out, pid, base = _recorded(tmp_path)
    reached = tmp_path / "reached.txt"
    reached.unlink(missing_ok=True)
    with pytest.raises(ReplayError, match=r"timed out after 25.*raise --timeout"):
        replay_step(out, 1, base, timeout=25)
    assert reached.read_text() == "reached", "the hang must have happened at the replayed step"
    assert not pid_alive(int(pid.read_text())), "the hung process was left running"
    assert list((out / "replay").glob("step_000001_run1.json")) == []  # no partial result


def test_the_cli_timeout_reports_the_error_and_exits_with_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    RunStore(run).save_checkpoint(0, {"step": 0})
    RunStore(run).write_meta({"fingerprint_version": 3, "checkpoint_format": 2})
    script = tmp_path / "s.py"
    script.write_text("pass\n", encoding="utf8")

    def hang(command: Any, **kw: Any) -> Any:
        raise subprocess.TimeoutExpired(command, kw["timeout"])

    monkeypatch.setattr(replay_module.subprocess, "run", hang)
    res = CliRunner().invoke(app, ["replay", str(run), "--step", "0", "--script", str(script), "--timeout", "7"])
    assert res.exit_code == 2 and "timed out after 7" in res.output


def test_a_script_interrupted_during_the_replay_is_reported_as_interrupted(tmp_path: Path) -> None:
    out, pid, base = _recorded(tmp_path)
    (tmp_path / "reached.txt").unlink(missing_ok=True)
    with pytest.raises(ReplayError) as err:
        replay_step(out, 1, [*base, "--mode", "interrupt"])
    text = str(err.value)
    assert "interrupted" in text and "KeyboardInterrupt" in text and "exit" in text
    assert (tmp_path / "reached.txt").exists()
    assert not pid_alive(int(pid.read_text()))
    assert list((out / "replay").glob("step_000001_run*.json")) == []


def test_ctrl_c_in_the_parent_propagates_and_leaves_no_partial_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    RunStore(run).save_checkpoint(0, {"step": 0})
    RunStore(run).write_meta({"fingerprint_version": 3, "checkpoint_format": 2})
    stale = run / "replay" / "step_000000_run1.json"
    stale.parent.mkdir()
    stale.write_text("{}", encoding="utf8")

    def interrupted(command: Any, **kw: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(replay_module.subprocess, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        replay_step(run, 0, [sys.executable, "-c", "pass"])
    assert not stale.exists()


# ------------------------------------------------------------------ 4. what a restored state proves


def _log(pre_hash: str | None, matches: bool | None) -> FineLog:
    return FineLog(step=3, entries=[], pre_state_hash=pre_hash, pre_state_matches_record=matches)


def test_a_matching_state_is_described_as_parameters_and_buffers_only(tmp_path: Path) -> None:
    notes = _restoration_notes(RunStore(tmp_path), 2, 3, _log("h", True), _log("h", True))
    assert len(notes) == 1 and notes[0].startswith("Model parameters and buffers matched")
    assert "not compared" in notes[0] and "Optimizer" in notes[0]


def test_an_unchecked_state_is_not_called_verified(tmp_path: Path) -> None:
    notes = _restoration_notes(RunStore(tmp_path), 2, 3, _log("h", None), _log("h", None))
    assert "could not be verified" in notes[0] and "matched" not in notes[0]


def test_a_mismatch_adds_no_reassuring_note(tmp_path: Path) -> None:
    assert _restoration_notes(RunStore(tmp_path), 2, 3, _log("h", False), _log("h", False)) == []


def test_changes_between_the_checkpoint_and_the_step_are_called_out(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.write_meta({"outside_step_changes": [1, 3, 5]})
    notes = _restoration_notes(store, 2, 4, _log("h", True), _log("h", True))
    assert any("[3]" in n and "outside td.step" in n for n in notes)
    assert not any("[1]" in n or "[5]" in n for n in notes)


def test_the_replay_command_prints_what_was_and_was_not_checked(tmp_path: Path) -> None:
    out = tmp_path / "A"
    script = FIXTURES / "inplace_train.py"
    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: "1"}
    subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True)
    res = CliRunner().invoke(app, ["replay", str(out), "--step", "1", "--script", str(script)])
    assert "Model parameters and buffers matched the recording" in res.output
    assert "not compared" in res.output


# ------------------------------------------------------------------ 5. H-07: reports


COMMAND = [
    sys.executable, str(Path.home() / "projects" / "train.py"), "--data", "/secret/dataset", "--api-key=abc123",
]


def _diagnosis() -> Diagnosis:
    home = str(Path.home())
    return Diagnosis(
        compare=CompareResult(diverged=True, step=2, differing_fields=["param_hash"], needs_replay=True),
        classification=Classification(
            cause=Cause.UNKNOWN_OP, evidence="e", suggested_fix="f", step=2,
            stack=[f"{home}\\projects\\train.py:40 in forward", f"{home}/lib/model.py:8 in step"],
        ),
        note=f"see {home}/runs/A",
        command=COMMAND,
    )


def test_the_html_report_hides_arguments_and_the_home_directory() -> None:
    html = render_html(_diagnosis())
    assert "secret/dataset" not in html and "abc123" not in html
    assert "(+3 arguments hidden)" in html and "train.py" in html
    assert str(Path.home()) not in html and str(Path.home()).replace("\\", "/") not in html
    assert "~" in html


def test_redaction_can_be_turned_off_per_call_and_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "abc123" in render_html(_diagnosis(), redact=False)
    monkeypatch.setenv("TORCH_DIVERGE_NO_REDACT", "1")
    assert "abc123" in render_html(_diagnosis())


def test_the_terminal_output_redacts_stack_frames(capsys: pytest.CaptureFixture[str]) -> None:
    from rich.console import Console

    console = Console(width=200, force_terminal=False)
    with console.capture() as capture:
        print_diagnosis(console, _diagnosis())
    text = capture.get()
    assert str(Path.home()) not in text and "train.py:40 in forward" in text


def test_the_json_record_is_not_redacted_and_the_docs_say_so(tmp_path: Path) -> None:
    path = save_diagnosis(_diagnosis(), tmp_path / "diagnosis.json")
    assert "abc123" in path.read_text(encoding="utf8")
    doc = (Path(__file__).parent.parent.parent / "docs" / "security.md").read_text(encoding="utf8")
    assert "diagnosis.json" in doc and "not redacted" in doc.lower()


def test_display_command_and_redact_text_edge_cases() -> None:
    assert display_command([]) == ""
    assert display_command(["python"]) == "python"
    assert display_command(["python", "-c", "print(1)"]) == "python (+2 arguments hidden)"
    assert display_command(["python", "a.py"]) == "python a.py"
    assert display_command(["python", "a.py", "--x"]) == "python a.py (+1 argument hidden)"
    assert redact_text("no paths here") == "no paths here"


# ------------------------------------------------------------------ 5. M-02: sitecustomize


def test_an_existing_sitecustomize_still_runs_when_the_fix_is_applied(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    marker = tmp_path / "ran.txt"
    (other / "sitecustomize.py").write_text(
        f"open({str(marker)!r}, 'w').write('the user hook ran')\n", encoding="utf8"
    )
    env = {**os.environ, **fix_env(Fix(), {"PYTHONPATH": str(other)})}
    proc = subprocess.run([sys.executable, "-c", "pass"], env=env, capture_output=True, text=True)  # noqa: PLW1510
    assert proc.returncode == 0, proc.stderr
    assert marker.read_text() == "the user hook ran"
    assert str(SITE_DIR) in env["PYTHONPATH"] and str(other) in env["PYTHONPATH"]


def test_a_failing_user_sitecustomize_is_reported_not_fatal(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "sitecustomize.py").write_text("raise RuntimeError('boom')\n", encoding="utf8")
    env = {**os.environ, **fix_env(Fix(), {"PYTHONPATH": str(other)})}
    proc = subprocess.run([sys.executable, "-c", "print('alive')"], env=env, capture_output=True, text=True)  # noqa: PLW1510
    assert proc.returncode == 0 and "alive" in proc.stdout and "boom" in proc.stderr


def test_a_fix_that_did_not_apply_is_detected_in_a_replay(tmp_path: Path) -> None:
    out = tmp_path / "A"
    script = FIXTURES / "inplace_train.py"
    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: "1"}
    subprocess.run([sys.executable, str(script)], env=env, check=True, capture_output=True)
    good = replay_step(out, 1, [sys.executable, str(script)], env=fix_env(Fix()), tag=".fixed")
    assert not good.diverged
    broken = {**fix_env(Fix()), "PYTHONPATH": ""}  # the startup hook can no longer run
    with pytest.raises(ReplayError, match="fix was not applied"):
        replay_step(out, 1, [sys.executable, str(script)], env=broken, tag=".fixed")


def test_a_fix_that_did_not_apply_is_detected_in_a_recorded_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = FIXTURES / "inplace_train.py"
    record_run([sys.executable, str(script)], tmp_path / "ok", Fix())  # applies: no error
    assert RunStore(tmp_path / "ok").read_meta()["fix_applied"] is True
    monkeypatch.setattr("torch_diverge.verify.fix_env", lambda fix, base=None: {"TORCH_DIVERGE_FIX": fix.model_dump_json()})
    with pytest.raises(RuntimeError, match="fix was not applied"):
        record_run([sys.executable, str(script)], tmp_path / "bad", Fix())


def _leaky_diagnosis() -> Diagnosis:
    """Free-text fields that can carry a path (a child's error line, evidence, warnings)."""
    from torch_diverge.verify import Verification

    home = str(Path.home())
    leak = rf"File {home}\secret_project\data.py, line 3"
    base = _diagnosis()
    return base.model_copy(update={
        "classification": base.classification.model_copy(  # type: ignore[union-attr]
            update={"evidence": leak, "suggested_fix": leak}
        ),
        "verification": Verification(verified=False, method=leak, detail=leak),
        "compare": base.compare.model_copy(update={"warnings": [leak]}),
    })


def test_free_text_fields_are_redacted_in_the_html_report() -> None:
    html = render_html(_leaky_diagnosis())
    assert "secret_project" in html  # the file name stays, the home directory goes
    assert str(Path.home()) not in html and str(Path.home()).replace("\\", "/") not in html


def test_free_text_fields_are_redacted_in_the_terminal_output() -> None:
    from rich.console import Console

    console = Console(width=300, force_terminal=False)
    with console.capture() as capture:
        print_diagnosis(console, _leaky_diagnosis())
    text = capture.get()
    assert "secret_project" in text and str(Path.home()) not in text
