"""P5: a candidate fix is a hypothesis with a record of what was established.

verified means: the fix really ran, the cause was supported by the experiment, the divergent step
replays identically (op-level causes), AND two complete recordings with the fix agree on every
field. One matching field is not enough; PyTorch raising "no deterministic implementation" is not a
repair.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from test_run_integrity import _make_run

from torch_diverge.causes import Cause
from torch_diverge.classify import Classification, ProbeResult
from torch_diverge.compare import CompareResult
from torch_diverge.fixes import Fix, fix_for
from torch_diverge.replay import NondeterministicOpError, ReplayError, ReplayResult
from torch_diverge.report import render_html
from torch_diverge.report.terminal import print_diagnosis, verification_lines
from torch_diverge.verify import (
    Diagnosis,
    Hypothesis,
    Verification,
    verify_fix,
    verify_hypotheses,
)


def classification(cause: Cause) -> Classification:
    return Classification(
        cause=cause, evidence="why", suggested_fix="do this", fix=fix_for(cause), step=1
    )


def fake_runs(monkeypatch: pytest.MonkeyPatch, **differences: Any) -> list[Path]:
    """record_run that writes hand-made runs; A and B differ in `differences` (field=value for B)."""
    made: list[Path] = []

    def fake(command: Any, out_dir: Any, fix: Any = None, ckpt_every: int = 1, cwd: Any = None,
             timeout: Any = None, max_steps: Any = None) -> Path:
        out = Path(out_dir)
        made.append(out)
        extra = differences if out.name == "B" else {}
        return _make_run(out, [0, 1, 2], **extra)

    monkeypatch.setattr("torch_diverge.verify.record_run", fake)
    return made


def replay_returns(monkeypatch: pytest.MonkeyPatch, diverged: bool) -> list[Any]:
    calls: list[Any] = []

    def fake(*args: Any, **kwargs: Any) -> ReplayResult:
        calls.append(kwargs.get("env"))
        return ReplayResult(step=1, restore_step=1, diverged=diverged)

    monkeypatch.setattr("torch_diverge.verify.replay_step", fake)
    return calls


# ------------------------------------------------------------------ data and seeding causes


def test_a_data_fix_is_verified_only_when_every_field_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_runs(monkeypatch)
    v = verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    assert v.verified is True and v.fix_verified is True
    assert (v.cause_confirmed, v.candidate_fix_applied, v.full_run_match) == ("confirmed", True, True)
    assert v.replay_match is None  # a data cause has no op-level replay
    assert v.hypotheses[0].full_run_result == "identical"


def test_one_matching_field_with_another_still_differing_is_not_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_runs(monkeypatch, grad_hash="other")
    v = verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    assert v.verified is False and v.cause_confirmed == "confirmed"
    assert v.full_run_match is False and v.hypotheses[0].full_run_result == "diverged"
    assert "rng_hash now matches" in v.detail and "grad_hash" in v.detail
    assert "not yet reproducible" in v.detail


def test_the_field_behind_the_cause_still_differing_means_the_cause_was_not_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_runs(monkeypatch, rng_hash="other")
    v = verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    assert v.verified is False and v.cause_confirmed == "not_confirmed"
    assert "rng_hash still differs" in v.detail


def test_a_fix_that_did_not_apply_is_not_verified_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Path:
        raise RuntimeError("the candidate fix was not applied in the training process (...)")

    monkeypatch.setattr("torch_diverge.verify.record_run", refuse)
    v = verify_fix(classification(Cause.DATA_SHUFFLE), tmp_path, ["x"])
    assert v.verified is False and v.candidate_fix_applied is False
    assert "not applied" in v.detail and v.full_run_match is False


def test_a_run_that_crashes_with_the_fix_is_not_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*args: Any, **kwargs: Any) -> Path:
        raise RuntimeError("training command failed (exit 1):\nboom")

    monkeypatch.setattr("torch_diverge.verify.record_run", crash)
    v = verify_fix(classification(Cause.DATA_WORKERS), tmp_path, ["x"])
    assert v.verified is False and v.hypotheses[0].full_run_result == "raised"
    assert "failed" in v.detail


# ------------------------------------------------------------------ op-level causes


def test_a_replay_that_still_differs_stops_before_the_full_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replay_returns(monkeypatch, diverged=True)
    made = fake_runs(monkeypatch)
    v = verify_fix(classification(Cause.CUDNN_ALGO), tmp_path, ["x"])
    assert v.verified is False and v.replay_match is False and v.cause_confirmed == "not_confirmed"
    assert v.full_run_match is None and made == []
    assert any("not attempted" in n for n in v.hypotheses[0].notes)


def test_a_matching_replay_is_not_enough_without_matching_full_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replay_returns(monkeypatch, diverged=False)
    fake_runs(monkeypatch, param_hash="other")
    v = verify_fix(classification(Cause.CUDNN_ALGO), tmp_path, ["x"])
    assert v.verified is False and v.replay_match is True and v.full_run_match is False
    assert v.cause_confirmed == "confirmed"
    assert "step now replays identically" in v.detail and "param_hash" in v.detail


def test_a_matching_replay_and_matching_full_runs_is_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = replay_returns(monkeypatch, diverged=False)
    fake_runs(monkeypatch)
    v = verify_fix(classification(Cause.CUDNN_ALGO), tmp_path, ["x"])
    assert v.verified is True and v.replay_match is True and v.full_run_match is True
    assert v.candidate_fix_applied is True and v.cause_confirmed == "confirmed"
    assert calls and calls[0] is not None  # the replay got the fix's environment


def test_a_replay_where_the_fix_did_not_apply_is_not_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> ReplayResult:
        raise ReplayError("the candidate fix was not applied in the replay process")

    monkeypatch.setattr("torch_diverge.verify.replay_step", refuse)
    made = fake_runs(monkeypatch)
    v = verify_fix(classification(Cause.CUBLAS), tmp_path, ["x"])
    assert v.verified is False and v.candidate_fix_applied is False and made == []


def test_pytorch_refusing_a_nondeterministic_op_is_not_a_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise NondeterministicOpError("index_add_cuda_", "index_add_cuda_ does not have ...")

    monkeypatch.setattr("torch_diverge.verify.replay_step", boom)
    made = fake_runs(monkeypatch)
    v = verify_fix(classification(Cause.ATOMIC_ACCUM), tmp_path, ["x"])
    assert v.verified is False and v.cause_confirmed == "confirmed"
    assert v.hypotheses[0].replay_result == "raised" and made == []


def test_the_precomputed_probe_is_reused_for_the_deterministic_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = classification(Cause.UNKNOWN_OP)
    c.probe = ProbeResult(outcome="matches")
    called = replay_returns(monkeypatch, diverged=True)
    fake_runs(monkeypatch)
    v = verify_fix(c, tmp_path, ["x"])
    assert called == [] and v.replay_match is True and v.verified is True


def test_environment_causes_and_missing_fixes_are_reported_only(tmp_path: Path) -> None:
    assert verify_fix(classification(Cause.ENV), tmp_path, ["x"]).verified is None
    v = verify_fix(Classification(cause=Cause.UNKNOWN_OP, evidence="e", suggested_fix="s"), tmp_path, ["x"])
    assert v.verified is None and v.hypotheses == []


# ------------------------------------------------------------------ the record


def test_the_hypothesis_records_what_was_proposed_and_what_happened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replay_returns(monkeypatch, diverged=False)
    fake_runs(monkeypatch)
    h = verify_fix(classification(Cause.CUDNN_ALGO), tmp_path, ["x"]).hypotheses[0]
    assert h.cause == "CUDNN_ALGO" and h.explanation == "why" and h.proposed_change == "do this"
    assert h.fix is not None and h.fix.cudnn_deterministic
    assert (h.candidate_fix_applied, h.replay_result, h.full_run_result, h.fix_verified) == (
        True, "matches", "identical", True,
    )


def test_an_older_verification_record_still_loads() -> None:
    v = Verification.model_validate_json('{"verified": true, "method": "m", "detail": "d"}')
    assert v.verified is True and v.cause_confirmed == "unknown" and v.hypotheses == []
    assert v.candidate_fix_applied is None and v.full_run_match is None


def test_the_record_survives_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replay_returns(monkeypatch, diverged=False)
    fake_runs(monkeypatch)
    v = verify_fix(classification(Cause.CUDNN_ALGO), tmp_path, ["x"])
    assert Verification.model_validate_json(v.model_dump_json()) == v


def _diagnosis(v: Verification) -> Diagnosis:
    return Diagnosis(
        compare=CompareResult(diverged=True, step=1, differing_fields=["param_hash"]),
        classification=classification(Cause.CUDNN_ALGO), verification=v,
    )


def test_the_report_lists_each_thing_that_was_established(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replay_returns(monkeypatch, diverged=False)
    fake_runs(monkeypatch, param_hash="other")
    v = verify_fix(classification(Cause.CUDNN_ALGO), tmp_path, ["x"])
    lines = verification_lines(v)
    assert "cause confirmed by experiment: confirmed" in lines
    assert "candidate fix applied in the process: yes" in lines
    assert "two replays of the step agree with the fix: yes" in lines
    assert "two complete runs agree on every field with the fix: no" in lines
    console = Console(width=200)
    with console.capture() as capture:
        print_diagnosis(console, _diagnosis(v))
    assert "Fix not verified" in capture.get() and "two complete runs agree" in capture.get()
    assert "two complete runs agree on every field with the fix: no" in render_html(_diagnosis(v))


def test_a_reported_only_cause_shows_no_verification_lines() -> None:
    v = Verification(verified=None, method="n/a", detail="reported only")
    assert "complete runs" not in render_html(_diagnosis(v))


# ------------------------------------------------------------------ the hypothesis lab


def test_the_lab_tests_each_candidate_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[tuple[str, Fix | None]] = []

    def fake(command: Any, out_dir: Any, fix: Any = None, ckpt_every: int = 1, cwd: Any = None,
             timeout: Any = None, max_steps: Any = None) -> Path:
        out = Path(out_dir)
        made.append((out.parent.name, fix))
        diverge = {} if (fix and fix.seed_everything) else ({"param_hash": "x"} if out.name == "B" else {})
        return _make_run(out, [0, 1], **diverge)

    monkeypatch.setattr("torch_diverge.verify.record_run", fake)
    records = verify_hypotheses(
        tmp_path, ["x"],
        {"seed": Fix(seed_everything=True), "deterministic": Fix(deterministic_algorithms=True)},
    )
    assert [r.name for r in records] == ["seed", "deterministic"]
    assert [r.fix_verified for r in records] == [True, False]
    assert [r.full_run_result for r in records] == ["identical", "diverged"]
    assert {name for name, _ in made} == {"lab-seed", "lab-deterministic"}  # separate directories
    assert records[0].proposed_change and "seed_everything" in records[0].proposed_change


def test_one_failing_candidate_does_not_affect_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(command: Any, out_dir: Any, fix: Any = None, *args: Any, **kwargs: Any) -> Path:
        if fix and fix.cudnn_deterministic:
            raise RuntimeError("training command failed (exit 1)")
        return _make_run(Path(out_dir), [0, 1])

    monkeypatch.setattr("torch_diverge.verify.record_run", fake)
    records = verify_hypotheses(
        tmp_path, ["x"], {"bad": Fix(cudnn_deterministic=True), "good": Fix(seed_everything=True)}
    )
    assert records[0].fix_verified is False and records[0].full_run_result == "raised"
    assert records[1].fix_verified is True


def test_nothing_is_verified_before_its_own_full_run_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*args: Any, **kwargs: Any) -> Path:
        raise RuntimeError("training command failed")

    monkeypatch.setattr("torch_diverge.verify.record_run", never)
    (record,) = verify_hypotheses(tmp_path, ["x"], {"only": Fix(seed_everything=True)})
    assert record.fix_verified is False and record.full_run_match is False
    assert isinstance(record, Hypothesis) and record.replay_result == "not_run"


# ------------------------------------------------------------------ found by the independent review


def test_old_verification_runs_are_never_mixed_into_a_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for side in ("A", "B"):  # left over from an earlier diagnosis: more steps, a stamped fix
        _make_run(tmp_path / "verify" / "fix" / side, [0, 1, 2, 3, 4, 5], param_hash=f"stale{side}")
        (tmp_path / "verify" / "fix" / side / "meta.json").write_text(
            '{"fix_applied": true}', encoding="utf8"
        )

    def fake(command: Any, out_dir: Any, fix: Any = None, *args: Any, **kwargs: Any) -> Path:
        out = Path(out_dir)
        assert not out.exists(), "the directory must start empty"
        return _make_run(out, [0, 1, 2])

    monkeypatch.setattr("torch_diverge.verify.record_run", fake)
    v = verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    assert v.verified is True and v.hypotheses[0].full_run_result == "identical"


def test_a_lab_candidate_called_fix_does_not_collide_with_the_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs: list[Path] = []

    def fake(command: Any, out_dir: Any, fix: Any = None, *args: Any, **kwargs: Any) -> Path:
        dirs.append(Path(out_dir))
        return _make_run(Path(out_dir), [0, 1])

    monkeypatch.setattr("torch_diverge.verify.record_run", fake)
    verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    verify_hypotheses(tmp_path, ["x"], {"fix": Fix(seed_everything=True)})
    assert {d.parent.name for d in dirs} == {"fix", "lab-fix"}


@pytest.mark.parametrize("bad", ["../escape", "a/b", "a\\b", "", "..", "x y"])
def test_a_candidate_name_cannot_leave_the_verification_directory(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="invalid hypothesis name"):
        verify_hypotheses(tmp_path, ["x"], {bad: Fix(seed_everything=True)})
    assert not (tmp_path.parent / "escape").exists()


def test_the_settings_of_the_run_reach_the_verification_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got: list[dict[str, Any]] = []

    def fake(command: Any, out_dir: Any, fix: Any = None, ckpt_every: int = 1, cwd: Any = None,
             timeout: Any = None, max_steps: Any = None) -> Path:
        got.append({"ckpt_every": ckpt_every, "cwd": cwd, "max_steps": max_steps})
        return _make_run(Path(out_dir), [0, 1])

    monkeypatch.setattr("torch_diverge.verify.record_run", fake)
    verify_fix(
        classification(Cause.SEEDING), tmp_path / "A", ["x"], cwd=str(tmp_path), ckpt_every=5, max_steps=7
    )
    assert got and all(g == {"ckpt_every": 5, "cwd": str(tmp_path), "max_steps": 7} for g in got)


def test_diagnose_passes_ckpt_every_on_to_the_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []

    def fake_verify(c: Any, run_a: Any, command: Any, cwd: Any = None, ckpt_every: int = 1,
                    max_steps: Any = None) -> Verification:
        seen.append(ckpt_every)
        return Verification(verified=None, method="n/a", detail="x")

    monkeypatch.setattr("torch_diverge.verify.verify_fix", fake_verify)
    from torch_diverge.verify import diagnose

    a = _make_run(tmp_path / "A", [0, 1], rng_hash="a")
    b = _make_run(tmp_path / "B", [0, 1], rng_hash="b")  # an RNG difference needs no replay
    diagnose(a, b, ["x"], ckpt_every=5)
    assert seen == [5]


@pytest.mark.parametrize("error", [
    OSError("no such directory"),
    subprocess.TimeoutExpired(["x"], 5),
    FileNotFoundError("cwd"),
    ValueError("bad"),
])
def test_other_failures_of_a_verification_run_are_recorded_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Path:
        raise error

    monkeypatch.setattr("torch_diverge.verify.record_run", boom)
    v = verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    assert v.verified is False and v.hypotheses[0].full_run_result == "raised"
    assert v.detail.startswith("A run with the fix failed")


def test_the_failure_detail_keeps_the_useful_end_of_a_long_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Path:
        raise RuntimeError("training command failed (exit 1):\n" + "x" * 2000 + "\nZeroDivisionError: oops")

    monkeypatch.setattr("torch_diverge.verify.record_run", boom)
    v = verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    assert "ZeroDivisionError: oops" in v.detail and len(v.detail) < 900


def test_a_crash_in_the_second_run_only_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(command: Any, out_dir: Any, fix: Any = None, *args: Any, **kwargs: Any) -> Path:
        if Path(out_dir).name == "B":
            raise RuntimeError("training command failed (exit 1): second run")
        return _make_run(Path(out_dir), [0, 1])

    monkeypatch.setattr("torch_diverge.verify.record_run", fake)
    v = verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    assert v.verified is False and "second run" in v.detail


def test_runs_with_different_steps_are_not_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(command: Any, out_dir: Any, fix: Any = None, *args: Any, **kwargs: Any) -> Path:
        return _make_run(Path(out_dir), [0, 1, 2] if Path(out_dir).name == "A" else [0, 1])

    monkeypatch.setattr("torch_diverge.verify.record_run", fake)
    v = verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    assert v.verified is False and v.hypotheses[0].full_run_result == "step_mismatch"


def test_runs_with_no_step_in_common_cannot_confirm_the_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(command: Any, out_dir: Any, fix: Any = None, *args: Any, **kwargs: Any) -> Path:
        return _make_run(Path(out_dir), [0, 1] if Path(out_dir).name == "A" else [5, 6])

    monkeypatch.setattr("torch_diverge.verify.record_run", fake)
    v = verify_fix(classification(Cause.SEEDING), tmp_path, ["x"])
    assert v.verified is False and v.hypotheses[0].field_match is False
    assert v.hypotheses[0].full_run_result == "incomparable" and v.cause_confirmed == "not_confirmed"


def test_the_lab_can_replay_the_divergent_step_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = replay_returns(monkeypatch, diverged=False)
    fake_runs(monkeypatch)
    (record,) = verify_hypotheses(
        tmp_path, ["x"], {"det": Fix(deterministic_algorithms=True)}, step=1, replay=True
    )
    assert calls and record.replay_result == "matches" and record.fix_verified is True


def test_the_method_text_says_what_was_actually_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_runs(monkeypatch)
    c = classification(Cause.UNKNOWN_OP)
    c.probe = ProbeResult(outcome="matches")
    assert verify_fix(c, tmp_path, ["x"]).method.startswith("replay the step twice")
    only_runs = classification(Cause.SEEDING)
    assert "rerun both runs" in verify_fix(only_runs, tmp_path, ["x"]).method
    plain = verify_hypotheses(tmp_path, ["x"], {"s": Fix(seed_everything=True)})[0]
    assert plain.replay_result == "not_run"


def test_html_escapes_the_new_text() -> None:
    v = Verification(
        verified=False, method="m<b>", detail="<script>alert(1)</script>",
        cause_confirmed="confirmed", full_run_match=False,
    )
    html = render_html(_diagnosis(v))
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html


def test_a_hypothesis_that_never_ran_a_replay_does_not_claim_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_runs(monkeypatch, param_hash="other")
    (record,) = verify_hypotheses(tmp_path, ["x"], {"only": Fix(seed_everything=True)})
    assert record.replay_result == "not_run" and record.full_run_result == "diverged"
    assert "replays identically" not in record.detail
    assert "param_hash" in record.detail
    assert "removed this cause" not in record.detail
