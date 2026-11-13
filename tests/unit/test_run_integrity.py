"""P0.5 regression tests: runs that cannot be compared must not look identical (audit C-03),
a missing recording is a clear error (H-12), reading must not create directories (M-07), and
verification wording must say what was actually checked (C-02, wording only).
"""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from torch_diverge.causes import Cause
from torch_diverge.classify import Classification
from torch_diverge.cli import app
from torch_diverge.compare import CompareResult, compare_runs, exit_code
from torch_diverge.env import capture_env
from torch_diverge.fixes import Fix, fix_for
from torch_diverge.replay import NondeterministicOpError, ReplayResult
from torch_diverge.report import headline, render_html
from torch_diverge.store import MissingRecordingError, RunStore, StepRecord
from torch_diverge.verify import Diagnosis, diagnose, verify_fix


def _rec(step: int, **kw: str) -> StepRecord:
    base = {"batch_hash": "b", "rng_hash": "r", "param_hash": "p", "grad_hash": "g"}
    base.update(kw)
    return StepRecord(step=step, loss=1.0, optimizer_state_hash="o", wall_time=0.0, **base)


def _make_run(path: Path, steps: list[int], env: bool = True, **kw: str) -> Path:
    store = RunStore(path)
    if env:
        store.write_env(capture_env())
    for s in steps:
        store.append_step(_rec(s, **kw))
    return path


# ---------------------------------------------------------------- RunStore (M-07, H-12)


def test_constructing_a_runstore_creates_nothing(tmp_path: Path) -> None:
    RunStore(tmp_path / "nope")
    assert not (tmp_path / "nope").exists()


def test_writing_creates_the_directories(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "deep" / "run")
    store.append_step(_rec(0))
    store.write_env(capture_env())
    store.write_meta({"a": 1})
    store.save_checkpoint(0, {"step": 0})
    assert store.read_steps() == [_rec(0)]
    assert store.checkpoint_steps() == [0]
    assert store.read_meta() == {"a": 1}


def test_reading_a_missing_run_is_empty_and_creates_nothing(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "ghost")
    assert store.read_steps() == [] and store.checkpoint_steps() == []
    assert store.read_loaders() == []
    assert not (tmp_path / "ghost").exists()


def test_missing_env_is_a_specific_error_that_mentions_td_auto(tmp_path: Path) -> None:
    with pytest.raises(MissingRecordingError, match=r"td\.auto") as exc:
        RunStore(tmp_path / "ghost").read_env()
    assert isinstance(exc.value, FileNotFoundError)  # old `except FileNotFoundError` still works


# ---------------------------------------------------------------- status (C-03)


def test_status_is_derived_when_not_given() -> None:
    assert CompareResult(diverged=True).status == "diverged"
    assert CompareResult(diverged=False).status == "identical"
    assert CompareResult(diverged=False, status="incomparable").status == "incomparable"


def test_old_json_without_status_still_loads() -> None:
    old = '{"diverged": true, "step": 3, "differing_fields": ["param_hash"], "steps_compared": 4}'
    r = CompareResult.model_validate_json(old)
    assert r.status == "diverged" and r.step == 3
    assert CompareResult.model_validate_json(r.model_dump_json()) == r


def test_identical_runs(tmp_path: Path) -> None:
    a, b = _make_run(tmp_path / "A", [0, 1, 2]), _make_run(tmp_path / "B", [0, 1, 2])
    r = compare_runs(a, b)
    assert (r.status, r.diverged, r.steps_compared) == ("identical", False, 3)
    assert exit_code(r) == 0


def test_zero_overlap_is_incomparable_not_identical(tmp_path: Path) -> None:
    a, b = _make_run(tmp_path / "A", [0, 1, 2]), _make_run(tmp_path / "B", [5, 6])
    r = compare_runs(a, b)
    assert (r.status, r.diverged, r.steps_compared) == ("incomparable", False, 0)
    assert r.reason is not None and "no step numbers in common" in r.reason
    assert exit_code(r) == 2


@pytest.mark.parametrize(
    ("a_steps", "b_steps", "who"),
    [([0, 1], [], "run B recorded no steps"), ([], [0, 1], "run A recorded no steps"),
     ([], [], "neither run recorded")],
)
def test_empty_runs_are_incomparable(tmp_path: Path, a_steps: list[int], b_steps: list[int],
                                     who: str) -> None:
    a, b = _make_run(tmp_path / "A", a_steps), _make_run(tmp_path / "B", b_steps)
    r = compare_runs(a, b)
    assert r.status == "incomparable" and r.reason is not None and who in r.reason


def test_shorter_run_is_a_step_mismatch_not_identical(tmp_path: Path) -> None:
    a, b = _make_run(tmp_path / "A", [0, 1, 2, 3]), _make_run(tmp_path / "B", [0, 1])
    r = compare_runs(a, b)
    assert (r.status, r.diverged, r.steps_compared) == ("step_mismatch", False, 2)
    assert (r.steps_only_in_a, r.steps_only_in_b) == (2, 0)
    assert r.length_mismatch == (4, 2)  # old field unchanged
    assert exit_code(r) == 1


def test_equal_length_but_different_steps_is_a_step_mismatch(tmp_path: Path) -> None:
    a, b = _make_run(tmp_path / "A", [0, 1, 2]), _make_run(tmp_path / "B", [1, 2, 3])
    r = compare_runs(a, b)
    assert r.status == "step_mismatch" and r.length_mismatch is None
    assert (r.steps_only_in_a, r.steps_only_in_b) == (1, 1)


def test_a_divergence_wins_over_a_step_mismatch(tmp_path: Path) -> None:
    a = _make_run(tmp_path / "A", [0, 1, 2])
    b = _make_run(tmp_path / "B", [0, 1], param_hash="other")
    r = compare_runs(a, b)
    assert (r.status, r.diverged, r.step) == ("diverged", True, 0)
    assert exit_code(r) == 1


def test_compare_runs_without_a_recording_raises_the_specific_error(tmp_path: Path) -> None:
    a = _make_run(tmp_path / "A", [0])
    with pytest.raises(MissingRecordingError):
        compare_runs(a, tmp_path / "B")


# ---------------------------------------------------------------- CLI exit codes


def _invoke(*args: str):  # type: ignore[no-untyped-def]
    return CliRunner().invoke(app, list(args))


def test_cli_zero_overlap_exits_2(tmp_path: Path) -> None:
    a, b = _make_run(tmp_path / "A", [0, 1]), _make_run(tmp_path / "B", [7])
    res = _invoke("compare", str(a), str(b))
    assert res.exit_code == 2, res.output
    assert "cannot be compared" in res.output and "identical" not in res.output.lower()


def test_cli_step_mismatch_exits_1_and_says_not_identical(tmp_path: Path) -> None:
    a, b = _make_run(tmp_path / "A", [0, 1, 2]), _make_run(tmp_path / "B", [0, 1])
    res = _invoke("compare", str(a), str(b))
    assert res.exit_code == 1, res.output
    assert "not identical" in res.output.lower()


def test_cli_missing_recording_exits_2_without_a_traceback(tmp_path: Path) -> None:
    a = _make_run(tmp_path / "A", [0])
    res = _invoke("compare", str(a), str(tmp_path / "B"))
    assert res.exit_code == 2, res.output
    assert "td.auto" in res.output
    assert isinstance(res.exception, SystemExit)  # a clean exit, not a raised FileNotFoundError


def test_cli_compare_on_a_typo_path_creates_no_directory(tmp_path: Path) -> None:
    a = _make_run(tmp_path / "A", [0])
    _invoke("compare", str(a), str(tmp_path / "typo"))
    assert not (tmp_path / "typo").exists()


def test_cli_identical_still_exits_0(tmp_path: Path) -> None:
    a, b = _make_run(tmp_path / "A", [0, 1]), _make_run(tmp_path / "B", [0, 1])
    res = _invoke("compare", str(a), str(b))
    assert res.exit_code == 0 and "identical" in res.output.lower()


# ---------------------------------------------------------------- reports


def _diag(**kw: object) -> Diagnosis:
    return Diagnosis(compare=CompareResult(**kw))  # type: ignore[arg-type]


def test_headline_identical_is_unchanged() -> None:
    assert "bitwise identical over 4" in headline(_diag(diverged=False, steps_compared=4))


def test_headline_incomparable() -> None:
    h = headline(_diag(diverged=False, status="incomparable", reason="run B recorded no steps"))
    assert "cannot be compared" in h and "run B recorded no steps" in h
    assert "bitwise identical" not in h


def test_headline_step_mismatch_never_says_bitwise_identical() -> None:
    h = headline(_diag(diverged=False, status="step_mismatch", steps_compared=2,
                       steps_only_in_a=2, length_mismatch=(4, 2)))
    assert "not identical" in h.lower() and "2 common steps" in h
    assert "bitwise identical" not in h


@pytest.mark.parametrize(("status", "css"), [("incomparable", "headline bad"),
                                             ("step_mismatch", "headline warn"),
                                             ("identical", "headline ok")])
def test_html_colour_follows_status(status: str, css: str) -> None:
    html = render_html(_diag(diverged=False, status=status, reason="x", steps_compared=1))
    assert f'class="card {css}"' in html


# ---------------------------------------------------------------- verification wording (C-02)


def _classification(cause: Cause, fix: Fix | None) -> Classification:
    return Classification(cause=cause, evidence="e", suggested_fix="f", fix=fix, step=0)


def test_data_fix_verification_says_which_field_was_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_record_run(command, out_dir, fix=None, ckpt_every=1, cwd=None, timeout=None,
                        max_steps=None):  # type: ignore[no-untyped-def]
        param = "pA" if Path(out_dir).name == "A" else "pB"  # parameters still differ
        return _make_run(Path(out_dir), [0, 1, 2], param_hash=param)

    monkeypatch.setattr("torch_diverge.verify.record_run", fake_record_run)
    c = _classification(Cause.DATA_SHUFFLE, fix_for(Cause.DATA_SHUFFLE))
    v = verify_fix(c, tmp_path, ["x"])
    # P5: one matching field is no longer enough. The batches match, the parameters still differ.
    assert v.verified is False and v.fix_verified is False
    assert v.cause_confirmed == "confirmed" and v.full_run_match is False
    assert "batch_hash" in v.method
    detail = v.detail.lower()
    assert "batch_hash now matches" in detail and "param_hash" in detail and "reproducib" in detail


def test_atomic_error_wording_does_not_pretend_the_fix_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise NondeterministicOpError("index_add_cuda_", "index_add_cuda_ does not have a ...")

    monkeypatch.setattr("torch_diverge.verify.replay_step", boom)
    c = _classification(Cause.ATOMIC_ACCUM, Fix(deterministic_algorithms=True))
    v = verify_fix(c, tmp_path, ["x"])
    # P5: PyTorch raising confirms the op but is not a repair.
    assert v.verified is False and v.fix_verified is False
    assert v.cause_confirmed == "confirmed" and v.candidate_fix_applied is True
    assert v.full_run_match is None  # never attempted: training raises with the fix
    assert "deterministic implementation" in v.detail
    assert "not a repair" in v.detail and "raises" in v.detail


def test_replay_match_wording_says_one_step_not_a_full_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "torch_diverge.verify.replay_step",
        lambda *a, **k: ReplayResult(step=0, restore_step=0, diverged=False),
    )
    monkeypatch.setattr(
        "torch_diverge.verify.record_run",
        lambda command, out_dir, *a, **k: _make_run(Path(out_dir), [0, 1, 2]),
    )
    c = _classification(Cause.CUDNN_ALGO, fix_for(Cause.CUDNN_ALGO))
    v = verify_fix(c, tmp_path, ["x"])
    assert v.verified is True and v.replay_match is True and v.full_run_match is True
    assert "replay the step twice" in v.method and "complete runs" in v.method
    assert "every recorded field" in v.detail


# ---------------------------------------------------------------- follow-ups from the review


@pytest.mark.parametrize(
    ("a_steps", "b_steps", "status"),
    [([0, 1], [5], "incomparable"), ([0, 1, 2], [0, 1], "step_mismatch")],
)
def test_diagnose_passes_incomplete_comparisons_through(
    tmp_path: Path, a_steps: list[int], b_steps: list[int], status: str
) -> None:
    a, b = _make_run(tmp_path / "A", a_steps), _make_run(tmp_path / "B", b_steps)
    d = diagnose(a, b, ["unused"])  # not diverged, so no replay or subprocess is started
    assert d.compare.status == status
    assert d.classification is None and d.verification is None
    assert exit_code(d.compare) == (2 if status == "incomparable" else 1)


def test_exit_code_never_reads_an_unknown_status_as_success() -> None:
    for diverged in (True, False):
        r = CompareResult(diverged=diverged)
        r.status = "bogus"  # type: ignore[assignment]  # not reachable through compare_runs
        assert exit_code(r) == 2


def test_report_reads_a_diagnosis_saved_before_status_existed(tmp_path: Path) -> None:
    saved = Diagnosis(
        compare=CompareResult(diverged=True, step=2, differing_fields=["param_hash"],
                              needs_replay=True, steps_compared=4)
    )
    raw = json.loads(saved.model_dump_json())
    for key in ("status", "reason", "steps_only_in_a", "steps_only_in_b"):
        raw["compare"].pop(key)
    (tmp_path / "diagnosis.json").write_text(json.dumps(raw), encoding="utf8")
    res = _invoke("report", str(tmp_path), "--html", str(tmp_path / "r.html"))
    assert res.exit_code == 0, res.output
    assert "First divergence at step 2" in res.output


def test_cli_error_messages_have_no_literal_markup_tags(tmp_path: Path) -> None:
    a = _make_run(tmp_path / "A", [0])
    missing = _invoke("compare", str(a), str(tmp_path / "B"))
    no_ckpt = _invoke("replay", str(a), "--step", "1", "--", "unused")
    for res in (missing, no_ckpt):
        assert res.exit_code == 2, res.output
        assert "[red]" not in res.output and "[/red]" not in res.output
    assert "Replay failed" in no_ckpt.output
