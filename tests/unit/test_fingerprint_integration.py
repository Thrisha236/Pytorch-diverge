"""P1 integration: tracing must never crash training on tensors it cannot fingerprint (audit
H-02), runs recorded with a different hash format must not be compared (M-15), and anything that
could not be fingerprinted must be reported, not silently treated as equal.
"""

from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from torch_diverge.cli import app
from torch_diverge.compare import CompareResult, compare_runs, step_table
from torch_diverge.env import capture_env
from torch_diverge.fingerprint import (
    HASH_VERSION,
    UNHASHABLE_PREFIX,
    TensorFingerprint,
    hash_nested,
)
from torch_diverge.recorder.coarse import CoarseRecorder
from torch_diverge.recorder.fine import FineEntry, FineRecorder
from torch_diverge.replay import (
    ReplayError,
    ReplayResult,
    count_unhashable,
    find_divergence,
    replay_step,
    verify_batch,
)
from torch_diverge.report import render_html
from torch_diverge.store import RunStore, StepRecord
from torch_diverge.verify import Diagnosis


def _linear_run(path: Path, batch: object, steps: int = 2) -> Path:
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = CoarseRecorder(path, model, opt)
    for i in range(steps):
        with rec.step(i, batch=batch):
            model(torch.ones(2, 3)).sum().backward()
            opt.step()
            opt.zero_grad()
    return path


# ------------------------------------------------------------------ format version


def test_recorder_stamps_the_fingerprint_format(tmp_path: Path) -> None:
    run = _linear_run(tmp_path / "A", torch.ones(2))
    store = RunStore(run)
    assert store.fingerprint_version() == HASH_VERSION == 2
    assert store.read_meta()["fingerprint_version"] == HASH_VERSION


def test_a_run_without_a_stamp_is_format_1(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "old")
    store.write_meta({"ckpt_every": 1})
    assert store.fingerprint_version() == 1
    assert RunStore(tmp_path / "nothing").fingerprint_version() == 1


def _record(step: int, **kw: str) -> StepRecord:
    base = {"batch_hash": "b", "rng_hash": "r", "param_hash": "p", "grad_hash": "g"}
    base.update(kw)
    return StepRecord(step=step, loss=1.0, optimizer_state_hash="o", wall_time=0.0, **base)


def _hand_run(path: Path, version: int | None, **kw: str) -> Path:
    store = RunStore(path)
    store.write_env(capture_env())
    store.write_meta({} if version is None else {"fingerprint_version": version})
    for s in range(3):
        store.append_step(_record(s, **kw))
    return path


def test_runs_with_different_formats_are_not_compared(tmp_path: Path) -> None:
    r = compare_runs(_hand_run(tmp_path / "A", 2), _hand_run(tmp_path / "B", None))
    assert r.status == "incomparable" and not r.diverged
    assert r.reason is not None and "fingerprint format" in r.reason
    assert "v2" in r.reason and "v1" in r.reason


def test_two_old_format_runs_still_compare_with_each_other(tmp_path: Path) -> None:
    r = compare_runs(_hand_run(tmp_path / "A", None), _hand_run(tmp_path / "B", None))
    assert r.status == "identical"


def test_replay_refuses_a_run_recorded_in_an_older_format(tmp_path: Path) -> None:
    old = tmp_path / "old"
    RunStore(old).write_meta({"ckpt_every": 1})
    with pytest.raises(ReplayError, match="fingerprint format"):
        replay_step(old, 1, ["unused"])


def test_replay_of_a_current_run_without_checkpoints_keeps_its_old_error(tmp_path: Path) -> None:
    run = tmp_path / "run"
    RunStore(run).write_meta({"fingerprint_version": HASH_VERSION})
    with pytest.raises(ReplayError, match="checkpoint"):
        replay_step(run, 1, ["unused"])


# ------------------------------------------------------------------ recorder never crashes training


def test_sparse_gradients_are_recorded_not_a_crash(tmp_path: Path) -> None:
    emb = torch.nn.Embedding(10, 4, sparse=True)
    opt = torch.optim.SparseAdam(emb.parameters(), lr=0.1)
    rec = CoarseRecorder(tmp_path, emb, opt)
    idx = torch.tensor([1, 2, 2, 5])
    for i in range(2):
        with rec.step(i, batch=idx):
            emb(idx).sum().backward()  # sparse, uncoalesced gradient
            opt.step()
            opt.zero_grad()
    steps = RunStore(tmp_path).read_steps()
    assert len(steps) == 2
    for s in steps:
        for value in (s.batch_hash, s.param_hash, s.grad_hash, s.optimizer_state_hash):
            assert value is not None and not value.startswith(UNHASHABLE_PREFIX)
    assert steps[0].grad_hash != steps[1].grad_hash or steps[0].param_hash != steps[1].param_hash


def test_an_unhashable_batch_does_not_stop_training_and_is_reported(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = CoarseRecorder(tmp_path, model, opt)
    ran = []
    for i in range(2):
        with rec.step(i, batch=object()):  # a value torch-diverge cannot fingerprint
            ran.append(i)
            model(torch.ones(2, 3)).sum().backward()
            opt.step()
            opt.zero_grad()
    assert ran == [0, 1]  # training was not interrupted
    steps = RunStore(tmp_path).read_steps()
    assert all(s.batch_hash is not None and s.batch_hash.startswith(UNHASHABLE_PREFIX) for s in steps)
    assert all(not s.param_hash.startswith(UNHASHABLE_PREFIX) for s in steps)  # the rest is intact
    note = RunStore(tmp_path).read_meta()["unhashable"]
    assert "batch" in note and "object" in note["batch"]


def test_compare_warns_when_a_field_could_not_be_fingerprinted(tmp_path: Path) -> None:
    a = _linear_run(tmp_path / "A", object())
    b = _linear_run(tmp_path / "B", object())
    r = compare_runs(a, b)
    assert r.status == "identical"  # the markers are equal, so nothing can be said about the batch
    assert any("batch_hash" in w and "not detected" in w for w in r.warnings)


def test_a_clean_comparison_has_no_warnings(tmp_path: Path) -> None:
    a = _linear_run(tmp_path / "A", torch.ones(2))
    b = _linear_run(tmp_path / "B", torch.ones(2))
    assert compare_runs(a, b).warnings == []


def test_the_cli_prints_the_warning(tmp_path: Path) -> None:
    kw = {"batch_hash": f"{UNHASHABLE_PREFIX}nested"}
    a, b = _hand_run(tmp_path / "A", 2, **kw), _hand_run(tmp_path / "B", 2, **kw)
    res = CliRunner().invoke(app, ["compare", str(a), str(b)])
    assert res.exit_code == 0, res.output
    assert "could not be fingerprinted" in res.output and "not detected" in res.output


def test_old_compare_results_without_warnings_still_load() -> None:
    from torch_diverge.compare import CompareResult

    assert CompareResult.model_validate_json('{"diverged": false}').warnings == []


# ------------------------------------------------------------------ fine recorder


class _NestedOutput(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nested.nested_tensor([x, x])


def test_the_fine_recorder_survives_a_tensor_it_cannot_fingerprint() -> None:
    model = _NestedOutput()
    rec = FineRecorder(model)
    with rec.record():
        model(torch.ones(3))  # its output is a nested tensor, which cannot be fingerprinted
    outputs = [o for e in rec.entries for o in e.outputs]
    marked = [o for o in outputs if o.hash.startswith(UNHASHABLE_PREFIX)]
    assert marked and all(o.unsupported for o in marked)
    assert count_unhashable(rec.entries) == len(marked)


def _fp(hash_: str, **kw: object) -> TensorFingerprint:
    return TensorFingerprint(shape=(1,), dtype="torch.float32", device="cpu", hash=hash_, sum=0.0,
                             abs_sum=0.0, l2=0.0, max_abs=0.0, nan_count=0, inf_count=0, **kw)  # type: ignore[arg-type]


def _entry(seq: int, hash_: str) -> FineEntry:
    return FineEntry(seq=seq, kind="op", phase="forward", module="m", name="aten::add",
                     outputs=[_fp(hash_)])


def test_an_unhashable_output_is_never_reported_as_a_divergence() -> None:
    a = [_entry(0, f"{UNHASHABLE_PREFIX}nested")]
    b = [_entry(0, "deadbeef")]
    assert find_divergence(a, b, "op") is None  # nothing can be concluded either way
    assert find_divergence(b, a, "op") is None
    assert count_unhashable(a) == 1 and count_unhashable(b) == 0


def test_a_real_divergence_after_an_unhashable_output_is_still_found() -> None:
    a = [_entry(0, f"{UNHASHABLE_PREFIX}nested"), _entry(1, "aaa")]
    b = [_entry(0, f"{UNHASHABLE_PREFIX}nested"), _entry(1, "bbb")]
    d = find_divergence(a, b, "op")
    assert d is not None and d.seq == 1


def test_replay_result_has_an_unhashable_count_with_a_safe_default() -> None:
    r = ReplayResult(step=1, restore_step=1, diverged=False)
    assert r.unhashable_outputs == 0
    assert ReplayResult.model_validate_json(r.model_dump_json()) == r


# ------------------------------------------------------------------ review follow-ups


def test_a_field_unhashable_on_only_one_side_is_not_a_difference(tmp_path: Path) -> None:
    """An unhashable value never claims a match or a difference (it was a false DATA cause)."""
    a = _linear_run(tmp_path / "A", object())  # the batch cannot be fingerprinted
    c = _linear_run(tmp_path / "C", torch.ones(2))  # the batch can
    r = compare_runs(a, c)
    assert (r.status, r.diverged) == ("identical", False)
    assert any("run A" in w and "batch_hash" in w for w in r.warnings)
    assert not any("run B" in w for w in r.warnings)
    assert compare_runs(c, a).status == "identical"


def test_the_step_table_does_not_mark_unknown_fields_as_different() -> None:
    marker = _record(0, batch_hash=f"{UNHASHABLE_PREFIX}value:object")
    real = _record(0, batch_hash="abc")
    assert step_table([marker], [real])[0].differing == []
    assert step_table([_record(0, param_hash="x")], [_record(0)])[0].differing == ["param_hash"]


def test_verify_batch_skips_when_the_recording_has_no_hash() -> None:
    marker = f"{UNHASHABLE_PREFIX}value:object"
    verify_batch(1, object(), marker)  # nothing to check against
    verify_batch(1, torch.ones(2), marker)
    verify_batch(1, torch.ones(2), None)


def test_verify_batch_still_catches_a_mismatch_and_reports_an_unhashable_batch_clearly() -> None:
    expected = hash_nested(torch.ones(2))
    verify_batch(1, torch.ones(2), expected)  # a match is fine
    with pytest.raises(ReplayError, match="differs"):
        verify_batch(1, torch.zeros(2), expected)
    with pytest.raises(ReplayError, match="cannot be fingerprinted"):
        verify_batch(1, object(), expected)  # a ReplayError, not a raw TypeError


def test_recording_lets_interrupts_through_but_contains_hashing_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = torch.nn.Linear(2, 1)
    rec = CoarseRecorder(tmp_path, model, torch.optim.SGD(model.parameters(), lr=0.1))

    def raising(exc: BaseException):  # type: ignore[no-untyped-def]
        def hasher(obj: object) -> str:
            raise exc

        return hasher

    for interrupt in (KeyboardInterrupt(), SystemExit(3)):
        monkeypatch.setattr("torch_diverge.recorder.coarse.hash_nested", raising(interrupt))
        with pytest.raises(type(interrupt)):
            rec._hash("x", 1)
    monkeypatch.setattr("torch_diverge.recorder.coarse.hash_nested", raising(RuntimeError("boom")))
    assert rec._hash("x", 1) == f"{UNHASHABLE_PREFIX}error:RuntimeError"
    assert "boom" in rec._unhashable["x"]


def test_the_html_report_shows_warnings_escaped() -> None:
    warning = "run A: <b>batch_hash</b> could not be fingerprinted; differences there are not detected."
    html = render_html(Diagnosis(compare=CompareResult(diverged=False, warnings=[warning])))
    assert "could not be fingerprinted" in html
    assert "&lt;b&gt;batch_hash&lt;/b&gt;" in html and "<b>batch_hash" not in html


def test_the_cli_replay_refusal_for_an_old_run_is_clean(tmp_path: Path) -> None:
    old = tmp_path / "old"
    RunStore(old).write_meta({"ckpt_every": 1})
    res = CliRunner().invoke(app, ["replay", str(old), "--step", "1", "--", "unused"])
    assert res.exit_code == 2, res.output
    assert "fingerprint format" in res.output and "[red]" not in res.output
