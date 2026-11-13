"""End-to-end: record two runs of each seeded-bug script, diagnose, and verify the fix."""

import sys
from pathlib import Path

import pytest

from torch_diverge.classify import Cause
from torch_diverge.verify import diagnose, record_run

SCRIPT = Path(__file__).parents[1] / "fixtures" / "cause_train.py"

# cause arg -> (expected cause, module, op, fix verified?)
# "Verified" now means two complete runs with the fix agree on every field. The workers and shuffle
# fixtures only make the batches reproducible (nothing else in the script is seeded), so their fix
# is correctly reported as not verified; "atomic_raises" is a confirmed cause that no fix repairs.
CASES = {
    "workers": (Cause.DATA_WORKERS, None, None, False),
    "shuffle": (Cause.DATA_SHUFFLE, None, None, False),
    "seeding": (Cause.SEEDING, None, None, True),
    "cudnn": (Cause.CUDNN_ALGO, "blk", "convolution", True),
    "atomic": (Cause.ATOMIC_ACCUM, "blk", "aten::index_add_", True),
    "atomic_raises": (Cause.ATOMIC_ACCUM, "blk", "aten::index_add_", False),
    "cublas": (Cause.CUBLAS, "blk", "aten::addmm", True),
    "unknown": (Cause.UNKNOWN_OP, "blk", "aten::mul", False),
}


@pytest.mark.parametrize("name", list(CASES))
def test_cause_is_detected_and_verified(name: str, tmp_path: Path) -> None:
    cause, module, op, verified = CASES[name]
    cmd = [sys.executable, str(SCRIPT), "--cause", name]
    run_a = record_run(cmd, tmp_path / "A")
    run_b = record_run(cmd, tmp_path / "B")
    d = diagnose(run_a, run_b, cmd)

    assert d.compare.diverged
    assert d.classification is not None
    assert d.classification.cause == cause, d.classification
    if module:
        assert d.classification.module == module
    if op:
        assert d.classification.op is not None and op in d.classification.op
    assert d.verification is not None
    assert d.verification.verified is verified, d.verification
    if cause == Cause.UNKNOWN_OP:
        assert d.classification.stack and "cause_train.py" in " ".join(d.classification.stack)
    if name == "atomic_raises":
        assert "deterministic implementation" in d.verification.detail
        assert d.verification.cause_confirmed == "confirmed" and d.verification.full_run_match is None
    if name in ("workers", "shuffle"):
        v = d.verification
        assert v.cause_confirmed == "confirmed" and v.candidate_fix_applied is True
        assert v.full_run_match is False and "batch_hash now matches" in v.detail
    if name == "seeding":
        v = d.verification
        assert v.full_run_match is True and v.candidate_fix_applied is True and v.fix_verified is True


def test_env_difference_is_reported_only(tmp_path: Path) -> None:
    from torch_diverge.store import RunStore

    cmd = [sys.executable, str(SCRIPT), "--cause", "seeding"]
    run_a = record_run(cmd, tmp_path / "A")
    run_b = record_run(cmd, tmp_path / "B")
    store = RunStore(run_b)
    store.write_env(store.read_env().model_copy(update={"torch": "0.0.0"}))
    d = diagnose(run_a, run_b, cmd)
    assert d.classification is not None and d.classification.cause == Cause.ENV
    assert d.verification is not None and d.verification.verified is None


def test_identical_runs_have_no_diagnosis(tmp_path: Path) -> None:
    cmd = [sys.executable, str(SCRIPT), "--cause", "seeding"]
    # Seeding the runs through the fix makes them identical.
    from torch_diverge.fixes import Fix

    fix = Fix(seed_everything=True)
    run_a = record_run(cmd, tmp_path / "A", fix=fix)
    run_b = record_run(cmd, tmp_path / "B", fix=fix)
    d = diagnose(run_a, run_b, cmd)
    assert not d.compare.diverged and d.classification is None and d.verification is None
