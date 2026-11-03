"""Real-GPU checks (SPEC.md §8 P7). Run on a CUDA machine: pytest -q -m gpu tests/gpu -s

Skipped automatically when CUDA is not available. Nothing here is simulated: the scripts use
real index_add_ and cuDNN kernels (see gpu_train.py).
"""

import sys
from pathlib import Path

import pytest

from torch_diverge.causes import Cause
from torch_diverge.verify import diagnose, record_run

pytestmark = pytest.mark.gpu

SCRIPT = Path(__file__).parent / "gpu_train.py"
CUDNN_ATTEMPTS = 4


def _command(cause: str, steps: int = 4) -> list[str]:
    return [sys.executable, str(SCRIPT), "--cause", cause, "--steps", str(steps)]


def test_index_add_atomic_accumulation_is_detected_and_verified(tmp_path: Path) -> None:
    cmd = _command("atomic")
    run_a = record_run(cmd, tmp_path / "A")
    run_b = record_run(cmd, tmp_path / "B")
    d = diagnose(run_a, run_b, cmd)
    print(d.model_dump_json(indent=2))

    assert d.compare.diverged, "float32 atomicAdd with duplicate indices should differ run to run"
    assert d.classification is not None, d.note
    c = d.classification
    assert c.cause == Cause.ATOMIC_ACCUM, c
    assert c.module == "agg" and c.op is not None and "index_add" in c.op
    assert d.verification is not None and d.verification.verified is True, d.verification


def test_cudnn_benchmark_divergence_is_detected_and_verified(tmp_path: Path) -> None:
    # cuDNN non-determinism is probabilistic, so retry before giving up. If the two runs never
    # diverge there is nothing to diagnose, which is reported as a skip rather than a pass.
    cmd = _command("cudnn", steps=5)
    for attempt in range(CUDNN_ATTEMPTS):
        run_a = record_run(cmd, tmp_path / f"A{attempt}")
        run_b = record_run(cmd, tmp_path / f"B{attempt}")
        d = diagnose(run_a, run_b, cmd)
        if d.compare.diverged:
            break
    else:
        pytest.skip(f"no cuDNN divergence observed in {CUDNN_ATTEMPTS} attempts on this GPU")
    print(d.model_dump_json(indent=2))

    if d.classification is None:
        pytest.skip(f"divergence did not reproduce when the step was replayed: {d.note}")
    c = d.classification
    assert c.cause == Cause.CUDNN_ALGO, c
    assert c.op is not None and any(k in c.op for k in ("conv", "cudnn"))
    assert d.verification is not None and d.verification.verified is True, d.verification


def test_deterministic_script_has_no_divergence(tmp_path: Path) -> None:
    # Control: the same script with both fixes applied must reproduce bitwise.
    from torch_diverge.fixes import Fix

    fix = Fix(deterministic_algorithms=True, cudnn_deterministic=True,
              cublas_workspace_config=":4096:8")
    cmd = _command("atomic")
    run_a = record_run(cmd, tmp_path / "A", fix=fix)
    run_b = record_run(cmd, tmp_path / "B", fix=fix)
    d = diagnose(run_a, run_b, cmd)
    assert not d.compare.diverged, d.classification
