"""CPU smoke tests for the GPU scripts: they must run end to end and record steps.

The real divergences need CUDA (tests/gpu); here we only check the scripts themselves work.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from torch_diverge.store import RunStore
from torch_diverge.verify import record_run

SCRIPT = Path(__file__).parents[1] / "gpu" / "gpu_train.py"


@pytest.mark.parametrize("cause", ["atomic", "cudnn"])
def test_script_runs_and_records_on_cpu(cause: str, tmp_path: Path) -> None:
    cmd = [sys.executable, str(SCRIPT), "--cause", cause, "--steps", "2", "--device", "cpu"]
    out = record_run(cmd, tmp_path / "A")
    steps = RunStore(out).read_steps()
    assert [s.step for s in steps] == [0, 1]
    assert all(s.loss is not None for s in steps)


def test_script_refuses_cuda_when_unavailable() -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA is available")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--cause", "atomic", "--steps", "1"],
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode != 0 and "CUDA" in proc.stderr
