"""The GPU evidence recorder tells the truth about the machine it ran on, and the notebook is wired
to use it. (This is a test of the recorder and the notebook, not a GPU test.)"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

GPU = Path(__file__).parent.parent / "gpu"


def test_the_recorder_reports_what_the_machine_has(tmp_path: Path) -> None:
    out = tmp_path / "environment.json"
    proc = subprocess.run(
        [sys.executable, str(GPU / "record_environment.py"), "--out", str(out), "--config", "steps=3",
         "--config", "cause=atomic"],
        capture_output=True, text=True, check=False,
    )
    info = json.loads(out.read_text(encoding="utf8"))
    assert info["torch"] == torch.__version__ and info["cudnn"] == torch.backends.cudnn.version()
    assert info["configuration"] == {"steps": "3", "cause": "atomic"}
    assert info["python"] and info["torch_diverge"] and info["recorded_utc"].endswith("Z")
    if torch.cuda.is_available():
        assert proc.returncode == 0 and info["valid_gpu_evidence"] and info["gpu_name"]
    else:  # this CPU machine: the file must say it is not GPU evidence, and the exit code too
        assert proc.returncode == 1 and info["valid_gpu_evidence"] is False
        assert info["gpu_name"] is None and info["driver_version"] is None
        assert "No CUDA device" in info["note"] and "GPU evidence" in info["note"]


def test_the_notebook_records_the_environment_and_the_capsules() -> None:
    nb = json.loads((GPU / "torch_diverge_gpu_suite.ipynb").read_text(encoding="utf8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "record_environment.py" in code and "environment.json" in code
    assert code.count("--capsule") == 2
    assert "gpu_results.zip" in code and "environment.json" in code.split("gpu_results.zip")[1]
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids))


def test_the_committed_notebook_has_no_fabricated_outputs() -> None:
    nb = json.loads((GPU / "torch_diverge_gpu_suite.ipynb").read_text(encoding="utf8"))
    outputs = [c for c in nb["cells"] if c["cell_type"] == "code" and c.get("outputs")]
    assert outputs == [], "outputs belong in the notebook only after a real run"


@pytest.mark.gpu
def test_on_a_gpu_the_recorder_marks_the_evidence_valid() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from importlib import util

    spec = util.spec_from_file_location("record_environment", GPU / "record_environment.py")
    assert spec and spec.loader
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.collect()["valid_gpu_evidence"] is True
