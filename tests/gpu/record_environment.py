"""Record the machine a GPU run happened on, so the results can be tied to real hardware.

    python tests/gpu/record_environment.py --out environment.json [--steps 3 --cause atomic ...]

Everything is read from the machine; nothing is filled in. Without a CUDA device the file says so
(`"valid_gpu_evidence": false`), and results gathered then must not be described as GPU validation.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch


def _nvidia_smi(query: str) -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True, text=True, check=False, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def collect(configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    import torch_diverge

    cuda = torch.cuda.is_available()
    info: dict[str, Any] = {
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "valid_gpu_evidence": cuda,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "torch_diverge": torch_diverge.__version__,
        "cuda_available": cuda,
        "device_count": torch.cuda.device_count() if cuda else 0,
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))) if cuda else None,
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory if cuda else None,
        "driver_version": _nvidia_smi("driver_version") if cuda else None,
        "nvidia_smi_gpu": _nvidia_smi("name") if cuda else None,
        "configuration": configuration or {},
    }
    if not cuda:
        info["note"] = "No CUDA device was available: nothing recorded with this file is GPU evidence."
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", action="append", default=[], metavar="KEY=VALUE",
                        help="test configuration to record (repeatable)")
    args = parser.parse_args()
    configuration = dict(item.split("=", 1) for item in args.config if "=" in item)
    info = collect(configuration)
    args.out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print(json.dumps(info, indent=2))
    return 0 if info["valid_gpu_evidence"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
