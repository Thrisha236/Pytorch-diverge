"""Environment capture (SPEC.md §6.1)."""

from __future__ import annotations

import os
import platform

import numpy as np
import torch
from pydantic import BaseModel


class EnvInfo(BaseModel):
    torch: str
    cuda: str | None
    cudnn: int | None
    gpu_name: str | None
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    deterministic_algorithms: bool
    cublas_workspace_config: str | None
    python: str
    numpy: str
    os: str


def capture_env() -> EnvInfo:
    cuda = torch.cuda.is_available()
    return EnvInfo(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu_name=torch.cuda.get_device_name(0) if cuda else None,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        python=platform.python_version(),
        numpy=np.__version__,
        os=platform.platform(),
    )


def diff_env(a: EnvInfo, b: EnvInfo) -> dict[str, tuple[object, object]]:
    """Fields that differ between two environments, as {field: (a_value, b_value)}."""
    da, db = a.model_dump(), b.model_dump()
    return {k: (da[k], db[k]) for k in da if da[k] != db[k]}
