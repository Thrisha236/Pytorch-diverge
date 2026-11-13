"""Automatic fixes that the verifier applies to a rerun without editing user code.

A fix is passed to the training process through environment variables. The directory
`_site/` (holding a `sitecustomize.py`) goes on PYTHONPATH so the fix is active before the
script starts, in DataLoader worker processes too. Torch backend flags are applied once more
from `td.auto()`, because scripts usually set them after startup and would override the fix.
"""

from __future__ import annotations

import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel
from torch.utils.data import DataLoader

from torch_diverge.causes import Cause

ENV_FIX = "TORCH_DIVERGE_FIX"
SITE_DIR = Path(__file__).parent / "_site"

# Positions in DataLoader.__init__(dataset, batch_size, shuffle, sampler, batch_sampler,
# num_workers, collate_fn, pin_memory, drop_last, timeout, worker_init_fn,
# multiprocessing_context, generator): only inject what the caller did not pass positionally.
_WORKER_INIT_FN_POS = 10
_GENERATOR_POS = 12


class Fix(BaseModel):
    seed: int = 0
    seed_everything: bool = False  # seed python, numpy, torch (and CUDA) at startup
    seed_loader_generator: bool = False  # give DataLoaders a seeded generator if they lack one
    seed_loader_workers: bool = False  # give DataLoader workers a seeding worker_init_fn
    deterministic_algorithms: bool = False
    cudnn_deterministic: bool = False  # cudnn.benchmark=False, cudnn.deterministic=True
    cublas_workspace_config: str | None = None


def fix_for(cause: Cause) -> Fix | None:
    table: dict[Cause, Fix] = {
        Cause.DATA_WORKERS: Fix(seed_loader_workers=True, seed_loader_generator=True),
        Cause.DATA_SHUFFLE: Fix(seed_loader_generator=True),
        Cause.SEEDING: Fix(seed_everything=True),
        Cause.CUDNN_ALGO: Fix(cudnn_deterministic=True),
        Cause.ATOMIC_ACCUM: Fix(deterministic_algorithms=True),
        Cause.CUBLAS: Fix(cublas_workspace_config=":4096:8"),
        Cause.UNKNOWN_OP: Fix(deterministic_algorithms=True),
    }
    return table.get(cause)


def fix_env(fix: Fix, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment variables that make a child process run with `fix` applied."""
    base = os.environ if base is None else base
    path = os.pathsep.join(p for p in (str(SITE_DIR), base.get("PYTHONPATH", "")) if p)
    env = {"PYTHONPATH": path, ENV_FIX: fix.model_dump_json()}
    if fix.cublas_workspace_config:
        env["CUBLAS_WORKSPACE_CONFIG"] = fix.cublas_workspace_config
    return env


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA when available


def worker_init_fn(worker_id: int) -> None:
    """Seed Python and NumPy in a DataLoader worker from torch's per-worker seed."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def _patch_dataloader(fix: Fix) -> None:
    original = DataLoader.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        if (
            fix.seed_loader_workers
            and len(args) <= _WORKER_INIT_FN_POS
            and kwargs.get("worker_init_fn") is None
        ):
            kwargs["worker_init_fn"] = worker_init_fn
        if (
            fix.seed_loader_generator
            and len(args) <= _GENERATOR_POS
            and kwargs.get("generator") is None
        ):
            kwargs["generator"] = torch.Generator().manual_seed(fix.seed)
        original(self, *args, **kwargs)

    DataLoader.__init__ = init  # type: ignore[method-assign]


def apply_startup(fix: Fix) -> None:
    if fix.seed_everything:
        seed_everything(fix.seed)
    if fix.seed_loader_workers or fix.seed_loader_generator:
        _patch_dataloader(fix)


def apply_runtime_flags(fix: Fix) -> None:
    if fix.cublas_workspace_config:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", fix.cublas_workspace_config)
    if fix.deterministic_algorithms:
        torch.use_deterministic_algorithms(True)
    if fix.cudnn_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def fix_from_env() -> Fix | None:
    raw = os.environ.get(ENV_FIX)
    return Fix.model_validate_json(raw) if raw else None


_STARTUP_APPLIED = False


def startup_applied() -> bool:
    """True once this process ran the fix at startup (sitecustomize). A child that could not import
    torch_diverge early never sets it, which is how a fix that silently did not apply is caught."""
    return _STARTUP_APPLIED


def apply_from_env(startup: bool = False) -> None:
    """`startup=True` from sitecustomize; False from `td.auto()` (flags only)."""
    global _STARTUP_APPLIED
    fix = fix_from_env()
    if fix is None:
        return
    if startup:
        apply_startup(fix)
        _STARTUP_APPLIED = True
    apply_runtime_flags(fix)
