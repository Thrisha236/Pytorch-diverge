"""torch-diverge: a PyTorch training divergence debugger."""

from __future__ import annotations

import os
from contextlib import AbstractContextManager, nullcontext
from typing import Protocol

import torch

from torch_diverge.fixes import apply_from_env
from torch_diverge.recorder.coarse import (
    ENV_CKPT_EVERY,
    ENV_MAX_STEPS,
    ENV_OUT,
    CoarseRecorder,
    install_loader_probe,
)
from torch_diverge.replay import (
    ENV_REPLAY_LOG,
    ENV_REPLAY_RUN,
    ENV_REPLAY_STACK_SEQ,
    ENV_REPLAY_STEP,
    ReplayRecorder,
)

__version__ = "0.0.1"


class _Recorder(Protocol):
    def step(self, step: int, batch: object = None) -> AbstractContextManager[None]: ...


_recorder: _Recorder | None = None

if os.environ.get(ENV_OUT):  # only runs started by the CLI pay for the DataLoader probe
    install_loader_probe()


def auto(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """Start recording if the CLI set the environment variables; otherwise do nothing."""
    global _recorder
    apply_from_env()  # re-apply fix flags that the script may have overridden
    replay_run = os.environ.get(ENV_REPLAY_RUN)
    if replay_run:  # replay mode wins: the process re-executes one recorded step
        _recorder = ReplayRecorder(
            replay_run,
            int(os.environ[ENV_REPLAY_STEP]),
            os.environ[ENV_REPLAY_LOG],
            model,
            optimizer,
            stack_seq=int(os.environ[ENV_REPLAY_STACK_SEQ])
            if ENV_REPLAY_STACK_SEQ in os.environ
            else None,
        )
        return
    out = os.environ.get(ENV_OUT)
    if not out:
        return
    every = int(os.environ.get(ENV_CKPT_EVERY, "1"))
    max_steps = int(os.environ[ENV_MAX_STEPS]) if ENV_MAX_STEPS in os.environ else None
    _recorder = CoarseRecorder(out, model, optimizer, ckpt_every=every, max_steps=max_steps)


def step(step: int, batch: object = None) -> AbstractContextManager[None]:
    """Record fingerprints around one training step. No-op unless `auto` started a recorder."""
    if _recorder is None:
        return nullcontext()
    return _recorder.step(step, batch=batch)


__all__ = ["__version__", "auto", "step"]
