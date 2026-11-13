"""torch-diverge: a PyTorch training divergence debugger."""

from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Literal, Protocol

import torch

from torch_diverge.context import StepContext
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
from torch_diverge.state import default_registry, register_known, register_state

__version__ = "0.0.1"


class _Recorder(Protocol):
    def step(self, step: int, batch: object = None) -> AbstractContextManager[StepContext]: ...


_recorder: _Recorder | None = None

if os.environ.get(ENV_OUT) or os.environ.get(ENV_REPLAY_RUN):
    install_loader_probe()  # only runs started by the CLI pay for the DataLoader probe


def auto(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: object = None,
    scaler: object = None,
    ema: object = None,
    state: Mapping[str, object] | None = None,
    save_batch: bool = True,
    include_grads: bool = False,
    capture_loss: Literal["auto", "explicit"] = "auto",
) -> None:
    """Start recording if the CLI set the environment variables; otherwise do nothing.

    The optional arguments name extra state to checkpoint and restore: a learning-rate
    `scheduler`, an AMP `scaler`, an `ema` model, and any further objects in `state` (name to
    object with state_dict()/load_state_dict(), or a NumPy/torch Generator). Use
    `td.register_state` for anything else. `save_batch=False` keeps batches out of checkpoints;
    `include_grads=True` also checkpoints `.grad` (gradient accumulation). The loss of each step is
    taken from `ctx.record_loss(loss)` (see `td.step`) or, with the default `capture_loss="auto"`,
    from the first scalar `.backward()` runs on, which patches `Tensor.backward` during the step;
    `capture_loss="explicit"` records only what `record_loss` reports and patches nothing.
    """
    global _recorder
    apply_from_env()  # re-apply fix flags that the script may have overridden
    if _recorder is not None and hasattr(_recorder, "close"):
        _recorder.close()  # a second auto() must not leave the first recorder's hooks behind
        _recorder = None
    register_known(
        default_registry, scheduler=scheduler, scaler=scaler, ema=ema, **(state or {})
    )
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
    _recorder = CoarseRecorder(
        out,
        model,
        optimizer,
        ckpt_every=every,
        max_steps=max_steps,
        save_batch=save_batch,
        include_grads=include_grads,
        capture_loss=capture_loss,
    )


def step(step: int, batch: object = None) -> AbstractContextManager[StepContext]:
    """Record fingerprints around one training step. No-op unless `auto` started a recorder.

    `with td.step(i, batch=b) as ctx:` gives a `StepContext`; `ctx.record_loss(loss)` reports the
    loss explicitly. Using the plain `with td.step(i, batch=b):` form works as before.
    """
    if _recorder is None:
        return nullcontext(StepContext())
    return _recorder.step(step, batch=batch)


def close() -> None:
    """Stop recording: remove the recorder's hooks and forget it. Safe to call at any time."""
    global _recorder
    if _recorder is not None and hasattr(_recorder, "close"):
        _recorder.close()
    _recorder = None


__all__ = ["StepContext", "__version__", "auto", "close", "register_state", "step"]
