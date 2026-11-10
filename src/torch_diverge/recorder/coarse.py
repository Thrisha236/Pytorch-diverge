"""Coarse recorder: cheap per-step records and checkpoints (SPEC.md §6.3).

A checkpoint saved for step k holds the state *before* step k runs (model, optimizer, RNG
states and the batch), which is exactly what the replayer needs to re-execute step k.
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

from torch_diverge.env import capture_env
from torch_diverge.fingerprint import (
    HASH_VERSION,
    fingerprint_format,
    hash_nested,
    unhashable_marker,
)
from torch_diverge.store import LoaderInfo, RunStore, StepRecord

ENV_OUT = "TORCH_DIVERGE_OUT"
ENV_CKPT_EVERY = "TORCH_DIVERGE_CKPT_EVERY"
ENV_MAX_STEPS = "TORCH_DIVERGE_MAX_STEPS"


_LOADERS: list[LoaderInfo] = []


def install_loader_probe() -> None:
    """Record the configuration of every DataLoader built from now on (idempotent)."""
    from torch.utils.data import DataLoader, RandomSampler

    if getattr(DataLoader, "_td_probed", False):
        return
    original = DataLoader.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        sampler_generator = getattr(self.sampler, "generator", None)
        _LOADERS.append(
            LoaderInfo(
                num_workers=self.num_workers,
                has_worker_init_fn=self.worker_init_fn is not None,
                has_generator=self.generator is not None or sampler_generator is not None,
                shuffle=isinstance(self.sampler, RandomSampler),
            )
        )

    DataLoader.__init__ = init  # type: ignore[method-assign]
    DataLoader._td_probed = True  # type: ignore[attr-defined]


def capture_rng_states() -> dict[str, Any]:
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def restore_rng_states(states: dict[str, Any]) -> None:
    torch.set_rng_state(states["torch_cpu"])
    if states["torch_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["torch_cuda"])
    np.random.set_state(states["numpy"])
    random.setstate(states["python"])


class CoarseRecorder:
    def __init__(
        self,
        out_dir: str | Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        ckpt_every: int = 1,
        max_steps: int | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.ckpt_every = max(1, ckpt_every)
        self.max_steps = max_steps  # guard: end the process after this many recorded steps
        self._recorded = 0
        self.store = RunStore(out_dir)
        self.store.write_env(capture_env())
        self.store.update_meta(
            {
                "ckpt_every": self.ckpt_every,
                # Runs recorded with a different hash definition are never compared.
                "fingerprint_version": HASH_VERSION,
                "fingerprint": fingerprint_format(),
            }
        )
        self._loaders_written = -1
        self._in_step = False
        self._grad_hash: str | None = None
        # Values that could not be fingerprinted: field -> why. Recording must never break the
        # user's training, so such a value gets an "unhashable:" marker and is reported instead.
        self._unhashable: dict[str, str] = {}
        self._unhashable_saved = 0
        # Grads are usually zeroed inside the step, so grab them just before optimizer.step().
        optimizer.register_step_pre_hook(self._on_optimizer_step)

    def _hash(self, field: str, obj: object) -> str:
        try:
            return hash_nested(obj)
        except Exception as exc:  # noqa: BLE001  tracing must not crash the training run
            self._unhashable.setdefault(field, f"{type(exc).__name__}: {exc}")
            return unhashable_marker(exc)

    def _grads(self) -> list[torch.Tensor | None]:
        return [p.grad for p in self.model.parameters()]

    def _on_optimizer_step(self, *_: object) -> None:
        if self._in_step and self._grad_hash is None:
            self._grad_hash = self._hash("grad", self._grads())

    @contextmanager
    def step(self, step: int, batch: object = None) -> Iterator[None]:
        if self.max_steps is not None and self._recorded >= self.max_steps:
            raise SystemExit(0)
        t0 = time.perf_counter()
        rng = capture_rng_states()
        rng_hash = self._hash("rng", rng)
        batch_hash = self._hash("batch", batch) if batch is not None else None
        if step % self.ckpt_every == 0:
            self.store.save_checkpoint(
                step,
                {
                    "step": step,
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "rng": rng,
                    "batch": batch,
                },
            )

        # The step API has no loss argument, so record the first scalar that backward() runs on.
        loss: list[float] = []
        orig_backward = torch.Tensor.backward

        def backward(t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            if not loss and t.numel() == 1:
                loss.append(float(t.detach()))
            return orig_backward(t, *args, **kwargs)

        self._in_step, self._grad_hash = True, None
        setattr(torch.Tensor, "backward", backward)  # noqa: B010
        try:
            yield
        finally:
            setattr(torch.Tensor, "backward", orig_backward)  # noqa: B010
            self._in_step = False
        if len(_LOADERS) != self._loaders_written:
            self.store.update_meta({"dataloaders": [info.model_dump() for info in _LOADERS]})
            self._loaders_written = len(_LOADERS)
        record = StepRecord(
            step=step,
            loss=loss[0] if loss else None,
            batch_hash=batch_hash,
            rng_hash=rng_hash,
            param_hash=self._hash("param", self.model.state_dict()),
            grad_hash=self._grad_hash or self._hash("grad", self._grads()),
            optimizer_state_hash=self._hash("optimizer", self.optimizer.state_dict()),
            wall_time=time.perf_counter() - t0,
        )
        if len(self._unhashable) != self._unhashable_saved:
            self.store.update_meta({"unhashable": self._unhashable})
            self._unhashable_saved = len(self._unhashable)
        self.store.append_step(record)
        self._recorded += 1
