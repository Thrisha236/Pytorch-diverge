"""Coarse recorder: cheap per-step records and checkpoints (SPEC.md §6.3).

A checkpoint saved for step k holds the state *before* step k runs (model, optimizer, RNG
states and the batch), which is exactly what the replayer needs to re-execute step k.
"""

from __future__ import annotations

import os
import random
import time
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from torch_diverge.capabilities import check_capabilities, unsupported
from torch_diverge.checkpoint import CHECKPOINT_FORMAT
from torch_diverge.context import StepContext
from torch_diverge.env import capture_env
from torch_diverge.fingerprint import (
    HASH_VERSION,
    fingerprint_format,
    hash_nested,
    unhashable_marker,
)
from torch_diverge.fixes import ENV_FIX, startup_applied
from torch_diverge.recorder import dispatch
from torch_diverge.state import (
    StateRegistry,
    add_loader_generator,
    default_registry,
    register_known,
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
        for generator in (self.generator, sampler_generator):
            if isinstance(generator, torch.Generator):
                add_loader_generator(generator)  # its state is part of every checkpoint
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
        registry: StateRegistry | None = None,
        scheduler: object = None,
        scaler: object = None,
        ema: object = None,
        state: Mapping[str, object] | None = None,
        save_batch: bool = True,
        include_grads: bool = False,
        capture_loss: Literal["auto", "explicit"] = "auto",
    ) -> None:
        if capture_loss not in ("auto", "explicit"):
            raise ValueError(f"capture_loss must be 'auto' or 'explicit', not {capture_loss!r}")
        self.capture_loss = capture_loss
        capabilities = check_capabilities(model, optimizer)
        for blocked in unsupported(capabilities):
            warnings.warn(
                f"torch-diverge: this run cannot be replayed ({blocked.name}: {blocked.detail}). "
                "Recording and comparing still work.",
                stacklevel=3,
            )
        self.model = model
        self.optimizer = optimizer
        self.registry = registry if registry is not None else default_registry
        register_known(self.registry, scheduler=scheduler, scaler=scaler, ema=ema, **(state or {}))
        self.save_batch = save_batch
        self.include_grads = include_grads  # also checkpoint .grad (for gradient accumulation)
        self.ckpt_every = max(1, ckpt_every)
        self.max_steps = max_steps  # guard: end the process after this many recorded steps
        self._recorded = 0
        self.store = RunStore(out_dir)
        self.store.write_env(capture_env())
        self.store.update_meta(
            {
                "ckpt_every": self.ckpt_every,
                "checkpoint_format": CHECKPOINT_FORMAT,
                "capabilities": [c.model_dump() for c in capabilities],
                **({"fix_applied": startup_applied()} if os.environ.get(ENV_FIX) else {}),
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
        self._skipped_saved: dict[str, str] = {}
        self._last_versions: tuple[int | None, ...] | None = None
        self._outside: list[int] = []  # steps that began after the model was changed outside td.step
        # Grads are usually zeroed inside the step, so grab them just before optimizer.step().
        self._hook: Any = optimizer.register_step_pre_hook(self._on_optimizer_step)

    def close(self) -> None:
        """Remove the optimizer hook. Safe to call more than once."""
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    def _hash(self, field: str, obj: object) -> str:
        try:
            return hash_nested(obj)
        except Exception as exc:  # noqa: BLE001  tracing must not crash the training run
            self._unhashable.setdefault(field, f"{type(exc).__name__}: {exc}")
            return unhashable_marker(exc)

    def _checkpoint(
        self, step: int, rng: dict[str, Any], batch: object, batch_hash: str | None
    ) -> None:
        """State *before* the step, in format 2. The batch is kept only when it is plain tensors
        and numbers (and `save_batch` is on); replay checks it against `batch_hash` either way."""
        captured = self.registry.capture(snapshot=False)  # written out right away: no copy needed
        ckpt: dict[str, Any] = {
            "step": step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rng": rng,
            "batch_hash": batch_hash,
            "state": captured.safe,
            "state_skipped": captured.skipped,
        }
        if self.save_batch and batch is not None:
            ckpt["batch"] = batch
        if self.include_grads:
            ckpt["grads"] = [p.grad for p in self.model.parameters()]
        self.store.save_checkpoint(step, ckpt, trusted=captured.trusted or None)
        if captured.skipped != self._skipped_saved:
            self.store.update_meta({"state_skipped": captured.skipped})
            self._skipped_saved = dict(captured.skipped)

    def _grads(self) -> list[torch.Tensor | None]:
        return [p.grad for p in self.model.parameters()]

    def _on_optimizer_step(self, *_: object) -> None:
        if self._in_step and self._grad_hash is None:
            self._grad_hash = self._hash("grad", self._grads())

    def _versions(self) -> tuple[int | None, ...]:
        """Version counters of the model's parameters and buffers: cheap, and they move whenever
        something writes to them through PyTorch (not through `.data` or NumPy views)."""
        return tuple(
            dispatch.tensor_version(t) for t in (*self.model.parameters(), *self.model.buffers())
        )

    @contextmanager
    def step(self, step: int, batch: object = None) -> Iterator[StepContext]:
        if self._in_step:
            raise RuntimeError(
                "td.step is not re-entrant: a step is already open. Close it before opening the next."
            )
        if self.max_steps is not None and self._recorded >= self.max_steps:
            raise SystemExit(0)
        versions = self._versions()
        if self._last_versions is not None and versions != self._last_versions:
            # Something changed the model between the end of the last step and the start of this
            # one (a manual weight edit, an EMA swap, a forward pass outside td.step). A replay
            # restores a checkpoint taken inside the step, so it cannot reproduce that.
            self._outside.append(step)
            self.store.update_meta({"outside_step_changes": list(self._outside)})
        ctx = StepContext(enabled=True)
        t0 = time.perf_counter()
        rng = capture_rng_states()
        rng_hash = self._hash("rng", rng)
        batch_hash = self._hash("batch", batch) if batch is not None else None
        if step % self.ckpt_every == 0:
            self._checkpoint(step, rng, batch, batch_hash)

        # Without `ctx.record_loss`, fall back to the first scalar that backward() runs on.
        loss: list[float] = []
        orig_backward = torch.Tensor.backward

        def backward(t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            if not loss and t.numel() == 1:
                loss.append(float(t.detach()))
            return orig_backward(t, *args, **kwargs)

        self._in_step, self._grad_hash = True, None
        patch = self.capture_loss == "auto"
        if patch:
            setattr(torch.Tensor, "backward", backward)  # noqa: B010
        try:
            yield ctx
        finally:
            if patch:
                setattr(torch.Tensor, "backward", orig_backward)  # noqa: B010
            self._in_step = False
            # Even after an aborted step: what that step changed is not "outside td.step".
            self._last_versions = self._versions()
        if len(_LOADERS) != self._loaders_written:
            self.store.update_meta({"dataloaders": [info.model_dump() for info in _LOADERS]})
            self._loaders_written = len(_LOADERS)
        record = StepRecord(
            step=step,
            loss=ctx.loss if ctx.explicit else (loss[0] if loss else None),
            batch_hash=batch_hash,
            rng_hash=rng_hash,
            param_hash=self._hash("param", self.model.state_dict()),
            grad_hash=self._grad_hash or self._hash("grad", self._grads()),
            optimizer_state_hash=self._hash("optimizer", self.optimizer.state_dict()),
            wall_time=time.perf_counter() - t0,
            extra_state_hash=(
                self._hash("extra_state", self.registry.collect())
                if self.registry.has_state()
                else None
            ),
        )
        if len(self._unhashable) != self._unhashable_saved:
            self.store.update_meta({"unhashable": self._unhashable})
            self._unhashable_saved = len(self._unhashable)
        self.store.append_step(record)
        self._recorded += 1
