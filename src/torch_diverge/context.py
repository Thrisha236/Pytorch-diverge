"""The object `td.step(...)` hands to the training loop.

    with td.step(step, batch=batch) as ctx:
        loss = model(batch).loss
        ctx.record_loss(loss)       # optional, explicit, exact
        loss.backward()

Without `record_loss` the recorder falls back to noting the first scalar that `.backward()` runs on
(`capture_loss="auto"`, the default). That fallback patches `Tensor.backward` for the duration of
the step; `td.auto(..., capture_loss="explicit")` turns the patch off and records only what the
loop reports. When nothing is recording, `record_loss` does nothing and never touches the loss (so
it costs no GPU synchronisation).
"""

from __future__ import annotations

import numbers

import torch


def loss_as_float(loss: object) -> float:
    """A loss as a Python float; anything that is not a single number is refused."""
    if isinstance(loss, torch.Tensor):
        if loss.is_complex():
            raise ValueError("record_loss expects a real number, got a complex tensor")
        if loss.numel() != 1:
            raise ValueError(
                f"record_loss expects a single number or a one-element tensor, got a tensor of "
                f"shape {tuple(loss.shape)}"
            )
        return float(loss.detach())  # the one place that waits for the GPU
    if isinstance(loss, numbers.Real) and not isinstance(loss, bool):
        return float(loss)  # int, float, NumPy scalars
    size = getattr(loss, "size", None)
    if size == 1 and hasattr(loss, "item") and not isinstance(loss, (str, bytes)):
        try:  # a one-element NumPy array
            return float(loss.item())
        except (TypeError, ValueError):
            pass
    raise ValueError(
        f"record_loss expects a single number or a one-element tensor, got {type(loss).__name__}"
    )


class StepContext:
    """Handle for one training step. Safe to use whether or not a recorder is active."""

    def __init__(self, enabled: bool = False) -> None:
        self._enabled = enabled
        self.loss: float | None = None
        self.explicit = False

    def record_loss(self, loss: object) -> None:
        """Record this step's loss. If called more than once in a step the last value is kept; with
        a GradScaler, pass the unscaled loss if that is the one you want compared."""
        if not self._enabled:
            return
        self.loss = loss_as_float(loss)
        self.explicit = True
