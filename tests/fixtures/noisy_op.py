"""A custom operator whose kernel is non-deterministic: `tdtest::noisy_add(x)` returns x plus noise
drawn from OS entropy inside the kernel. Its tensor inputs, arguments and generator state are
identical in two runs while its output differs, which is what a racing GPU kernel looks like to the
tracer. (An op that draws from a `torch.Generator` is not a model of that: the generator's state is
an input, and the analysis compares it.)

Importing this module registers the operator; do it once per process.
"""

from __future__ import annotations

import numpy as np
import torch


@torch.library.custom_op("tdtest::noisy_add", mutates_args=())
def noisy_add(x: torch.Tensor) -> torch.Tensor:
    draw = np.random.default_rng().standard_normal(tuple(x.shape)).astype(np.float32)
    return x + torch.from_numpy(draw).to(x.dtype) * 1e-3


@noisy_add.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _setup(ctx: object, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
    return None


def _backward(ctx: object, grad: torch.Tensor) -> torch.Tensor:
    return grad


noisy_add.register_autograd(_backward, setup_context=_setup)
