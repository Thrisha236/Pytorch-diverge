"""A custom operator with a non-deterministic kernel, standing in for a racing GPU kernel.

`demo::flaky_scale(x)` returns x plus noise drawn from OS entropy inside the kernel. Its tensor
inputs, its arguments and the random-number state are identical in two runs while its output is
not, which is how an atomicAdd race or a non-deterministic cuDNN algorithm looks to torch-diverge.
This is a CPU simulation for the demonstration; it is not evidence about real GPU kernels.
"""

from __future__ import annotations

import numpy as np
import torch


@torch.library.custom_op("demo::flaky_scale", mutates_args=())
def flaky_scale(x: torch.Tensor) -> torch.Tensor:
    noise = np.random.default_rng().standard_normal(tuple(x.shape)).astype(np.float32)
    return x + torch.from_numpy(noise).to(x.dtype) * 1e-4


@flaky_scale.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _setup(ctx: object, inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
    return None


def _backward(ctx: object, grad: torch.Tensor) -> torch.Tensor:
    return grad


flaky_scale.register_autograd(_backward, setup_context=_setup)
