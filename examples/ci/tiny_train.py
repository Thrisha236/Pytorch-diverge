"""A tiny training loop used by the CI examples. Replace it with your own training code."""

from __future__ import annotations

import numpy as np
import torch

import torch_diverge as td


def train(steps: int, noise_step: int | None = None) -> None:
    """Train a small model for `steps` steps; seeds everything itself (see docs/ci.md).

    `noise_step` injects non-deterministic noise (OS entropy) into one gradient: a controlled
    stand-in for a real regression such as an unseeded dropout or a racing kernel.
    """
    np.random.seed(0)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    td.auto(model=model, optimizer=optimizer)
    entropy = np.random.default_rng()
    for step in range(steps):
        generator = torch.Generator().manual_seed(step)  # the data is reproducible by design
        batch = torch.randn(16, 8, generator=generator)
        target = torch.randn(16, 1, generator=generator)
        with td.step(step, batch=(batch, target)) as ctx:
            loss = torch.nn.functional.mse_loss(model(batch), target)
            ctx.record_loss(loss)
            loss.backward()
            if step == noise_step:
                noise = torch.from_numpy(entropy.standard_normal((1, 16)).astype(np.float32))
                model[2].weight.grad += 1e-3 * noise
            optimizer.step()
            optimizer.zero_grad()
