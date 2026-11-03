"""Seeded-fault toy training run on CPU, used by the comparator tests.

Each knob injects one kind of fault so tests know the right answer in advance:
  - data_seed / data_flip_step: different batches (DATA)
  - seed: different global RNG state at startup (SEEDING)
  - noise_step / noise_seed: unseeded noise added to a gradient inside one step, drawn from a
    private generator so the global RNG state is untouched (in-step non-determinism)
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from torch_diverge.recorder import coarse


def run(
    out: Path,
    steps: int = 6,
    seed: int = 0,
    data_seed: int = 1,
    data_flip_step: int | None = None,
    noise_step: int | None = None,
    noise_seed: int = 0,
    ckpt_every: int = 1,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(8, 1)
    )
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    rec = coarse.CoarseRecorder(out, model, opt, ckpt_every=ckpt_every)
    data_gen = torch.Generator().manual_seed(data_seed)
    noise_gen = torch.Generator().manual_seed(noise_seed)
    for i in range(steps):
        if data_flip_step is not None and i == data_flip_step:
            data_gen = torch.Generator().manual_seed(data_seed + 1000)
        batch = torch.randn(5, 4, generator=data_gen)
        with rec.step(i, batch=batch):
            loss = model(batch).pow(2).mean()
            loss.backward()
            if noise_step == i:
                p = next(model.parameters())
                assert p.grad is not None
                p.grad += 1e-3 * torch.randn(p.grad.shape, generator=noise_gen)
            opt.step()
            opt.zero_grad()
    return out
