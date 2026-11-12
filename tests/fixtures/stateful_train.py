"""Deterministic training script whose result depends on state outside the model and optimizer.

It uses a learning-rate scheduler, a NumPy Generator that scales the batch, an
accumulation counter and an EMA copy of the model. If any of them were not restored by a replay,
the replayed step would not match the recording. `--noise-step` makes one step non-deterministic.
"""

from __future__ import annotations

import argparse
import copy
import random

import numpy as np
import torch

import torch_diverge as td


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--noise-step", type=int, default=-1)
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    ema = copy.deepcopy(model)
    rng = np.random.default_rng(123)
    accumulated = [0]

    td.auto(model=model, optimizer=opt, scheduler=sched, ema=ema)
    td.register_state("numpy_rng", rng)
    td.register_state(
        "accumulated",
        get=lambda: accumulated[0],
        set=lambda value: accumulated.__setitem__(0, value),
    )

    for step in range(args.steps):
        batch = torch.randn(5, 4, generator=torch.Generator().manual_seed(step))
        scale = float(rng.uniform(0.5, 1.5))
        if step == args.noise_step:
            scale += float(np.random.default_rng().standard_normal()) * 1e-3  # OS entropy
        with td.step(step, batch=batch):
            loss = (model(batch * scale) - 1.0).pow(2).mean() + 0.01 * accumulated[0]
            loss.backward()
            opt.step()
            opt.zero_grad()
            sched.step()
            accumulated[0] += 1
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters(), strict=True):
                    pe.mul_(0.9).add_(p, alpha=0.1)


if __name__ == "__main__":
    main()
