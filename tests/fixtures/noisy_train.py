"""Standalone training script with an injected non-deterministic op, for replay tests.

`NoisyAdd` adds noise drawn from OS entropy when it is switched on for one step. The noise lives
in a plain attribute (not a buffer, not the global RNG), so neither checkpoints nor RNG restore
can make it repeat: every process gets different noise, like a race in a real GPU kernel.
The expected localisation is module `noise`, op `aten::add`, forward pass, at --noise-step.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch

import torch_diverge as td


class NoisyAdd(torch.nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        draw = np.random.default_rng().standard_normal(features).astype(np.float32)
        self.noise = torch.from_numpy(draw) * 1e-3
        self.active = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.noise if self.active else x


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8)
        self.noise = NoisyAdd(8)
        self.act = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.noise(self.fc1(x))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--noise-step", type=int, default=-1)
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    model = Net()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    td.auto(model=model, optimizer=opt)
    for step in range(args.steps):
        batch = torch.randn(5, 4, generator=torch.Generator().manual_seed(step))
        model.noise.active = step == args.noise_step
        with td.step(step, batch=batch):
            loss = model(batch).pow(2).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()


if __name__ == "__main__":
    main()
