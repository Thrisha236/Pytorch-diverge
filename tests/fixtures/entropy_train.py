"""Training script with a non-deterministic *operation*, for causal-analysis tests.

At `--noise-step` the `noise` module draws its noise with `torch.randn` from a generator seeded by
OS entropy. That op has no tensor inputs, so (like a racing GPU kernel) a difference in its output
cannot be explained by anything earlier: it is the introducer, and the add, the activation and the
second layer after it only carry the difference. Expected: module `noise`, op `aten::randn`.
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch

import torch_diverge as td


class Noise(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.active = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return x
        g = torch.Generator().manual_seed(int.from_bytes(os.urandom(4), "little"))
        return x + torch.randn(x.shape[-1], generator=g) * 1e-3


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8)
        self.noise = Noise()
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
