"""A small CNN trained on synthetic images, with a bug you can switch on.

    --bug none     fully seeded: two runs are bitwise identical
    --bug seed     the weights are initialised without a seed: two runs diverge from step 0
    --bug kernel   at --bug-step a non-deterministic operator runs inside the model: the runs agree
                   until that step, then diverge

Run it under torch-diverge with the commands in docs/demo.md.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F
from flaky_op import flaky_scale

import torch_diverge as td


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 4, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(4, 8, 3, padding=1)
        self.head = torch.nn.Linear(8, 3)
        self.flaky = False  # switched on at the bug step

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.mean(dim=(2, 3))
        if self.flaky:
            x = flaky_scale(x)  # the non-deterministic kernel
        return self.head(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bug", choices=("none", "seed", "kernel"), default="none")
    parser.add_argument("--bug-step", type=int, default=3)
    parser.add_argument("--steps", type=int, default=6)
    args = parser.parse_args()

    if args.bug != "seed":  # the seed bug is exactly this missing block
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)

    model = Net()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    td.auto(model=model, optimizer=opt)

    data = torch.Generator().manual_seed(123)  # the data is always reproducible
    for step in range(args.steps):
        images = torch.randn(16, 1, 8, 8, generator=data)
        labels = torch.randint(0, 3, (16,), generator=data)
        model.flaky = args.bug == "kernel" and step == args.bug_step
        with td.step(step, batch=(images, labels)) as ctx:
            loss = F.cross_entropy(model(images), labels)
            ctx.record_loss(loss)
            loss.backward()
            opt.step()
            opt.zero_grad()
        print(f"step {step} loss {float(loss):.6f}")


if __name__ == "__main__":
    main()
