"""Deterministic training script whose in-place operations are written inside forward().

No module has `inplace=True`, so nothing can be seen in advance: `F.relu(x, inplace=True)` is a
plain function call. The first replay fails on a module backward hook and is repeated with tensor
hooks.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

import torch_diverge as td


class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 4)
        self.fc2 = torch.nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x), inplace=True)  # functional, so no module has inplace=True
        return self.fc2(h + x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()

    torch.manual_seed(0)
    model = Net()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    td.auto(model=model, optimizer=opt)
    for step in range(args.steps):
        batch = torch.randn(5, 4, generator=torch.Generator().manual_seed(step))
        with td.step(step, batch=batch) as ctx:
            loss = model(batch).pow(2).mean()
            ctx.record_loss(loss)
            loss.backward()
            opt.step()
            opt.zero_grad()


if __name__ == "__main__":
    main()
