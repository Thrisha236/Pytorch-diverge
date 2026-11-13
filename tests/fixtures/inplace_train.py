"""Deterministic training script with an in-place activation (`ReLU(inplace=True)`)."""

from __future__ import annotations

import argparse

import torch

import torch_diverge as td


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--noise-step", type=int, default=-1)
    args = parser.parse_args()

    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.ReLU(inplace=True), torch.nn.Linear(8, 1)
    )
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
