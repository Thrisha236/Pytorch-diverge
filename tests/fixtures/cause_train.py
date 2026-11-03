"""Seeded-bug training script, one mode per cause in SPEC.md §7 (run with --cause NAME).

The data/seeding causes are real bugs. The op-level causes (cudnn, atomic, cublas, unknown)
cannot be reproduced on CPU, so each one simulates the GPU behaviour: a plain-attribute tensor
drawn from OS entropy per process feeds the suspect op, like a race in a real kernel, and it
turns to zeros when the relevant switch is on (cudnn.benchmark off, deterministic algorithms
on, CUBLAS_WORKSPACE_CONFIG set). Real GPU reproductions live in tests/gpu (phase P7).

Expected diagnosis:
  workers   DATA_WORKERS   random augmentation in DataLoader workers, nothing seeded
  shuffle   DATA_SHUFFLE   shuffle=True with no generator and no global seed
  seeding   SEEDING        dropout, nothing seeded
  cudnn     CUDNN_ALGO     convolution, cudnn.benchmark=True          (module blk)
  atomic    ATOMIC_ACCUM   aten::index_add_, fixed by deterministic mode
  atomic_raises            same op, but deterministic mode raises "no deterministic version"
  cublas    CUBLAS         aten::addmm, deterministic mode on, CUBLAS_WORKSPACE_CONFIG unset
  unknown   UNKNOWN_OP     aten::mul, not fixed by deterministic mode
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

import torch_diverge as td


def _noise(*shape: int) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng().standard_normal(shape).astype(np.float32)) * 1e-3


class Block(torch.nn.Module):
    """Holds the suspect op for the op-level causes."""

    def __init__(self, cause: str) -> None:
        super().__init__()
        self.cause = cause
        self.weight = torch.nn.Parameter(torch.randn(8, 8) * 0.1)
        self.noise = _noise(8)
        self.src = _noise(2, 8)
        self.scale = 1 + self.noise  # computed here so `forward` has no op ahead of the mul
        self.idx = torch.tensor([0, 1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cause = self.cause
        if cause == "cudnn":
            bias = self.noise if torch.backends.cudnn.benchmark else torch.zeros(8)
            out = F.conv1d(x.unsqueeze(-1), self.weight.unsqueeze(-1), bias=bias)
            return out.squeeze(-1)
        if cause in ("atomic", "atomic_raises"):
            src = self.src
            if torch.are_deterministic_algorithms_enabled():
                if cause == "atomic_raises":
                    raise RuntimeError(
                        "index_add_cuda_ does not have a deterministic implementation, but you "
                        "set 'torch.use_deterministic_algorithms(True)'."
                    )
                src = torch.zeros_like(src)
            return x.clone().index_add_(0, self.idx, src)
        if cause == "cublas":
            bias = torch.zeros(8) if os.environ.get("CUBLAS_WORKSPACE_CONFIG") else self.noise
            return torch.addmm(bias, x, self.weight)
        if cause == "unknown":
            return x * self.scale
        return x


class Net(torch.nn.Module):
    def __init__(self, cause: str) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 8)
        self.blk = Block(cause)
        self.drop = torch.nn.Dropout(0.5 if cause == "seeding" else 0.0)
        self.act = torch.nn.ReLU()
        self.fc2 = torch.nn.Linear(8, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.drop(self.blk(self.fc1(x)))))


class AugmentedData(torch.utils.data.Dataset):  # type: ignore[type-arg]
    def __init__(self, augment: bool) -> None:
        self.augment = augment

    def __len__(self) -> int:
        return 40

    def __getitem__(self, i: int) -> torch.Tensor:
        x = torch.full((4,), float(i)) / 40
        if self.augment:  # worker seeds come from torch's base seed, which is unseeded here
            x = x + torch.from_numpy(np.random.rand(4).astype(np.float32))
        return x


def batches(cause: str, steps: int, per_step: int = 5):  # type: ignore[no-untyped-def]
    if cause in ("workers", "shuffle"):
        loader = torch.utils.data.DataLoader(
            AugmentedData(augment=cause == "workers"),
            batch_size=per_step,
            shuffle=cause == "shuffle",
            num_workers=2 if cause == "workers" else 0,
            persistent_workers=cause == "workers",
        )
        yield from zip(range(steps), loader, strict=False)
    else:
        for step in range(steps):
            yield step, torch.randn(per_step, 4, generator=torch.Generator().manual_seed(step))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cause", required=True)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    cause = args.cause

    if cause in ("atomic", "atomic_raises", "cudnn", "cublas", "unknown"):
        # Seed everything so that only the simulated op-level non-determinism differs.
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
    if cause == "cudnn":
        torch.backends.cudnn.benchmark = True
    if cause == "cublas":
        torch.use_deterministic_algorithms(True)

    model = Net(cause)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    td.auto(model=model, optimizer=opt)
    for step, batch in batches(cause, args.steps):
        with td.step(step, batch=batch):
            loss = model(batch).pow(2).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()


if __name__ == "__main__":
    main()
