"""Real GPU non-determinism, nothing simulated (run with --cause atomic|cudnn).

  atomic  A GNN-style neighbourhood sum: x[src] scattered into nodes with Tensor.index_add_.
          Many edges share a destination node, and float32 atomicAdd on CUDA adds them in a
          scheduling-dependent order, so the result differs from run to run.
          Expected diagnosis: ATOMIC_ACCUM, module `agg`, op aten::index_add_.
  cudnn   Two convolutions with torch.backends.cudnn.benchmark=True (algorithm autotuning) and
          cudnn.deterministic=False. Whether two runs actually differ depends on the GPU and
          the cuDNN version, so a divergence is likely but not guaranteed.
          Expected diagnosis when it happens: CUDNN_ALGO on a convolution op.

Use --device cpu only as a smoke test of this script; CPU runs are not expected to diverge.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch

import torch_diverge as td

N_NODES, N_EDGES, FEATURES = 2000, 200_000, 64


class Aggregate(torch.nn.Module):
    """Sum each node's incoming messages (the scatter-add at the heart of most GNN layers)."""

    def __init__(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("src", src, persistent=False)
        self.register_buffer("dst", dst, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x).index_add_(0, self.dst, x[self.src])


class GNN(torch.nn.Module):
    def __init__(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        super().__init__()
        self.lin1 = torch.nn.Linear(FEATURES, FEATURES)
        self.agg = Aggregate(src, dst)
        self.act = torch.nn.ReLU()
        self.lin2 = torch.nn.Linear(FEATURES, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.agg(self.lin1(x))))


class ConvNet(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 32, 3, padding=1)
        self.act = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv2d(32, 32, 3, padding=1)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.fc = torch.nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv2(self.act(self.conv1(x))))
        return self.fc(self.pool(h).flatten(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cause", choices=["atomic", "cudnn"], required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; use --device cpu for a smoke test")

    # Seed everything, so any difference between two runs comes from the kernels.
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = torch.device(args.device)

    edge_gen = torch.Generator().manual_seed(123)
    if args.cause == "atomic":
        src = torch.randint(0, N_NODES, (N_EDGES,), generator=edge_gen).to(device)
        dst = torch.randint(0, N_NODES, (N_EDGES,), generator=edge_gen).to(device)
        model: torch.nn.Module = GNN(src, dst).to(device)
        shape = (N_NODES, FEATURES)
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        model = ConvNet().to(device)
        shape = (64, 3, 64, 64)

    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    td.auto(model=model, optimizer=opt)
    for step in range(args.steps):
        data_gen = torch.Generator().manual_seed(step)
        batch = torch.randn(shape, generator=data_gen).to(device)
        with td.step(step, batch=batch):
            loss = model(batch).pow(2).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()


if __name__ == "__main__":
    main()
