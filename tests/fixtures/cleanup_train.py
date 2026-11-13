"""Training script with `finally` and `atexit` handlers that write a marker file.

Used to show that a replay (one step re-run, then the process ends) never runs user cleanup code
that could overwrite files: the handlers must run when the script is recorded and not when a step
is replayed.
"""

from __future__ import annotations

import argparse
import atexit
from pathlib import Path

import torch

import torch_diverge as td


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--marker", required=True)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    marker = Path(args.marker)

    state = {"finally": False, "atexit": False}

    def write() -> None:
        marker.write_text("+".join(k for k, v in state.items() if v), encoding="utf8")

    def at_exit() -> None:
        state["atexit"] = True
        write()

    atexit.register(at_exit)

    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    td.auto(model=model, optimizer=opt)
    try:
        for step in range(args.steps):
            batch = torch.ones(2, 3) * (step + 1)
            with td.step(step, batch=batch) as ctx:
                loss = model(batch).pow(2).mean()
                ctx.record_loss(loss)
                loss.backward()
                opt.step()
                opt.zero_grad()
    finally:
        state["finally"] = True
        write()


if __name__ == "__main__":
    main()
