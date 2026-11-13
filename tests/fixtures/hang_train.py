"""Training script that hangs forever at the replayed step (and trains normally when recorded).

It writes its process id before importing torch and a marker when it reaches the step, so a test can
prove the hang happened at the step and that the process was really killed afterwards.
"""

import argparse
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--pidfile", required=True)
parser.add_argument("--reached", required=True)
parser.add_argument("--mode", choices=("hang", "interrupt"), default="hang")
args = parser.parse_args()
with open(args.pidfile, "w", encoding="utf8") as handle:
    handle.write(str(os.getpid()))

import torch

import torch_diverge as td

REPLAYING = bool(os.environ.get("TORCH_DIVERGE_REPLAY_RUN"))
TARGET = int(os.environ.get("TORCH_DIVERGE_REPLAY_STEP", "-1"))

torch.manual_seed(0)
model = torch.nn.Linear(3, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
td.auto(model=model, optimizer=opt)
for step in range(3):
    batch = torch.ones(2, 3) * (step + 1)
    with td.step(step, batch=batch) as ctx:
        if REPLAYING and step == TARGET:
            with open(args.reached, "w", encoding="utf8") as handle:
                handle.write("reached")
            if args.mode == "interrupt":
                raise KeyboardInterrupt
            sys.stdout.flush()
            time.sleep(300)  # killed long before this ends
        loss = model(batch).pow(2).mean()
        ctx.record_loss(loss)
        loss.backward()
        opt.step()
        opt.zero_grad()
