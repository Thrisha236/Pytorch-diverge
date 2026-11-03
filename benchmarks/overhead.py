"""Measure torch-diverge overhead (SPEC.md §10) on a synthetic MLP, on this machine's CPU.

    python benchmarks/overhead.py            ->  benchmarks/overhead.json

Measures: coarse-mode slowdown per step (checkpoint every step and every 10), disk use per
step, the cost of the fine recorder on one step, and the wall time of a full two-process
replay. Run it on an otherwise idle machine; it says nothing about GPU training.
"""

import contextlib
import hashlib
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
import torch
from _common import FIXTURES, ROOT, machine_info, save

from torch_diverge.recorder import coarse as coarse_module
from torch_diverge.recorder.coarse import CoarseRecorder
from torch_diverge.recorder.fine import FineRecorder
from torch_diverge.replay import replay_step
from torch_diverge.verify import record_run

STEPS, WARMUP, BATCH, REPEATS = 40, 5, 128, 3


def _legacy_update(h: "hashlib._Hash", obj: object) -> None:
    """The original serial hasher (before chunked/parallel hashing), kept for A/B timing."""
    if isinstance(obj, torch.Tensor):
        c = obj.detach().to("cpu").contiguous()
        h.update(b"T" + str(c.dtype).encode() + str(tuple(c.shape)).encode())
        h.update(c.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        h.update(b"N" + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    elif isinstance(obj, Mapping):
        h.update(b"D" + str(len(obj)).encode())
        for k in sorted(obj, key=repr):
            h.update(repr(k).encode())
            _legacy_update(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(b"L" + str(len(obj)).encode())
        for v in obj:
            _legacy_update(h, v)
    else:
        h.update(b"R" + repr(obj).encode())


def legacy_hash_nested(obj: object) -> str:
    h = hashlib.blake2b(digest_size=16)
    _legacy_update(h, obj)
    return h.hexdigest()


@contextlib.contextmanager
def legacy_hashing(on: bool) -> Iterator[None]:
    original = coarse_module.hash_nested
    if on:
        coarse_module.hash_nested = legacy_hash_nested
    try:
        yield
    finally:
        coarse_module.hash_nested = original


def make_model() -> tuple[torch.nn.Module, torch.optim.Optimizer]:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(256, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, 10),
    )
    return model, torch.optim.Adam(model.parameters(), lr=1e-3)


def batch_for(step: int) -> torch.Tensor:
    return torch.randn(BATCH, 256, generator=torch.Generator().manual_seed(step))


def train_step(model: torch.nn.Module, opt: torch.optim.Optimizer, batch: torch.Tensor) -> None:
    model(batch).pow(2).mean().backward()
    opt.step()
    opt.zero_grad()


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def time_steps(recorder: CoarseRecorder | None, model: torch.nn.Module,
               opt: torch.optim.Optimizer) -> list[float]:
    times = []
    for step in range(STEPS):
        batch = batch_for(step)
        t0 = time.perf_counter()
        if recorder is None:
            train_step(model, opt, batch)
        else:
            with recorder.step(step, batch=batch):
                train_step(model, opt, batch)
        times.append(time.perf_counter() - t0)
    return times[WARMUP:]


def coarse(ckpt_every: int | None, legacy: bool = False) -> dict[str, float]:
    with legacy_hashing(legacy):
        return _coarse(ckpt_every)


def _coarse(ckpt_every: int | None) -> dict[str, float]:
    model, opt = make_model()
    tmp = Path(tempfile.mkdtemp(prefix="td-bench-"))
    try:
        rec = None if ckpt_every is None else CoarseRecorder(tmp, model, opt, ckpt_every=ckpt_every)
        times = time_steps(rec, model, opt)
        out = {"median_step_ms": statistics.median(times) * 1000}
        if ckpt_every is not None:
            out["disk_bytes_per_step"] = dir_bytes(tmp) / STEPS
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def fine_step() -> dict[str, float]:
    model, opt = make_model()
    fine = FineRecorder(model, opt)
    plain, recorded = [], []
    for i in range(8):
        batch = batch_for(i)
        t0 = time.perf_counter()
        train_step(model, opt, batch)
        plain.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        with fine.record():
            train_step(model, opt, batch)
        recorded.append(time.perf_counter() - t0)
    return {
        "plain_step_ms": statistics.median(plain[2:]) * 1000,
        "fine_step_ms": statistics.median(recorded[2:]) * 1000,
        "log_entries": len(fine.entries),
    }


def replay_wall_time() -> dict[str, float]:
    """Wall time of replay_step (two script launches, incl. interpreter + torch import)."""
    script = FIXTURES / "noisy_train.py"
    cmd = [sys.executable, str(script), "--steps", "3", "--noise-step", "1"]
    tmp = Path(tempfile.mkdtemp(prefix="td-bench-"))
    try:
        run = record_run(cmd, tmp / "A")
        t0 = time.perf_counter()
        replay_step(run, 1, cmd)
        return {"replay_step_wall_s": time.perf_counter() - t0}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def summarise(runs: list[dict[str, float]]) -> dict[str, float]:
    """Median of the per-run medians, with the spread across repeats."""
    times = [r["median_step_ms"] for r in runs]
    out = {"median_step_ms": statistics.median(times), "min_step_ms": min(times),
           "max_step_ms": max(times)}
    if "disk_bytes_per_step" in runs[0]:
        out["disk_bytes_per_step"] = statistics.median(r["disk_bytes_per_step"] for r in runs)
    return out


def main() -> None:
    model, _ = make_model()
    n_params = sum(p.numel() for p in model.parameters())
    configs = {
        "baseline": lambda: coarse(None),
        "coarse_ckpt_every_1": lambda: coarse(1),
        "coarse_ckpt_every_10": lambda: coarse(10),
        "legacy_hash_ckpt_every_1": lambda: coarse(1, legacy=True),
        "legacy_hash_ckpt_every_10": lambda: coarse(10, legacy=True),
    }
    runs: dict[str, list[dict[str, float]]] = {name: [] for name in configs}
    for _ in range(REPEATS):  # interleaved, so slow drift hits every config alike
        for name, fn in configs.items():
            runs[name].append(fn())
    summary = {name: summarise(r) for name, r in runs.items()}
    base = summary["baseline"]["median_step_ms"]
    for name, row in summary.items():
        if name != "baseline":
            row["slowdown_x"] = row["median_step_ms"] / base
            row["slowdown_min_x"] = row["min_step_ms"] / base
            row["slowdown_max_x"] = row["max_step_ms"] / base
    result = {
        "machine": machine_info(),
        "model": f"synthetic MLP 256-1024-1024-10, {n_params} parameters, Adam, batch {BATCH}",
        "steps_timed": STEPS - WARMUP,
        "repeats": REPEATS,
        **summary,
        "fine_single_step": fine_step(),
        "replay_two_process": replay_wall_time(),
    }
    save(ROOT / "benchmarks" / "overhead.json", result)


if __name__ == "__main__":
    main()
