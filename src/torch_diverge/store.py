"""On-disk run format: JSONL step records + .pt checkpoints (SPEC.md §6.3).

Layout of a run directory:
    env.json        environment capture
    meta.json       recorder settings (e.g. ckpt_every)
    steps.jsonl     one StepRecord per line
    ckpt/ckpt_<step>.pt
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel

from torch_diverge.env import EnvInfo


class StepRecord(BaseModel):
    step: int
    loss: float | None
    batch_hash: str | None
    rng_hash: str
    param_hash: str
    grad_hash: str
    optimizer_state_hash: str
    wall_time: float


class LoaderInfo(BaseModel):
    """What the recorder saw of a DataLoader's configuration (used to tell data causes apart)."""

    num_workers: int = 0
    has_worker_init_fn: bool = False
    has_generator: bool = False  # a generator was passed to the loader or its sampler
    shuffle: bool = False


class MissingRecordingError(FileNotFoundError):
    """A run directory holds no recording (usually: the script never called `td.auto`)."""


class RunStore:
    """A run directory. Directories are created when something is written, never on read, so
    comparing or reporting on a mistyped path leaves no stray directories behind."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.ckpt_dir = self.path / "ckpt"

    def _ensure_dir(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)

    def append_step(self, record: StepRecord) -> None:
        self._ensure_dir(self.path)
        with open(self.path / "steps.jsonl", "a", encoding="utf8") as f:
            f.write(record.model_dump_json() + "\n")

    def read_steps(self) -> list[StepRecord]:
        p = self.path / "steps.jsonl"
        if not p.exists():
            return []
        with open(p, encoding="utf8") as f:
            return [StepRecord.model_validate_json(line) for line in f if line.strip()]

    def write_env(self, env: EnvInfo) -> None:
        self._ensure_dir(self.path)
        (self.path / "env.json").write_text(env.model_dump_json(indent=2), encoding="utf8")

    def read_env(self) -> EnvInfo:
        try:
            text = (self.path / "env.json").read_text(encoding="utf8")
        except FileNotFoundError as exc:
            raise MissingRecordingError(
                f"No recording found in {self.path} (env.json is missing). Did the script call "
                "td.auto(model=..., optimizer=...) and wrap its training steps in td.step(...)?"
            ) from exc
        return EnvInfo.model_validate_json(text)

    def write_meta(self, meta: dict[str, Any]) -> None:
        self._ensure_dir(self.path)
        (self.path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf8")

    def read_meta(self) -> dict[str, Any]:
        meta: dict[str, Any] = json.loads((self.path / "meta.json").read_text(encoding="utf8"))
        return meta

    def update_meta(self, updates: dict[str, Any]) -> None:
        try:
            meta = self.read_meta()
        except FileNotFoundError:
            meta = {}
        self.write_meta({**meta, **updates})

    def fingerprint_version(self) -> int:
        """The hash definition this run was recorded with; runs without a stamp are format 1."""
        try:
            return int(self.read_meta().get("fingerprint_version", 1))
        except FileNotFoundError:
            return 1

    def read_loaders(self) -> list[LoaderInfo]:
        try:
            raw = self.read_meta().get("dataloaders", [])
        except FileNotFoundError:
            return []
        return [LoaderInfo.model_validate(item) for item in raw]

    def _ckpt_path(self, step: int) -> Path:
        return self.ckpt_dir / f"ckpt_{step:06d}.pt"

    def save_checkpoint(self, step: int, ckpt: dict[str, Any]) -> None:
        self._ensure_dir(self.ckpt_dir)
        torch.save(ckpt, self._ckpt_path(step))

    def load_checkpoint(self, step: int) -> dict[str, Any]:
        # Checkpoints hold numpy/python RNG states, so full unpickling is needed. Only load
        # checkpoints written by your own runs.
        out: dict[str, Any] = torch.load(
            self._ckpt_path(step), map_location="cpu", weights_only=False
        )
        return out

    def checkpoint_steps(self) -> list[int]:
        return sorted(int(p.stem.split("_")[1]) for p in self.ckpt_dir.glob("ckpt_*.pt"))
