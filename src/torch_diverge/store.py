"""On-disk run format: JSONL step records + .pt checkpoints (SPEC.md §6.3).

Layout of a run directory:
    env.json        environment capture
    meta.json       recorder settings (e.g. ckpt_every)
    steps.jsonl     one StepRecord per line
    ckpt/ckpt_<step>.pt
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict

from torch_diverge.checkpoint import (
    CHECKPOINT_FORMAT,
    UnsafeStateError,
    decode_rng,
    encode_rng,
    unsafe_reason,
)
from torch_diverge.env import EnvInfo


class StepRecord(BaseModel):
    # A NaN or infinite loss must survive the JSON file: the default writes it as null, which is
    # indistinguishable from "no loss recorded".
    model_config = ConfigDict(ser_json_inf_nan="constants")

    step: int
    loss: float | None
    batch_hash: str | None
    rng_hash: str
    param_hash: str
    grad_hash: str
    optimizer_state_hash: str
    wall_time: float
    # Fingerprint of the registered extra state (scheduler, scaler, EMA, ...); None when nothing is
    # registered, and for runs recorded before this field existed.
    extra_state_hash: str | None = None


class LoaderInfo(BaseModel):
    """What the recorder saw of a DataLoader's configuration (used to tell data causes apart)."""

    num_workers: int = 0
    has_worker_init_fn: bool = False
    has_generator: bool = False  # a generator was passed to the loader or its sampler
    shuffle: bool = False
    # Whether the loader's seeding was verified. Reading its configuration cannot show that: a
    # worker_init_fn or generator that exists may seed nothing. Always "unknown" when recorded.
    seed_behaviour: str = "unknown"

    def describe(self) -> str:
        """What is known about the loader, without calling a hook proof of seeding."""
        facts = [
            f"{self.num_workers} worker(s)",
            "generator present" if self.has_generator else "generator absent",
            "worker_init_fn present" if self.has_worker_init_fn else "worker_init_fn absent",
            "shuffles" if self.shuffle else "no shuffle",
        ]
        note = (
            "seed behaviour not verified (a hook or generator that exists may not seed anything)"
            if self.seed_behaviour == "unknown"
            else f"seed behaviour {self.seed_behaviour}"
        )
        return f"{', '.join(facts)}; {note}"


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

    def checkpoint_format(self) -> int:
        """The checkpoint layout this run was recorded with; runs without a stamp are format 1."""
        try:
            return int(self.read_meta().get("checkpoint_format", 1))
        except FileNotFoundError:
            return 1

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

    def _trusted_path(self, step: int) -> Path:
        return self.ckpt_dir / f"trusted_{step:06d}.pt"

    def save_checkpoint(
        self, step: int, ckpt: dict[str, Any], trusted: dict[str, Any] | None = None
    ) -> None:
        """Write a format-2 checkpoint: only tensors and plain values; the rest is dropped and
        listed under `dropped` so a replay can say what is missing. `trusted` values are pickled
        into a separate file that is only read on request."""
        self._ensure_dir(self.ckpt_dir)
        out = dict(ckpt)
        if "rng" in out:
            out["rng"] = encode_rng(out["rng"])
        dropped: dict[str, str] = {}
        for key in list(out):
            reason = unsafe_reason(out[key])
            if reason:
                dropped[key] = reason
                del out[key]
        out["format"] = CHECKPOINT_FORMAT
        if dropped:
            out["dropped"] = dropped
        if trusted:
            out["trusted_names"] = sorted(trusted)
            self._atomic_save(trusted, self._trusted_path(step))
        self._atomic_save(out, self._ckpt_path(step))

    @staticmethod
    def _atomic_save(obj: Any, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, path)  # a crash never leaves a half-written checkpoint under its name

    def load_checkpoint(self, step: int, trust: bool = False) -> dict[str, Any]:
        """Read a checkpoint without unpickling objects (`weights_only=True`).

        The pickled `trusted` state, if any, is only read when `trust` is set.
        """
        path = self._ckpt_path(step)
        if not path.exists():
            raise FileNotFoundError(path)
        try:
            out: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise UnsafeStateError(
                f"{path.name} could not be read in safe mode ({type(exc).__name__}). It was "
                "written by an older torch-diverge, is damaged, or holds objects that are not "
                "plain tensors and numbers. Checkpoints are never loaded with unrestricted "
                "unpickling; record the run again."
            ) from exc
        if "rng" in out:
            out["rng"] = decode_rng(out["rng"])
        if trust and self._trusted_path(step).exists():
            out["trusted_state"] = torch.load(  # explicit opt-in: the user vouches for this file
                self._trusted_path(step), map_location="cpu", weights_only=False
            )
        return out

    def checkpoint_steps(self) -> list[int]:
        """Steps that have a checkpoint; files whose names are not `ckpt_<digits>.pt` are ignored."""
        steps = []
        for p in self.ckpt_dir.glob("ckpt_*.pt"):
            digits = p.stem.removeprefix("ckpt_")
            if digits.isascii() and digits.isdigit() and p.is_file():
                steps.append(int(digits))
        return sorted(steps)
