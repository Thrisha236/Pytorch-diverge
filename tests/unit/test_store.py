from pathlib import Path

import torch

from torch_diverge.env import capture_env
from torch_diverge.store import RunStore, StepRecord


def _rec(step: int) -> StepRecord:
    return StepRecord(
        step=step, loss=1.0 / (step + 1), batch_hash="b", rng_hash="r", param_hash="p",
        grad_hash="g", optimizer_state_hash="o", wall_time=0.01,
    )


def test_jsonl_roundtrip_and_append(tmp_path: Path) -> None:
    s = RunStore(tmp_path / "A")
    s.append_step(_rec(0))
    s.append_step(_rec(1))
    assert RunStore(tmp_path / "A").read_steps() == [_rec(0), _rec(1)]


def test_checkpoint_roundtrip_bit_exact(tmp_path: Path) -> None:
    s = RunStore(tmp_path)
    lin = torch.nn.Linear(3, 2)
    ckpt = {"step": 4, "model": lin.state_dict(), "batch": {"x": torch.randn(2, 3)}}
    s.save_checkpoint(4, ckpt)
    out = s.load_checkpoint(4)
    assert torch.equal(out["batch"]["x"], ckpt["batch"]["x"])
    for k, v in lin.state_dict().items():
        assert torch.equal(out["model"][k], v)


def test_checkpoint_steps_sorted(tmp_path: Path) -> None:
    s = RunStore(tmp_path)
    for i in (4, 0, 2):
        s.save_checkpoint(i, {"step": i})
    assert s.checkpoint_steps() == [0, 2, 4]


def test_env_and_meta(tmp_path: Path) -> None:
    s = RunStore(tmp_path)
    s.write_env(capture_env())
    s.write_meta({"ckpt_every": 3})
    assert s.read_env() == capture_env()
    assert s.read_meta() == {"ckpt_every": 3}
