import random
from pathlib import Path

import numpy as np
import pytest
import torch

import torch_diverge as td
from torch_diverge.fingerprint import hash_nested
from torch_diverge.recorder.coarse import (
    ENV_CKPT_EVERY,
    ENV_OUT,
    CoarseRecorder,
    capture_rng_states,
    restore_rng_states,
)
from torch_diverge.store import RunStore


def _seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _train(out: Path, steps: int = 4, seed: int = 0, ckpt_every: int = 1, data_seed: int = 1):
    _seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Dropout(0.5),
                                torch.nn.Linear(8, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    rec = CoarseRecorder(out, model, opt, ckpt_every=ckpt_every)
    g = torch.Generator().manual_seed(data_seed)
    for i in range(steps):
        batch = torch.randn(5, 4, generator=g)
        with rec.step(i, batch=batch):
            loss = model(batch).pow(2).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
    return RunStore(out).read_steps()


def test_records_every_step(tmp_path: Path) -> None:
    recs = _train(tmp_path, steps=4)
    assert [r.step for r in recs] == [0, 1, 2, 3]
    for r in recs:
        assert r.loss is not None and r.loss > 0
        assert all([r.batch_hash, r.rng_hash, r.param_hash, r.grad_hash, r.optimizer_state_hash])
        assert r.wall_time >= 0
    assert len({r.param_hash for r in recs}) == 4  # params change every step
    assert (tmp_path / "env.json").exists()


def test_identical_runs_identical_hashes(tmp_path: Path) -> None:
    a = _train(tmp_path / "A")
    b = _train(tmp_path / "B")
    for x, y in zip(a, b):
        assert x.model_copy(update={"wall_time": 0}) == y.model_copy(update={"wall_time": 0})


def test_seed_change_changes_rng_and_params(tmp_path: Path) -> None:
    a = _train(tmp_path / "A", seed=0)
    b = _train(tmp_path / "B", seed=1)
    assert a[0].rng_hash != b[0].rng_hash
    assert a[0].param_hash != b[0].param_hash


def test_batch_change_changes_batch_hash(tmp_path: Path) -> None:
    a = _train(tmp_path / "A", data_seed=1)
    b = _train(tmp_path / "B", data_seed=2)
    assert a[0].batch_hash != b[0].batch_hash
    assert a[0].rng_hash == b[0].rng_hash  # same seed, only data differs


def test_ckpt_every(tmp_path: Path) -> None:
    _train(tmp_path, steps=5, ckpt_every=2)
    assert RunStore(tmp_path).checkpoint_steps() == [0, 2, 4]
    assert RunStore(tmp_path).read_meta()["ckpt_every"] == 2


def test_checkpoint_replays_step_bit_exactly(tmp_path: Path) -> None:
    recs = _train(tmp_path, steps=4)
    ck = RunStore(tmp_path).load_checkpoint(2)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Dropout(0.5),
                                torch.nn.Linear(8, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    restore_rng_states(ck["rng"])
    assert hash_nested(capture_rng_states()) == recs[2].rng_hash
    assert hash_nested(ck["batch"]) == recs[2].batch_hash
    loss = model(ck["batch"]).pow(2).mean()
    loss.backward()
    opt.step()
    assert hash_nested(model.state_dict()) == recs[2].param_hash
    assert hash_nested(opt.state_dict()) == recs[2].optimizer_state_hash
    assert float(loss.detach()) == recs[2].loss


def test_grad_hash_taken_before_zero_grad(tmp_path: Path) -> None:
    recs = _train(tmp_path)
    empty = hash_nested([None] * 4)
    assert all(r.grad_hash != empty for r in recs)


def test_backward_patch_restored(tmp_path: Path) -> None:
    orig = torch.Tensor.backward
    _train(tmp_path)
    assert torch.Tensor.backward is orig


def test_auto_noop_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_OUT, raising=False)
    monkeypatch.setattr(td, "_recorder", None)
    m = torch.nn.Linear(1, 1)
    td.auto(model=m, optimizer=torch.optim.SGD(m.parameters(), lr=0.1))
    with td.step(0, batch=torch.ones(1)):
        pass
    assert td._recorder is None


def test_auto_with_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(ENV_OUT, str(tmp_path))
    monkeypatch.setenv(ENV_CKPT_EVERY, "1")
    monkeypatch.setattr(td, "_recorder", None)
    m = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    td.auto(model=m, optimizer=opt)
    x = torch.ones(3, 2)
    with td.step(0, batch=x):
        m(x).sum().backward()
        opt.step()
        opt.zero_grad()
    assert len(RunStore(tmp_path).read_steps()) == 1


def test_max_steps_guard_exits_after_n_steps(tmp_path: Path) -> None:
    m = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    rec = CoarseRecorder(tmp_path, m, opt, max_steps=2)
    for i in range(2):
        with rec.step(i, batch=torch.ones(1)):
            pass
    with pytest.raises(SystemExit) as exc, rec.step(2, batch=torch.ones(1)):
        pytest.fail("the body of a step past the limit must not run")
    assert exc.value.code == 0
    assert len(RunStore(tmp_path).read_steps()) == 2
