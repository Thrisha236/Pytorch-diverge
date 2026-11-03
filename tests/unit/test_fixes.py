import json
import os
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import torch_diverge as td
from torch_diverge import fixes
from torch_diverge.classify import Cause
from torch_diverge.fixes import Fix, fix_env, fix_for
from torch_diverge.recorder import coarse
from torch_diverge.recorder.coarse import ENV_OUT, CoarseRecorder
from torch_diverge.store import RunStore


@pytest.fixture
def restore_torch_state() -> Iterator[None]:
    det = torch.are_deterministic_algorithms_enabled()
    bench, cudnn_det = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
    init = DataLoader.__init__
    yield
    torch.use_deterministic_algorithms(det)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = bench, cudnn_det
    DataLoader.__init__ = init  # type: ignore[method-assign]


def test_fix_for_each_cause() -> None:
    assert fix_for(Cause.ENV) is None and fix_for(Cause.DATA) is None
    seeding = fix_for(Cause.SEEDING)
    assert seeding is not None and seeding.seed_everything
    workers = fix_for(Cause.DATA_WORKERS)
    assert workers is not None and workers.seed_loader_workers and workers.seed_loader_generator
    shuffle = fix_for(Cause.DATA_SHUFFLE)
    assert shuffle is not None and shuffle.seed_loader_generator and not shuffle.seed_loader_workers
    cudnn = fix_for(Cause.CUDNN_ALGO)
    assert cudnn is not None and cudnn.cudnn_deterministic
    for cause in (Cause.ATOMIC_ACCUM, Cause.UNKNOWN_OP):
        f = fix_for(cause)
        assert f is not None and f.deterministic_algorithms
    cublas = fix_for(Cause.CUBLAS)
    assert cublas is not None and cublas.cublas_workspace_config == ":4096:8"


def test_fix_env_roundtrip() -> None:
    fix = Fix(seed_everything=True, cublas_workspace_config=":4096:8")
    env = fix_env(fix, {"PYTHONPATH": "/existing"})
    assert Fix.model_validate(json.loads(env[fixes.ENV_FIX])) == fix
    assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    site_dir, _, rest = env["PYTHONPATH"].partition(os.pathsep)
    assert (Path(site_dir) / "sitecustomize.py").exists() and rest == "/existing"


def test_seed_everything_makes_all_rngs_repeatable() -> None:
    def draw() -> tuple[float, float, float]:
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    fixes.seed_everything(3)
    a = draw()
    fixes.seed_everything(3)
    assert draw() == a


def test_dataloader_patch_seeds_shuffle_and_workers(restore_torch_state: None) -> None:
    fixes.apply_startup(Fix(seed_loader_generator=True, seed_loader_workers=True))
    ds = list(range(20))
    orders = [[int(b) for b in DataLoader(ds, batch_size=1, shuffle=True)] for _ in range(2)]
    assert orders[0] == orders[1]
    loader = DataLoader(ds, num_workers=2)
    assert loader.worker_init_fn is fixes.worker_init_fn
    own = DataLoader(ds, num_workers=2, worker_init_fn=print)  # user's choice is kept
    assert own.worker_init_fn is print


def test_runtime_flags(restore_torch_state: None) -> None:
    fixes.apply_runtime_flags(Fix(deterministic_algorithms=True, cudnn_deterministic=True))
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic


def test_auto_reapplies_flags_after_user_code(
    monkeypatch: pytest.MonkeyPatch, restore_torch_state: None
) -> None:
    monkeypatch.setenv(fixes.ENV_FIX, Fix(cudnn_deterministic=True).model_dump_json())
    monkeypatch.delenv(ENV_OUT, raising=False)
    monkeypatch.setattr(td, "_recorder", None)
    torch.backends.cudnn.benchmark = True  # the user's script turns it on...
    m = torch.nn.Linear(1, 1)
    td.auto(model=m, optimizer=torch.optim.SGD(m.parameters(), lr=0.1))
    assert not torch.backends.cudnn.benchmark  # ...and the fix wins


def test_loader_probe_records_config_in_meta(tmp_path: Path, restore_torch_state: None) -> None:
    coarse._LOADERS.clear()
    coarse.install_loader_probe()
    DataLoader(list(range(8)), shuffle=True, num_workers=0)
    DataLoader(list(range(8)), num_workers=2, worker_init_fn=print, generator=torch.Generator())
    m = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    rec = CoarseRecorder(tmp_path, m, opt)
    with rec.step(0, batch=torch.ones(1)):
        pass
    a, b = RunStore(tmp_path).read_loaders()
    assert (a.shuffle, a.num_workers, a.has_generator) == (True, 0, False)
    assert (b.shuffle, b.num_workers, b.has_worker_init_fn, b.has_generator) == (
        False, 2, True, True,
    )
