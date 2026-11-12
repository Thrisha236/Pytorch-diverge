"""P2 acceptance: every saved component is restored to *equal* values through a real checkpoint file,
and the comparison sees a difference in each recorded field without confusing a missing value, a
NaN and a value that could not be fingerprinted.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from torch_diverge.compare import compare_runs
from torch_diverge.env import capture_env, diff_env
from torch_diverge.fingerprint import HASH_VERSION, hash_nested
from torch_diverge.recorder.coarse import (
    CoarseRecorder,
    capture_rng_states,
    install_loader_probe,
)
from torch_diverge.replay import ReplayRecorder
from torch_diverge.state import StateRegistry
from torch_diverge.store import RunStore, StepRecord


class _Sampler:
    """A sampler that can say where it is (the `state_dict` convention used by stateful loaders)."""

    def __init__(self) -> None:
        self.position = 0

    def state_dict(self) -> dict[str, int]:
        return {"position": self.position}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.position = state["position"]


def _world(seed: int = 0) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 6), torch.nn.BatchNorm1d(6), torch.nn.ReLU(), torch.nn.Linear(6, 1)
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    return {
        "model": model,
        "opt": opt,
        "sched": torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5),
        "scaler": torch.amp.GradScaler("cpu", init_scale=256.0),
        "ema": torch.nn.Linear(4, 6),
        "np_gen": np.random.default_rng(seed),
        "t_gen": torch.Generator().manual_seed(seed),
        "sampler": _Sampler(),
        "counter": [0],
    }


def _registry(w: dict[str, Any]) -> StateRegistry:
    reg = StateRegistry()
    reg.register("scheduler", w["sched"])
    reg.register("scaler", w["scaler"])
    reg.register("ema", w["ema"])
    reg.register("np_gen", w["np_gen"])
    reg.register("t_gen", w["t_gen"])
    reg.register("sampler", w["sampler"])
    reg.register("counter", get=lambda: w["counter"][0], set=lambda v: w["counter"].__setitem__(0, v))
    return reg


def _train_one_step(w: dict[str, Any], batch: torch.Tensor) -> None:
    out = w["model"](batch).pow(2).mean()
    w["scaler"].scale(out).backward()  # also initialises the scaler's scale
    w["opt"].step()
    w["opt"].zero_grad()
    w["sched"].step()
    w["scaler"].update(new_scale=w["scaler"].get_scale() * 2)
    with torch.no_grad():
        w["ema"].weight.mul_(0.9)
    w["np_gen"].random(3)
    torch.rand(2, generator=w["t_gen"])
    w["sampler"].position += 1
    w["counter"][0] += 1
    random.random(), np.random.rand(), torch.rand(1)


def _everything(w: dict[str, Any]) -> dict[str, str]:
    """A fingerprint of each component, so equality of every one can be asserted separately."""
    return {
        "model": hash_nested(w["model"].state_dict()),  # parameters and buffers
        "optimizer": hash_nested(w["opt"].state_dict()),
        "scheduler": hash_nested(w["sched"].state_dict()),
        "scaler": hash_nested(w["scaler"].state_dict()),
        "ema": hash_nested(w["ema"].state_dict()),
        "np_gen": hash_nested(w["np_gen"].bit_generator.state),
        "t_gen": hash_nested(w["t_gen"].get_state()),
        "sampler": hash_nested(w["sampler"].state_dict()),
        "counter": hash_nested(w["counter"][0]),
        "rng": hash_nested(capture_rng_states()),
    }


def test_every_component_is_restored_to_equal_values_through_a_checkpoint_file(
    tmp_path: Path,
) -> None:
    w = _world()
    reg = _registry(w)
    batch = torch.randn(8, 4, generator=torch.Generator().manual_seed(1))
    run = tmp_path / "run"
    rec = CoarseRecorder(run, w["model"], w["opt"], registry=reg)
    _train_one_step(w, batch)  # state that is not the initial state
    before = _everything(w)

    with rec.step(1, batch=batch):  # writes the checkpoint of the state *before* this step
        _train_one_step(w, batch)
        assert _everything(w) != before  # the step really changed every component

    # A fresh process stand-in: new objects with different state, restored from the file.
    w2 = _world(seed=99)
    assert _everything(w2) != before
    replayer = ReplayRecorder(
        run, 1, tmp_path / "log.json", w2["model"], w2["opt"], registry=_registry(w2)
    )
    replayer._restore(batch)
    after = _everything(w2)
    assert after == before, [k for k in before if before[k] != after[k]]


def test_the_restored_run_continues_bit_exactly(tmp_path: Path) -> None:
    """Equal state is not enough: the step after the restore must give the same result."""
    w = _world()
    reg = _registry(w)
    batch = torch.randn(8, 4, generator=torch.Generator().manual_seed(1))
    rec = CoarseRecorder(tmp_path / "run", w["model"], w["opt"], registry=reg)
    _train_one_step(w, batch)
    with rec.step(1, batch=batch):
        _train_one_step(w, batch)
    expected = _everything(w)

    w2 = _world(seed=7)
    ReplayRecorder(
        tmp_path / "run", 1, tmp_path / "log.json", w2["model"], w2["opt"], registry=_registry(w2)
    )._restore(batch)
    _train_one_step(w2, batch)
    assert _everything(w2) == expected


def test_buffers_are_part_of_the_checkpoint(tmp_path: Path) -> None:
    w = _world()
    w["model"].train()
    w["model"](torch.randn(8, 4))  # moves BatchNorm's running statistics
    rec = CoarseRecorder(tmp_path / "run", w["model"], w["opt"], registry=StateRegistry())
    with rec.step(0, batch=None):
        pass
    saved = RunStore(tmp_path / "run").load_checkpoint(0)["model"]
    assert {"1.running_mean", "1.running_var", "1.num_batches_tracked"} <= set(saved)
    assert torch.equal(saved["1.running_mean"], w["model"][1].running_mean)


def test_dataloader_generator_state_round_trips(tmp_path: Path) -> None:
    install_loader_probe()
    g = torch.Generator().manual_seed(11)
    loader = DataLoader(list(range(20)), batch_size=4, shuffle=True, generator=g)
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    reg = StateRegistry(loaders=True)
    names_before = [n for n in reg.capture().safe if n.startswith("dataloader")]
    assert names_before, "the loader's generator must be registered by the probe"
    rec = CoarseRecorder(tmp_path / "run", model, opt, registry=reg)
    with rec.step(0, batch=None):
        pass
    order_then = [b.tolist() for b in loader]  # consumes the generator
    order_again_without_restore = [b.tolist() for b in loader]
    assert order_then != order_again_without_restore

    ReplayRecorder(tmp_path / "run", 0, tmp_path / "l.json", model, opt, registry=reg)._restore(None)
    assert [b.tolist() for b in loader] == order_then  # same shuffle after the restore


@pytest.mark.gpu
def test_cuda_rng_round_trips(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device: the CUDA RNG path is untested on this machine")
    torch.cuda.manual_seed_all(5)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = CoarseRecorder(tmp_path / "run", model, opt, registry=StateRegistry())
    with rec.step(0, batch=None):
        pass
    expected = torch.rand(3, device="cuda")
    torch.rand(10, device="cuda")
    ReplayRecorder(tmp_path / "run", 0, tmp_path / "l.json", model, opt, registry=StateRegistry())._restore(None)
    assert torch.equal(torch.rand(3, device="cuda"), expected)


def test_cuda_rng_states_are_in_the_encoded_form_when_present() -> None:
    from torch_diverge.checkpoint import decode_rng, encode_rng

    states = capture_rng_states()
    states["torch_cuda"] = [torch.zeros(16, dtype=torch.uint8), torch.ones(16, dtype=torch.uint8)]
    back = decode_rng(encode_rng(states))
    assert hash_nested(back) == hash_nested(states)  # a simulated two-device state survives


# ------------------------------------------------------------------ comparison correctness


def _record(step: int, **kw: Any) -> StepRecord:
    base: dict[str, Any] = {
        "loss": 1.0, "batch_hash": "b", "rng_hash": "r", "param_hash": "p", "grad_hash": "g",
        "optimizer_state_hash": "o", "extra_state_hash": None, "wall_time": 0.0,
    }
    base.update(kw)
    return StepRecord(step=step, **base)


def _run(path: Path, differ_at: int | None = None, **kw: Any) -> Path:
    store = RunStore(path)
    store.write_env(capture_env())
    store.write_meta({"fingerprint_version": HASH_VERSION})
    for s in range(4):
        store.append_step(_record(s, **(kw if s == differ_at else {})))
    return path


@pytest.mark.parametrize(
    "field, value",
    [
        ("batch_hash", "B"), ("rng_hash", "R"), ("param_hash", "P"), ("grad_hash", "G"),
        ("optimizer_state_hash", "O"), ("extra_state_hash", "X"), ("loss", 2.0),
    ],
)
def test_each_recorded_field_alone_is_a_divergence_at_the_right_step(
    tmp_path: Path, field: str, value: Any
) -> None:
    r = compare_runs(_run(tmp_path / "A"), _run(tmp_path / "B", differ_at=2, **{field: value}))
    assert r.diverged and r.step == 2 and r.differing_fields == [field]


def test_a_buffer_change_alone_is_seen_through_the_parameter_fingerprint(tmp_path: Path) -> None:
    def record(path: Path, bump: float) -> Path:
        w = _world()
        w["model"][1].running_mean += bump
        rec = CoarseRecorder(path, w["model"], w["opt"], registry=StateRegistry())
        with rec.step(0, batch=None):
            pass
        return path

    r = compare_runs(record(tmp_path / "A", 0.0), record(tmp_path / "B", 1e-6))
    assert r.diverged and "param_hash" in r.differing_fields


def test_missing_nan_and_unfingerprintable_values_are_three_different_things(tmp_path: Path) -> None:
    nan, missing = float("nan"), None
    # NaN against a missing loss is a difference (a run that logged nothing is not a run that
    # produced NaN); NaN against NaN of the same bits is not.
    assert compare_runs(_run(tmp_path / "a", 1, loss=nan), _run(tmp_path / "b", 1, loss=missing)).diverged
    assert not compare_runs(_run(tmp_path / "c", 1, loss=nan), _run(tmp_path / "d", 1, loss=nan)).diverged
    # A hash that is *missing* on one side only is a difference; one that could not be computed is
    # unknown (never a divergence) and is reported as a warning instead.
    only_one = compare_runs(_run(tmp_path / "e"), _run(tmp_path / "f", 1, extra_state_hash="x"))
    assert only_one.diverged and only_one.differing_fields == ["extra_state_hash"]
    unknown = compare_runs(
        _run(tmp_path / "g", 1, extra_state_hash="unhashable:invalid"),
        _run(tmp_path / "h", 1, extra_state_hash="x"),
    )
    assert not unknown.diverged and any("extra_state_hash" in w for w in unknown.warnings)


def test_environment_differences_are_reported_and_decide_the_cause(tmp_path: Path) -> None:
    a, b = _run(tmp_path / "A"), _run(tmp_path / "B", differ_at=1, param_hash="P")
    env = capture_env()
    changed = env.model_copy(update={"torch": env.torch + ".other"})
    assert diff_env(env, changed)
    RunStore(b).write_env(changed)
    r = compare_runs(a, b)
    assert r.diverged and r.cause is not None and r.cause.value == "ENV" and r.env_diff
