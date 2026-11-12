"""P2: complete reproducibility state and safe checkpoints.

Covers the state registry (scheduler, GradScaler, NumPy and torch generators, EMA, samplers, custom
get/set), checkpoint format 2 (no unrestricted unpickling), the comparison of optimizer state and
loss, the replay prefix check, the DataLoader wording and the confirmation before `replay` runs a
recorded command.
"""

from __future__ import annotations

import copy
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

import torch_diverge as td
from torch_diverge.checkpoint import (
    CHECKPOINT_FORMAT,
    UnsafeStateError,
    decode_rng,
    encode_rng,
    is_safe,
)
from torch_diverge.cli import app
from torch_diverge.compare import compare_runs
from torch_diverge.env import capture_env
from torch_diverge.fingerprint import HASH_VERSION, hash_nested
from torch_diverge.recorder.coarse import (
    ENV_CKPT_EVERY,
    ENV_OUT,
    CoarseRecorder,
    capture_rng_states,
    restore_rng_states,
)
from torch_diverge.replay import ReplayError, replay_step
from torch_diverge.state import StateError, StateRegistry
from torch_diverge.store import LoaderInfo, RunStore, StepRecord

FIXTURES = Path(__file__).parent.parent / "fixtures"


# ------------------------------------------------------------------ the registry


def test_scheduler_state_is_captured_and_restored() -> None:
    opt = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=1.0)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    reg = StateRegistry()
    reg.register("scheduler", sched)
    sched.step()
    captured = reg.capture()
    lr_then = opt.param_groups[0]["lr"]
    sched.step()
    sched.step()
    assert sched.last_epoch == 3
    reg.restore(captured.safe, captured.trusted)
    # The learning rate itself lives in the optimizer; the scheduler owns the position.
    assert sched.last_epoch == 1 and sched.get_last_lr() == [lr_then]


def test_grad_scaler_state_is_captured_and_restored() -> None:
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, enabled=True)
    reg = StateRegistry()
    reg.register("scaler", scaler)
    captured = reg.capture()
    scaler.load_state_dict({**scaler.state_dict(), "scale": 7.0})
    assert scaler.state_dict()["scale"] == 7.0
    reg.restore(captured.safe, captured.trusted)
    assert scaler.state_dict()["scale"] == 1024.0


def test_numpy_generator_is_captured_and_restored_bit_exactly() -> None:
    rng = np.random.default_rng(5)
    reg = StateRegistry()
    reg.register("rng", rng)
    rng.random(3)
    captured = reg.capture()
    expected = rng.random(4)
    rng.random(10)
    reg.restore(captured.safe, captured.trusted)
    assert np.array_equal(rng.random(4), expected)


def test_torch_generator_is_captured_and_restored_bit_exactly() -> None:
    g = torch.Generator().manual_seed(9)
    reg = StateRegistry()
    reg.register("loader_generator", g)
    torch.rand(1, generator=g)
    captured = reg.capture()
    expected = torch.rand(4, generator=g)
    torch.rand(10, generator=g)
    reg.restore(captured.safe, captured.trusted)
    assert torch.equal(torch.rand(4, generator=g), expected)


def test_ema_model_and_sampler_with_state_dict_are_restored() -> None:
    ema = torch.nn.Linear(2, 2)

    class Sampler:
        def __init__(self) -> None:
            self.position = 0

        def state_dict(self) -> dict[str, int]:
            return {"position": self.position}

        def load_state_dict(self, state: dict[str, int]) -> None:
            self.position = state["position"]

    sampler = Sampler()
    reg = StateRegistry()
    reg.register("ema", ema)
    reg.register("sampler", sampler)
    sampler.position = 3
    before = copy.deepcopy(ema.state_dict())
    captured = reg.capture()
    sampler.position = 99
    with torch.no_grad():
        ema.weight.add_(1.0)
    reg.restore(captured.safe, captured.trusted)
    assert sampler.position == 3 and torch.equal(ema.weight, before["weight"])


def test_custom_get_set_covers_an_accumulation_counter() -> None:
    counter = [4]
    reg = StateRegistry()
    reg.register("accumulation", get=lambda: counter[0], set=lambda v: counter.__setitem__(0, v))
    captured = reg.capture()
    counter[0] = 0
    reg.restore(captured.safe, captured.trusted)
    assert counter == [4]


def test_registration_errors_are_explicit() -> None:
    reg = StateRegistry()
    reg.register("a", torch.nn.Linear(1, 1))
    with pytest.raises(StateError, match="already registered"):
        reg.register("a", torch.nn.Linear(1, 1))
    with pytest.raises(StateError, match="get.*set|state_dict"):
        reg.register("b", object())
    with pytest.raises(StateError, match="either an object or get"):
        reg.register("c", torch.nn.Linear(1, 1), get=lambda: 1, set=lambda v: None)
    with pytest.raises(StateError, match="name"):
        reg.register("", torch.nn.Linear(1, 1))


def test_state_that_cannot_be_stored_safely_is_reported_not_pickled() -> None:
    class Opaque:
        pass

    reg = StateRegistry()
    reg.register("opaque", get=lambda: Opaque(), set=lambda v: None)
    reg.register("fine", get=lambda: {"x": 1}, set=lambda v: None)
    captured = reg.capture()
    assert "opaque" in captured.skipped and "trusted" in captured.skipped["opaque"]
    assert captured.safe == {"fine": {"x": 1}} and captured.trusted == {}


def test_trusted_state_is_kept_apart_and_needs_explicit_trust_to_restore() -> None:
    class Opaque:
        def __init__(self, value: int) -> None:
            self.value = value

    box = [Opaque(1)]
    reg = StateRegistry()
    reg.register("opaque", get=lambda: box[0], set=lambda v: box.__setitem__(0, v), trusted=True)
    captured = reg.capture()
    assert captured.safe == {} and set(captured.trusted) == {"opaque"}
    box[0] = Opaque(2)
    with pytest.raises(StateError, match="trust"):
        reg.restore(captured.safe, {}, trusted_names=["opaque"], allow_trusted=False)
    reg.restore(captured.safe, captured.trusted, trusted_names=["opaque"], allow_trusted=True)
    assert box[0].value == 1


def test_restore_refuses_a_mismatch_between_recording_and_replay() -> None:
    reg = StateRegistry()
    reg.register("scheduler", get=lambda: 1, set=lambda v: None)
    with pytest.raises(StateError, match="not registered"):
        reg.restore({"scheduler": 1, "ema": {}}, {})
    with pytest.raises(StateError, match="no saved"):
        StateRegistry_with_two = StateRegistry()
        StateRegistry_with_two.register("a", get=lambda: 1, set=lambda v: None)
        StateRegistry_with_two.register("b", get=lambda: 2, set=lambda v: None)
        StateRegistry_with_two.restore({"a": 1}, {})


def test_loader_generators_are_registered_automatically() -> None:
    from torch.utils.data import DataLoader

    from torch_diverge.recorder.coarse import install_loader_probe

    install_loader_probe()
    g = torch.Generator().manual_seed(3)
    loader = DataLoader(list(range(8)), batch_size=2, shuffle=True, generator=g)
    reg = StateRegistry(loaders=True)
    captured = reg.capture()
    names = [n for n in captured.safe if n.startswith("dataloader")]
    assert names, "the generator of a DataLoader is part of the captured state"
    assert loader.generator is g


# ------------------------------------------------------------------ safe checkpoints


def test_the_format_is_stamped_and_documented() -> None:
    assert CHECKPOINT_FORMAT == 2


def test_rng_states_round_trip_and_keep_their_hash() -> None:
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    states = capture_rng_states()
    encoded = encode_rng(states)
    assert is_safe(encoded)
    again = decode_rng(encoded)
    assert hash_nested(again) == hash_nested(states)
    random.random(), np.random.rand(), torch.rand(1)
    restore_rng_states(again)
    assert hash_nested(capture_rng_states()) == hash_nested(states)


def test_unsafe_values_are_recognised() -> None:
    class Opaque:
        pass

    assert is_safe({"a": [1, 2.0, "x", None, True, torch.ones(2), (1, 2)], 3: {"b": b"c"}})
    assert not is_safe(Opaque())
    assert not is_safe({"a": np.zeros(2)})
    assert not is_safe(torch.nn.Parameter(torch.ones(1)))
    assert not is_safe({("tuple", "key"): 1})
    deep: list[Any] = []
    for _ in range(300):
        deep = [deep]
    assert not is_safe(deep)  # very deep structures are refused, not recursed into


class _Boom:
    """Unpickling this would write a file: the proof that nothing is executed."""

    def __init__(self, marker: str) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Any, ...]:
        return (Path(self.marker).write_text, ("executed",))


def test_a_malicious_checkpoint_is_refused_and_nothing_runs(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run")
    store.save_checkpoint(0, {"step": 0})
    marker = tmp_path / "pwned.txt"
    path = store.ckpt_dir / "ckpt_000000.pt"
    with open(path, "wb") as f:
        pickle.dump({"step": 0, "evil": _Boom(str(marker))}, f)
    with pytest.raises(UnsafeStateError, match="safe|trusted|record"):
        store.load_checkpoint(0)
    assert not marker.exists()


def test_saving_drops_what_cannot_be_stored_safely_and_says_so(tmp_path: Path) -> None:
    class Opaque:
        pass

    store = RunStore(tmp_path)
    store.save_checkpoint(0, {"step": 0, "model": {"w": torch.ones(2)}, "batch": Opaque()})
    out = store.load_checkpoint(0)
    assert "batch" not in out and "batch" in out["dropped"]
    assert torch.equal(out["model"]["w"], torch.ones(2))


def test_the_checkpoint_keeps_the_batch_hash_and_the_registered_state(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, 1, 0.5)
    reg = StateRegistry()
    rec = CoarseRecorder(tmp_path, model, opt, registry=reg, scheduler=sched)
    batch = torch.ones(3, 2)
    with rec.step(0, batch=batch):
        model(batch).sum().backward()
        opt.step()
        sched.step()
    ck = RunStore(tmp_path).load_checkpoint(0)
    assert ck["batch_hash"] == RunStore(tmp_path).read_steps()[0].batch_hash
    assert "scheduler" in ck["state"]
    assert RunStore(tmp_path).read_meta()["checkpoint_format"] == CHECKPOINT_FORMAT


def test_the_batch_can_be_left_out_of_checkpoints(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = CoarseRecorder(tmp_path, model, opt, save_batch=False)
    with rec.step(0, batch=torch.ones(3, 2)):
        pass
    ck = RunStore(tmp_path).load_checkpoint(0)
    assert "batch" not in ck and ck["batch_hash"]


def test_gradients_carried_into_a_step_can_be_saved(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.ones(1, 2)).sum().backward()  # a gradient left by a previous micro-step
    rec = CoarseRecorder(tmp_path, model, opt, include_grads=True)
    with rec.step(0, batch=None):
        pass
    ck = RunStore(tmp_path).load_checkpoint(0)
    assert torch.equal(ck["grads"][0], model.weight.grad)
    assert RunStore(tmp_path).load_checkpoint(0)["grads"][1] is not None


# ------------------------------------------------------------------ comparing the new fields


def _record(step: int, **kw: Any) -> StepRecord:
    base: dict[str, Any] = {
        "batch_hash": "b", "rng_hash": "r", "param_hash": "p", "grad_hash": "g",
        "optimizer_state_hash": "o", "loss": 1.0, "wall_time": 0.0, "extra_state_hash": None,
    }
    base.update(kw)
    return StepRecord(step=step, **base)


def _hand_run(path: Path, **kw: Any) -> Path:
    store = RunStore(path)
    store.write_env(capture_env())
    store.write_meta({"fingerprint_version": HASH_VERSION})
    for s in range(3):
        store.append_step(_record(s, **(kw if s == 1 else {})))
    return path


@pytest.mark.parametrize(
    "field, value",
    [("optimizer_state_hash", "o2"), ("loss", 2.0), ("extra_state_hash", "x")],
)
def test_a_difference_in_optimizer_state_loss_or_registered_state_is_a_divergence(
    tmp_path: Path, field: str, value: Any
) -> None:
    a = _hand_run(tmp_path / "A", **({"extra_state_hash": "y"} if field == "extra_state_hash" else {}))
    b = _hand_run(tmp_path / "B", **{field: value})
    r = compare_runs(a, b)
    assert r.diverged and r.step == 1 and field in r.differing_fields
    assert r.needs_replay


def test_equal_nan_losses_and_missing_losses_are_not_a_divergence(tmp_path: Path) -> None:
    a = _hand_run(tmp_path / "A", loss=float("nan"))
    b = _hand_run(tmp_path / "B", loss=float("nan"))
    assert compare_runs(a, b).status == "identical"
    c = _hand_run(tmp_path / "C", loss=None)
    d = _hand_run(tmp_path / "D", loss=None)
    assert compare_runs(c, d).status == "identical"
    assert compare_runs(a, c).diverged  # a loss on one side only is a difference


def test_negative_zero_loss_differs_from_positive_zero(tmp_path: Path) -> None:
    r = compare_runs(_hand_run(tmp_path / "A", loss=0.0), _hand_run(tmp_path / "B", loss=-0.0))
    assert r.diverged and "loss" in r.differing_fields


def test_a_nan_or_infinite_loss_survives_the_jsonl_file(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    for i, value in enumerate((float("nan"), float("inf"), -float("inf"), 0.5, None)):
        store.append_step(_record(i, loss=value))
    back = [r.loss for r in store.read_steps()]
    assert back[0] != back[0] and back[1:] == [float("inf"), -float("inf"), 0.5, None]


def test_runs_recorded_before_the_new_fields_still_load() -> None:
    old = '{"step": 0, "loss": 1.0, "batch_hash": "b", "rng_hash": "r", "param_hash": "p", ' \
          '"grad_hash": "g", "optimizer_state_hash": "o", "wall_time": 0.0}'
    assert StepRecord.model_validate_json(old).extra_state_hash is None


# ------------------------------------------------------------------ recorder hygiene (M-08)


def test_closing_a_recorder_removes_its_optimizer_hook(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    before = len(opt._optimizer_step_pre_hooks)
    rec = CoarseRecorder(tmp_path, model, opt)
    assert len(opt._optimizer_step_pre_hooks) == before + 1
    rec.close()
    rec.close()  # idempotent
    assert len(opt._optimizer_step_pre_hooks) == before


def test_a_second_auto_closes_the_first_recorder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_OUT, str(tmp_path / "r"))
    monkeypatch.setattr(td, "_recorder", None)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    before = len(opt._optimizer_step_pre_hooks)
    td.auto(model=model, optimizer=opt)
    td.auto(model=model, optimizer=opt)
    assert len(opt._optimizer_step_pre_hooks) == before + 1


def test_auto_keeps_working_with_the_old_signature_and_takes_optional_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_OUT, str(tmp_path / "r"))
    monkeypatch.setattr(td, "_recorder", None)
    from torch_diverge.state import default_registry

    default_registry.clear()
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, 1)
    scaler = torch.amp.GradScaler("cpu")
    td.auto(model=model, optimizer=opt, scheduler=sched, scaler=scaler, ema=torch.nn.Linear(2, 1),
            state={"extra": torch.nn.Linear(1, 1)})
    assert set(default_registry.names()) == {"scheduler", "scaler", "ema", "extra"}
    default_registry.clear()


# ------------------------------------------------------------------ end to end replay


def _record_script(script_args: list[str], out: Path, every: int) -> list[str]:
    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: str(every)}
    cmd = [sys.executable, str(FIXTURES / "stateful_train.py"), *script_args]
    subprocess.run(cmd, env=env, check=True, capture_output=True)
    return cmd


@pytest.fixture(scope="module")
def stateful_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    out = tmp_path_factory.mktemp("stateful") / "A"
    return out, _record_script([], out, every=2)


def test_every_registered_component_is_in_the_checkpoint(stateful_run: tuple[Path, list[str]]) -> None:
    run, _ = stateful_run
    ck = RunStore(run).load_checkpoint(2)
    assert set(ck["state"]) == {"scheduler", "ema", "numpy_rng", "accumulated"}
    assert ck["state"]["accumulated"] == 2
    assert RunStore(run).read_steps()[2].extra_state_hash


def test_replaying_a_step_restores_all_registered_state(stateful_run: tuple[Path, list[str]]) -> None:
    run, cmd = stateful_run
    for step in (3, 4):  # 3 and 4 restore from checkpoints 2 and 4
        result = replay_step(run, step, cmd)
        assert not result.diverged
        assert result.pre_step_state == "matches_recording", result


def test_a_replay_that_cannot_restore_the_state_is_refused(
    stateful_run: tuple[Path, list[str]], tmp_path: Path
) -> None:
    import shutil

    run, cmd = stateful_run
    copy_of_run = tmp_path / "A"
    shutil.copytree(run, copy_of_run)
    store = RunStore(copy_of_run)
    ck = store.load_checkpoint(4)
    ck["state"].pop("scheduler")  # a recording whose scheduler state is missing
    ck["rng"] = capture_rng_states()
    store.save_checkpoint(4, ck)
    with pytest.raises(ReplayError, match="scheduler"):
        replay_step(copy_of_run, 5, cmd)


def test_noise_between_the_checkpoint_and_the_replayed_step_is_flagged(tmp_path: Path) -> None:
    out = tmp_path / "A"
    cmd = _record_script(["--noise-step", "2"], out, every=2)  # step 2 sits between checkpoint 2 and step 3
    result = replay_step(out, 3, cmd)
    assert result.pre_step_state in {"differs_between_replays", "differs_from_recording"}


def test_runs_without_the_new_checkpoint_format_cannot_be_replayed(tmp_path: Path) -> None:
    run = tmp_path / "old"
    store = RunStore(run)
    store.write_meta({"fingerprint_version": HASH_VERSION})
    store.save_checkpoint(0, {"step": 0})
    with pytest.raises(ReplayError, match="checkpoint format"):
        replay_step(run, 0, ["unused"])


# ------------------------------------------------------------------ the loader wording


def test_loader_description_never_calls_a_hook_proof_of_seeding() -> None:
    info = LoaderInfo(num_workers=2, has_worker_init_fn=True, has_generator=True, shuffle=True)
    text = info.describe()
    assert "generator present" in text and "worker_init_fn present" in text
    assert "not verified" in text and "seeded" not in text.replace("not seeded", "")
    assert LoaderInfo(num_workers=2).describe().count("absent") == 2


def test_data_classification_lists_what_is_known_and_unknown() -> None:
    from torch_diverge.classify import classify
    from torch_diverge.compare import CompareResult

    cmp = CompareResult(diverged=True, step=2, differing_fields=["batch_hash"], cause="DATA")  # type: ignore[arg-type]
    loaders = [LoaderInfo(num_workers=2, has_worker_init_fn=True, has_generator=True, shuffle=True)]
    c = classify(cmp, capture_env(), loaders)
    assert "generator present" in c.evidence and "not verified" in c.evidence
    assert "seed behaviour" in c.evidence


# ------------------------------------------------------------------ replay runs a recorded command


def _run_with_recorded_command(tmp_path: Path) -> tuple[Path, Path]:
    marker = tmp_path / "ran.txt"
    run = tmp_path / "run"
    RunStore(run).write_meta(
        {"fingerprint_version": HASH_VERSION, "checkpoint_format": CHECKPOINT_FORMAT,
         "command": [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('x')"]}
    )
    return run, marker


def test_replay_does_not_run_a_recorded_command_without_confirmation(tmp_path: Path) -> None:
    run, marker = _run_with_recorded_command(tmp_path)
    res = CliRunner().invoke(app, ["replay", str(run), "--step", "0"])
    assert res.exit_code == 2
    assert "--yes" in res.output and "-c" in res.output  # the command is shown
    assert not marker.exists()


def test_replay_runs_the_recorded_command_with_yes(tmp_path: Path) -> None:
    run, marker = _run_with_recorded_command(tmp_path)
    res = CliRunner().invoke(app, ["replay", str(run), "--step", "0", "--yes"])
    # There is no checkpoint, so the replay stops before the command runs; it got past the prompt.
    assert "--yes" not in res.output.replace("Pass --yes", "") and "checkpoint" in res.output
    assert not marker.exists()


def test_replay_trusts_a_command_typed_on_the_command_line(tmp_path: Path) -> None:
    run, _ = _run_with_recorded_command(tmp_path)
    res = CliRunner().invoke(
        app, ["replay", str(run), "--step", "0", "--", sys.executable, "-c", "pass"]
    )
    assert "--yes" not in res.output  # no prompt: the user wrote this command


def test_trust_checkpoints_is_an_explicit_option(tmp_path: Path) -> None:
    res = CliRunner().invoke(app, ["replay", "--help"])
    assert "--trust-checkpoints" in res.output and "--yes" in res.output
