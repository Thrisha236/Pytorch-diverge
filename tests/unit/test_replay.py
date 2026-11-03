import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from torch_diverge.cli import app
from torch_diverge.fingerprint import TensorFingerprint
from torch_diverge.recorder.coarse import ENV_CKPT_EVERY, ENV_OUT
from torch_diverge.recorder.fine import FineEntry
from torch_diverge.replay import ReplayError, find_divergence, replay_step

SCRIPT = Path(__file__).parents[1] / "fixtures" / "noisy_train.py"


def _fp(h: str, l2: float = 1.0) -> TensorFingerprint:
    return TensorFingerprint(
        shape=(1,), dtype="torch.float32", device="cpu", hash=h, sum=0.0, abs_sum=0.0,
        l2=l2, max_abs=l2, nan_count=0, inf_count=0,
    )


def _e(seq: int, name: str = "aten::add", h: str = "a", kind: str = "op", module: str = "m",
       l2: float = 1.0) -> FineEntry:
    return FineEntry(seq=seq, kind=kind, phase="forward", module=module, name=name,  # type: ignore[arg-type]
                     outputs=[_fp(h, l2)])


def test_find_divergence_identical() -> None:
    a = [_e(0), _e(1, "aten::mul")]
    assert find_divergence(a, list(a), "op") is None


def test_find_divergence_hash_difference_reports_first_op_and_size() -> None:
    a = [_e(0), _e(1, "aten::mul", h="x", l2=2.0), _e(2, h="y")]
    b = [_e(0), _e(1, "aten::mul", h="z", l2=2.5), _e(2, h="w")]
    d = find_divergence(a, b, "op")
    assert d is not None
    assert (d.seq, d.name, d.module, d.phase, d.structural) == (1, "aten::mul", "m", "forward", False)
    assert d.l2_delta == pytest.approx(0.5)


def test_find_divergence_structural() -> None:
    d = find_divergence([_e(0), _e(1, "aten::mul")], [_e(0), _e(1, "aten::sub")], "op")
    assert d is not None and d.structural and d.seq == 1
    d = find_divergence([_e(0), _e(1)], [_e(0)], "op")
    assert d is not None and d.structural and d.seq == 1


def test_find_divergence_filters_by_kind() -> None:
    a = [_e(0, kind="module", h="x"), _e(1, h="same")]
    b = [_e(0, kind="module", h="y"), _e(1, h="same")]
    assert find_divergence(a, b, "op") is None
    d = find_divergence(a, b, "module")
    assert d is not None and d.seq == 0


def _record_run(out: Path, noise_step: int, ckpt_every: int, steps: int = 5) -> list[str]:
    env = {**os.environ, ENV_OUT: str(out), ENV_CKPT_EVERY: str(ckpt_every)}
    cmd = [sys.executable, str(SCRIPT), "--steps", str(steps), "--noise-step", str(noise_step)]
    subprocess.run(cmd, env=env, check=True, capture_output=True)
    return cmd


@pytest.fixture(scope="module")
def noisy_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    out = tmp_path_factory.mktemp("noisy") / "A"
    return out, _record_run(out, noise_step=3, ckpt_every=2)


def test_replay_localises_injected_noisy_op(noisy_run: tuple[Path, list[str]]) -> None:
    run_dir, cmd = noisy_run
    # Step 3 has no checkpoint (ckpt_every=2), so this also covers restoring from step 2.
    r = replay_step(run_dir, 3, cmd)
    assert r.diverged and r.restore_step == 2 and r.fallback_reason is None
    op = r.first_divergent_op
    assert op is not None
    assert (op.module, op.name, op.phase) == ("noise", "aten::add", "forward")
    assert not op.structural and op.l2_delta is not None and op.l2_delta > 0
    mod = r.first_divergent_module
    assert mod is not None and mod.module == "noise" and mod.phase == "forward"
    assert (run_dir / "replay" / "step_000003.json").exists()


def test_replay_deterministic_step_does_not_diverge(noisy_run: tuple[Path, list[str]]) -> None:
    run_dir, cmd = noisy_run
    r = replay_step(run_dir, 2, cmd)  # noise only fires at step 3
    assert not r.diverged and r.first_divergent_op is None and r.restore_step == 2


def test_cli_replay(noisy_run: tuple[Path, list[str]]) -> None:
    run_dir, cmd = noisy_run
    res = CliRunner().invoke(app, ["replay", str(run_dir), "--step", "3", "--", *cmd])
    assert res.exit_code == 1, res.output
    assert "aten::add" in res.output and "noise" in res.output


def test_replay_errors(tmp_path: Path, noisy_run: tuple[Path, list[str]]) -> None:
    run_dir, cmd = noisy_run
    with pytest.raises(ReplayError, match="never reached step"):
        replay_step(run_dir, 99, cmd)
    with pytest.raises(ReplayError, match="checkpoint"):
        replay_step(tmp_path, 1, cmd)
