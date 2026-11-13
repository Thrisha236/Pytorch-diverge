"""pytest integration: `@pytest.mark.reproducible(steps=N)` (SPEC.md §3).

The marked test runs your training twice in this process with recording on, then compares the
two runs. The test body must call `td.auto(model=..., optimizer=...)` and wrap each training
step in `td.step(...)`, and it must seed everything itself (the second run starts from
whatever state the first one left behind).

A failure names the first divergent step and, when triage settles it, the cause (ENV, DATA or
SEEDING). Divergence inside a step needs a replay, which needs a script: run
`torch-diverge run <script>` to localise the operation.

Torch is imported only when a marked test runs, so installing the plugin costs nothing for
unrelated pytest sessions.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "reproducible(steps=None, ckpt_every=1): run the test twice with torch-diverge and "
        "fail if the two training runs are not bitwise identical",
    )


def _run_once(
    func: Callable[..., Any], kwargs: dict[str, Any], out: Path, steps: int | None, every: int
) -> None:
    import torch_diverge as td
    from torch_diverge.recorder.coarse import ENV_CKPT_EVERY, ENV_MAX_STEPS, ENV_OUT

    names = (ENV_OUT, ENV_CKPT_EVERY, ENV_MAX_STEPS)
    saved = {n: os.environ.get(n) for n in names}
    os.environ[ENV_OUT], os.environ[ENV_CKPT_EVERY] = str(out), str(every)
    os.environ.pop(ENV_MAX_STEPS, None)
    if steps is not None:
        os.environ[ENV_MAX_STEPS] = str(steps)
    td.close()
    try:
        func(**kwargs)
    except SystemExit as exc:  # the --steps guard ends the run with exit code 0
        if exc.code not in (None, 0):
            raise
    finally:
        td.close()  # also removes the recorder's optimizer hook, which would otherwise leak
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _failure_message(result: Any) -> str:
    from torch_diverge.classify import SUGGESTED_FIX

    fields = ", ".join(result.differing_fields)
    lines = [f"Training is not reproducible: first divergence at step {result.step} (differing: {fields})."]
    if result.cause is not None:
        lines.append(f"Cause: {result.cause.value}. {SUGGESTED_FIX[result.cause]}")
        if result.env_diff:
            lines.append("Environment differences: " + ", ".join(result.env_diff))
    else:
        lines.append(
            "The inputs and RNG state match, so the cause is inside the step. Run "
            "`torch-diverge run <your training script>` to find the operation."
        )
    return "\n".join(lines)


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    marker = pyfuncitem.get_closest_marker("reproducible")
    if marker is None:
        return None

    from torch_diverge.compare import compare_runs
    from torch_diverge.store import RunStore

    steps = marker.kwargs.get("steps")
    every = marker.kwargs.get("ckpt_every", 1)
    kwargs = {n: pyfuncitem.funcargs[n] for n in pyfuncitem._fixtureinfo.argnames}
    with tempfile.TemporaryDirectory(prefix="torch-diverge-") as tmp:
        runs = {label: Path(tmp) / label for label in ("A", "B")}
        for out in runs.values():
            _run_once(pyfuncitem.obj, kwargs, out, steps, every)
        for label, ordinal in (("A", "first"), ("B", "second")):
            if not RunStore(runs[label]).read_steps():
                pytest.fail(
                    f"No training steps were recorded in the {ordinal} run. Call "
                    "td.auto(model=..., optimizer=...) once and wrap each training step in "
                    "`with td.step(step, batch=batch):`.",
                    pytrace=False,
                )
        result = compare_runs(runs["A"], runs["B"])
    if result.status in ("incomparable", "step_mismatch"):
        pytest.fail(
            "Training is not reproducible: the two runs recorded different steps "
            f"({result.steps_only_in_a} only in the first run, {result.steps_only_in_b} only in "
            "the second). A run that stops early or takes a different path is not reproducible.",
            pytrace=False,
        )
    if result.diverged:
        pytest.fail(_failure_message(result), pytrace=False)
    return True
