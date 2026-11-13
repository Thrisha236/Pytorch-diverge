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

CI gate (`--td-report-dir DIR`, or TORCH_DIVERGE_REPORT_DIR): for every marked test the plugin writes
`DIR/<test>/diagnosis.json` and `report.html`, and `DIR/summary.json` for the session. It also
separates two kinds of failure that a plain red build mixes up:

- a genuine divergence (the two runs differ): exit code 1, as for any failed test;
- an infrastructure error (the test body raised, no steps were recorded, the runs cannot be
  compared): exit code 70, when no test diverged.

Without a report directory nothing changes: the exit codes are pytest's own. The reports contain
fingerprints and statistics only (no weights, checkpoints, batches or command). See docs/ci.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

ENV_REPORT_DIR = "TORCH_DIVERGE_REPORT_DIR"
EXIT_DIVERGENCE = 1
EXIT_INFRASTRUCTURE = 70  # EX_SOFTWARE: the check could not be carried out
_RESULTS = pytest.StashKey[list[dict[str, Any]]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("torch-diverge")
    group.addoption(
        "--td-report-dir", action="store", default=None, metavar="DIR",
        help="write diagnosis.json, report.html and summary.json for reproducible tests here "
        f"(or set {ENV_REPORT_DIR}); also exit 70 for infrastructure errors without a divergence",
    )


def _report_root(config: pytest.Config) -> Path | None:
    value = config.getoption("td_report_dir", default=None) or os.environ.get(ENV_REPORT_DIR)
    return Path(value) if value else None


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_RESULTS] = []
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


def _folder_name(nodeid: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", nodeid).strip("_")[-60:]
    return f"{stem}-{hashlib.sha1(nodeid.encode()).hexdigest()[:8]}"


def _record(item: pytest.Function, outcome: str, detail: str = "", **extra: Any) -> None:
    item.config.stash[_RESULTS].append(
        {"test": item.nodeid, "outcome": outcome, "detail": detail, **extra}
    )


def _write_reports(item: pytest.Function, result: Any, runs: dict[str, Path]) -> str | None:
    """diagnosis.json and report.html for one test (rendered while the temporary runs exist)."""
    root = _report_root(item.config)
    if root is None:
        return None
    from torch_diverge.report import render_html, save_diagnosis
    from torch_diverge.report.redact import redact_text
    from torch_diverge.verify import Diagnosis

    note = (
        "Recorded in-process by the pytest plugin: the first divergent step and the differing "
        "fields only. Finding the operation needs a replay: run `torch-diverge run <script>`."
    )
    diagnosis = Diagnosis(compare=result, note=note, run_a=str(runs["A"]), run_b=str(runs["B"]))
    folder = root / _folder_name(item.nodeid)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.html").write_text(render_html(diagnosis), encoding="utf8")
    saved = save_diagnosis(
        diagnosis.model_copy(update={"run_a": None, "run_b": None}), folder / "diagnosis.json"
    )
    saved.write_text(redact_text(saved.read_text(encoding="utf8"), True), encoding="utf8")
    return folder.name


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

    def infrastructure(message: str) -> None:
        _record(pyfuncitem, "infrastructure_error", message)
        pytest.fail(f"Infrastructure error (this is not a divergence): {message}", pytrace=False)

    with tempfile.TemporaryDirectory(prefix="torch-diverge-") as tmp:
        runs = {label: Path(tmp) / label for label in ("A", "B")}
        for out in runs.values():
            try:
                _run_once(pyfuncitem.obj, kwargs, out, steps, every)
            except Exception as exc:  # the training code itself failed: no verdict on determinism
                _record(pyfuncitem, "infrastructure_error", f"{type(exc).__name__}: {exc}")
                raise
        for label, ordinal in (("A", "first"), ("B", "second")):
            if not RunStore(runs[label]).read_steps():
                infrastructure(
                    f"No training steps were recorded in the {ordinal} run. Call "
                    "td.auto(model=..., optimizer=...) once and wrap each training step in "
                    "`with td.step(step, batch=batch):`."
                )
        try:
            result = compare_runs(runs["A"], runs["B"])
        except (ValueError, OSError) as exc:
            infrastructure(f"the two runs could not be compared: {exc}")
        if result.status == "incomparable":
            infrastructure("the two runs could not be compared (incomparable records)")
        report = _write_reports(pyfuncitem, result, runs)
    if result.status == "step_mismatch":
        message = (
            "Training is not reproducible: the two runs recorded different steps "
            f"({result.steps_only_in_a} only in the first run, {result.steps_only_in_b} only in "
            "the second). A run that stops early or takes a different path is not reproducible."
        )
        _record(pyfuncitem, "diverged", message, report_dir=report, step=None)
        pytest.fail(message, pytrace=False)
    if result.diverged:
        message = _failure_message(result)
        _record(
            pyfuncitem, "diverged", message, report_dir=report, step=result.step,
            cause=result.cause.value if result.cause else None,
        )
        pytest.fail(message, pytrace=False)
    _record(pyfuncitem, "reproducible", "", report_dir=report)
    return True


def _step_summary(tests: list[dict[str, Any]]) -> str:
    rows = "\n".join(
        f"| `{t['test']}` | {t['outcome']} | {t.get('step') or ''} | {t.get('cause') or ''} |"
        for t in tests
    )
    return (
        "## torch-diverge reproducibility gate\n\n"
        "| test | outcome | first divergent step | cause |\n|---|---|---|---|\n" + rows + "\n\n"
        "`diverged` is a genuine reproducibility regression; `infrastructure_error` means the "
        "check could not be carried out (it says nothing about determinism). "
        "CPU run, not GPU validation.\n"
    )


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    root = _report_root(session.config)
    tests = session.config.stash[_RESULTS]
    if root is None or not tests:
        return
    import torch_diverge

    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "torch_diverge": torch_diverge.__version__,
        "gpu": False,
        "exit_codes": {"divergence": EXIT_DIVERGENCE, "infrastructure_error": EXIT_INFRASTRUCTURE},
        "tests": tests,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        try:
            with open(target, "a", encoding="utf8") as handle:
                handle.write(_step_summary(tests))
        except OSError:
            pass
    diverged = sum(t["outcome"] == "diverged" for t in tests)
    broken = sum(t["outcome"] == "infrastructure_error" for t in tests)
    if diverged == 0 and broken and session.testsfailed == broken:
        session.exitstatus = EXIT_INFRASTRUCTURE
