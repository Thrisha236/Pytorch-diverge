"""Self-contained HTML report (SPEC.md §4 reporter)."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from torch_diverge.compare import StepRow, step_table
from torch_diverge.report.redact import display_command, redact_model, redact_text
from torch_diverge.report.terminal import headline, verdict, verification_lines
from torch_diverge.store import RunStore
from torch_diverge.verify import Diagnosis

_env = Environment(loader=FileSystemLoader(Path(__file__).parent / "templates"), autoescape=True)


def _rows(d: Diagnosis) -> list[StepRow]:
    if not (d.run_a and d.run_b):
        return []
    try:
        return step_table(RunStore(d.run_a).read_steps(), RunStore(d.run_b).read_steps())
    except OSError:
        return []


def _state(d: Diagnosis) -> str:
    """ok / bad / warn: drives the colour of the summary."""
    if d.compare.status == "incomparable":
        return "bad"
    if d.compare.status == "step_mismatch":
        return "warn"
    if not d.compare.diverged:
        return "ok"
    verified = d.verification.verified if d.verification else None
    return {True: "ok", False: "bad", None: "warn"}[verified]


def render_html(d: Diagnosis, redact: bool | None = None) -> str:
    """The report. Paths, the home directory and script arguments are redacted unless `redact` is
    False (or TORCH_DIVERGE_NO_REDACT=1); see report/redact.py."""
    rows = _rows(d)  # reads the run directories: needs the real paths, before redaction
    d = redact_model(d, redact)
    return _env.get_template("report.html.j2").render(
        d=d, headline=headline(d), verdict=verdict(d), state=_state(d), rows=rows,
        causal=d.replay.causal if d.replay else None,
        red=lambda text: redact_text(str(text), redact),
        command=display_command(d.command, redact) if d.command else "",
        verification_lines=(
            verification_lines(d.verification) if d.verification and d.verification.method != "n/a" else []
        ),
    )
