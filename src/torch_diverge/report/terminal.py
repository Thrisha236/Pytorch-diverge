"""Terminal rendering of a Diagnosis (SPEC.md §4 reporter)."""

from __future__ import annotations

from rich.console import Console

from torch_diverge.causal import format_chain
from torch_diverge.report.redact import redact_model, redact_text
from torch_diverge.verify import Diagnosis, Verification


def _where(d: Diagnosis) -> str:
    c = d.classification
    if c is None or (c.module is None and c.op is None):
        return ""
    parts = []
    if c.module:
        parts.append(f"in {c.module}")
    if c.op:
        parts.append(f"operation {c.op}")
    return ", " + ", ".join(parts)


def verification_lines(v: Verification) -> list[str]:
    """What was actually established, one fact per line."""
    yes = {True: "yes", False: "no", None: "not checked"}
    lines = [
        f"cause confirmed by experiment: {v.cause_confirmed.replace('_', ' ')}",
        f"candidate fix applied in the process: {yes[v.candidate_fix_applied]}",
    ]
    if v.replay_match is not None:
        lines.append(f"two replays of the step agree with the fix: {yes[v.replay_match]}")
    lines.append(f"two complete runs agree on every field with the fix: {yes[v.full_run_match]}")
    return lines


def verdict(d: Diagnosis) -> str | None:
    v = d.verification
    if v is None or v.verified is None:
        return None
    return "Fix verified" if v.verified else "Fix not verified"


def headline(d: Diagnosis) -> str:
    """One-paragraph summary, in the shape of the SPEC.md §3 example."""
    cmp = d.compare
    if cmp.status == "incomparable":
        return f"The runs cannot be compared: {cmp.reason}."
    if cmp.status == "step_mismatch":
        return (
            f"No divergence in the {cmp.steps_compared} common steps, but the runs are not "
            f"identical: they recorded different steps ({cmp.steps_only_in_a} only in A, "
            f"{cmp.steps_only_in_b} only in B)."
        )
    if not cmp.diverged:
        return f"The runs are bitwise identical over {cmp.steps_compared} compared steps."
    text = f"First divergence at step {cmp.step}{_where(d)}."
    c = d.classification
    if c is None:
        return text + (f" {redact_text(d.note)}" if d.note else "")
    text += f" Cause: {c.cause.value}."
    state = verdict(d)
    if state and d.verification:
        text += f" {state}: {d.verification.method}."
    return text


def print_diagnosis(console: Console, d: Diagnosis) -> None:
    d = redact_model(d)
    cmp = d.compare
    if cmp.env_diff:
        console.print("[yellow]Environments differ:[/yellow]", soft_wrap=True)
        for field, (va, vb) in cmp.env_diff.items():
            console.print(f"  {field}: {va!r} vs {vb!r}", soft_wrap=True)
    for warning in cmp.warnings:
        console.print(f"Warning: {warning}", soft_wrap=True, markup=False, style="yellow")
    if cmp.length_mismatch and cmp.status != "step_mismatch":
        console.print(
            f"[yellow]Run lengths differ ({cmp.length_mismatch[0]} vs {cmp.length_mismatch[1]}); "
            f"compared {cmp.steps_compared} common steps.[/yellow]",
            soft_wrap=True,
        )
    if cmp.status == "incomparable":
        console.print(f"[bold red]{headline(d)}[/bold red]", soft_wrap=True)
        return
    if cmp.status == "step_mismatch":
        console.print(f"[yellow]{headline(d)}[/yellow]", soft_wrap=True)
        return
    if not cmp.diverged:
        console.print(f"[green]{headline(d)}[/green]", soft_wrap=True)
        return
    console.print(f"[bold red]{headline(d)}[/bold red]", soft_wrap=True)
    c = d.classification
    if c is None:
        return
    console.print(f"  Evidence: {c.evidence}", soft_wrap=True, markup=False, highlight=False)
    if c.attribution_note and c.attribution != "introducer_candidate":
        console.print(f"  Caution: {c.attribution_note}.", soft_wrap=True, markup=False, style="yellow")
    if d.replay and d.replay.causal:
        for line in format_chain(d.replay.causal):
            console.print(f"  {redact_text(line)}", soft_wrap=True, markup=False, highlight=False)
    console.print(f"  Suggested fix: {c.suggested_fix}", soft_wrap=True)
    if d.verification:
        colour = {True: "green", False: "red", None: "yellow"}[d.verification.verified]
        console.print(
            f"  [{colour}]{verdict(d) or 'Verification'}[/{colour}]: {d.verification.detail}",
            soft_wrap=True,
        )
        for line in verification_lines(d.verification):
            console.print(f"    {line}", soft_wrap=True, markup=False)
    if c.stack:
        console.print("  Stack of the divergent op:", soft_wrap=True)
        for frame in c.stack[-8:]:
            console.print(f"    {redact_text(frame)}", soft_wrap=True, markup=False)
    if d.note:
        console.print(f"[yellow]{redact_text(d.note)}[/yellow]", soft_wrap=True)
