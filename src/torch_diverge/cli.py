"""Command-line interface: run, compare, replay, report (SPEC.md §3)."""

import shutil
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from torch_diverge.capsule import export_capsule, inspect_capsule, validate_capsule
from torch_diverge.causal import format_chain
from torch_diverge.compare import CompareResult, compare_runs, exit_code
from torch_diverge.replay import Divergence, ReplayError, ReplayResult, replay_step
from torch_diverge.report import (
    DIAGNOSIS_FILE,
    load_diagnosis,
    print_diagnosis,
    render_html,
    save_diagnosis,
)
from torch_diverge.report.redact import redact_text
from torch_diverge.store import MissingRecordingError, RunStore
from torch_diverge.verify import diagnose, record_run

app = typer.Typer(help="Find where two PyTorch training runs diverge.")
capsule_app = typer.Typer(help="Export, inspect and validate shareable evidence capsules.")
app.add_typer(capsule_app, name="capsule")

# Files that mark a directory as a run recorded by torch-diverge (safe to replace).
_RUN_MARKERS = ("steps.jsonl", "env.json", "meta.json")


@app.callback()
def main() -> None:
    """torch-diverge entry point."""


def resolve_run_dir(path: Path) -> Path:
    """A run directory, or the runs/ directory that holds run A (as written by `run`)."""
    if (path / "steps.jsonl").exists():
        return path
    if (path / "A" / "steps.jsonl").exists():
        return path / "A"
    return path


def _print_result(console: Console, r: CompareResult) -> None:
    if r.env_diff:
        console.print("[yellow]Environments differ:[/yellow]")
        for field, (va, vb) in r.env_diff.items():
            console.print(f"  {field}: {va!r} vs {vb!r}")
    for warning in r.warnings:
        console.print(f"Warning: {warning}", soft_wrap=True, markup=False, style="yellow")
    if r.status == "diverged" and r.length_mismatch:
        console.print(
            f"[yellow]Run lengths differ ({r.length_mismatch[0]} vs {r.length_mismatch[1]} "
            f"steps); compared {r.steps_compared} common steps.[/yellow]"
        )
    if r.status == "incomparable":
        console.print(f"[red]The runs cannot be compared: {r.reason}.[/red]", soft_wrap=True)
        return
    if r.status == "step_mismatch":
        console.print(
            f"[yellow]No divergence in the {r.steps_compared} common steps, but the runs are "
            f"not identical: they recorded different steps ({r.steps_only_in_a} only in A, "
            f"{r.steps_only_in_b} only in B).[/yellow]",
            soft_wrap=True,
        )
        return
    if not r.diverged:
        console.print(f"[green]Runs are identical over {r.steps_compared} compared steps.[/green]")
        return
    console.print(
        f"[red]First divergence at step {r.step}[/red] (differing: {', '.join(r.differing_fields)})"
    )
    if r.cause is not None:
        console.print(f"Cause: [bold]{r.cause.value}[/bold]")
    else:
        console.print("Inputs and RNG match, so the cause is inside the step. Replay is needed.")


@app.command()
def compare(run_a: Path, run_b: Path) -> None:
    """Compare two recorded runs.

    Exits 0 if identical, 1 if they diverge or recorded different steps, 2 if they cannot be
    compared (nothing recorded, or no steps in common).
    """
    console = Console()
    try:
        result = compare_runs(resolve_run_dir(run_a), resolve_run_dir(run_b))
    except MissingRecordingError as exc:
        console.print(str(exc), soft_wrap=True, markup=False, style="red")
        raise typer.Exit(code=2) from exc
    _print_result(console, result)
    raise typer.Exit(code=exit_code(result))


def _prepare_run_dir(path: Path) -> None:
    """Empty a previous run directory, but never one that isn't ours."""
    if not path.exists():
        return
    if any(path.iterdir()) and not any((path / m).exists() for m in _RUN_MARKERS):
        raise ValueError(f"{path} exists and is not a torch-diverge run; refusing to delete it")
    shutil.rmtree(path)


@app.command()
def run(
    script: Annotated[Path, typer.Argument(help="Training script to run twice.")],
    script_args: Annotated[
        list[str] | None, typer.Argument(help="Arguments for the script, after `--`.")
    ] = None,
    steps: Annotated[
        int | None, typer.Option("--steps", help="Stop each run after this many steps.")
    ] = None,
    ckpt_every: Annotated[int, typer.Option("--ckpt-every", help="Checkpoint interval.")] = 1,
    out: Annotated[Path, typer.Option("--out", help="Directory for runs and reports.")] = Path(
        "runs"
    ),
    html: Annotated[Path | None, typer.Option("--html", help="HTML report path.")] = None,
    no_verify: Annotated[bool, typer.Option("--no-verify", help="Skip the fix rerun.")] = False,
    capsule: Annotated[
        Path | None,
        typer.Option("--capsule", help="Also write a shareable evidence capsule to this file."),
    ] = None,
) -> None:
    """Run SCRIPT twice, find where the runs diverge, name the cause and verify a fix.

    Writes A/, B/, diagnosis.json and report.html under --out. Exits 0 if the runs are identical,
    1 if they diverge or recorded different steps, 2 on an error or if they cannot be compared.
    """
    console = Console()
    command = [sys.executable, str(script), *(script_args or [])]
    run_a, run_b = out / "A", out / "B"
    try:
        _prepare_run_dir(run_a)
        _prepare_run_dir(run_b)
        console.print(f"Recording run A and run B of {script} ...", soft_wrap=True)
        record_run(command, run_a, ckpt_every=ckpt_every, max_steps=steps)
        record_run(command, run_b, ckpt_every=ckpt_every, max_steps=steps)
        console.print("Comparing runs ...")
        diagnosis = diagnose(
            run_a, run_b, command, verify=not no_verify, max_steps=steps, ckpt_every=ckpt_every
        )
    except (ValueError, RuntimeError, MissingRecordingError) as exc:
        console.print(str(exc), soft_wrap=True, markup=False, style="red")
        raise typer.Exit(code=2) from exc

    save_diagnosis(diagnosis, out / DIAGNOSIS_FILE)
    html_path = html or out / "report.html"
    html_path.write_text(render_html(diagnosis), encoding="utf8")
    print_diagnosis(console, diagnosis)
    console.print(f"JSON: {out / DIAGNOSIS_FILE}   HTML: {html_path}", soft_wrap=True)
    if capsule is not None:
        export_capsule(out, capsule)
        console.print(f"Capsule: {capsule}", soft_wrap=True, markup=False)
    raise typer.Exit(code=exit_code(diagnosis.compare))


@app.command()
def report(
    runs: Annotated[Path, typer.Argument(help="Directory (or file) holding diagnosis.json.")],
    html: Annotated[Path | None, typer.Option("--html", help="Write the HTML report here.")] = None,
) -> None:
    """Show the saved diagnosis of a `run`, and write its HTML report."""
    console = Console()
    try:
        diagnosis = load_diagnosis(runs)
    except FileNotFoundError as exc:
        console.print(f"[red]No diagnosis found at {runs}; run `torch-diverge run` first.[/red]")
        raise typer.Exit(code=2) from exc
    print_diagnosis(console, diagnosis)
    html_path = html or (runs if runs.is_dir() else runs.parent) / "report.html"
    html_path.write_text(render_html(diagnosis), encoding="utf8")
    console.print(f"HTML: {html_path}", soft_wrap=True)


@app.command()
def replay(
    run_dir: Path,
    step: Annotated[int, typer.Option("--step", help="Step to replay (usually the first one).")],
    command: Annotated[
        list[str] | None,
        typer.Argument(help="Arguments for --script, or a whole training command, after `--`."),
    ] = None,
    script: Annotated[
        Path | None,
        typer.Option(
            "--script", help="The training script to replay (required unless a command is given)."
        ),
    ] = None,
    timeout: Annotated[
        float | None,
        typer.Option("--timeout", help="Stop a replay process that runs longer than this (seconds)."),
    ] = None,
    trust_checkpoints: Annotated[
        bool,
        typer.Option(
            "--trust-checkpoints",
            help="Also load pickled custom state (registered with trusted=True). Only for "
            "recordings you made yourself.",
        ),
    ] = False,
) -> None:
    """Replay one step of a recorded run twice and find the first divergent operation.

    RUN_DIR is a run directory or the runs/ directory written by `run`. You must supply the
    training script (`--script train.py -- <script args>`) or a full command after `--`: the
    command stored in a run directory is information only and is never executed, because a
    run directory can come from anyone. Exits 1 if the two replays diverge.
    """
    console = Console()
    run_dir = resolve_run_dir(run_dir)
    if script is not None:
        if not script.is_file():
            console.print(f"The script {script} does not exist.", markup=False, style="red")
            raise typer.Exit(code=2)
        cmd = [sys.executable, str(script.resolve()), *(command or [])]
    else:
        cmd = command or []
    if not cmd:
        console.print(
            "Replay needs the training script, which you must supply: the command recorded in a "
            "run directory is never executed.",
            soft_wrap=True, markup=False, style="red",
        )
        recorded = _recorded_command(run_dir)
        if recorded:
            console.print("Recorded for information only:", markup=False)
            console.print("  " + " ".join(recorded), soft_wrap=True, markup=False, highlight=False)
        console.print(
            "Use: torch-diverge replay RUN_DIR --step N --script train.py -- <script args>",
            soft_wrap=True, markup=False,
        )
        raise typer.Exit(code=2)
    try:
        result = replay_step(
            run_dir, step, cmd, timeout=timeout, trust_checkpoints=trust_checkpoints or None
        )
    except ReplayError as exc:
        console.print(f"Replay failed: {exc}", markup=False, style="red")
        raise typer.Exit(code=2) from exc
    _print_replay(console, result)
    raise typer.Exit(code=1 if result.diverged else 0)


def _recorded_command(run_dir: Path) -> list[str] | None:
    try:
        cmd = RunStore(run_dir).read_meta().get("command")
    except FileNotFoundError:
        return None
    return list(cmd) if cmd else None


def _where(d: Divergence) -> str:
    size = ""
    if d.l2_delta is not None:
        size = f", |l2 delta| {d.l2_delta:.3g} (max_abs {d.max_abs_a:.3g} vs {d.max_abs_b:.3g})"
    kind = "structure differs" if d.structural else "values differ"
    return f"{d.name} in {d.module or '<none>'} ({d.phase} pass, seq {d.seq}; {kind}{size})"


def _print_replay(console: Console, r: ReplayResult) -> None:
    console.print(f"Replayed step {r.step} twice from the checkpoint at step {r.restore_step}.")
    for note in r.capability_notes:
        console.print(f"Note: {note}", soft_wrap=True, markup=False, style="yellow")
    for note in r.restoration_notes:
        console.print(note, soft_wrap=True, markup=False)
    if r.fallback_reason:
        console.print(f"[yellow]Module-level results only: {r.fallback_reason}[/yellow]")
    if r.unhashable_outputs:
        console.print(
            f"Warning: {r.unhashable_outputs} operation output(s) could not be fingerprinted; "
            "differences there are not detected.",
            soft_wrap=True, markup=False, style="yellow",
        )
    if r.pre_step_state == "differs_between_replays":
        console.print(
            "Warning: the two replays already differed before this step began, so the operation "
            "below may only be where an earlier difference shows up.",
            soft_wrap=True, markup=False, style="yellow",
        )
    elif r.pre_step_state == "differs_from_recording":
        console.print(
            "Warning: the state before this step does not equal the recorded state after the "
            "previous step; something outside the registered state may differ.",
            soft_wrap=True, markup=False, style="yellow",
        )
    if not r.diverged:
        console.print("[green]The two replays are bitwise identical.[/green]")
        return
    if r.causal and r.causal.outcome != "NOT_COMPARABLE":
        for line in format_chain(r.causal):
            console.print(redact_text(line), soft_wrap=True, markup=False, highlight=False)
    if r.first_divergent_op:
        console.print(f"[red]First divergent op:[/red] {_where(r.first_divergent_op)}")
    if r.first_divergent_module:
        console.print(f"First divergent module: {_where(r.first_divergent_module)}")


@capsule_app.command("export")
def capsule_export(
    runs: Annotated[Path, typer.Argument(help="Directory written by `torch-diverge run`.")],
    out: Annotated[Path, typer.Option("--out", help="Capsule file to write.")] = Path("case.tdcapsule"),
    no_steps: Annotated[
        bool, typer.Option("--no-steps", help="Leave out the per-step fingerprint files.")
    ] = False,
) -> None:
    """Write a shareable capsule: the diagnosis and its evidence, without weights, data or commands."""
    console = Console()
    try:
        path = export_capsule(runs, out, include_steps=not no_steps)
    except (FileNotFoundError, ValueError) as exc:
        console.print(str(exc), soft_wrap=True, markup=False, style="red")
        raise typer.Exit(code=2) from exc
    report = validate_capsule(path)
    cid = report.manifest.capsule_id if report.manifest else "?"
    console.print(f"Wrote {path} (capsule_id {cid}); nothing private or executable is inside.",
                  soft_wrap=True, markup=False)


@capsule_app.command("validate")
def capsule_validate(file: Annotated[Path, typer.Argument(help="Capsule file.")]) -> None:
    """Check a capsule's structure, schema and hashes. Nothing is extracted or executed."""
    console = Console()
    report = validate_capsule(file)
    for warning in report.warnings:
        console.print(f"Warning: {warning}", soft_wrap=True, markup=False, style="yellow")
    if not report.ok:
        console.print("Capsule is NOT valid:", markup=False, style="red")
        for problem in report.problems:
            console.print(f"  - {problem}", soft_wrap=True, markup=False)
        raise typer.Exit(code=2)
    console.print(f"Capsule is valid ({len(report.manifest.files if report.manifest else [])} files, "
                  "every hash matches).", soft_wrap=True, markup=False)


@capsule_app.command("inspect")
def capsule_inspect(file: Annotated[Path, typer.Argument(help="Capsule file.")]) -> None:
    """Show what a capsule says. Nothing is extracted or executed."""
    console = Console()
    text = inspect_capsule(file)
    console.print(text, soft_wrap=True, markup=False, highlight=False)
    if text.startswith("Capsule is NOT VALID"):
        raise typer.Exit(code=2)
