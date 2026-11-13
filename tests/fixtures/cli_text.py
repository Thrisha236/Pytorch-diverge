"""Help text of a CLI command as plain, unwrapped text, the same on every terminal and CI runner."""

from __future__ import annotations

import re

from typer.testing import CliRunner

from torch_diverge.cli import app

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def plain_output(*args: str) -> str:
    """Output of `torch-diverge ARGS` without colour codes, on a wide terminal."""
    result = CliRunner().invoke(app, list(args), env={"COLUMNS": "250", "NO_COLOR": "1", "TERM": "dumb"})
    return _ANSI.sub("", result.output)
