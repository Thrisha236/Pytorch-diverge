"""Keep a shared report from carrying more about the machine than it needs to (audit H-07).

HTML reports and terminal output are what people paste into issues and chats. By default they show
the training command as the interpreter and script names plus a count of hidden arguments (script
arguments can hold dataset paths or keys), and replace the home directory and the working directory
in paths and stack frames. `diagnosis.json` is the working record of a run and is NOT redacted: it
holds the full command, absolute paths and argument values, so review it before sharing it.

`--no-redact` (or TORCH_DIVERGE_NO_REDACT=1) turns redaction off.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

_M = TypeVar("_M", bound=BaseModel)

ENV_NO_REDACT = "TORCH_DIVERGE_NO_REDACT"


def redaction_enabled() -> bool:
    return os.environ.get(ENV_NO_REDACT, "") not in ("1", "true", "yes")


def _patterns() -> list[tuple[re.Pattern[str], str]]:
    """One pattern per directory that matches it with either kind of slash, mixed or not."""
    out = []
    for raw, label in ((os.getcwd(), "."), (str(Path.home()), "~")):
        parts = [p for p in re.split(r"[\\/]+", raw) if p]
        if len(raw) <= 3 or not parts:
            continue
        lead = r"[\\/]?" if raw[:1] in ("/", "\\") else ""
        pattern = lead + r"[\\/]+".join(re.escape(p) for p in parts)
        out.append((re.compile(pattern, re.IGNORECASE if os.name == "nt" else 0), label))
    return sorted(out, key=lambda p: -len(p[0].pattern))  # longest first: cwd before home


def redact_text(text: str, enabled: bool | None = None) -> str:
    """`text` with the working directory and home directory replaced."""
    if enabled is False or (enabled is None and not redaction_enabled()):
        return text
    for pattern, label in _patterns():
        text = pattern.sub(label, text)
    return text


def redact_model(model: _M, enabled: bool | None = None) -> _M:
    """A copy of a report model with the working and home directories replaced in EVERY text field
    (evidence, details, warnings, notes, stacks), not only the ones a template remembers to filter."""
    if enabled is False or (enabled is None and not redaction_enabled()):
        return model
    return type(model).model_validate_json(redact_text(model.model_dump_json(), True))


def display_command(command: Sequence[str], enabled: bool | None = None) -> str:
    """The command as shown in a report: names only, with the number of hidden arguments."""
    if enabled is False or (enabled is None and not redaction_enabled()):
        return " ".join(command)
    shown = [Path(command[0]).name] if command else []
    rest = list(command[1:])
    if rest and Path(rest[0]).suffix in (".py", ".sh"):
        shown.append(Path(rest[0]).name)
        rest = rest[1:]
    if rest:
        shown.append(f"(+{len(rest)} argument{'s' if len(rest) != 1 else ''} hidden)")
    return " ".join(shown)
