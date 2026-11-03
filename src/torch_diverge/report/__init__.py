"""Reporters: terminal, JSON and HTML renderings of a Diagnosis."""

from __future__ import annotations

from pathlib import Path

from torch_diverge.report.html import render_html
from torch_diverge.report.terminal import headline, print_diagnosis
from torch_diverge.verify import Diagnosis

__all__ = ["headline", "load_diagnosis", "print_diagnosis", "render_html", "save_diagnosis"]

DIAGNOSIS_FILE = "diagnosis.json"


def save_diagnosis(d: Diagnosis, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(d.model_dump_json(indent=2), encoding="utf8")
    return path


def load_diagnosis(path: str | Path) -> Diagnosis:
    """Load a diagnosis from a JSON file, or from a runs directory holding diagnosis.json."""
    path = Path(path)
    if path.is_dir():
        path = path / DIAGNOSIS_FILE
    return Diagnosis.model_validate_json(path.read_text(encoding="utf8"))
