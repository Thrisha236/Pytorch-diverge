"""Op-level logging through TorchDispatchMode (SPEC.md §6.6).

This is the ONLY module that touches private PyTorch API (torch.utils._python_dispatch,
OpOverload._schema, torch._C._current_graph_task_id). If a new PyTorch version breaks any of
it, `available()` turns False and the fine recorder falls back to module-level results.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

try:
    from torch.utils._python_dispatch import TorchDispatchMode

    _IMPORT_ERROR: str | None = None
except ImportError as exc:  # pragma: no cover - depends on the installed torch
    TorchDispatchMode = object  # type: ignore[assignment,misc]
    _IMPORT_ERROR = str(exc)

OpCallback = Callable[[str, Any], None]


def available() -> bool:
    return _IMPORT_ERROR is None


def unavailable_reason() -> str:
    return f"TorchDispatchMode is unavailable in torch {torch.__version__}: {_IMPORT_ERROR}"


def op_name(func: Any) -> str:
    """'aten::index_add_' style name, without the overload suffix."""
    try:
        return str(func._schema.name)
    except AttributeError:
        return str(func)


def in_backward() -> bool:
    try:
        return bool(torch._C._current_graph_task_id() != -1)
    except AttributeError:  # pragma: no cover - depends on the installed torch
        return False


class _LoggingMode(TorchDispatchMode):  # type: ignore[misc]
    def __init__(self, on_op: OpCallback) -> None:
        super().__init__()
        self._on_op = on_op

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        self._on_op(op_name(func), out)
        return out


@contextmanager
def op_logging(on_op: OpCallback) -> Iterator[None]:
    """Call `on_op(name, output)` after every aten operation executed inside the block."""
    with _LoggingMode(on_op):
        yield
