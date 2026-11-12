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
# Before an op runs: (name, overload, args, kwargs, written tensors, schema argument names) -> a
# token handed to the "after" callback. "Written" are the tensor arguments the op's schema says it
# writes into.
PreCallback = Callable[[str, str, tuple[Any, ...], dict[str, Any], list[Any], list[str]], Any]
# After it ran: (name, overload, output, token).
PostCallback = Callable[[str, str, Any, Any], None]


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


def overload_name(func: Any) -> str:
    """'aten::add.Tensor' style name: the operation plus its overload."""
    try:
        return f"{func._schema.name}.{func._schema.overload_name or 'default'}"
    except AttributeError:
        return str(func)


def argument_names(func: Any) -> list[str]:
    """Names of the schema's arguments, in order (for labelling positional arguments)."""
    try:
        return [str(a.name) for a in func._schema.arguments]
    except AttributeError:  # pragma: no cover - depends on the installed torch
        return []


def tensor_version(t: torch.Tensor) -> int | None:
    """The tensor's version counter, or None where it has none (inference tensors, ...)."""
    try:
        return int(t._version)
    except Exception:  # noqa: BLE001
        return None


# Ops that write into an argument although their schema does not say so: name -> positions of the
# written arguments. Found by experiment on torch 2.15; other undeclared writers are not seen.
_UNDECLARED_WRITES = {
    "aten::native_batch_norm": (3, 4),  # running_mean, running_var
    "aten::cudnn_batch_norm": (3, 4),
    "aten::miopen_batch_norm": (3, 4),
}


def written_tensors(func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[torch.Tensor]:
    """Tensor arguments `func` writes into, read from its schema (`Tensor(a!)` and `out=`).

    This is what the version counter cannot say: `_foreach_*_`, fused optimizer ops and batch-norm
    running statistics write without bumping it under a dispatch mode, and the counter of an
    `out=` tensor only moves after the op returns.
    """
    try:
        schema = func._schema
        specs = list(schema.arguments)
        mutable = bool(schema.is_mutable)
    except AttributeError:  # pragma: no cover - depends on the installed torch
        return []
    out: list[torch.Tensor] = []
    if not mutable:
        for position in _UNDECLARED_WRITES.get(str(schema.name), ()):
            if position < len(args) and isinstance(args[position], torch.Tensor):
                out.append(args[position])
        return out

    def collect(value: Any) -> None:
        if isinstance(value, torch.Tensor):
            if not any(value is t for t in out):
                out.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    for spec, value in zip(specs, args, strict=False):
        if spec.alias_info is not None and spec.alias_info.is_write:
            collect(value)
    by_name = {s.name: s for s in specs}
    for key, value in kwargs.items():
        spec = by_name.get(key)
        if spec is not None and spec.alias_info is not None and spec.alias_info.is_write:
            collect(value)
    return out


def in_backward() -> bool:
    return backward_task() != -1


def backward_task() -> int:
    """Id of the running backward pass (-1 outside one); it differs between `backward()` calls."""
    try:
        return int(torch._C._current_graph_task_id())
    except AttributeError:  # pragma: no cover - depends on the installed torch
        return -1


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


class _TracingMode(TorchDispatchMode):  # type: ignore[misc]
    """Calls `on_pre` before and `on_post` after every op, so the arguments can be read before an
    in-place op changes them."""

    def __init__(self, on_pre: PreCallback, on_post: PostCallback) -> None:
        super().__init__()
        self._on_pre, self._on_post = on_pre, on_post

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        kwargs = kwargs or {}
        name = op_name(func)
        overload = overload_name(func)
        token = self._on_pre(
            name, overload, args, kwargs, written_tensors(func, args, kwargs), argument_names(func)
        )
        out = func(*args, **kwargs)
        self._on_post(name, overload, out, token)
        return out


@contextmanager
def op_tracing(on_pre: PreCallback, on_post: PostCallback) -> Iterator[None]:
    """Like `op_logging`, with a callback before each op as well (used for input evidence)."""
    with _TracingMode(on_pre, on_post):
        yield


@contextmanager
def op_logging(on_op: OpCallback) -> Iterator[None]:
    """Call `on_op(name, output)` after every aten operation executed inside the block."""
    with _LoggingMode(on_op):
        yield
