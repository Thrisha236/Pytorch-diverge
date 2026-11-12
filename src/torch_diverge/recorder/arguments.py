"""Canonical forms of the non-tensor arguments of an operation (dimensions, flags, scalars, dtypes).

The causal analysis compares them so that two calls with the same tensors but a different `dim`,
`keepdim` or scalar are not mistaken for one operation that produced different results. A value is
turned into text only if its meaning is exact and independent of the Python object's `repr`:

    None, bool, int, float (as its exact bits), complex, str, torch.dtype / device / layout /
    memory_format, and lists or tuples of those.

Anything else is recorded as `unsupported:<type>`, which the analysis treats as "could not be
compared", never as equal. Tensors are not arguments here (they are fingerprinted), and neither is a
`torch.Generator` (its state is not an operation attribute; see `GENERATOR`).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any

import torch

UNSUPPORTED = "unsupported:"
# Stand-in for a torch.Generator argument. It is equal on both sides by construction: the state of
# a generator is not an attribute of the call (the per-step RNG fingerprint covers the global one).
GENERATOR = "generator:not compared"
_MAX_TEXT = 200  # longer canonical text is replaced by its digest


def is_unsupported(value: str) -> bool:
    return value.startswith(UNSUPPORTED)


def _digest(text: str) -> str:
    return "h:" + hashlib.blake2b(text.encode("utf8"), digest_size=16).hexdigest()


def canonical(value: object) -> str | None:
    """Exact text for `value`, or None when it holds a tensor (not an argument of this kind)."""
    if value is None:
        return "n:None"
    if isinstance(value, bool):  # before int: True is an int
        return f"b:{int(value)}"
    if type(value) is int:
        return f"i:{value}"
    if type(value) is float:
        return "f:nan" if math.isnan(value) else f"f:{value.hex()}"
    if type(value) is complex:
        return f"c:{value.real.hex()},{value.imag.hex()}"
    if type(value) is str:
        return "s:" + json.dumps(value)
    if isinstance(value, torch.dtype):
        return f"dtype:{value}"
    if isinstance(value, torch.device):
        return f"device:{value}"
    if isinstance(value, torch.layout):
        return f"layout:{value}"
    if isinstance(value, torch.memory_format):
        return f"memory_format:{value}"
    if isinstance(value, torch.Generator):
        return GENERATOR
    if isinstance(value, torch.Tensor):
        return None
    if isinstance(value, (list, tuple, torch.Size)):
        parts = []
        for item in value:
            part = canonical(item)
            if part is None:
                return None  # a sequence of tensors: fingerprinted as tensors, not here
            parts.append(part)
        text = "seq:[" + ",".join(parts) + "]"
        return text if len(text) <= _MAX_TEXT else _digest(text)
    return f"{UNSUPPORTED}{type(value).__qualname__}"


def canonical_arguments(
    args: Sequence[Any], kwargs: dict[str, Any], names: Sequence[str]
) -> dict[str, str]:
    """Canonical text of every non-tensor argument, by schema name (`arg<i>` past the schema)."""
    out: dict[str, str] = {}
    for i, value in enumerate(args):
        text = canonical(value)
        if text is not None:
            out[names[i] if i < len(names) else f"arg{i}"] = text
    for key, value in kwargs.items():
        text = canonical(value)
        if text is not None:
            out[key] = text
    return out
