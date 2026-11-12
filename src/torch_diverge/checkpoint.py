"""Checkpoint format 2: tensors and plain Python values only, loaded without unpickling objects.

Checkpoints used to be written with `torch.save` and read with `weights_only=False`, which runs
arbitrary code from the file. Format 2 stores only values `torch.load(weights_only=True)` accepts:
tensors, numbers, strings, bytes, None, and lists, tuples and dicts of those. Python and NumPy
RNG states, which hold tuples of ints and an `ndarray`, are converted to that form and back.

Anything that cannot be stored this way is left out and reported, never pickled silently. Custom
state that must be pickled can be registered as *trusted* (see `state.py`); it goes into a separate
file that is only read when the user asks for it explicitly.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
import torch

CHECKPOINT_FORMAT = 2

_MAX_DEPTH = 64


class UnsafeStateError(RuntimeError):
    """A checkpoint holds something that is not plain tensors and numbers (or is unreadable)."""


def unsafe_reason(obj: object, _depth: int = 0) -> str | None:
    """Why `obj` cannot be stored in a format-2 checkpoint, or None when it can."""
    if _depth > _MAX_DEPTH:
        return "it is nested more than 64 levels deep"
    if type(obj) in (type(None), bool, int, float, str, bytes):
        return None
    if isinstance(obj, torch.Tensor):
        if type(obj) is not torch.Tensor:
            return f"a {type(obj).__name__} is not a plain tensor"
        if obj.layout != torch.strided or obj.is_quantized or obj.is_nested:
            return f"a {obj.layout} / quantized / nested tensor cannot be stored safely"
        return None
    if type(obj) in (list, tuple):
        for item in obj:  # type: ignore[attr-defined]
            reason = unsafe_reason(item, _depth + 1)
            if reason:
                return reason
        return None
    if type(obj) in (dict, OrderedDict):
        for key, value in obj.items():  # type: ignore[attr-defined]
            if type(key) not in (str, int):
                return f"a dict key of type {type(key).__name__} is not a string or int"
            reason = unsafe_reason(value, _depth + 1)
            if reason:
                return reason
        return None
    kind = f"{type(obj).__module__}.{type(obj).__qualname__}"
    return f"a value of type {kind} is not tensors or plain numbers"


def is_safe(obj: object) -> bool:
    return unsafe_reason(obj) is None


def encode_rng(states: dict[str, Any]) -> dict[str, Any]:
    """RNG states (as `capture_rng_states` returns them) in the safe form."""
    name, keys, pos, has_gauss, cached = states["numpy"]
    version, internal, gauss = states["python"]
    return {
        "torch_cpu": states["torch_cpu"],
        "torch_cuda": list(states["torch_cuda"]),
        "numpy": {
            "name": str(name),
            "keys": torch.from_numpy(np.asarray(keys, dtype=np.int64).copy()),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached": float(cached),
        },
        "python": {"version": int(version), "state": [int(v) for v in internal], "gauss": gauss},
    }


def decode_rng(encoded: dict[str, Any]) -> dict[str, Any]:
    """Inverse of `encode_rng`: the form `restore_rng_states` takes."""
    np_state = encoded["numpy"]
    py = encoded["python"]
    return {
        "torch_cpu": encoded["torch_cpu"],
        "torch_cuda": list(encoded["torch_cuda"]),
        "numpy": (
            np_state["name"],
            np.array(np_state["keys"].numpy(), dtype=np.uint32),
            np_state["pos"],
            np_state["has_gauss"],
            np_state["cached"],
        ),
        "python": (py["version"], tuple(py["state"]), py["gauss"]),
    }
