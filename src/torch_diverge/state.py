"""Registry of extra training state that a checkpoint must hold (schedulers, scalers, EMA, ...).

torch-diverge does not guess what state a training pipeline has. The model, the optimizer and the
Python, NumPy and PyTorch RNGs are always recorded; everything else is registered explicitly:

    td.auto(model=m, optimizer=o, scheduler=s, scaler=g, ema=e)     # the common ones
    td.register_state("sampler", sampler)                           # state_dict / load_state_dict
    td.register_state("rng", np.random.default_rng(0))              # NumPy Generator
    td.register_state("accum", get=lambda: n[0], set=lambda v: ...) # anything, by hand

A registered component is captured before every checkpointed step, restored by a replay, and its
state is part of each step record (`extra_state_hash`), so a divergence in it is detected.

State is stored as tensors and plain Python values. A component whose state is anything else
(for example an arbitrary object) is reported as skipped; it can be registered with
`trusted=True`, which pickles it into a separate file that is only loaded when the user passes
`--trust-checkpoints`.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from torch_diverge.checkpoint import unsafe_reason


class StateError(RuntimeError):
    """A state component is registered wrongly, or cannot be restored."""


@dataclass
class Captured:
    safe: dict[str, Any] = field(default_factory=dict)
    trusted: dict[str, Any] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)


@dataclass
class _Entry:
    get: Callable[[], Any]
    set: Callable[[Any], None]
    trusted: bool


def _snapshot(value: Any) -> Any:
    """A copy that later in-place changes of the live object cannot reach."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return type(value)((k, _snapshot(v)) for k, v in value.items())
    if isinstance(value, list):
        return [_snapshot(v) for v in value]
    if isinstance(value, tuple) and type(value) is tuple:
        return tuple(_snapshot(v) for v in value)
    return copy.deepcopy(value)


def _torch_generator_entry(g: torch.Generator) -> tuple[Callable[[], Any], Callable[[Any], None]]:
    def set_state(state: Any) -> None:
        g.set_state(state)

    return g.get_state, set_state


def _adapt(name: str, obj: object) -> tuple[Callable[[], Any], Callable[[Any], None]]:
    if isinstance(obj, np.random.Generator):
        def set_np(state: Any) -> None:
            obj.bit_generator.state = state

        return (lambda: copy.deepcopy(obj.bit_generator.state)), set_np
    if isinstance(obj, torch.Generator):
        return _torch_generator_entry(obj)
    state_dict = getattr(obj, "state_dict", None)
    load_state_dict = getattr(obj, "load_state_dict", None)
    if callable(state_dict) and callable(load_state_dict):
        return state_dict, load_state_dict
    raise StateError(
        f"cannot register {name!r}: a {type(obj).__name__} has no state_dict()/load_state_dict() "
        "and is not a NumPy or torch Generator. Pass get=... and set=... instead."
    )


_LOADER_GENERATORS: list[torch.Generator] = []


def add_loader_generator(generator: torch.Generator) -> None:
    """Remember the generator of a DataLoader (or its sampler) so its state is checkpointed."""
    if not any(generator is g for g in _LOADER_GENERATORS):
        _LOADER_GENERATORS.append(generator)


class StateRegistry:
    def __init__(self, loaders: bool = False) -> None:
        self._entries: dict[str, _Entry] = {}
        self._loaders = loaders  # also hold the generators of the DataLoaders the probe saw

    # -- registration ---------------------------------------------------------------------

    def register(
        self,
        name: str,
        obj: object = None,
        *,
        get: Callable[[], Any] | None = None,
        set: Callable[[Any], None] | None = None,
        trusted: bool = False,
    ) -> None:
        if not name or not isinstance(name, str):
            raise StateError("a state component needs a non-empty string name")
        if name in self._entries:
            raise StateError(f"state {name!r} is already registered")
        if obj is not None and (get is not None or set is not None):
            raise StateError(f"register {name!r} with either an object or get and set, not both")
        if obj is not None:
            getter, setter = _adapt(name, obj)
        elif get is not None and set is not None:
            getter, setter = get, set
        else:
            raise StateError(
                f"register {name!r} with an object that has state_dict()/load_state_dict(), "
                "a NumPy or torch Generator, or with both get= and set="
            )
        self._entries[name] = _Entry(getter, setter, trusted)

    def unregister(self, name: str) -> None:
        self._entries.pop(name, None)

    def clear(self) -> None:
        self._entries.clear()

    def names(self) -> list[str]:
        return list(self._entries)

    def has_state(self) -> bool:
        return bool(self._all())

    # -- capture and restore ----------------------------------------------------------------

    def _loader_entries(self) -> dict[str, _Entry]:
        if not self._loaders:
            return {}
        return {
            f"dataloader{i}.generator": _Entry(*_torch_generator_entry(g), False)
            for i, g in enumerate(_LOADER_GENERATORS)
        }

    def _all(self) -> dict[str, _Entry]:
        return {**self._entries, **self._loader_entries()}

    def capture(self, snapshot: bool = True) -> Captured:
        """The current state of every component. `snapshot=False` skips the defensive copy; use
        it only when the result is written out immediately."""
        out = Captured()
        for name, entry in self._all().items():
            value = entry.get()
            if snapshot:
                value = _snapshot(value)
            if entry.trusted:
                out.trusted[name] = value
                continue
            reason = unsafe_reason(value)
            if reason:
                out.skipped[name] = (
                    f"cannot be stored safely ({reason}); return tensors and plain numbers, or "
                    "register it with trusted=True and replay with --trust-checkpoints"
                )
            else:
                out.safe[name] = value
        return out

    def collect(self) -> dict[str, Any]:
        """Live state of every component, for fingerprinting (no copy)."""
        return {name: entry.get() for name, entry in self._all().items()}

    def restore(
        self,
        safe: Mapping[str, Any],
        trusted: Mapping[str, Any],
        *,
        trusted_names: Iterable[str] = (),
        allow_trusted: bool = False,
        skipped: Mapping[str, str] | None = None,
    ) -> None:
        entries = self._all()
        trusted_names = list(trusted_names) or list(trusted)
        saved = set(safe) | set(trusted_names) | set(skipped or {})
        for name in sorted(saved - set(entries)):
            if name.startswith("dataloader") and name.endswith(".generator"):
                continue  # a loader built differently now: its generator is not required
            raise StateError(
                f"state {name!r} was saved when the run was recorded but is not registered now; "
                "register it again (td.auto(...) arguments or td.register_state) before the step"
            )
        for name in sorted(set(entries) - saved):
            if name.startswith("dataloader") and name.endswith(".generator"):
                continue
            raise StateError(
                f"state {name!r} is registered now but the checkpoint has no saved state for it"
            )
        for name in sorted(set(skipped or {}) & set(entries)):
            raise StateError(
                f"state {name!r} could not be saved safely when the run was recorded "
                f"({(skipped or {})[name]})"
            )
        needs_trust = [n for n in trusted_names if n in entries]
        if needs_trust and not allow_trusted:
            raise StateError(
                f"state {needs_trust[0]!r} was saved as trusted pickle data; pass "
                "--trust-checkpoints (only for recordings you made yourself) to load it"
            )
        for name, entry in entries.items():
            if name in safe:
                entry.set(_snapshot(safe[name]))
            elif name in trusted:
                entry.set(trusted[name])


default_registry = StateRegistry(loaders=True)


def register_known(registry: StateRegistry, **components: object) -> None:
    """Register the named components that are not None, replacing an earlier registration."""
    for name, obj in components.items():
        if obj is not None:
            registry.unregister(name)
            registry.register(name, obj)


def register_state(
    name: str,
    obj: object = None,
    *,
    get: Callable[[], Any] | None = None,
    set: Callable[[Any], None] | None = None,
    trusted: bool = False,
) -> None:
    """Register extra training state with the registry that `td.auto` uses (see module doc)."""
    default_registry.register(name, obj, get=get, set=set, trusted=trusted)
