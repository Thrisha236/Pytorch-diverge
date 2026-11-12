"""Fine recorder: module hooks + dispatch-mode op log for one step (SPEC.md §6.5).

Entries share one global sequence counter, so they reflect execution order. Module entries are
keyed by (phase, module qualname, call_index). Op entries carry the module active at the time:
the innermost module in forward, and in backward the module whose backward pre-hook fired last
(backward visits modules in reverse order, so this attributes each module's backward ops to it).

Limitation: full backward hooks cannot be used on modules with in-place activations
(e.g. ReLU(inplace=True)); such models fail inside the replay step.
"""

from __future__ import annotations

import traceback
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any, Literal

import torch
from pydantic import BaseModel

from torch_diverge.fingerprint import TensorFingerprint, fingerprint
from torch_diverge.recorder import dispatch

Phase = Literal["forward", "backward", "optimizer"]


class FineEntry(BaseModel):
    seq: int
    kind: Literal["op", "module"]
    phase: Phase
    module: str | None
    name: str  # aten op name for ops, module class name for modules
    call_index: int | None = None  # modules only
    outputs: list[TensorFingerprint]


class FineLog(BaseModel):
    step: int
    entries: list[FineEntry]
    fallback_reason: str | None = None
    stack: list[str] | None = None  # Python stack of the op at `stack_seq`, if requested
    # Replay only: fingerprint of the model state the replayed step started from, and whether it
    # equals the recorded state after the previous step (None: not checked).
    pre_state_hash: str | None = None
    pre_state_matches_record: bool | None = None


def _user_stack() -> list[str]:
    """Current Python stack without torch / torch_diverge internals."""
    return [
        f"{f.filename}:{f.lineno} in {f.name}"
        for f in traceback.extract_stack()
        if "site-packages" not in f.filename and "torch_diverge" not in f.filename
    ]


def _tensors(obj: Any) -> list[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, (list, tuple)):
        return [t for item in obj for t in _tensors(item)]
    return []


class FineRecorder:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        stack_seq: int | None = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.stack_seq = stack_seq
        self.stack: list[str] | None = None
        self.names = {m: (n or "<root>") for n, m in model.named_modules()}
        self.entries: list[FineEntry] = []
        self.fallback_reason: str | None = None
        self._reset()

    def _reset(self) -> None:
        self.entries = []
        self._seq = 0
        self._stack: list[str] = []
        self._bwd_module: str | None = None
        self._in_optimizer = False
        self._calls: dict[tuple[str, str], int] = {}
        self._busy = False  # fingerprinting runs ops too; don't log the recorder's own work

    @staticmethod
    def _fingerprint(t: torch.Tensor) -> TensorFingerprint:
        """Fingerprint `t`; a tensor that cannot be fingerprinted is recorded as such instead of
        crashing the traced step (replay never claims a difference or a match for it)."""
        try:
            return fingerprint(t)
        except Exception as exc:  # noqa: BLE001
            return TensorFingerprint.placeholder(t, exc)

    def _add(
        self, kind: Literal["op", "module"], phase: Phase, module: str | None, name: str,
        tensors: list[torch.Tensor], call_index: int | None = None,
    ) -> None:
        if kind == "op" and self._seq == self.stack_seq:
            self.stack = _user_stack()
        self._busy = True
        try:
            outputs = [self._fingerprint(t) for t in tensors]
        finally:
            self._busy = False
        self.entries.append(
            FineEntry(
                seq=self._seq, kind=kind, phase=phase, module=module, name=name,
                call_index=call_index, outputs=outputs,
            )
        )
        self._seq += 1

    def _module_entry(self, phase: Phase, mod: torch.nn.Module, tensors: list[torch.Tensor]) -> None:
        qual = self.names[mod]
        idx = self._calls.get((phase, qual), 0)
        self._calls[(phase, qual)] = idx + 1
        self._add("module", phase, qual, type(mod).__name__, tensors, call_index=idx)

    def _on_op(self, name: str, out: Any) -> None:
        tensors = _tensors(out)
        if self._busy or not tensors:
            return
        if self._in_optimizer:
            phase: Phase = "optimizer"
            module = None
        elif dispatch.in_backward():
            phase, module = "backward", self._bwd_module
        else:
            phase, module = "forward", (self._stack[-1] if self._stack else None)
        self._add("op", phase, module, name, tensors)

    def _install_hooks(self) -> list[Any]:
        handles: list[Any] = []
        for mod in self.names:
            qual = self.names[mod]

            def fwd_pre(_m: torch.nn.Module, _a: Any, qual: str = qual) -> None:
                self._stack.append(qual)

            def fwd(m: torch.nn.Module, _a: Any, out: Any) -> None:
                self._stack.pop()
                self._module_entry("forward", m, _tensors(out))

            def bwd_pre(_m: torch.nn.Module, _g: Any, qual: str = qual) -> None:
                self._bwd_module = qual

            def bwd(m: torch.nn.Module, grad_in: Any, _grad_out: Any) -> None:
                self._module_entry("backward", m, _tensors(grad_in))

            handles.append(mod.register_forward_pre_hook(fwd_pre))
            handles.append(mod.register_forward_hook(fwd))
            handles.append(mod.register_full_backward_pre_hook(bwd_pre))
            handles.append(mod.register_full_backward_hook(bwd))
        if self.optimizer is not None:
            def opt_pre(*_: object) -> None:
                self._in_optimizer = True

            def opt_post(*_: object) -> None:
                self._in_optimizer = False

            handles.append(self.optimizer.register_step_pre_hook(opt_pre))
            handles.append(self.optimizer.register_step_post_hook(opt_post))
        return handles

    @contextmanager
    def record(self) -> Iterator[None]:
        self._reset()
        use_ops = dispatch.available()
        self.fallback_reason = None if use_ops else dispatch.unavailable_reason()
        handles = self._install_hooks()
        ctx: Any = dispatch.op_logging(self._on_op) if use_ops else nullcontext()
        try:
            with ctx:
                yield
        finally:
            for h in handles:
                h.remove()

    def log(self, step: int) -> FineLog:
        return FineLog(
            step=step, entries=self.entries, fallback_reason=self.fallback_reason, stack=self.stack
        )


