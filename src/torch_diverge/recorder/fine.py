"""Fine recorder: module hooks + dispatch-mode op log for one step (SPEC.md §6.5).

Entries share one global sequence counter, so they reflect execution order. Module entries are
keyed by (phase, module qualname, call_index). Op entries carry the module active at the time:
the innermost module in forward, and in backward the module whose backward pre-hook fired last
(backward visits modules in reverse order, so this attributes each module's backward ops to it).

Limitation: full backward hooks cannot be used on modules with in-place activations
(e.g. ReLU(inplace=True)); such models fail inside the replay step.
"""

from __future__ import annotations

import hashlib
import os
import sys
import traceback
import weakref
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import torch
from pydantic import BaseModel

from torch_diverge.fingerprint import TensorFingerprint, UnsupportedTensorError, fingerprint
from torch_diverge.recorder import dispatch
from torch_diverge.recorder.arguments import canonical_arguments

Phase = Literal["forward", "backward", "optimizer"]


class FineEntry(BaseModel):
    seq: int
    kind: Literal["op", "module"]
    phase: Phase
    module: str | None
    name: str  # aten op name for ops, module class name for modules
    call_index: int | None = None  # modules only
    outputs: list[TensorFingerprint]
    # Operation identity and evidence for the causal analysis (all optional: logs written before
    # they existed still load, and are then reported as having no input evidence).
    overload: str | None = None  # full overload name, e.g. "aten::add.Tensor"
    inputs: list[TensorFingerprint] = []  # tensor arguments, fingerprinted before the op ran
    inputs_captured: bool = False
    # Canonical text of the non-tensor arguments by name (see recorder/arguments.py).
    arguments: dict[str, str] = {}
    arguments_captured: bool = False
    # Positions (in `inputs`) of tensors the op only overwrites (`copy_`, `fill_`, `out=`): their
    # old contents are irrelevant, so an uninitialised one is not a read of undefined memory.
    write_only_inputs: list[int] = []
    module_call: int | None = None  # which call of the active module this op ran in
    site: str | None = None  # innermost Python source line outside torch, when there is one


class FineLog(BaseModel):
    step: int
    entries: list[FineEntry]
    fallback_reason: str | None = None
    stack: list[str] | None = None  # Python stack of the op at `stack_seq`, if requested
    # Replay only: fingerprint of the model state the replayed step started from, and whether it
    # equals the recorded state after the previous step (None: not checked).
    pre_state_hash: str | None = None
    pre_state_matches_record: bool | None = None
    # Restrictions that applied while this step was traced (for example: no module-level backward
    # entries because the model has in-place activations).
    limits: list[str] = []
    # Replay only: did the candidate fix (if any) run at interpreter startup in this process?
    fix_applied: bool | None = None


def _user_stack() -> list[str]:
    """Current Python stack without torch / torch_diverge internals."""
    return [
        f"{f.filename}:{f.lineno} in {f.name}"
        for f in traceback.extract_stack()
        if "site-packages" not in f.filename and "torch_diverge" not in f.filename
    ]


UNINITIALISED = "uninitialized"


def _returns_uninitialised(op: str) -> bool:
    """Ops whose output memory is undefined until something writes it (`aten::empty` and kin)."""
    base = op.removeprefix("aten::")
    return base.startswith(("empty", "new_empty", "_empty"))


class _Coverage:
    """Which bytes of an `empty`-created storage have been written, as merged byte intervals.

    Only writes through a dense, non-overlapping tensor (a contiguous tensor or a permutation of
    one) add coverage. Any other write (a strided slice such as `t[:, :2]`) is not credited, so a
    buffer written that way stays "partially initialised" until a dense write covers it: the
    tracker errs towards "not comparable", never towards "initialised".
    """

    __slots__ = ("intervals", "nbytes", "ref", "untracked")

    def __init__(self, nbytes: int, ref: Any) -> None:
        self.nbytes = nbytes
        self.intervals: list[tuple[int, int]] = []
        self.ref = ref
        self.untracked = False  # something was written through a non-dense view: where is unknown

    def add(self, start: int, end: int) -> None:
        if end <= start:
            return
        merged: list[tuple[int, int]] = []
        for s, e in sorted([*self.intervals, (start, end)]):
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        self.intervals = merged

    def covers(self, start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in self.intervals)

    def overlaps(self, start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in self.intervals)


def _dense_region(t: torch.Tensor) -> tuple[int, int] | None:
    """Byte range [start, end) of storage that `t` occupies if it is dense and non-overlapping
    (every byte of the range belongs to exactly one element), else None."""
    if t.numel() == 0:
        return None
    expected = 1
    for stride, size in sorted((st, sz) for st, sz in zip(t.stride(), t.shape, strict=True) if sz > 1):
        if stride != expected:
            return None
        expected *= size
    item = int(t.element_size())
    start = int(t.storage_offset()) * item
    return start, start + int(t.numel()) * item


def _uninitialised(t: torch.Tensor) -> TensorFingerprint:
    """Stand-in for a tensor nobody has written yet: its bytes are whatever the allocator left,
    so they say nothing about the run and must never decide that two runs differ."""
    return TensorFingerprint(
        shape=tuple(int(d) for d in t.shape), dtype=str(t.dtype), device=str(t.device),
        hash=UNINITIALISED, sum=0.0, abs_sum=0.0, l2=0.0, max_abs=0.0, nan_count=0, inf_count=0,
        layout="strided", stats_unavailable="uninitialised memory",
    )


PARTIAL = "partially_initialized"

# Ops that draw random numbers. Most overloads take a `generator` argument, but the plain ones
# (`rand`, `native_dropout`, ...) use the default generator without listing it in their schema.
_RANDOM_OPS = frozenset({
    "rand", "rand_like", "randn", "randn_like", "randint", "randint_like", "randperm", "normal",
    "normal_", "uniform_", "bernoulli", "bernoulli_", "multinomial", "exponential_", "cauchy_",
    "log_normal_", "geometric_", "random_", "poisson", "binomial", "native_dropout",
    "_fused_dropout", "dropout", "feature_dropout", "alpha_dropout", "feature_alpha_dropout",
    "rrelu_with_noise", "_standard_gamma", "_sample_dirichlet",
})
# In-place ops that overwrite their target without reading it.
_PURE_WRITES = frozenset({
    "copy_", "fill_", "zero_", "normal_", "uniform_", "random_", "bernoulli_", "exponential_",
    "cauchy_", "log_normal_", "geometric_",
})
GENERATOR_STATE = "generator_state"

# Ops that rewrite a tensor's metadata in place (their schema says `Tensor(a!)`) but not its data.
_METADATA_ONLY = frozenset({
    "t_", "transpose_", "swapaxes_", "swapdims_", "squeeze_", "unsqueeze_", "as_strided_",
    "detach_", "resize_", "resize_as_", "set_", "requires_grad_",
})

_OWN_DIRS = tuple(
    os.path.normcase(os.path.dirname(p))
    for p in (torch.__file__, os.path.dirname(os.path.abspath(__file__)))
)


def _source_site() -> str | None:
    """The innermost frame outside torch and torch-diverge (the line that issued the op)."""
    frame = sys._getframe(2)
    for _ in range(100):
        if frame is None:
            return None
        filename = frame.f_code.co_filename
        if not filename.startswith("<") and not os.path.normcase(filename).startswith(_OWN_DIRS):
            return f"{filename}:{frame.f_lineno} in {frame.f_code.co_name}"
        frame = frame.f_back  # type: ignore[assignment]
    return None


def _generator_state(
    args: tuple[Any, ...], kwargs: dict[str, Any], tensors: list[torch.Tensor]
) -> str:
    """Identity of the random-number state a random op is about to consume.

    CPU only: an explicit `torch.Generator` or the default generator is read with `get_state()`
    before the op runs. Any other device is recorded as unsupported, which makes the operation
    unresolved instead of leaving the generator out of the evidence.
    """
    explicit = next(
        (v for v in (*args, *kwargs.values()) if isinstance(v, torch.Generator)), None
    )
    device: str
    if explicit is not None:
        device = explicit.device.type
    else:
        requested = kwargs.get("device")
        device = (
            torch.device(requested).type if isinstance(requested, (str, torch.device))
            else (tensors[0].device.type if tensors else "cpu")
        )
    if device != "cpu":
        return f"unsupported:generator_state:{device}"
    try:
        state = (explicit if explicit is not None else torch.default_generator).get_state()
        return "gen:" + hashlib.blake2b(state.numpy().tobytes(), digest_size=16).hexdigest()
    except Exception as exc:  # noqa: BLE001
        return f"unsupported:generator_state:{type(exc).__name__}"


def _storage_ptr(t: torch.Tensor) -> int | None:
    try:
        return int(t.untyped_storage().data_ptr())
    except Exception:  # noqa: BLE001  tensors without storage (meta, subclasses, ...)
        return None


@dataclass
class _Pending:
    """What is known about an op before it runs."""

    phase: Phase
    module: str | None
    module_call: int | None
    inputs: list[TensorFingerprint]
    site: str | None
    tensors: list[torch.Tensor]  # the input tensors themselves (to spot aliasing and in-place)
    written: list[torch.Tensor]  # the arguments the op writes into (from its schema)
    arguments: dict[str, str]  # canonical non-tensor arguments (recorder/arguments.py)
    write_only: list[int]  # positions in `inputs` that the op only overwrites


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
        cache_fingerprints: bool = True,
        backward_hooks: Literal["auto", "module", "tensor"] = "auto",
    ):
        if backward_hooks not in ("auto", "module", "tensor"):
            raise ValueError(
                f"backward_hooks must be 'auto', 'module' or 'tensor', not {backward_hooks!r}"
            )
        self.model = model
        self.optimizer = optimizer
        self.stack_seq = stack_seq
        # How backward operations are attributed to modules. "module" uses full module backward
        # hooks, which wrap outputs in a view and so break in-place activations; "tensor" hooks the
        # first output tensor of each module instead; "auto" picks "tensor" for models that contain
        # in-place modules.
        self.backward_hooks = backward_hooks
        self.limits: list[str] = []
        self._tensor_handles: list[Any] = []
        self._hooked: dict[int, Any] = {}
        # Inputs are usually earlier outputs, so a fingerprint is reused while nothing has written
        # to the tensor: its version counter is unchanged AND no traced op has written to its
        # storage (the counter alone misses `_foreach_*_`, fused and batch-norm writes). Writes
        # outside the traced ops (NumPy views, C extensions) are invisible to both. The cache holds
        # weak references only: a strong reference makes PyTorch insert extra `detach` ops into
        # the trace, and an entry is dropped when its tensor is freed.
        self.cache_fingerprints = cache_fingerprints
        self.stack: list[str] | None = None
        self.names = {m: (n or "<root>") for n, m in model.named_modules()}
        self.entries: list[FineEntry] = []
        self.fallback_reason: str | None = None
        self._reset()

    def _reset(self) -> None:
        self.entries = []
        self._seq = 0
        self._stack: list[tuple[str, int]] = []  # (module, which call of it) of the live forwards
        self._bwd_module: str | None = None
        self._bwd_task = -1
        self._in_optimizer = False
        self._calls: dict[tuple[str, str], int] = {}
        self._entered: dict[str, int] = {}  # forward calls started, per module
        self._bwd_visits: dict[str, int] = {}  # backward visits started, per module
        self._cache: dict[int, tuple[weakref.ref[torch.Tensor], int, int, TensorFingerprint]] = {}
        self._epoch: dict[int, int] = {}  # storage address -> number of traced writes to it
        self._coverage: dict[int, _Coverage] = {}  # storage address -> written bytes (empty only)
        self._busy = False  # fingerprinting runs ops too; don't log the recorder's own work

    @staticmethod
    def _fingerprint(t: torch.Tensor) -> TensorFingerprint:
        """Fingerprint `t`; a tensor that cannot be fingerprinted is recorded as such instead of
        crashing the traced step (replay never claims a difference or a match for it)."""
        try:
            return fingerprint(t)
        except Exception as exc:  # noqa: BLE001
            return TensorFingerprint.placeholder(t, exc)

    def _register_empty(self, t: torch.Tensor) -> None:
        """Start tracking the bytes of a storage that `empty` just allocated."""
        try:
            storage = t.untyped_storage()
            ptr, nbytes = int(storage.data_ptr()), int(storage.nbytes())
        except Exception:  # noqa: BLE001  tensors without storage
            return
        if nbytes == 0:
            return
        coverage = self._coverage

        def forget(ref: Any) -> None:  # the storage is gone: its address may be reused
            entry = coverage.get(ptr)
            if entry is not None and entry.ref is ref:
                del coverage[ptr]

        try:
            coverage[ptr] = _Coverage(nbytes, weakref.ref(storage, forget))
        except TypeError:  # not weak-referenceable: leave it untracked
            return

    def _mark_written(self, w: torch.Tensor) -> None:
        ptr = _storage_ptr(w)
        entry = self._coverage.get(ptr) if ptr is not None else None
        if entry is None:
            return
        region = _dense_region(w)
        if region is not None:
            entry.add(*region)
        else:
            entry.untracked = True

    def _verdict(self, t: torch.Tensor) -> str:
        """"ok" (fingerprint it), "uninit" (nothing it holds was ever written) or "partial"
        (some of what it holds was written, some not, or that cannot be told)."""
        ptr = _storage_ptr(t)
        entry = self._coverage.get(ptr) if ptr is not None else None
        if entry is None or t.numel() == 0:
            return "ok"
        region = _dense_region(t)
        written_somewhere = bool(entry.intervals) or entry.untracked
        if region is None:  # a strided view: only a fully written storage vouches for it
            if entry.covers(0, entry.nbytes):
                return "ok"
            return "partial" if written_somewhere else "uninit"
        if entry.covers(*region):
            return "ok"
        # A write through a strided view may have touched this region; it cannot be ruled out.
        return "partial" if entry.overlaps(*region) or entry.untracked else "uninit"

    def _cached_fingerprint(self, t: torch.Tensor, fresh: bool = False) -> TensorFingerprint:
        """Fingerprint `t`, reusing the last one while nothing has written to it (see __init__).
        Memory that `empty` allocated is fingerprinted only where it has been written: a tensor
        nobody wrote gets the "uninitialized" stand-in, a half-written one is "not comparable".
        `fresh` skips the lookup: an op has just written to `t`."""
        version = dispatch.tensor_version(t)
        ptr = _storage_ptr(t)
        epoch = self._epoch.get(ptr, 0) if ptr is not None else 0
        if version is not None and not fresh:
            hit = self._cache.get(id(t))
            if hit is not None and hit[0]() is t and hit[1] == version and hit[2] == epoch:
                return hit[3]
        verdict = self._verdict(t)
        if verdict == "uninit":
            fp = _uninitialised(t)
        elif verdict == "partial":
            fp = TensorFingerprint.placeholder(t, UnsupportedTensorError(
                PARTIAL, "only part of this buffer has been written, so its contents are undefined"
            ))
        else:
            fp = self._fingerprint(t)
        if version is not None and (verdict != "ok" or self.cache_fingerprints):
            self._remember(t, version, epoch, fp)
        return fp

    def _remember(self, t: torch.Tensor, version: int, epoch: int, fp: TensorFingerprint) -> None:
        key = id(t)
        cache = self._cache

        def forget(ref: weakref.ref[torch.Tensor]) -> None:
            entry = cache.get(key)
            if entry is not None and entry[0] is ref:
                del cache[key]

        try:
            cache[key] = (weakref.ref(t, forget), version, epoch, fp)
        except TypeError:  # not weak-referenceable: just do not cache it
            pass

    def _output_fingerprint(
        self, t: torch.Tensor, name: str, kind: str, pending: _Pending | None
    ) -> TensorFingerprint:
        # A tensor the op wrote into (`copy_`, `add(..., out=t)`, a batch-norm running statistic)
        # has real contents now, and its version counter only moves after the op returns.
        # Metadata-only ops (`t_`, `resize_`) write nothing.
        written = (
            pending is not None
            and name.removeprefix("aten::") not in _METADATA_ONLY
            and any(t is w for w in pending.written)
        )
        return self._cached_fingerprint(t, fresh=written)

    def _add(
        self, kind: Literal["op", "module"], phase: Phase, module: str | None, name: str,
        tensors: list[torch.Tensor], call_index: int | None = None,
        pending: _Pending | None = None, overload: str | None = None,
    ) -> None:
        if kind == "op" and self._seq == self.stack_seq:
            self.stack = _user_stack()
        self._busy = True
        try:
            outputs = [self._output_fingerprint(t, name, kind, pending) for t in tensors]
        finally:
            self._busy = False
        extra: dict[str, Any] = {}
        if pending is not None:
            extra = {
                "overload": overload, "inputs": pending.inputs, "inputs_captured": True,
                "arguments": pending.arguments, "arguments_captured": True,
                "write_only_inputs": pending.write_only,
                "module_call": pending.module_call, "site": pending.site,
            }
        self.entries.append(
            FineEntry(
                seq=self._seq, kind=kind, phase=phase, module=module, name=name,
                call_index=call_index, outputs=outputs, **extra,
            )
        )
        self._seq += 1

    def _module_entry(self, phase: Phase, mod: torch.nn.Module, tensors: list[torch.Tensor]) -> None:
        qual = self.names[mod]
        idx = self._calls.get((phase, qual), 0)
        self._calls[(phase, qual)] = idx + 1
        self._add("module", phase, qual, type(mod).__name__, tensors, call_index=idx)

    def _context(self) -> tuple[Phase, str | None, int | None]:
        """Phase, active module and which call (or backward visit) of it we are in."""
        if self._in_optimizer:
            return "optimizer", None, None
        task = dispatch.backward_task()
        if task != -1:
            if task != self._bwd_task:  # a new backward() call: forget the previous pass's module
                self._bwd_task, self._bwd_module = task, None
            module = self._bwd_module
            visit = self._bwd_visits.get(module, 0) - 1 if module is not None else None
            return "backward", module, visit
        if not self._stack:
            return "forward", None, None
        module, call = self._stack[-1]
        return "forward", module, call

    def _on_pre(
        self, name: str, overload: str, args: tuple[Any, ...], kwargs: dict[str, Any],
        written: list[torch.Tensor], names: list[str],
    ) -> _Pending | None:
        if self._busy:
            return None
        phase, module, call = self._context()
        self._busy = True
        try:
            tensors = _tensors((args, kwargs))
            inputs = [self._cached_fingerprint(t) for t in tensors]
        finally:
            self._busy = False
        # Backward ops run in the autograd engine: a Python line there would be the call to
        # .backward(), not the code that made the op, so none is recorded.
        site = None if phase == "backward" else _source_site()
        arguments = canonical_arguments(args, kwargs, names)
        if "generator" in names or name.removeprefix("aten::") in _RANDOM_OPS:
            arguments[GENERATOR_STATE] = _generator_state(args, kwargs, tensors)
        write_only = self._write_only(name, overload, tensors, written)
        return _Pending(phase, module, call, inputs, site, tensors, written, arguments, write_only)

    @staticmethod
    def _write_only(
        name: str, overload: str, tensors: list[torch.Tensor], written: list[torch.Tensor]
    ) -> list[int]:
        """Positions of input tensors the op overwrites without reading."""
        base = name.removeprefix("aten::")
        if overload.endswith(".out"):
            targets = written
        elif base in _PURE_WRITES and written:
            targets = written[:1]
        else:
            return []
        return [i for i, t in enumerate(tensors) if any(t is w for w in targets)]

    def _on_post(self, name: str, overload: str, out: Any, pending: _Pending | None) -> None:
        if self._busy or pending is None:
            return
        if name.removeprefix("aten::") not in _METADATA_ONLY:
            for w in pending.written:  # whatever shares this storage is stale from now on
                ptr = _storage_ptr(w)
                if ptr is not None:
                    self._epoch[ptr] = self._epoch.get(ptr, 0) + 1
                self._mark_written(w)
        tensors = _tensors(out)
        if _returns_uninitialised(name):
            for t in tensors:
                self._register_empty(t)
        # An op's effect is what it returns plus what it wrote into (`_foreach_add_` returns
        # nothing; batch norm updates running statistics it does not return).
        tensors += [w for w in pending.written if not any(w is t for t in tensors)]
        if not tensors:
            return
        self._add(
            "op", pending.phase, pending.module, name, tensors, pending=pending, overload=overload
        )

    def _use_tensor_hooks(self) -> bool:
        if self.backward_hooks == "tensor":
            return True
        if self.backward_hooks == "module":
            return False
        return any(getattr(m, "inplace", False) is True for m in self.names)

    def _hook_output(self, qual: str, out: Any) -> None:
        """Attribute the backward work that starts at each output of this module to the module.

        A tensor is identified by its autograd node, not by the Python object: an in-place module
        (`ReLU(inplace=True)`) returns the tensor its input module already returned, but with a new
        node, so it gets its own hook, while a parent module that returns its child's output (same
        node) does not: the innermost module that produced a node owns it. One call of a module is
        one visit however many of its outputs receive a gradient."""
        outputs = [t for t in _tensors(out) if t.requires_grad]
        if not outputs:
            return
        fired = [False]

        def on_grad(_grad: torch.Tensor, qual: str = qual) -> None:
            self._bwd_module = qual
            if not fired[0]:
                fired[0] = True
                self._bwd_visits[qual] = self._bwd_visits.get(qual, 0) + 1

        for t in outputs:
            node = t.grad_fn if t.grad_fn is not None else t
            if id(node) in self._hooked:
                continue
            self._hooked[id(node)] = node  # held until the recording ends, so ids stay unique
            self._tensor_handles.append(t.register_hook(on_grad))

    def _install_hooks(self) -> list[Any]:
        handles: list[Any] = []
        tensor_mode = self._use_tensor_hooks()
        if tensor_mode:
            self.limits.append(
                "the model has in-place modules, so backward operations are attributed through "
                "tensor hooks and module-level backward entries are not recorded"
                if self.backward_hooks == "auto"
                else "backward operations are attributed through tensor hooks; module-level "
                "backward entries are not recorded"
            )
        for mod in self.names:
            qual = self.names[mod]

            def fwd_pre(_m: torch.nn.Module, _a: Any, qual: str = qual) -> None:
                call = self._entered.get(qual, 0)
                self._entered[qual] = call + 1
                self._stack.append((qual, call))

            def fwd(m: torch.nn.Module, _a: Any, out: Any, qual: str = qual) -> None:
                self._stack.pop()
                self._module_entry("forward", m, _tensors(out))
                if tensor_mode:
                    self._hook_output(qual, out)

            def bwd_pre(_m: torch.nn.Module, _g: Any, qual: str = qual) -> None:
                self._bwd_module = qual
                self._bwd_visits[qual] = self._bwd_visits.get(qual, 0) + 1

            def bwd(m: torch.nn.Module, grad_in: Any, _grad_out: Any) -> None:
                self._module_entry("backward", m, _tensors(grad_in))

            handles.append(mod.register_forward_pre_hook(fwd_pre))
            handles.append(mod.register_forward_hook(fwd))
            if not tensor_mode:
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
        self.limits = []
        self._tensor_handles = []
        self._hooked = {}
        use_ops = dispatch.available()
        self.fallback_reason = None if use_ops else dispatch.unavailable_reason()
        handles = self._install_hooks()
        ctx: Any = dispatch.op_tracing(self._on_pre, self._on_post) if use_ops else nullcontext()
        try:
            with ctx:
                yield
        finally:
            for h in handles:
                h.remove()
            for h in self._tensor_handles:
                h.remove()
            self._tensor_handles = []
            self._hooked = {}

    def log(self, step: int) -> FineLog:
        return FineLog(
            step=step, entries=self.entries, fallback_reason=self.fallback_reason, stack=self.stack,
            limits=list(self.limits),
        )


