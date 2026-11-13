"""What torch-diverge can and cannot do with a given model, checked before a replay is attempted.

The result is stored in the run (`meta.json["capabilities"]`) when it is recorded, so `replay` can
refuse a configuration that cannot work before it starts any process, and can tell the user about
limits that apply to a configuration that can.

    supported    tested and expected to work
    limited      works, with a stated restriction
    untested     the code path exists but was never run on this kind of hardware
    unsupported  will not work; replay is refused
"""

from __future__ import annotations

import contextlib
from typing import Literal

import torch
from pydantic import BaseModel

from torch_diverge.recorder import dispatch

Status = Literal["supported", "limited", "untested", "unsupported"]

_PARALLEL = {"DistributedDataParallel", "DataParallel", "FullyShardedDataParallel", "FSDP"}
# Words in a class name that suggest a wrapper torch-diverge has never seen (accelerate, DeepSpeed,
# Lightning, home-made ones). They are not refused, but they are not called supported either.
_WRAPPER_WORDS = ("Wrapper", "Engine", "Parallel", "Sharded", "Offload")


def _is_parallel_instance(m: torch.nn.Module) -> bool:
    """Real wrapper classes, however a subclass is named."""
    classes: list[type] = [torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel]
    for name in ("FullyShardedDataParallel", "FSDPModule"):  # FSDP1 and FSDP2 (fully_shard)
        with contextlib.suppress(Exception):  # distributed support is optional
            from torch.distributed import fsdp

            classes.append(getattr(fsdp, name))
    return isinstance(m, tuple(classes))


def _is_scripted(m: torch.nn.Module) -> bool:
    return isinstance(m, torch.jit.ScriptModule) or isinstance(
        getattr(m, "forward", None), torch.jit.ScriptFunction
    )


def _forward_is_compiled(m: torch.nn.Module) -> bool:
    forward = getattr(m, "forward", None)
    return hasattr(forward, "_torchdynamo_orig_callable") or (
        getattr(m, "_compiled_call_impl", None) is not None
    )


class Capability(BaseModel):
    name: str
    status: Status
    detail: str


def unsupported(caps: list[Capability]) -> list[Capability]:
    return [c for c in caps if c.status == "unsupported"]


def _device_types(model: torch.nn.Module) -> set[str]:
    return {t.device.type for t in (*model.parameters(), *model.buffers())}


def check_capabilities(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> list[Capability]:
    """Every check, in a fixed order, each with a status and a plain-language detail."""
    modules = list(model.modules())
    names = {type(m).__name__ for m in modules}
    out: list[Capability] = []

    if dispatch.available():
        out.append(Capability(
            name="operation_tracing", status="supported",
            detail="aten operations can be traced with TorchDispatchMode",
        ))
    else:
        out.append(Capability(
            name="operation_tracing", status="limited",
            detail=f"{dispatch.unavailable_reason()}; replay gives module-level results only",
        ))

    inplace = [n for n, m in model.named_modules() if getattr(m, "inplace", False) is True]
    if inplace:
        shown = ", ".join(repr(n or "<root>") for n in inplace[:3])
        out.append(Capability(
            name="inplace_activations", status="limited",
            detail=(
                f"in-place modules ({shown}) conflict with module backward hooks, so backward "
                "operations are attributed through tensor hooks and module-level backward entries "
                "are not recorded"
            ),
        ))
    else:
        out.append(Capability(
            name="inplace_activations", status="supported",
            detail=(
                "no in-place modules found (in-place operations written inside forward(), such as "
                "`x += y` or `F.relu(x, inplace=True)`, cannot be detected in advance; a replay "
                "that fails on one is repeated with tensor hooks)"
            ),
        ))

    compiled_inplace = any(_forward_is_compiled(m) for m in modules)
    scripted = any(_is_scripted(m) for m in modules)
    if scripted:
        out.append(Capability(
            name="scripted_model", status="unsupported",
            detail="torch.jit.script / torch.jit.trace: the module hooks and eager operation trace "
            "do not apply to TorchScript; replay the eager model instead",
        ))
    else:
        out.append(Capability(name="scripted_model", status="supported", detail="not scripted"))
    if "OptimizedModule" in names or compiled_inplace:
        out.append(Capability(
            name="compiled_model", status="unsupported",
            detail="torch.compile: the dispatch trace would see compiled graphs, not the eager "
            "operations that ran; replay the eager model instead",
        ))
    else:
        out.append(Capability(name="compiled_model", status="supported", detail="not compiled"))

    wrappers = sorted(names & _PARALLEL)
    wrappers += sorted(
        type(m).__name__ for m in modules
        if _is_parallel_instance(m) and type(m).__name__ not in _PARALLEL
    )
    unknown = sorted({
        type(m).__name__ for m in modules
        if type(m).__name__ not in wrappers
        and not type(m).__module__.startswith("torch.")
        and any(w in type(m).__name__ for w in _WRAPPER_WORDS)
    })
    if wrappers:
        out.append(Capability(
            name="parallel_wrapper", status="unsupported",
            detail=f"{', '.join(dict.fromkeys(wrappers))}: multi-process and multi-device "
            "training is not replayed; record and replay a single-process run",
        ))
    elif unknown:
        out.append(Capability(
            name="parallel_wrapper", status="untested",
            detail=f"{', '.join(unknown)}: looks like a model wrapper that torch-diverge has never "
            "been run with; replay may not behave as for a plain module",
        ))
    else:
        out.append(Capability(
            name="parallel_wrapper", status="supported", detail="no parallel wrapper",
        ))

    devices = _device_types(model)
    if not devices - {"cpu"}:
        out.append(Capability(name="device", status="supported", detail="CPU"))
    elif devices - {"cpu", "cuda"}:
        odd = ", ".join(sorted(devices - {"cpu", "cuda"}))
        out.append(Capability(
            name="device", status="unsupported", detail=f"device type(s) not supported: {odd}",
        ))
    else:
        out.append(Capability(
            name="device", status="untested",
            detail="CUDA: no GPU run of this replay machinery exists for this build; the code path "
            "is the CPU one, and generator state is only captured on the CPU",
        ))

    params = list(model.parameters())
    if any(p.device.type == "meta" for p in params):
        out.append(Capability(
            name="parameters", status="unsupported",
            detail="meta-device parameters hold no data and cannot be checkpointed",
        ))
    elif any(p.layout != torch.strided or p.is_quantized for p in params):
        out.append(Capability(
            name="parameters", status="limited",
            detail="sparse or quantized parameters are fingerprinted but not all state restores",
        ))
    else:
        out.append(Capability(name="parameters", status="supported", detail="dense parameters"))
    return out
