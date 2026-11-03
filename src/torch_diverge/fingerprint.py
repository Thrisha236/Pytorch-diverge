"""Tensor fingerprints: a bitwise hash plus magnitude statistics (SPEC.md §6.2)."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from pydantic import BaseModel


class TensorFingerprint(BaseModel):
    shape: tuple[int, ...]
    dtype: str
    device: str
    hash: str
    sum: float
    abs_sum: float
    l2: float
    max_abs: float
    nan_count: int
    inf_count: int


class DiffStats(BaseModel):
    max_abs_diff: float
    relative_l2: float


def _to_cpu(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to("cpu")


def _hash_bytes(t: torch.Tensor) -> str:
    raw = t.contiguous().reshape(-1).view(torch.uint8)
    h = hashlib.blake2b(digest_size=16)
    h.update(str(t.dtype).encode())  # same bytes under different dtypes must not collide
    h.update(raw.numpy().tobytes())
    return h.hexdigest()


def fingerprint(t: torch.Tensor) -> TensorFingerprint:
    """Fingerprint a tensor. Equality of two tensors is equality of `hash`."""
    device = str(t.device)
    c = _to_cpu(t)
    if c.is_complex():
        vals = c.abs().to(torch.float64)
        nan = int(torch.isnan(c).sum())
        inf = int(torch.isinf(c).sum())
        total = float(c.to(torch.complex128).sum().real) if c.numel() else 0.0
    else:
        vals = c.to(torch.float64)
        nan = int(torch.isnan(vals).sum())
        inf = int(torch.isinf(vals).sum())
        total = 0.0
    finite = vals[torch.isfinite(vals)]
    if not c.is_complex():
        total = float(finite.sum())
    return TensorFingerprint(
        shape=tuple(c.shape),
        dtype=str(c.dtype),
        device=device,
        hash=_hash_bytes(c),
        sum=total,
        abs_sum=float(finite.abs().sum()),
        l2=float(finite.square().sum().sqrt()),
        max_abs=float(finite.abs().max()) if finite.numel() else 0.0,
        nan_count=nan,
        inf_count=inf,
    )


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> DiffStats:
    """Magnitude of the difference between two same-shaped tensors."""
    x = _to_cpu(a).to(torch.float64)
    y = _to_cpu(b).to(torch.float64)
    delta = x - y
    max_abs = float(delta.abs().max()) if delta.numel() else 0.0
    denom = float(x.square().sum().sqrt())
    num = float(delta.square().sum().sqrt())
    return DiffStats(max_abs_diff=max_abs, relative_l2=num / denom if denom else num)


# Hashing large tensors dominates the cost of recording a step. hashlib releases the GIL on big
# buffers, so leaf buffers are hashed in chunks on a thread pool and the chunk digests are
# combined in order: the result is the same for any number of threads.
_CHUNK = 256 * 1024
_PARALLEL_MIN = 1024 * 1024  # total leaf bytes below which threads are not worth it
_MAX_WORKERS = min(8, os.cpu_count() or 1)
_pool: ThreadPoolExecutor | None = None
_pool_pid = -1


def _get_pool() -> ThreadPoolExecutor:
    global _pool, _pool_pid
    if _pool is None or _pool_pid != os.getpid():  # a forked child must not reuse the parent's
        _pool, _pool_pid = ThreadPoolExecutor(_MAX_WORKERS), os.getpid()
    return _pool


def _chunk_digest(view: memoryview) -> bytes:
    return hashlib.blake2b(view, digest_size=16).digest()


def _leaf_digests(buffers: list[memoryview]) -> list[bytes]:
    """One 16-byte digest per buffer (its chunk digests combined, with its length)."""
    chunked = [[b[i : i + _CHUNK] for i in range(0, len(b), _CHUNK)] or [b] for b in buffers]
    flat = [c for chunks in chunked for c in chunks]
    if _MAX_WORKERS > 1 and sum(len(b) for b in buffers) >= _PARALLEL_MIN:
        digests = list(_get_pool().map(_chunk_digest, flat))
    else:
        digests = [_chunk_digest(c) for c in flat]
    out, pos = [], 0
    for buf, chunks in zip(buffers, chunked, strict=True):
        h = hashlib.blake2b(len(buf).to_bytes(8, "little"), digest_size=16)
        for d in digests[pos : pos + len(chunks)]:
            h.update(d)
        pos += len(chunks)
        out.append(h.digest())
    return out


def _collect(parts: list[bytes | memoryview], obj: object) -> None:
    """Flatten `obj` into byte tokens, with raw leaf buffers left as memoryviews (zero-copy)."""
    if isinstance(obj, torch.Tensor):
        c = _to_cpu(obj).contiguous()
        parts.append(b"T" + str(c.dtype).encode() + str(tuple(c.shape)).encode())
        parts.append(c.reshape(-1).view(torch.uint8).numpy().data)  # zero-copy memoryview
    elif isinstance(obj, np.ndarray) and not obj.dtype.hasobject:
        a = np.ascontiguousarray(obj)
        parts.append(b"N" + str(a.dtype).encode() + str(a.shape).encode())
        parts.append(a.reshape(-1).view(np.uint8).data)  # zero-copy memoryview
    elif isinstance(obj, Mapping):
        parts.append(b"D" + str(len(obj)).encode())
        for k in sorted(obj, key=repr):
            parts.append(repr(k).encode())
            _collect(parts, obj[k])
    elif isinstance(obj, (list, tuple)):
        parts.append(b"L" + str(len(obj)).encode())
        for v in obj:
            _collect(parts, v)
    else:
        parts.append(b"R" + repr(obj).encode())


def hash_nested(obj: object) -> str:
    """Bitwise hash of tensors/arrays nested in dicts, lists and tuples (order-stable)."""
    parts: list[bytes | memoryview] = []
    _collect(parts, obj)
    digests = iter(_leaf_digests([p for p in parts if isinstance(p, memoryview)]))
    h = hashlib.blake2b(digest_size=16)
    for part in parts:
        h.update(next(digests) if isinstance(part, memoryview) else part)
    return h.hexdigest()
