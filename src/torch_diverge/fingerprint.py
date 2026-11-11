"""Tensor fingerprints (SPEC.md §6.2).

What a fingerprint means is defined in docs/fingerprint_semantics.md. In short: two tensors have
the same fingerprint when they have the same layout kind, dtype, logical shape and the same
element bit patterns, read in row-major order. Strides, storage offsets, views, memory format,
device and requires_grad are not part of the identity. The digest is BLAKE2b-128 over a
self-describing token stream, so it detects accidental differences; it is not a proof of equality.

`hash_nested()` and `fingerprint().hash` use one definition. Anything without a defined meaning
raises `UnsupportedValueError` instead of being hashed by `repr()` or by address.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import os
import struct
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel

# Bump when the byte-level definition below changes. Runs record it, and runs recorded with a
# different version are never compared (their hashes mean different things).
#   2: first logical-value format (P1).
#   3: bool tensors are hashed as logical values (any non-zero byte is True), the sparse COO
#      `is_coalesced()` flag is verified instead of trusted, and sparse tensors that break their
#      layout's invariants are rejected (P1.1).
HASH_VERSION = 3

# What the recorders store in place of a hash they could not compute. Two markers are equal, so
# a difference in such a value cannot be detected: comparisons report it as a warning.
UNHASHABLE_PREFIX = "unhashable:"


class UnsupportedValueError(TypeError):
    """A value has no defined fingerprint (`kind` says what it was)."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class UnsupportedTensorError(UnsupportedValueError):
    """A tensor of a kind that cannot be fingerprinted (nested, meta, mkldnn, ...)."""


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
    # "strided", "sparse_coo", "sparse_csr", ..., or "quantized:<scheme>". For a placeholder (a
    # tensor that could not be fingerprinted) it holds the kind of the error instead.
    layout: str = "strided"
    # Set (and `hash` is an "unhashable:" marker) when the tensor could not be fingerprinted.
    unsupported: str | None = None
    # Set when the hash is valid but the magnitude statistics could not be computed (a few exotic
    # dtypes); the statistics are then zero.
    stats_unavailable: str | None = None

    @classmethod
    def placeholder(cls, t: torch.Tensor, exc: BaseException) -> TensorFingerprint:
        """Stand-in for a tensor that could not be fingerprinted; never claims a value."""
        try:
            shape = tuple(int(d) for d in t.shape)
        except Exception:  # noqa: BLE001  exotic tensors may not even report a shape
            shape = ()
        kind = exc.kind if isinstance(exc, UnsupportedTensorError) else "unknown"
        return cls(
            shape=shape, dtype=str(getattr(t, "dtype", "?")), device=str(getattr(t, "device", "?")),
            hash=unhashable_marker(exc), sum=0.0, abs_sum=0.0, l2=0.0, max_abs=0.0, nan_count=0,
            inf_count=0, layout=kind, unsupported=f"{type(exc).__name__}: {exc}",
        )


class DiffStats(BaseModel):
    max_abs_diff: float
    relative_l2: float


def fingerprint_format() -> dict[str, Any]:
    """The hash definition in force, as recorded in a run's meta.json."""
    return {"version": HASH_VERSION, "algorithm": "blake2b-128", "leaf_bytes": _CHUNK}


def unhashable_marker(exc: BaseException) -> str:
    kind = exc.kind if isinstance(exc, UnsupportedValueError) else f"error:{type(exc).__name__}"
    return f"{UNHASHABLE_PREFIX}{kind}"


def is_unhashable(value: str | None) -> bool:
    return value is not None and value.startswith(UNHASHABLE_PREFIX)


def _to_cpu(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to("cpu")


# --- scheduling of the chunk hashing ------------------------------------------------------
# Hashing large tensors dominates the cost of recording a step, and hashlib releases the GIL on
# big buffers. A data buffer is cut into leaves of `_CHUNK` bytes, each leaf is hashed, and the
# leaf digests are combined in order. `_CHUNK` is part of the format (changing it changes every
# digest); the number of threads and the grouping of leaves into tasks are scheduling only and
# never change a digest.
_CHUNK = 256 * 1024
_PARALLEL_MIN = 1024 * 1024  # total data bytes below which threads are not worth it
_MAX_WORKERS = min(8, os.cpu_count() or 1)
_CHUNKS_PER_TASK = 1
_pool: ThreadPoolExecutor | None = None
_pool_pid = -1


def _get_pool() -> ThreadPoolExecutor:
    global _pool, _pool_pid
    if _pool is None or _pool_pid != os.getpid():  # a forked child must not reuse the parent's
        _pool, _pool_pid = ThreadPoolExecutor(_MAX_WORKERS), os.getpid()
    return _pool


def _chunk_digest(view: memoryview) -> bytes:
    return hashlib.blake2b(view, digest_size=16).digest()


def _group_digests(group: list[memoryview]) -> list[bytes]:
    return [_chunk_digest(c) for c in group]


def _leaf_digests(buffers: list[memoryview]) -> list[bytes]:
    """One 16-byte digest per data buffer: its length plus the digests of its leaves, in order."""
    chunk = _CHUNK
    chunked = [[b[i : i + chunk] for i in range(0, len(b), chunk)] or [b] for b in buffers]
    flat = [c for chunks in chunked for c in chunks]
    if _MAX_WORKERS > 1 and sum(len(b) for b in buffers) >= _PARALLEL_MIN:
        step = max(1, _CHUNKS_PER_TASK)
        groups = [flat[i : i + step] for i in range(0, len(flat), step)]
        digests = [d for part in _get_pool().map(_group_digests, groups) for d in part]
    else:
        digests = _group_digests(flat)
    out, pos = [], 0
    for buf, chunks in zip(buffers, chunked, strict=True):
        h = hashlib.blake2b(struct.pack("<Q", len(buf)), digest_size=16)
        for d in digests[pos : pos + len(chunks)]:
            h.update(d)
        pos += len(chunks)
        out.append(h.digest())
    return out


# --- the token stream ---------------------------------------------------------------------


class _Leaf:
    """A data buffer waiting to be hashed (zero-copy view of a tensor or array)."""

    __slots__ = ("view",)

    def __init__(self, view: memoryview) -> None:
        self.view = view


Part = bytes | _Leaf


def _tok(tag: bytes, payload: bytes) -> bytes:
    """tag (1 byte) + payload length (4 bytes, little endian) + payload."""
    if len(payload) > 0xFFFFFFFF:
        raise UnsupportedValueError(
            "size", "cannot fingerprint a single string or bytes value of more than 4 GiB"
        )
    return tag + struct.pack("<I", len(payload)) + payload


def _dims(shape: Any) -> bytes:
    n = len(shape)
    return struct.pack(f"<I{n}q", n, *shape)  # ndim, then each dimension as int64


def _dtype_dims(dtype: torch.dtype, shape: Any) -> bytes:
    return str(dtype).encode() + b"\x00" + _dims(shape)


def _layout_header(name: str, t: torch.Tensor) -> bytes:
    return name.encode() + b"\x00" + _dtype_dims(t.dtype, t.shape)


def _version_tag() -> bytes:
    return f"torch-diverge/v{HASH_VERSION}/blake2b-128/leaf{_CHUNK}".encode()


def _finalize_bytes(parts: list[Part]) -> bytes:
    digests = iter(_leaf_digests([p.view for p in parts if isinstance(p, _Leaf)]))
    h = hashlib.blake2b(digest_size=16)
    h.update(_tok(b"V", _version_tag()))
    for p in parts:
        h.update(next(digests) if isinstance(p, _Leaf) else p)
    return h.digest()


def _dense_tokens(parts: list[Part], c: torch.Tensor) -> torch.Tensor:
    """Tokens of a strided CPU tensor: header, then the digest of its row-major bytes."""
    if c.is_conj() or c.is_neg():  # materialise lazy conjugate / negation bits first
        c = c.resolve_conj().resolve_neg()
    c = c.contiguous()
    if c.dtype == torch.bool:
        # A bool holds one logical value; PyTorch reads any non-zero byte as True, but a view of
        # integer data can store 2 or 255. Hash the logical value, not the stored byte.
        raw = c.reshape(-1).view(torch.uint8)
        if bool((raw > 1).any()):
            c = (raw != 0).reshape(c.shape)
    try:
        data = c.reshape(-1).view(torch.uint8).numpy().data  # zero-copy memoryview
    except RuntimeError as exc:
        kind = "subclass" if "subclass" in str(exc) else "dtype"
        raise UnsupportedTensorError(
            kind, f"cannot read the bytes of a {type(c).__name__} of dtype {c.dtype}: {exc}"
        ) from exc
    parts.append(_tok(b"T", _dtype_dims(c.dtype, c.shape)))
    parts.append(_Leaf(data))
    return c


_COMPRESSED: dict[torch.layout, tuple[str, tuple[str, str, str]]] = {
    torch.sparse_csr: ("sparse_csr", ("crow_indices", "col_indices", "values")),
    torch.sparse_csc: ("sparse_csc", ("ccol_indices", "row_indices", "values")),
    torch.sparse_bsr: ("sparse_bsr", ("crow_indices", "col_indices", "values")),
    torch.sparse_bsc: ("sparse_bsc", ("ccol_indices", "row_indices", "values")),
}


def _invalid(message: str) -> UnsupportedTensorError:
    return UnsupportedTensorError("invalid", f"cannot fingerprint a malformed sparse tensor: {message}")


def _coo_in_range(indices: torch.Tensor, shape: torch.Size, sparse_dim: int) -> bool:
    if indices.numel() == 0:
        return True
    limits = torch.tensor(list(shape[:sparse_dim]), dtype=indices.dtype).unsqueeze(1)
    return bool(((indices >= 0) & (indices < limits)).all())


def _coo_is_canonical(indices: torch.Tensor) -> bool:
    """True when the (sparse_dim, nnz) indices are strictly increasing in lexicographic order."""
    sparse_dim, nnz = indices.shape
    if nnz < 2:
        return True
    if sparse_dim == 0:
        return False  # a scalar-shaped COO tensor holds at most one entry once coalesced
    before, after = indices[:, :-1], indices[:, 1:]
    differs = before != after
    first = differs.to(torch.uint8).argmax(dim=0, keepdim=True)  # first differing dimension
    ok = differs.any(dim=0) & (after.gather(0, first) > before.gather(0, first)).squeeze(0)
    return bool(ok.all())


def _coalesced(d: torch.Tensor) -> torch.Tensor:
    try:
        return d.coalesce()
    except (NotImplementedError, RuntimeError) as exc:
        raise UnsupportedTensorError(
            "dtype", f"cannot coalesce a sparse tensor of dtype {d.dtype}: {exc}"
        ) from exc


def _coo_tokens(parts: list[Part], d: torch.Tensor) -> torch.Tensor:
    # Logical sparse equality: a COO tensor is hashed in its coalesced form (duplicates summed,
    # indices sorted). Never densified. The `is_coalesced()` flag is a claim made by whoever built
    # the tensor (`is_coalesced=True` is not checked by PyTorch), so a tensor that claims to be
    # coalesced is verified and, if it is not, coalesced like any other.
    if not d.is_coalesced():
        d = _coalesced(d)
        indices, values = _to_cpu(d.indices()), _to_cpu(d.values())
        if not _coo_in_range(indices, d.shape, d.sparse_dim()):
            raise _invalid("an index is outside the tensor's shape")
    else:
        indices, values = _to_cpu(d.indices()), _to_cpu(d.values())
        if not _coo_in_range(indices, d.shape, d.sparse_dim()):
            raise _invalid("an index is outside the tensor's shape")
        if not _coo_is_canonical(indices):
            d = _coalesced(torch.sparse_coo_tensor(indices, values, d.shape))
            indices, values = d.indices(), d.values()
    header = _layout_header("sparse_coo", d) + struct.pack("<II", d.sparse_dim(), d.dense_dim())
    parts.append(_tok(b"S", header))
    _dense_tokens(parts, indices)
    return _dense_tokens(parts, values)


def _canonical_compressed(
    d: torch.Tensor, name: str, accessors: tuple[str, str, str]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The (pointers, indices, values) of a CSR/CSC/BSR/BSC tensor on the host, validated and sorted.

    PyTorch does not check a compressed tensor's invariants when it is built. A pointer array that
    is wrong, an index out of range or a repeated index within a row (or column) has no meaning and
    is rejected. Indices stored in a different order within a row are the same tensor (the output
    of `sparse @ sparse` has them), so they are sorted, carrying their values, before hashing.
    """
    pointers = _to_cpu(getattr(d, accessors[0])())
    indices = _to_cpu(getattr(d, accessors[1])())
    values = _to_cpu(d.values())
    nb = pointers.dim() - 1  # batch dimensions
    nnz = indices.shape[-1]
    if values.shape[nb] != nnz:
        raise _invalid("the number of values differs from the number of stored indices")
    rows, cols = d.shape[nb], d.shape[nb + 1]
    block = tuple(values.shape[nb + 1 : nb + 3]) if name in ("sparse_bsr", "sparse_bsc") else (1, 1)
    by_row = name in ("sparse_csr", "sparse_bsr")  # compressed along rows
    n_compressed = (rows // block[0]) if by_row else (cols // block[1])
    n_plain = (cols // block[1]) if by_row else (rows // block[0])
    batch = 1
    for extent in pointers.shape[:-1]:
        batch *= extent
    c = pointers.to(torch.int64).reshape(batch, pointers.shape[-1])
    p = indices.to(torch.int64).reshape(batch, nnz)
    if c.shape[1] != n_compressed + 1:
        raise _invalid("the pointer array has the wrong length for the tensor's shape")
    if bool((c[:, 0] != 0).any()) or bool((c[:, -1] != nnz).any()):
        raise _invalid("the pointer array must start at 0 and end at the number of stored values")
    if bool((c[:, 1:] < c[:, :-1]).any()):
        raise _invalid("the pointer array decreases")
    if nnz == 0:
        return pointers, indices, values
    if bool(((p < 0) | (p >= n_plain)).any()):
        raise _invalid("a stored index is outside the tensor's shape")
    if nnz == 1:
        return pointers, indices, values
    starts = torch.zeros(batch, nnz + 1, dtype=torch.bool)
    starts.scatter_(1, c[:, 1:-1], True)  # first entry of every row (or column) but the first
    inside = ~starts[:, 1:nnz]  # entry j+1 continues the row of entry j
    if bool(((p[:, 1:] < p[:, :-1]) & inside).any()):  # not sorted: sort within each row
        segment = starts[:, :nnz].to(torch.int64).cumsum(dim=1)
        by_index = p.argsort(dim=1, stable=True)
        by_segment = segment.gather(1, by_index).argsort(dim=1, stable=True)
        order = by_index.gather(1, by_segment)
        p = p.gather(1, order)
        rest = values.shape[nb + 1 :]
        flat = values.reshape(batch, nnz, *rest)
        flat = flat[torch.arange(batch).unsqueeze(1), order]
        values = flat.reshape(values.shape)
        indices = p.to(indices.dtype).reshape(indices.shape)
    if bool(((p[:, 1:] == p[:, :-1]) & inside).any()):
        raise _invalid("an index is stored twice in the same row or column")
    return pointers, indices, values


def _compressed_tokens(parts: list[Part], d: torch.Tensor) -> torch.Tensor:
    name, accessors = _COMPRESSED[d.layout]
    pointers, indices, values = _canonical_compressed(d, name, accessors)
    parts.append(_tok(b"S", _layout_header(name, d)))
    _dense_tokens(parts, pointers)
    _dense_tokens(parts, indices)
    return _dense_tokens(parts, values)


def _quantized_tokens(parts: list[Part], d: torch.Tensor) -> torch.Tensor:
    scheme = str(d.qscheme()).removeprefix("torch.")
    parts.append(_tok(b"Q", _layout_header(f"quantized:{scheme}", d)))
    try:
        ints = _dense_tokens(parts, _to_cpu(d.int_repr()))
    except RuntimeError as exc:
        raise UnsupportedTensorError("quantized", f"cannot read a {d.dtype} tensor: {exc}") from exc
    if scheme.startswith("per_tensor"):
        parts.append(_tok(b"q", struct.pack("<dq", d.q_scale(), d.q_zero_point())))
    elif scheme.startswith("per_channel"):
        parts.append(_tok(b"q", struct.pack("<q", d.q_per_channel_axis())))
        _dense_tokens(parts, _to_cpu(d.q_per_channel_scales()))
        _dense_tokens(parts, _to_cpu(d.q_per_channel_zero_points()))
    else:
        raise UnsupportedTensorError("quantized", f"unknown quantization scheme {scheme}")
    try:
        return _to_cpu(d).dequantize()  # statistics are taken on the dequantized values
    except RuntimeError:
        return ints


def _tensor_tokens(parts: list[Part], t: torch.Tensor) -> torch.Tensor:
    """Append the tokens of `t`; return a CPU tensor of its stored values (for statistics)."""
    if t.is_nested:
        raise UnsupportedTensorError(
            "nested", "cannot fingerprint a nested tensor: pass its component tensors or call "
            ".to_padded_tensor(...) first"
        )
    if t.device.type == "meta":
        raise UnsupportedTensorError("meta", "cannot fingerprint a meta tensor: it holds no data")
    layout = t.layout
    if layout == torch.strided and not t.is_quantized:  # the common case: one host copy, no more
        return _dense_tokens(parts, _to_cpu(t))
    d = t.detach()
    if d.is_quantized:
        return _quantized_tokens(parts, d)
    if layout == torch.sparse_coo:
        return _coo_tokens(parts, d)
    if layout in _COMPRESSED:
        return _compressed_tokens(parts, d)
    if str(layout) == "torch._mkldnn":
        raise UnsupportedTensorError(
            "mkldnn", "cannot fingerprint an mkldnn tensor: call .to_dense() first"
        )
    raise UnsupportedTensorError(str(layout), f"cannot fingerprint a tensor with layout {layout}")


@contextmanager
def _guard(path: set[int], obj: object) -> Iterator[None]:
    oid = id(obj)
    if oid in path:
        raise UnsupportedValueError(
            "cycle", "cannot fingerprint a structure that contains itself (a cycle)"
        )
    path.add(oid)
    try:
        yield
    finally:
        path.discard(oid)


def _array_tokens(parts: list[Part], a: np.ndarray[Any, Any]) -> None:
    if a.dtype.hasobject:
        raise UnsupportedValueError(
            "value:ndarray[object]", "cannot fingerprint a NumPy array of Python objects"
        )
    c = a if a.flags.c_contiguous else a.copy(order="C")
    if c.dtype == np.bool_ and bool((c.view(np.uint8) > 1).any()):
        c = c != 0  # a bool holds a logical value, as for tensors
    ident = a.dtype.str if a.dtype.names is None else str(a.dtype)
    parts.append(_tok(b"A", ident.encode() + b"\x00" + _dims(a.shape)))
    parts.append(_Leaf(c.reshape(-1).view(np.uint8).data))


_UNSET = object()  # a dataclass field that was never assigned


def _collect(parts: list[Part], obj: object, path: set[int]) -> None:
    """Flatten `obj` into tokens; raise UnsupportedValueError for anything without a meaning."""
    if isinstance(obj, torch.Tensor):
        _tensor_tokens(parts, obj)
    elif isinstance(obj, np.ma.MaskedArray):
        raise UnsupportedValueError(
            "value:MaskedArray",
            "cannot fingerprint a NumPy masked array: pass its data and mask as two plain arrays "
            "(np.ma.getdata and np.ma.getmaskarray)",
        )
    elif isinstance(obj, np.ndarray):
        _array_tokens(parts, obj)
    elif isinstance(obj, np.generic):
        parts.append(_tok(b"g", obj.dtype.str.encode() + b"\x00" + obj.tobytes()))
    elif isinstance(obj, enum.Enum):
        enum_cls = type(obj)  # the value is hashed too: composite flags have no member name
        parts.append(
            _tok(b"E", f"{enum_cls.__module__}.{enum_cls.__qualname__}\x00{obj.name or ''}".encode())
        )
        _collect(parts, obj.value, path)
    elif obj is None:
        parts.append(_tok(b"N", b""))
    elif isinstance(obj, bool):
        parts.append(_tok(b"B", b"\x01" if obj else b"\x00"))
    elif isinstance(obj, int):  # exact two's complement bytes: no digit limit, no __str__ override
        parts.append(_tok(b"I", int.to_bytes(obj, (obj.bit_length() + 8) // 8, "little", signed=True)))
    elif isinstance(obj, float):
        parts.append(_tok(b"F", struct.pack("<d", obj)))  # exact bits, so -0.0 and NaN payloads differ
    elif isinstance(obj, complex):
        parts.append(_tok(b"C", struct.pack("<dd", obj.real, obj.imag)))
    elif isinstance(obj, str):
        parts.append(_tok(b"s", str.encode(obj, "utf-8", "surrogatepass")))
    elif isinstance(obj, (bytes, bytearray)):
        parts.append(_tok(b"y", bytes(obj)))
    elif isinstance(obj, torch.dtype):
        parts.append(_tok(b"d", str(obj).encode()))
    elif isinstance(obj, torch.device):
        parts.append(_tok(b"v", str(obj).encode()))
    elif isinstance(obj, Mapping):
        with _guard(path, obj):
            items: list[tuple[bytes, list[Part], list[Part]]] = []
            for key, value in obj.items():
                key_parts: list[Part] = []
                _collect(key_parts, key, path)
                if any(isinstance(p, _Leaf) for p in key_parts):
                    raise UnsupportedValueError(
                        "key", "dictionary keys must be simple values (numbers, strings, ...), "
                        "not tensors or arrays"
                    )
                value_parts: list[Part] = []
                _collect(value_parts, value, path)
                items.append(
                    (b"".join(p for p in key_parts if isinstance(p, bytes)), key_parts, value_parts)
                )
            # Dictionary order never matters. Keys with identical encodings (distinct NaN objects)
            # are ordered by their values, so insertion order still does not matter.
            tied = Counter(item[0] for item in items)
            items.sort(key=lambda it: (it[0], _finalize_bytes(it[2]) if tied[it[0]] > 1 else b""))
            parts.append(_tok(b"M", struct.pack("<Q", len(items))))
            for _, key_parts, value_parts in items:
                parts.extend(key_parts)
                parts.extend(value_parts)
    elif isinstance(obj, (list, tuple)):  # lists and tuples are treated alike
        with _guard(path, obj):
            parts.append(_tok(b"L", struct.pack("<Q", len(obj))))
            for item in obj:
                _collect(parts, item, path)
    elif isinstance(obj, (set, frozenset)):
        digests = []
        with _guard(path, obj):
            for member in obj:
                member_parts: list[Part] = []
                _collect(member_parts, member, path)
                digests.append(_finalize_bytes(member_parts))
        parts.append(_tok(b"X", struct.pack("<Q", len(digests))))
        parts.extend(sorted(digests))  # set order never matters
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        with _guard(path, obj):
            fields = dataclasses.fields(obj)
            data_cls = type(obj)
            qualified = f"{data_cls.__module__}.{data_cls.__qualname__}".encode()
            parts.append(_tok(b"K", qualified + b"\x00" + struct.pack("<Q", len(fields))))
            for f in fields:
                parts.append(_tok(b"s", f.name.encode()))
                value = getattr(obj, f.name, _UNSET)
                if value is _UNSET:  # e.g. a field with init=False that was never assigned
                    parts.append(_tok(b"U", b""))
                else:
                    _collect(parts, value, path)
    else:
        value_cls = type(obj)
        raise UnsupportedValueError(
            f"value:{value_cls.__name__}",
            f"cannot fingerprint a value of type {value_cls.__module__}.{value_cls.__qualname__}. "
            "Convert it to tensors, numbers, strings, lists, dicts or a dataclass of those.",
        )


def hash_nested(obj: object) -> str:
    """Hex digest of tensors, arrays and simple values nested in dicts, lists, tuples, sets and
    dataclasses. Dict and set order never matter. Raises UnsupportedValueError for anything
    without a defined meaning, including cycles and absurdly deep nesting (see
    docs/fingerprint_semantics.md). Errors raised by PyTorch itself for exotic tensor subclasses
    other than those it recognises can still propagate."""
    parts: list[Part] = []
    try:
        _collect(parts, obj, set())
    except RecursionError as exc:
        raise UnsupportedValueError(
            "depth", "cannot fingerprint a structure nested this deeply"
        ) from exc
    return _finalize_bytes(parts).hex()


# --- statistics -----------------------------------------------------------------------------


_STATS_BLOCK = 1 << 20  # elements per block: bounds the temporary memory of the statistics


def _stats(c: torch.Tensor) -> dict[str, float | int]:
    """Magnitude statistics over the finite values (complex: over elements whose parts are both
    finite; `sum` is the real part of the sum). Indicators of size, not an exact record. Computed
    block by block in float64, so a huge tensor does not need several full-size copies."""
    flat = c.reshape(-1)
    nan = inf = 0
    total = abs_sum = sumsq = max_abs = 0.0
    for start in range(0, flat.numel(), _STATS_BLOCK):
        block = flat[start : start + _STATS_BLOCK]
        if block.is_complex():
            nan += int(torch.isnan(block).sum())
            inf += int(torch.isinf(block).sum())
            finite = block[torch.isfinite(block)]
            total += float(finite.to(torch.complex128).sum().real)
            vals = finite.abs().to(torch.float64)
        else:
            v = block.to(torch.float64)
            nan += int(torch.isnan(v).sum())
            inf += int(torch.isinf(v).sum())
            vals = v[torch.isfinite(v)]
            total += float(vals.sum())
        if vals.numel():
            abs_sum += float(vals.abs().sum())
            sumsq += float(vals.square().sum())
            max_abs = max(max_abs, float(vals.abs().max()))
    return {"sum": total, "abs_sum": abs_sum, "l2": sumsq**0.5, "max_abs": max_abs,
            "nan_count": nan, "inf_count": inf}


def _layout_name(t: torch.Tensor) -> str:
    if t.is_quantized:
        return f"quantized:{str(t.qscheme()).removeprefix('torch.')}"
    return str(t.layout).removeprefix("torch.")


def fingerprint(t: torch.Tensor) -> TensorFingerprint:
    """Fingerprint a tensor: its `hash` (equal to `hash_nested(t)`) plus magnitude statistics.

    Each tensor is copied to the host once. Sparse tensors are hashed through their stored
    components and never densified; statistics are over their stored values.
    """
    device = str(t.device)
    parts: list[Part] = []
    values = _tensor_tokens(parts, t)
    digest = _finalize_bytes(parts).hex()
    try:
        stats: dict[str, float | int] = _stats(values)
        stats_unavailable = None
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        # A few exotic dtypes (int4, bits8, ...) have a valid hash but cannot be converted to
        # float64: say so instead of failing, so `fingerprint` and `hash_nested` agree.
        stats = {"sum": 0.0, "abs_sum": 0.0, "l2": 0.0, "max_abs": 0.0, "nan_count": 0,
                 "inf_count": 0}
        stats_unavailable = f"{type(exc).__name__}: {exc}"
    return TensorFingerprint(
        shape=tuple(int(d) for d in t.shape),
        dtype=str(t.dtype),
        device=device,
        hash=digest,
        layout=_layout_name(t),
        stats_unavailable=stats_unavailable,
        **stats,  # type: ignore[arg-type]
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
