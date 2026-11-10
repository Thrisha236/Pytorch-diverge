"""P1: the documented meaning of a tensor fingerprint (docs/fingerprint_semantics.md).

Equality is about logical values, bitwise: same layout kind, dtype, shape and element bit patterns.
Memory layout (strides, offset, views, memory format), device and requires_grad do not matter.
"""

import dataclasses
import enum
import hashlib
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from torch_diverge import fingerprint as fp
from torch_diverge.fingerprint import (
    HASH_VERSION,
    UnsupportedTensorError,
    UnsupportedValueError,
    fingerprint,
    fingerprint_format,
    hash_nested,
)

CHUNK = fp._CHUNK


def flip_one_bit(t: torch.Tensor) -> torch.Tensor:
    c = t.clone()
    c.reshape(-1).view(torch.uint8)[0] ^= 1  # lowest bit of the first stored byte
    return c


def nan_with_payload(payload: int) -> torch.Tensor:
    return torch.tensor([0x7FC00000 | payload], dtype=torch.int32).view(torch.float32)


# ------------------------------------------------------------------ the documented format


def _tok(tag: bytes, payload: bytes) -> bytes:
    return tag + struct.pack("<I", len(payload)) + payload


def reference_hash(t: torch.Tensor) -> str:
    """Independent implementation of the documented v2 format for a dense strided tensor."""
    t = t.detach().cpu().contiguous()
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
    header = (str(t.dtype).encode() + b"\x00" + struct.pack("<I", t.dim())
              + b"".join(struct.pack("<q", d) for d in t.shape))
    chunks = [raw[i : i + CHUNK] for i in range(0, len(raw), CHUNK)] or [b""]
    data = hashlib.blake2b(struct.pack("<Q", len(raw)), digest_size=16)
    for c in chunks:
        data.update(hashlib.blake2b(c, digest_size=16).digest())
    tag = f"torch-diverge/v{HASH_VERSION}/blake2b-128/leaf{CHUNK}".encode()
    h = hashlib.blake2b(digest_size=16)
    h.update(_tok(b"V", tag))
    h.update(_tok(b"T", header))
    h.update(data.digest())
    return h.hexdigest()


@pytest.mark.parametrize(
    "t",
    [
        torch.arange(12.0).reshape(3, 4),
        torch.arange(12.0).reshape(3, 4).t(),
        torch.tensor(1.5),
        torch.zeros(0),
        torch.zeros(0, 3, dtype=torch.int64),
        torch.arange(10, dtype=torch.int16),
        torch.tensor([True, False, True]),
        torch.ones(5, dtype=torch.bfloat16),
        torch.tensor([1 + 2j, 3 - 4j]),
        torch.zeros(CHUNK - 1, dtype=torch.uint8),
        torch.zeros(CHUNK, dtype=torch.uint8),
        torch.zeros(CHUNK + 1, dtype=torch.uint8),
        torch.arange(CHUNK // 4 * 3 + 5, dtype=torch.float32),
    ],
)
def test_hash_matches_the_documented_format(t: torch.Tensor) -> None:
    assert hash_nested(t) == reference_hash(t)
    assert fingerprint(t).hash == reference_hash(t)  # one definition for both entry points


def test_format_metadata() -> None:
    assert HASH_VERSION == 2
    info = fingerprint_format()
    assert info == {"version": 2, "algorithm": "blake2b-128", "leaf_bytes": CHUNK}


# ------------------------------------------------------------------ what equality ignores


def test_clone_view_and_parameter_are_equal() -> None:
    a = torch.randn(6, 5, generator=torch.Generator().manual_seed(0))
    assert hash_nested(a) == hash_nested(a.clone())
    assert hash_nested(a[2:]) == hash_nested(a[2:].clone())  # storage offset
    assert hash_nested(torch.nn.Parameter(a.clone())) == hash_nested(a)  # requires_grad
    assert hash_nested(a.clone().requires_grad_()) == hash_nested(a)


def test_strides_and_memory_format_do_not_matter() -> None:
    a = torch.arange(24.0).reshape(2, 3, 4)
    assert hash_nested(a.permute(2, 0, 1)) == hash_nested(a.permute(2, 0, 1).contiguous())
    assert hash_nested(a.transpose(0, 1)) == hash_nested(a.transpose(0, 1).contiguous())
    n = torch.arange(2 * 3 * 4 * 5.0).reshape(2, 3, 4, 5)
    assert hash_nested(n) == hash_nested(n.contiguous(memory_format=torch.channels_last))
    assert hash_nested(a[:, ::2, :]) == hash_nested(a[:, ::2, :].contiguous())
    e = torch.arange(4.0).expand(3, 4)  # stride 0
    assert hash_nested(e) == hash_nested(e.contiguous())


def test_a_transposed_tensor_is_not_equal_to_the_original() -> None:
    a = torch.arange(12.0).reshape(3, 4)
    assert hash_nested(a.t().contiguous()) != hash_nested(a)  # same numbers, different shape


# ------------------------------------------------------------------ what equality distinguishes


@pytest.mark.parametrize(
    "t",
    [torch.arange(8.0), torch.arange(8.0, dtype=torch.float64), torch.arange(8.0).half(),
     torch.arange(8.0).bfloat16(), torch.arange(8, dtype=torch.int8), torch.arange(8),
     torch.tensor([True, False]), torch.tensor([1 + 1j, 2 - 2j])],
)
def test_one_flipped_bit_changes_the_hash(t: torch.Tensor) -> None:
    assert hash_nested(flip_one_bit(t)) != hash_nested(t)
    assert fingerprint(flip_one_bit(t)).hash != fingerprint(t).hash


def test_one_ulp_float_changes_are_detected() -> None:
    a = torch.ones(16)
    up = a.clone()
    up[7] = torch.nextafter(up[7], torch.tensor(2.0))
    assert hash_nested(up) != hash_nested(a)
    h = torch.ones(4, dtype=torch.float16)
    h2 = h.clone()
    h2[0] = torch.nextafter(h2[0], torch.tensor(2.0, dtype=torch.float16))
    assert hash_nested(h2) != hash_nested(h)


def test_shape_is_part_of_the_hash_in_both_entry_points() -> None:
    x = torch.arange(12.0)
    for a, b in ((x, x.reshape(3, 4)), (x.reshape(3, 4), x.reshape(4, 3)), (x.reshape(12, 1), x)):
        assert hash_nested(a) != hash_nested(b)
        assert fingerprint(a).hash != fingerprint(b).hash
    assert len({hash_nested(torch.zeros(s)) for s in ((0,), (0, 3), (3, 0), (0, 0))}) == 4


def test_dtype_is_part_of_the_hash_even_for_identical_values_or_bytes() -> None:
    assert hash_nested(torch.zeros(3)) != hash_nested(torch.zeros(3, dtype=torch.float64))
    assert hash_nested(torch.arange(3, dtype=torch.int32)) != hash_nested(torch.arange(3))
    assert hash_nested(torch.tensor([True])) != hash_nested(torch.tensor([1], dtype=torch.uint8))
    raw = torch.tensor([0x3F80, 0x4000], dtype=torch.int16)  # same bytes, two float formats
    assert hash_nested(raw.view(torch.float16)) != hash_nested(raw.view(torch.bfloat16))
    bits = torch.tensor([0x3F800000], dtype=torch.int32)
    assert hash_nested(bits.view(torch.float32)) != hash_nested(bits)  # float 1.0 vs int


def test_nan_payloads_are_distinguished() -> None:
    assert hash_nested(nan_with_payload(1)) != hash_nested(nan_with_payload(2))
    assert hash_nested(nan_with_payload(5)) == hash_nested(nan_with_payload(5))
    assert hash_nested(nan_with_payload(0)) != hash_nested(torch.tensor([float("-inf")]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_signed_zero_is_distinguished(dtype: torch.dtype) -> None:
    pos, neg = torch.tensor([0.0], dtype=dtype), torch.tensor([-0.0], dtype=dtype)
    assert hash_nested(pos) != hash_nested(neg)
    assert fingerprint(pos).hash != fingerprint(neg).hash
    assert hash_nested(torch.tensor([float("inf")])) != hash_nested(torch.tensor([float("-inf")]))


def test_empty_tensors() -> None:
    assert hash_nested(torch.zeros(0)) == hash_nested(torch.zeros(0))
    assert hash_nested(torch.zeros(0)) != hash_nested(torch.zeros(0, dtype=torch.int64))
    fpr = fingerprint(torch.zeros(0, 4))
    assert (fpr.shape, fpr.sum, fpr.max_abs, fpr.nan_count) == ((0, 4), 0.0, 0.0, 0)


@pytest.mark.parametrize(
    "dtype",
    [torch.bool, torch.float16, torch.bfloat16, torch.complex64, torch.complex128, torch.int8,
     torch.uint8, torch.int16, torch.int32, torch.int64, torch.float8_e4m3fn, torch.float8_e5m2,
     torch.uint16, torch.uint32, torch.uint64],
)
def test_every_common_dtype_is_hashable_and_value_sensitive(dtype: torch.dtype) -> None:
    a = torch.ones(4).to(dtype)
    b = torch.zeros(4).to(dtype)
    assert hash_nested(a) == hash_nested(a.clone())
    assert hash_nested(a) != hash_nested(b)
    assert fingerprint(a).dtype == str(dtype)


def test_fingerprint_stats_for_complex_ignore_non_finite_parts() -> None:
    fpr = fingerprint(torch.tensor([1 + 1j, complex(float("nan"), 0.0), 2 + 0j]))
    assert fpr.nan_count == 1
    assert fpr.sum == 3.0  # was nan before P1 (finding L-02)
    assert fpr.max_abs == pytest.approx(2.0)


# ------------------------------------------------------------------ parallel == serial == oracle


def _hash_with(monkeypatch: pytest.MonkeyPatch, obj: object, **settings: int) -> str:
    for name, value in settings.items():
        monkeypatch.setattr(fp, name, value)
    monkeypatch.setattr(fp, "_pool", None)  # rebuild the pool with the patched worker count
    return hash_nested(obj)


@pytest.mark.parametrize("nbytes", [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 3 * CHUNK + 7])
def test_serial_parallel_and_oracle_agree_at_chunk_boundaries(
    monkeypatch: pytest.MonkeyPatch, nbytes: int
) -> None:
    t = torch.arange(nbytes, dtype=torch.int64).to(torch.uint8)
    expected = reference_hash(t)
    serial = _hash_with(monkeypatch, [t], _PARALLEL_MIN=1 << 60, _MAX_WORKERS=1)
    parallel = _hash_with(monkeypatch, [t], _PARALLEL_MIN=0, _MAX_WORKERS=4)
    assert serial == hash_nested([t]) == parallel
    assert hash_nested(t) == expected


@pytest.mark.parametrize("workers", [1, 2, 8])
@pytest.mark.parametrize("chunks_per_task", [1, 2, 5])
def test_scheduling_never_changes_the_hash(
    monkeypatch: pytest.MonkeyPatch, workers: int, chunks_per_task: int
) -> None:
    obj = {"a": torch.randn(700_000, generator=torch.Generator().manual_seed(1)),
           "b": [torch.arange(70_000), torch.ones(3)], "c": np.arange(300_000)}
    baseline = hash_nested(obj)
    got = _hash_with(monkeypatch, obj, _PARALLEL_MIN=0, _MAX_WORKERS=workers,
                     _CHUNKS_PER_TASK=chunks_per_task)
    assert got == baseline


def test_the_leaf_size_is_part_of_the_format(monkeypatch: pytest.MonkeyPatch) -> None:
    t = torch.arange(100_000.0)
    default = hash_nested(t)
    monkeypatch.setattr(fp, "_CHUNK", 1024)
    assert hash_nested(t) != default  # changing the constant is a format change (documented)
    assert fingerprint_format()["leaf_bytes"] == 1024


def test_concurrent_hashing_from_many_threads_is_consistent() -> None:
    t = torch.randn(400_000, generator=torch.Generator().manual_seed(2))
    expected = hash_nested(t)
    with ThreadPoolExecutor(6) as ex:
        assert set(ex.map(lambda _: hash_nested(t), range(12))) == {expected}


def test_structure_is_unambiguous() -> None:
    z = torch.zeros(4)
    assert hash_nested([z, z]) != hash_nested([torch.zeros(8)])
    assert hash_nested([[z], z]) != hash_nested([z, [z]])
    assert hash_nested({"a": [z]}) != hash_nested({"a": z})
    assert hash_nested([]) != hash_nested({})
    assert hash_nested([1, 2]) != hash_nested([12])


# ------------------------------------------------------------------ sparse


def _coo(indices: list[list[int]], values: list[float], size: tuple[int, ...]) -> torch.Tensor:
    return torch.sparse_coo_tensor(torch.tensor(indices), torch.tensor(values), size)


def test_sparse_coo_is_hashed_without_densifying() -> None:
    huge = _coo([[0, 10**6], [0, 10**6]], [1.0, 2.0], (10**6 + 1, 10**6 + 1))  # 1e12 elements
    h = hash_nested(huge)  # would not fit in memory if it were densified
    fpr = fingerprint(huge)
    assert fpr.hash == h and fpr.layout == "sparse_coo"
    assert fpr.shape == (10**6 + 1, 10**6 + 1)
    assert (fpr.sum, fpr.max_abs) == (3.0, 2.0)  # statistics over the stored values only


def test_sparse_coo_equality_is_logical_after_coalescing() -> None:
    dup = _coo([[0, 0, 1], [1, 1, 0]], [1.0, 2.0, 3.0], (2, 2))  # duplicate index, summed
    merged = _coo([[0, 1], [1, 0]], [3.0, 3.0], (2, 2))
    assert not dup.is_coalesced()
    assert hash_nested(dup) == hash_nested(merged)
    assert hash_nested(merged) != hash_nested(_coo([[0, 1], [1, 0]], [3.0, 4.0], (2, 2)))
    assert hash_nested(merged) != hash_nested(_coo([[0, 1], [1, 1]], [3.0, 3.0], (2, 2)))
    assert hash_nested(merged) != hash_nested(_coo([[0, 1], [1, 0]], [3.0, 3.0], (2, 3)))


def test_sparse_and_dense_with_the_same_values_are_different() -> None:
    merged = _coo([[0, 1], [1, 0]], [3.0, 3.0], (2, 2))
    assert hash_nested(merged) != hash_nested(merged.to_dense())


def test_empty_and_requires_grad_sparse() -> None:
    empty = torch.sparse_coo_tensor(torch.zeros(2, 0, dtype=torch.long), torch.zeros(0), (3, 3))
    assert hash_nested(empty) == hash_nested(empty.clone())
    assert fingerprint(empty).max_abs == 0.0
    g = _coo([[0], [0]], [1.0], (2, 2)).requires_grad_()
    assert hash_nested(g) == hash_nested(g.detach())


def test_hybrid_coo_keeps_dense_dimensions() -> None:
    hybrid = torch.sparse_coo_tensor(torch.tensor([[0, 1]]), torch.ones(2, 3), (4, 3))
    flat = torch.sparse_coo_tensor(torch.tensor([[0, 1], [0, 0]]), torch.ones(2), (4, 3))
    assert hash_nested(hybrid) != hash_nested(flat)


@pytest.mark.parametrize("make", ["to_sparse_csr", "to_sparse_csc"])
def test_compressed_sparse_layouts(make: str) -> None:
    dense = torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
    s = getattr(dense, make)()
    changed = dense.clone()
    changed[1, 2] = 4.0
    assert hash_nested(s) == hash_nested(getattr(dense.clone(), make)())
    assert hash_nested(s) != hash_nested(getattr(changed, make)())
    assert fingerprint(s).layout == str(s.layout).removeprefix("torch.")
    assert hash_nested(dense.to_sparse_csr()) != hash_nested(dense.to_sparse_csc())


@pytest.mark.parametrize("make", ["to_sparse_bsr", "to_sparse_bsc"])
def test_block_sparse_layouts(make: str) -> None:
    dense = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    s = getattr(dense, make)((1, 1))
    assert hash_nested(s) == hash_nested(getattr(dense.clone(), make)((1, 1)))
    changed = dense.clone()
    changed[0, 0] = 5.0
    assert hash_nested(s) != hash_nested(getattr(changed, make)((1, 1)))
    assert fingerprint(s).layout == str(s.layout).removeprefix("torch.")


# ------------------------------------------------------------------ quantized


def _q(values: list[float] = (0.1, -0.2, 0.3), scale: float = 0.1, zp: int = 2,  # type: ignore[assignment]
       dtype: torch.dtype = torch.qint8) -> torch.Tensor:
    return torch.quantize_per_tensor(torch.tensor(values), scale, zp, dtype)


def test_quantized_per_tensor_equality() -> None:
    q = _q()
    assert hash_nested(q) == hash_nested(_q())
    assert hash_nested(q) != hash_nested(_q(values=[0.1, -0.2, 0.4]))
    assert hash_nested(q) != hash_nested(_q(scale=0.2))  # same ints, different meaning
    assert hash_nested(q) != hash_nested(_q(zp=3))
    assert hash_nested(q) != hash_nested(_q(dtype=torch.quint8, zp=2))
    fpr = fingerprint(q)
    assert fpr.layout == "quantized:per_tensor_affine" and fpr.dtype == str(torch.qint8)
    assert fpr.hash == hash_nested(q) and fpr.max_abs == pytest.approx(0.3, abs=1e-6)


def test_quantized_per_channel_equality() -> None:
    x = torch.arange(6.0).reshape(2, 3)

    def build(scales: list[float], axis: int = 0) -> torch.Tensor:
        n = x.shape[axis]
        return torch.quantize_per_channel(x, torch.tensor(scales[:n]), torch.zeros(n, dtype=torch.long),
                                          axis, torch.qint8)

    q = build([0.1, 0.2])
    assert hash_nested(q) == hash_nested(build([0.1, 0.2]))
    assert hash_nested(q) != hash_nested(build([0.1, 0.25]))
    assert hash_nested(q) != hash_nested(build([0.1, 0.2, 0.3], axis=1))
    assert fingerprint(q).layout == "quantized:per_channel_affine"


def test_packed_quantized_dtype_is_hashable() -> None:
    def build(seed: int) -> torch.Tensor:
        values = torch.rand(4, generator=torch.Generator().manual_seed(seed))
        return torch.quantize_per_tensor(values, 0.1, 0, torch.quint4x2)

    assert hash_nested(build(0)) == hash_nested(build(0))
    assert hash_nested(build(0)) != hash_nested(build(1))


# ------------------------------------------------------------------ unsupported kinds are explicit


def _nested() -> torch.Tensor:
    return torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])


@pytest.mark.parametrize(
    ("make", "kind"),
    [(_nested, "nested"), (lambda: torch.empty(2, device="meta"), "meta"),
     (lambda: torch.randn(2, 2).to_mkldnn(), "mkldnn")],
)
def test_unsupported_tensors_raise_a_clear_error_never_a_silent_hash(make, kind: str) -> None:  # type: ignore[no-untyped-def]
    t = make()
    for call in (lambda: hash_nested(t), lambda: hash_nested([1, {"x": t}]), lambda: fingerprint(t)):
        with pytest.raises(UnsupportedTensorError) as exc:
            call()
        assert exc.value.kind == kind
        assert kind in str(exc.value)
    assert issubclass(UnsupportedTensorError, UnsupportedValueError)
    assert issubclass(UnsupportedValueError, TypeError)


def test_mkldnn_error_says_how_to_fix_it() -> None:
    with pytest.raises(UnsupportedTensorError, match=r"to_dense"):
        hash_nested(torch.randn(2, 2).to_mkldnn())


# ------------------------------------------------------------------ values other than tensors


@dataclasses.dataclass
class Batch:
    x: torch.Tensor
    label: str = "a"


class Colour(enum.Enum):
    RED = 1
    BLUE = 2


def test_a_change_deep_inside_a_custom_object_is_detected() -> None:
    """Before P1 a truncated repr() made a 5,000-element change invisible (finding H-05)."""
    a = torch.zeros(5000)
    b = a.clone()
    b[2500] = 1.0
    assert hash_nested(Batch(a)) != hash_nested(Batch(b))
    assert hash_nested(Batch(a)) == hash_nested(Batch(a.clone()))
    assert hash_nested(Batch(a, "a")) != hash_nested(Batch(a, "b"))
    assert hash_nested(Batch(a)) != hash_nested([a])  # the type name is part of the hash


def test_objects_without_a_defined_meaning_are_rejected_not_hashed_by_address() -> None:
    class Plain:
        pass

    for obj in (object(), Plain(), lambda: 1, [Plain()], {"k": Plain()}):
        with pytest.raises(UnsupportedValueError) as exc:
            hash_nested(obj)
        assert "dataclass" in str(exc.value) or "convert" in str(exc.value)


def test_cycles_are_rejected_instead_of_overflowing_the_stack() -> None:
    a: list[object] = []
    a.append(a)
    with pytest.raises(UnsupportedValueError, match="cycl"):
        hash_nested(a)


def test_python_scalars_are_distinct_and_exact() -> None:
    values = [None, True, False, 0, 1, 1.0, "1", b"1", -0.0, 0.0, 2**70, "", float("inf"), 1 + 2j]
    hashes = {hash_nested(v) for v in values}
    assert len(hashes) == len(values)
    nan_a = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    nan_b = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000002))[0]
    assert hash_nested(nan_a) != hash_nested(nan_b)
    assert hash_nested("é") == hash_nested("é") and hash_nested("é") != hash_nested("e")


def test_lists_and_tuples_hash_alike_but_dict_order_does_not_matter() -> None:
    assert hash_nested([1, 2.5]) == hash_nested((1, 2.5))  # documented: sequences are alike
    assert hash_nested({"a": 1, "b": 2}) == hash_nested({"b": 2, "a": 1})
    assert hash_nested({"a": 1}) != hash_nested({"a": 2})
    assert hash_nested({1: "x", "1": "y"}) == hash_nested({"1": "y", 1: "x"})
    assert hash_nested(torch.Size([2, 3])) == hash_nested((2, 3))


def test_sets_are_order_independent() -> None:
    first = {"alpha", "beta", "gamma", "delta"}
    second = set()
    for item in ("delta", "gamma", "beta", "alpha"):
        second.add(item)
    assert hash_nested(first) == hash_nested(second) == hash_nested(frozenset(first))
    assert hash_nested(first) != hash_nested({"alpha", "beta", "gamma"})
    assert hash_nested(set()) != hash_nested([])


def test_numpy_scalars_arrays_and_object_arrays() -> None:
    assert hash_nested(np.float32(1.0)) != hash_nested(np.float64(1.0))
    assert hash_nested(np.float32(1.0)) != hash_nested(1.0)
    assert hash_nested(np.arange(5)) == hash_nested(np.arange(5))
    assert hash_nested(np.arange(6).reshape(2, 3)) != hash_nested(np.arange(6).reshape(3, 2))
    assert hash_nested(np.arange(6).reshape(2, 3).T) == hash_nested(np.ascontiguousarray(np.arange(6).reshape(2, 3).T))
    with pytest.raises(UnsupportedValueError):
        hash_nested(np.array([object(), object()], dtype=object))


def test_enums_dtypes_and_devices_have_stable_meaning() -> None:
    assert hash_nested(Colour.RED) == hash_nested(Colour.RED) != hash_nested(Colour.BLUE)
    assert hash_nested(torch.float32) != hash_nested(torch.float64)
    assert hash_nested(torch.device("cpu")) == hash_nested(torch.device("cpu"))


def test_tensor_dict_keys_are_rejected() -> None:
    with pytest.raises(UnsupportedValueError):
        hash_nested({torch.ones(1): 1})


# ------------------------------------------------------------------ transfers


def test_one_host_copy_per_tensor_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hashing and fingerprinting must not copy a tensor to the host more than once."""
    calls = []
    original = fp._to_cpu

    def counting(t: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(t.shape))
        return original(t)

    monkeypatch.setattr(fp, "_to_cpu", counting)
    t = torch.arange(24.0).reshape(4, 6)
    hash_nested(t)
    assert len(calls) == 1
    calls.clear()
    fingerprint(t)
    assert len(calls) == 1
    calls.clear()
    hash_nested([t, t.t(), {"x": t}])
    assert len(calls) == 3


# ------------------------------------------------------------------ found by adversarial testing


class _Flags(enum.IntFlag):
    A = 1
    B = 2


def test_composite_flag_members_are_distinguished_by_value() -> None:
    assert hash_nested(_Flags(8)) != hash_nested(_Flags(16))  # no member name for either
    assert hash_nested(_Flags.A | _Flags.B) != hash_nested(_Flags.A)
    assert hash_nested(_Flags.A) == hash_nested(_Flags.A)


def test_masked_arrays_are_rejected_not_hashed_without_their_mask() -> None:
    with pytest.raises(UnsupportedValueError, match="masked"):
        hash_nested(np.ma.array([1.0, 2.0], mask=[0, 1]))


def test_integers_are_exact_and_unbounded() -> None:
    class Odd(int):
        def __str__(self) -> str:
            return "zzz"

    edge = [0, -1, 1, 127, 128, 255, 256, -128, -129, 2**63, -(2**63), 10**5000]
    assert len({hash_nested(v) for v in edge}) == len(edge)
    assert hash_nested(10**5000) != hash_nested(10**5000 + 1)  # beyond str()'s digit limit
    assert hash_nested(Odd(5)) == hash_nested(5)


def test_a_dataclass_field_that_was_never_assigned_is_hashable() -> None:
    @dataclasses.dataclass
    class D:
        a: int
        b: int = dataclasses.field(init=False)

    d = D(1)
    before = hash_nested(d)
    d.b = 2
    assert hash_nested(d) != before
    assert hash_nested(D(1)) == before


def test_exotic_dtypes_have_a_hash_even_without_statistics() -> None:
    if not hasattr(torch, "int4"):
        pytest.skip("this torch has no int4 dtype")
    t = torch.zeros(4, dtype=torch.int4)
    fpr = fingerprint(t)  # used to raise NotImplementedError from the statistics
    assert fpr.hash == hash_nested(t)
    assert fpr.stats_unavailable is not None and fpr.max_abs == 0.0
    assert fingerprint(torch.ones(3)).stats_unavailable is None


def test_a_wrapper_tensor_subclass_is_unsupported_not_a_crash() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        t = torch.empty(3)
    with pytest.raises(UnsupportedTensorError) as exc:
        hash_nested(t)
    assert exc.value.kind == "subclass"


def test_distinct_nan_keys_hash_the_same_in_any_insertion_order() -> None:
    n1, n2 = float("nan"), float("nan")  # two different objects, so both survive as keys
    assert hash_nested({n1: 1, n2: 2}) == hash_nested({n2: 2, n1: 1})
    assert hash_nested({n1: 1, n2: 2}) != hash_nested({n1: 1, n2: 3})


def test_absurdly_deep_nesting_is_a_clear_error() -> None:
    deep: list[object] = []
    for _ in range(5000):
        deep = [deep]
    with pytest.raises(UnsupportedValueError) as exc:
        hash_nested(deep)
    assert exc.value.kind == "depth"
    shallow: list[object] = []
    for _ in range(50):
        shallow = [shallow]
    assert hash_nested(shallow) == hash_nested(shallow)


def test_a_lazily_negated_tensor_is_resolved_before_hashing() -> None:
    a = torch.tensor([1.0, 2.0])
    neg = torch._neg_view(a)
    assert neg.is_neg()
    assert hash_nested(neg) == hash_nested(neg.resolve_neg()) == hash_nested(-a)
    assert hash_nested(neg) != hash_nested(a)


def test_a_lazy_conjugate_view_is_resolved_before_hashing() -> None:
    a = torch.tensor([1 + 2j, 3 - 4j])
    lazy = a.conj()
    assert lazy.is_conj()
    assert hash_nested(lazy) == hash_nested(lazy.resolve_conj()) != hash_nested(a)


def test_statistics_do_not_depend_on_the_block_size(monkeypatch: pytest.MonkeyPatch) -> None:
    t = torch.randn(5000, generator=torch.Generator().manual_seed(3))
    t[10], t[4000], t[4999] = float("nan"), float("inf"), -float("inf")
    one_block = fingerprint(t)
    monkeypatch.setattr(fp, "_STATS_BLOCK", 7)
    many_blocks = fingerprint(t)
    assert many_blocks.hash == one_block.hash
    assert (many_blocks.nan_count, many_blocks.inf_count) == (1, 2) == (
        one_block.nan_count, one_block.inf_count)
    assert many_blocks.max_abs == one_block.max_abs
    for name in ("sum", "abs_sum", "l2"):
        assert getattr(many_blocks, name) == pytest.approx(getattr(one_block, name), rel=1e-12)
    assert one_block.sum == pytest.approx(float(t[torch.isfinite(t)].double().sum()), rel=1e-12)


def test_batched_and_hybrid_compressed_sparse_layouts() -> None:
    batched = torch.ones(2, 2, 2).to_sparse_csr()
    changed = torch.ones(2, 2, 2)
    changed[1, 1, 1] = 2.0
    assert hash_nested(batched) == hash_nested(torch.ones(2, 2, 2).to_sparse_csr())
    assert hash_nested(batched) != hash_nested(changed.to_sparse_csr())
    hybrid = torch.arange(24.0).reshape(3, 4, 2).to_sparse_csr(dense_dim=1)
    assert hash_nested(hybrid) == hash_nested(torch.arange(24.0).reshape(3, 4, 2).to_sparse_csr(dense_dim=1))
    assert fingerprint(hybrid).shape == (3, 4, 2)


def test_a_non_contiguous_quantized_tensor_equals_its_contiguous_copy() -> None:
    q = torch.quantize_per_tensor(torch.arange(6.0).reshape(2, 3), 0.5, 1, torch.qint8)
    qt = q.transpose(0, 1)
    assert not qt.is_contiguous()
    assert hash_nested(qt) == hash_nested(qt.contiguous())


def test_sparse_hashes_are_of_the_stored_layout_not_the_dense_values() -> None:
    """Documented: index dtype, stored order and explicit zeros are part of a sparse identity."""
    dense = torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
    s = dense.to_sparse_csr()
    s32 = torch.sparse_csr_tensor(
        s.crow_indices().to(torch.int32), s.col_indices().to(torch.int32), s.values(), s.shape
    )
    assert torch.equal(s.to_dense(), s32.to_dense())
    assert hash_nested(s) != hash_nested(s32)  # same matrix, different index dtype
    with_zero = _coo([[0, 0], [0, 0]], [1.0, -1.0], (2, 2))  # duplicates that sum to an explicit 0
    empty = torch.sparse_coo_tensor(torch.zeros(2, 0, dtype=torch.long), torch.zeros(0), (2, 2))
    assert torch.equal(with_zero.to_dense(), empty.to_dense())
    assert hash_nested(with_zero) != hash_nested(empty)
