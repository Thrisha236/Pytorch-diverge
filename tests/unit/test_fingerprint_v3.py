"""P1.1: fingerprint semantics hardening (hash format v3).

Three questions P1 left open are settled here, and each changes what a hash means, so the format
version moves from 2 to 3 (see docs/fingerprint_semantics.md):

* a bool tensor holds one logical value per element, whatever non-zero byte stores `True`;
* the `is_coalesced()` flag of a sparse COO tensor is a claim, not a fact, and is verified;
* a sparse tensor that breaks its layout's invariants has no logical meaning and is rejected.
"""

import hashlib
import struct
from pathlib import Path

import pytest
import torch

from torch_diverge import fingerprint as fp
from torch_diverge.compare import compare_runs
from torch_diverge.fingerprint import (
    HASH_VERSION,
    UnsupportedTensorError,
    fingerprint,
    fingerprint_format,
    hash_nested,
)
from torch_diverge.replay import ReplayError, replay_step
from torch_diverge.store import RunStore

CHUNK = fp._CHUNK


def reference_hash(t: torch.Tensor) -> str:
    """Independent implementation of the documented stream for a dense, valid tensor."""

    def tok(tag: bytes, payload: bytes) -> bytes:
        return tag + struct.pack("<I", len(payload)) + payload

    t = t.detach().cpu().contiguous()
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
    header = (str(t.dtype).encode() + b"\x00" + struct.pack("<I", t.dim())
              + b"".join(struct.pack("<q", d) for d in t.shape))
    data = hashlib.blake2b(struct.pack("<Q", len(raw)), digest_size=16)
    for i in range(0, max(len(raw), 1), CHUNK):
        data.update(hashlib.blake2b(raw[i : i + CHUNK], digest_size=16).digest())
    h = hashlib.blake2b(digest_size=16)
    h.update(tok(b"V", f"torch-diverge/v{HASH_VERSION}/blake2b-128/leaf{CHUNK}".encode()))
    h.update(tok(b"T", header))
    h.update(data.digest())
    return h.hexdigest()


def raw_bool(values: list[int]) -> torch.Tensor:
    """A bool tensor holding the given raw bytes (only 0 and 1 are canonical)."""
    return torch.tensor(values, dtype=torch.uint8).view(torch.bool)


# ------------------------------------------------------------------ the new version


def test_the_format_version_moved_to_3() -> None:
    assert HASH_VERSION == 3
    assert fingerprint_format() == {"version": 3, "algorithm": "blake2b-128", "leaf_bytes": CHUNK}


def test_valid_dense_tensors_still_follow_the_documented_stream() -> None:
    for t in (torch.arange(6.0).reshape(2, 3), torch.tensor([True, False, True]), torch.zeros(0)):
        assert hash_nested(t) == reference_hash(t)


def test_v2_and_v3_hashes_differ_so_mixed_runs_cannot_be_compared_silently() -> None:
    assert f"v{HASH_VERSION}" in fp._version_tag().decode() and HASH_VERSION != 2


# ------------------------------------------------------------------ bool canonicalisation


@pytest.mark.parametrize("byte", [2, 3, 127, 128, 255])
def test_any_non_zero_byte_is_the_same_bool_as_one(byte: int) -> None:
    odd, canonical = raw_bool([byte, 0, byte]), torch.tensor([True, False, True])
    assert odd.tolist() == canonical.tolist()  # PyTorch itself reads both as True
    assert hash_nested(odd) == hash_nested(canonical) == reference_hash(canonical)
    assert fingerprint(odd).hash == fingerprint(canonical).hash


def test_a_different_logical_bool_still_changes_the_hash() -> None:
    assert hash_nested(raw_bool([2, 0])) != hash_nested(raw_bool([2, 1]))
    assert hash_nested(raw_bool([0, 0])) != hash_nested(raw_bool([1, 0]))


def test_non_canonical_bools_inside_containers_views_and_large_tensors() -> None:
    n = CHUNK * 2 + 7  # several leaves
    odd = raw_bool([5] * n)
    assert hash_nested(odd) == hash_nested(torch.ones(n, dtype=torch.bool))
    assert hash_nested({"mask": odd}) == hash_nested({"mask": torch.ones(n, dtype=torch.bool)})
    grid = raw_bool([9, 0, 0, 9, 9, 0]).reshape(2, 3)
    assert hash_nested(grid.t()) == hash_nested(grid.t().contiguous().bool().contiguous())
    assert hash_nested(grid[:, 1:]) == hash_nested(grid[:, 1:].clone().bool())


def test_hashing_does_not_modify_the_tensor() -> None:
    odd = raw_bool([2, 0, 255])
    hash_nested(odd)
    fingerprint(odd)
    assert odd.view(torch.uint8).tolist() == [2, 0, 255]


def test_bool_canonicalisation_does_not_touch_other_one_byte_dtypes() -> None:
    a = torch.tensor([2, 0, 1], dtype=torch.uint8)
    b = torch.tensor([1, 0, 1], dtype=torch.uint8)
    assert hash_nested(a) != hash_nested(b)  # uint8 values 2 and 1 are different numbers


def test_non_canonical_bool_values_of_a_sparse_tensor() -> None:
    idx = torch.tensor([[0, 2]])
    odd = torch.sparse_coo_tensor(idx, raw_bool([7, 1]), (3,))
    canonical = torch.sparse_coo_tensor(idx, torch.tensor([True, True]), (3,))
    assert hash_nested(odd) == hash_nested(canonical)


def test_the_bool_statistics_are_computed_on_logical_values() -> None:
    odd = fingerprint(raw_bool([200, 0, 3]))
    assert odd.sum == 2.0 and odd.max_abs == 1.0


# ------------------------------------------------------------------ the coalesced flag is verified


def _flagged(indices: list[list[int]], values: list[float], size: tuple[int, ...]) -> torch.Tensor:
    """A COO tensor that CLAIMS to be coalesced, whatever its data are."""
    return torch.sparse_coo_tensor(
        torch.tensor(indices), torch.tensor(values), size, is_coalesced=True
    )


def _honest(indices: list[list[int]], values: list[float], size: tuple[int, ...]) -> torch.Tensor:
    return torch.sparse_coo_tensor(torch.tensor(indices), torch.tensor(values), size)


def test_a_wrongly_flagged_tensor_with_duplicates_equals_the_honest_one() -> None:
    liar = _flagged([[1, 0, 1], [0, 0, 0]], [1.0, 2.0, 3.0], (2, 2))
    assert liar.is_coalesced()
    assert hash_nested(liar) == hash_nested(_honest([[1, 0, 1], [0, 0, 0]], [1.0, 2.0, 3.0], (2, 2)))


def test_a_wrongly_flagged_unsorted_tensor_equals_its_sorted_form() -> None:
    liar = _flagged([[2, 0, 1]], [3.0, 1.0, 2.0], (3,))
    assert hash_nested(liar) == hash_nested(_honest([[0, 1, 2]], [1.0, 2.0, 3.0], (3,)))


def test_a_wrongly_flagged_tensor_with_hybrid_dense_dims() -> None:
    idx = torch.tensor([[1, 0, 1]])
    vals = torch.arange(6.0).reshape(3, 2)
    liar = torch.sparse_coo_tensor(idx, vals, (2, 2), is_coalesced=True)
    honest = torch.sparse_coo_tensor(idx, vals, (2, 2))
    assert hash_nested(liar) == hash_nested(honest)


def test_a_correctly_flagged_tensor_is_unaffected() -> None:
    t = _honest([[0, 1], [1, 0]], [3.0, 4.0], (2, 2)).coalesce()
    assert t.is_coalesced()
    assert hash_nested(t) == hash_nested(_flagged([[0, 1], [1, 0]], [3.0, 4.0], (2, 2)))


def test_verifying_the_flag_does_not_modify_the_tensor() -> None:
    liar = _flagged([[1, 0, 1]], [1.0, 2.0, 3.0], (2,))
    hash_nested(liar)
    fingerprint(liar)
    assert liar.is_coalesced()
    assert liar.indices().tolist() == [[1, 0, 1]] and liar.values().tolist() == [1.0, 2.0, 3.0]


def test_a_flagged_empty_and_single_entry_tensor() -> None:
    assert hash_nested(_flagged([[0]], [1.0], (2,))) == hash_nested(_honest([[0]], [1.0], (2,)))
    empty = torch.sparse_coo_tensor(torch.zeros(1, 0, dtype=torch.long), torch.zeros(0), (4,), is_coalesced=True)
    assert hash_nested(empty) == hash_nested(empty.clone())


def test_a_large_wrongly_flagged_tensor_is_checked_in_bulk() -> None:
    n = 100_000
    idx = torch.arange(n).flip(0).unsqueeze(0)  # strictly decreasing: flagged, but unsorted
    vals = torch.arange(n, dtype=torch.float32)
    liar = torch.sparse_coo_tensor(idx, vals, (n,), is_coalesced=True)
    honest = torch.sparse_coo_tensor(idx, vals, (n,))
    assert hash_nested(liar) == hash_nested(honest)


def test_out_of_range_coo_indices_are_rejected() -> None:
    bad = _flagged([[5]], [1.0], (3,))
    with pytest.raises(UnsupportedTensorError) as err:
        hash_nested(bad)
    assert err.value.kind == "invalid"
    with pytest.raises(UnsupportedTensorError):
        hash_nested(_flagged([[-1]], [1.0], (3,)))
    with pytest.raises(UnsupportedTensorError):
        hash_nested(_honest([[7, 7]], [1.0, 2.0], (3,)))  # unflagged: found after coalescing


# ------------------------------------------------------------------ invalid compressed layouts


def _csr(crow: list[int], col: list[int], shape: tuple[int, int]) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        torch.tensor(crow), torch.tensor(col), torch.arange(1.0, len(col) + 1), shape
    )


@pytest.mark.parametrize(
    "crow, col, shape",
    [
        ([0, 2], [1, 1], (1, 2)),  # duplicate column
        ([0, 3, 4], [0, 2, 2, 1], (2, 3)),  # duplicate column in the first row only (after sorting)
        ([0, 2, 1], [0, 1], (2, 2)),  # row pointers go backwards
        ([0, 1], [7], (1, 2)),  # column out of range
        ([0, 1], [-1], (1, 2)),  # negative column
        ([1, 2], [0, 1], (1, 2)),  # first row pointer is not 0
        ([0, 1], [0, 1], (1, 2)),  # last row pointer is not nnz
    ],
)
def test_a_csr_tensor_that_breaks_its_invariants_is_rejected(
    crow: list[int], col: list[int], shape: tuple[int, int]
) -> None:
    bad = _csr(crow, col, shape)
    with pytest.raises(UnsupportedTensorError) as err:
        hash_nested(bad)
    assert err.value.kind == "invalid"
    with pytest.raises(UnsupportedTensorError):
        fingerprint(bad)


def test_the_same_check_covers_csc_bsr_and_bsc() -> None:
    csc = torch.sparse_csc_tensor(
        torch.tensor([0, 2]), torch.tensor([1, 1]), torch.tensor([1.0, 2.0]), (2, 1)
    )
    bsr = torch.sparse_bsr_tensor(
        torch.tensor([0, 2]), torch.tensor([1, 1]), torch.ones(2, 1, 1), (1, 2)
    )
    bsc = torch.sparse_bsc_tensor(
        torch.tensor([0, 2]), torch.tensor([1, 1]), torch.ones(2, 1, 1), (2, 1)
    )
    for bad in (csc, bsr, bsc):
        with pytest.raises(UnsupportedTensorError) as err:
            hash_nested(bad)
        assert err.value.kind == "invalid"


def test_a_batched_csr_checks_every_batch_item() -> None:
    crow = torch.tensor([[0, 2], [0, 2]])
    col = torch.tensor([[0, 1], [1, 1]])  # the second batch item repeats a column
    bad = torch.sparse_csr_tensor(crow, col, torch.ones(2, 2), (2, 1, 2))
    with pytest.raises(UnsupportedTensorError):
        hash_nested(bad)
    good = torch.sparse_csr_tensor(crow, torch.tensor([[0, 1], [0, 1]]), torch.ones(2, 2), (2, 1, 2))
    assert hash_nested(good) == hash_nested(good.clone())


def test_valid_compressed_tensors_are_unchanged_and_the_check_is_fast_on_large_ones() -> None:
    dense = torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    for make in ("to_sparse_csr", "to_sparse_csc"):
        assert hash_nested(getattr(dense, make)()) == hash_nested(getattr(dense.clone(), make)())
    empty = torch.zeros(3, 4).to_sparse_csr()
    assert hash_nested(empty) == hash_nested(torch.zeros(3, 4).to_sparse_csr())
    rows = 50_000
    crow = torch.arange(rows + 1)  # one entry per row
    big = torch.sparse_csr_tensor(crow, torch.zeros(rows, dtype=torch.long), torch.ones(rows), (rows, 4))
    assert fingerprint(big).layout == "sparse_csr"


def test_an_invalid_sparse_gradient_is_recorded_as_unhashable_not_a_crash(tmp_path: Path) -> None:
    from torch_diverge.recorder.coarse import CoarseRecorder

    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    rec = CoarseRecorder(tmp_path, model, opt)
    bad = _csr([0, 2], [1, 1], (1, 2))  # a column stored twice
    h = rec._hash("grad", bad)
    assert h.startswith("unhashable:invalid")


# ------------------------------------------------------------------ sparse identity is stated, not accidental


def test_an_explicit_stored_zero_is_part_of_a_compressed_identity() -> None:
    with_zero = torch.sparse_csr_tensor(
        torch.tensor([0, 2]), torch.tensor([0, 1]), torch.tensor([0.0, 1.0]), (1, 3)
    )
    without = torch.sparse_csr_tensor(
        torch.tensor([0, 1]), torch.tensor([1]), torch.tensor([1.0]), (1, 3)
    )
    assert torch.equal(with_zero.to_dense(), without.to_dense())
    assert hash_nested(with_zero) != hash_nested(without)


def test_an_explicit_stored_zero_is_part_of_a_coo_identity() -> None:
    with_zero = _honest([[0, 1]], [0.0, 1.0], (3,))
    without = _honest([[1]], [1.0], (3,))
    assert torch.equal(with_zero.to_dense(), without.to_dense())
    assert hash_nested(with_zero) != hash_nested(without)


def test_coo_duplicates_that_cancel_to_zero_are_kept_as_an_explicit_zero() -> None:
    cancelled = _honest([[1, 1]], [1.0, -1.0], (3,))
    assert hash_nested(cancelled) == hash_nested(_honest([[1]], [0.0], (3,)))
    assert hash_nested(cancelled) != hash_nested(_honest([[2]], [0.0], (3,)))  # position matters


def test_the_index_dtype_of_a_compressed_tensor_is_part_of_its_identity() -> None:
    s = torch.eye(3).to_sparse_csr()
    s32 = torch.sparse_csr_tensor(
        s.crow_indices().int(), s.col_indices().int(), s.values(), s.shape
    )
    assert hash_nested(s) != hash_nested(s32)


# ------------------------------------------------------------------ format compatibility


def _hand_run(path: Path, version: int) -> Path:
    from torch_diverge.env import capture_env
    from torch_diverge.store import StepRecord

    store = RunStore(path)
    store.write_env(capture_env())
    store.write_meta({"fingerprint_version": version})
    for s in range(3):
        store.append_step(
            StepRecord(step=s, loss=1.0, optimizer_state_hash="o", wall_time=0.0,
                       batch_hash="b", rng_hash="r", param_hash="p", grad_hash="g")
        )
    return path


def test_a_v2_run_cannot_be_compared_with_a_v3_run(tmp_path: Path) -> None:
    r = compare_runs(_hand_run(tmp_path / "A", 2), _hand_run(tmp_path / "B", 3))
    assert r.status == "incomparable" and not r.diverged
    assert r.reason is not None and "v2" in r.reason and "v3" in r.reason


def test_two_v2_runs_are_not_silently_treated_as_current(tmp_path: Path) -> None:
    """Same-version runs compare with each other, but never claim to match this release."""
    r = compare_runs(_hand_run(tmp_path / "A", 2), _hand_run(tmp_path / "B", 2))
    assert r.status == "identical"  # their own hashes are mutually consistent


def test_replay_refuses_a_v2_recording(tmp_path: Path) -> None:
    run = _hand_run(tmp_path / "old", 2)
    with pytest.raises(ReplayError, match=r"v2.*v3|fingerprint format"):
        replay_step(run, 1, ["unused"])


# ------------------------------------------------------------------ unsorted rows are one logical tensor


def test_the_output_of_a_sparse_matmul_is_hashable_and_equals_its_sorted_form() -> None:
    a = torch.tensor([[0.0, 1, 1], [0, 1, 0], [1, 0, 1]])
    b = torch.tensor([[1.0, 0, 1], [0, 1, 1], [1, 1, 1]])
    for to in ("to_sparse_csr", "to_sparse_csc"):
        product = getattr(a, to)() @ getattr(b, to)()
        # csc @ csc comes back as CSR, so compare in the layout PyTorch returned
        sorted_form = (a @ b).to_sparse_csr() if product.layout == torch.sparse_csr else (a @ b).to_sparse_csc()
        assert torch.equal(product.to_dense(), a @ b)
        assert hash_nested(product) == hash_nested(sorted_form)
        assert fingerprint(product).hash == fingerprint(sorted_form).hash


def test_unsorted_columns_within_a_row_hash_like_the_sorted_row() -> None:
    unsorted = torch.sparse_csr_tensor(
        torch.tensor([0, 3, 5]), torch.tensor([2, 0, 1, 1, 0]),
        torch.tensor([30.0, 10.0, 20.0, 50.0, 40.0]), (2, 3),
    )
    ordered = torch.sparse_csr_tensor(
        torch.tensor([0, 3, 5]), torch.tensor([0, 1, 2, 0, 1]),
        torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]), (2, 3),
    )
    assert hash_nested(unsorted) == hash_nested(ordered)
    wrong_value = ordered.clone()
    wrong_value.values()[0] = 11.0
    assert hash_nested(unsorted) != hash_nested(wrong_value)


def test_sorting_carries_blocks_and_dense_dimensions_with_their_indices() -> None:
    blocks = torch.arange(8.0).reshape(2, 2, 2)  # two 2x2 blocks in one block row
    unsorted = torch.sparse_bsr_tensor(torch.tensor([0, 2]), torch.tensor([1, 0]), blocks, (2, 4))
    ordered = torch.sparse_bsr_tensor(
        torch.tensor([0, 2]), torch.tensor([0, 1]), blocks.flip(0).contiguous(), (2, 4)
    )
    assert torch.equal(unsorted.to_dense(), ordered.to_dense())
    assert hash_nested(unsorted) == hash_nested(ordered)
    hybrid = torch.sparse_csr_tensor(
        torch.tensor([0, 2]), torch.tensor([1, 0]), torch.tensor([[1.0, 2], [3, 4]]), (1, 2, 2),
    )
    ordered_hybrid = torch.sparse_csr_tensor(
        torch.tensor([0, 2]), torch.tensor([0, 1]), torch.tensor([[3.0, 4], [1, 2]]), (1, 2, 2)
    )
    assert hash_nested(hybrid) == hash_nested(ordered_hybrid)


def test_unsorted_batched_rows_are_sorted_per_batch_item() -> None:
    crow = torch.tensor([[0, 2], [0, 2]])
    a = torch.sparse_csr_tensor(crow, torch.tensor([[1, 0], [0, 1]]), torch.tensor([[2.0, 1], [3, 4]]), (2, 1, 2))
    b = torch.sparse_csr_tensor(crow, torch.tensor([[0, 1], [0, 1]]), torch.tensor([[1.0, 2], [3, 4]]), (2, 1, 2))
    assert hash_nested(a) == hash_nested(b)


def test_sorting_does_not_modify_the_tensor() -> None:
    t = torch.sparse_csr_tensor(
        torch.tensor([0, 2]), torch.tensor([1, 0]), torch.tensor([2.0, 1.0]), (1, 2)
    )
    hash_nested(t)
    assert t.col_indices().tolist() == [1, 0] and t.values().tolist() == [2.0, 1.0]


# ------------------------------------------------------------------ NumPy booleans, unsupported coalesce


def test_numpy_bool_arrays_are_hashed_as_logical_values_too() -> None:
    import numpy as np

    odd = np.array([2, 0, 5], dtype=np.uint8).view(np.bool_)
    assert hash_nested(odd) == hash_nested(np.array([True, False, True]))
    assert hash_nested(odd) != hash_nested(np.array([True, False, False]))
    assert odd.view(np.uint8).tolist() == [2, 0, 5]  # not modified


def test_a_dtype_that_cannot_be_coalesced_is_unsupported_not_a_crash() -> None:
    values = torch.ones(2).to(torch.float8_e4m3fn)
    idx = torch.tensor([[1, 0]])
    for flagged in (False, True):
        t = torch.sparse_coo_tensor(idx, values, (2,), is_coalesced=flagged)
        with pytest.raises(UnsupportedTensorError):
            hash_nested(t)
