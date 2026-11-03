import pytest
import torch

from torch_diverge.fingerprint import diff_stats, fingerprint


def test_same_tensor_same_hash() -> None:
    a = torch.randn(4, 5, generator=torch.Generator().manual_seed(0))
    assert fingerprint(a).hash == fingerprint(a.clone()).hash


def test_tiny_change_changes_hash() -> None:
    a = torch.ones(8)
    b = a.clone()
    b[3] += 1e-7
    assert fingerprint(a).hash != fingerprint(b).hash


def test_metadata_and_stats() -> None:
    fp = fingerprint(torch.tensor([[1.0, -2.0], [3.0, -4.0]]))
    assert fp.shape == (2, 2)
    assert fp.dtype == "torch.float32"
    assert fp.device == "cpu"
    assert fp.sum == -2.0
    assert fp.abs_sum == 10.0
    assert fp.max_abs == 4.0
    assert abs(fp.l2 - 30.0**0.5) < 1e-9
    assert fp.nan_count == 0 and fp.inf_count == 0


def test_nan_inf_counts() -> None:
    fp = fingerprint(torch.tensor([1.0, float("nan"), float("inf"), -float("inf")]))
    assert fp.nan_count == 1
    assert fp.inf_count == 2
    assert fp.sum == 1.0


def test_non_contiguous_matches_contiguous() -> None:
    a = torch.arange(12.0).reshape(3, 4)
    assert fingerprint(a.t()).hash == fingerprint(a.t().contiguous()).hash


def test_requires_grad_ok() -> None:
    a = torch.ones(3, requires_grad=True)
    assert fingerprint(a).hash == fingerprint(torch.ones(3)).hash


def test_dtypes_and_empty() -> None:
    for t in (torch.tensor(1.5), torch.zeros(0), torch.tensor([True, False]),
              torch.arange(3), torch.ones(3, dtype=torch.bfloat16),
              torch.ones(3, dtype=torch.float16)):
        fingerprint(t)


def test_dtype_distinguishes_hash() -> None:
    assert fingerprint(torch.zeros(2)).hash != fingerprint(torch.zeros(2, dtype=torch.float64)).hash


def test_diff_stats() -> None:
    a = torch.tensor([3.0, 4.0])
    b = torch.tensor([3.0, 4.5])
    d = diff_stats(a, b)
    assert d.max_abs_diff == 0.5
    assert abs(d.relative_l2 - 0.5 / 5.0) < 1e-9
    assert diff_stats(a, a).max_abs_diff == 0.0


def test_hash_nested() -> None:
    from torch_diverge.fingerprint import hash_nested

    a = {"x": torch.ones(2), "y": [1, 2.5, None, "s"], "z": (torch.zeros(1),)}
    b = {"z": (torch.zeros(1),), "y": [1, 2.5, None, "s"], "x": torch.ones(2)}
    assert hash_nested(a) == hash_nested(b)  # dict order does not matter
    b["x"] = torch.ones(2) + 1e-7
    assert hash_nested(a) != hash_nested(b)
    assert hash_nested([torch.ones(2)]) != hash_nested(torch.ones(2))


# --- chunked / parallel hashing (hash_nested) ---------------------------------------------

CHUNK = 256 * 1024  # bytes; must match torch_diverge.fingerprint._CHUNK


def test_hash_nested_parallel_path_matches_sequential(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from torch_diverge import fingerprint as fp

    big = [torch.randn(300_000), torch.randn(700_000), torch.randn(10), torch.randn(0)]
    parallel = fp.hash_nested(big)
    monkeypatch.setattr(fp, "_PARALLEL_MIN", 1 << 60)  # force the single-threaded path
    assert fp.hash_nested(big) == parallel


def test_hash_nested_detects_change_in_any_chunk() -> None:
    from torch_diverge.fingerprint import hash_nested

    base = torch.zeros(3 * CHUNK // 4 + 5)  # a bit over three chunks of float32
    ref = hash_nested(base)
    for index in (0, CHUNK // 4 - 1, CHUNK // 4, 2 * CHUNK // 4, base.numel() - 1):
        changed = base.clone()
        changed[index] = 1e-30
        assert hash_nested(changed) != ref, index


@pytest.mark.parametrize("nbytes", [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK, 2 * CHUNK + 1])
def test_hash_nested_chunk_boundaries(nbytes: int) -> None:
    from torch_diverge.fingerprint import hash_nested

    a = torch.zeros(nbytes, dtype=torch.uint8)
    assert hash_nested(a) == hash_nested(a.clone())
    if nbytes:
        b = a.clone()
        b[-1] = 1
        assert hash_nested(a) != hash_nested(b)


def test_hash_nested_ignores_memory_layout_but_not_values() -> None:
    from torch_diverge.fingerprint import hash_nested

    a = torch.arange(12.0).reshape(3, 4)
    assert hash_nested(a.t()) == hash_nested(a.t().contiguous())
    assert hash_nested(a) != hash_nested(a.t().contiguous())  # same numbers, different shape


def test_hash_nested_leaf_boundaries_are_unambiguous() -> None:
    from torch_diverge.fingerprint import hash_nested

    one = [torch.zeros(4), torch.zeros(4)]
    merged = [torch.zeros(8)]
    assert hash_nested(one) != hash_nested(merged)


def test_hash_nested_numpy_and_special_dtypes() -> None:
    import numpy as np

    from torch_diverge.fingerprint import hash_nested

    for obj in (np.arange(5), np.zeros((0, 3)), torch.ones(3, dtype=torch.bfloat16),
                torch.tensor([True, False]), {"x": np.ones(2), "y": torch.ones(2)}):
        assert hash_nested(obj) == hash_nested(obj)
