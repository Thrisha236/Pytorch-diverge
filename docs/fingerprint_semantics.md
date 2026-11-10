# Fingerprint semantics (hash format v2)

This document defines what a torch-diverge fingerprint means. The code is
`src/torch_diverge/fingerprint.py`; the tests that pin every statement here are
`tests/unit/test_fingerprint_semantics.py` and `tests/unit/test_fingerprint_integration.py`.

## 1. In one paragraph

Two tensors have the same fingerprint when they have the same **layout kind, dtype, logical shape
and element bit patterns, read in row-major order**. How the tensor is laid out in memory (strides,
storage offset, being a view or a copy, memory format), which device it is on, and whether it
requires gradients are **not** part of its identity. `hash_nested()` and `fingerprint().hash` are
one definition, so the same tensor gives the same hash through either entry point.

## 2. What is and is not part of a tensor's identity

| Part of the identity | Not part of the identity |
|---|---|
| Layout kind: strided, `sparse_coo`, `sparse_csr`, `sparse_csc`, `sparse_bsr`, `sparse_bsc`, or `quantized:<scheme>` | Strides and storage offset |
| dtype (`torch.float32`, `torch.bfloat16`, `torch.qint8`, ...) | Whether the tensor is a view, a copy or a parameter |
| Logical shape (so `(0, 3)` and `(3, 0)` differ) | Memory format (`channels_last` and contiguous are equal when the logical values are equal) |
| Every element's **bit pattern** | Device (recorded as metadata, never hashed) |
| Sparse: `sparse_dim`/`dense_dim` (COO) and the stored components | `requires_grad`, `grad_fn`, `_version` |
| Quantized: scheme, scale(s), zero point(s), axis | Lazy conjugate/negation bits on complex tensors (resolved before hashing) |

Consequences of "bit pattern":

- `+0.0` and `-0.0` have different fingerprints.
- Two NaNs with different payloads have different fingerprints; two NaNs with the same payload are equal.
- A float32 `1.0` and an int32 `1065353216` (the same four bytes) differ, because the dtype is part of the identity.
- `float16` and `bfloat16` holding the same two bytes differ.
- A tensor and its transpose differ (different shape), unless you call `.contiguous()` on the
  transpose, which is a different logical tensor only if the values differ.

## 3. What the digest does and does not guarantee

The digest is **BLAKE2b with a 128-bit output**, applied over a self-describing byte stream (section 4).

- It is meant to detect an *accidental* difference between two runs. For unrelated inputs the chance
  that two different values share a digest is about 2^-128 per pair.
- It is **not collision-free** and not a proof of equality; it is not keyed and not meant to resist
  an adversary.
- Bytes are hashed in native byte order. All platforms PyTorch supports are little-endian, so digests
  agree across them; a big-endian machine would produce different digests for the same values.
- Digests are only comparable within the same **hash version** (`HASH_VERSION`, now 2). They are
  not comparable with runs recorded before P1 (format 1).

## 4. The format (normative)

Notation: `TOK(tag, payload) = tag (1 byte) + len(payload) (4 bytes, little endian) + payload`.
Dimensions are written as `ndim (uint32)` followed by each dimension as `int64`.

```
digest = BLAKE2b-128 over:
  TOK("V", "torch-diverge/v2/blake2b-128/leaf262144")        # version, algorithm, leaf size
  ...the tokens of the object (below)...

dense tensor  (strided, CPU copy, lazy conj/neg resolved, made contiguous, bytes via view(uint8)):
  TOK("T", str(dtype) + 0x00 + dims(shape))
  data digest (16 bytes) = BLAKE2b-128 over:
      uint64 nbytes
      for each leaf of at most 262144 bytes, in order (at least one, possibly empty):
          BLAKE2b-128(leaf)
```

A buffer is cut into leaves of `_CHUNK = 262144` bytes; every leaf is hashed; the leaf digests are
combined in order together with the total length. The leaf size is **part of the format**: changing
it changes every digest and therefore needs a new `HASH_VERSION`. How many threads hash the leaves,
and how many leaves a task takes, are scheduling only and never change a digest (tested).

Other kinds, each followed by dense tokens (`T` + data digest) in the order listed:

| Kind | Header token | Components, in order |
|---|---|---|
| Sparse COO | `TOK("S", "sparse_coo" 0x00 dtype 0x00 dims + uint32 sparse_dim + uint32 dense_dim)` | indices, values, of the **coalesced** tensor |
| CSR / BSR | `TOK("S", "sparse_csr"|"sparse_bsr" 0x00 dtype 0x00 dims)` | `crow_indices`, `col_indices`, `values` |
| CSC / BSC | `TOK("S", "sparse_csc"|"sparse_bsc" 0x00 dtype 0x00 dims)` | `ccol_indices`, `row_indices`, `values` |
| Quantized | `TOK("Q", "quantized:<scheme>" 0x00 dtype 0x00 dims)` | `int_repr()`, then per-tensor `TOK("q", float64 scale + int64 zero_point)`; per-channel `TOK("q", int64 axis)` + scales + zero points |

Containers and simple values (all tokens are length-framed, so boundaries are unambiguous):

| Value | Encoding |
|---|---|
| `None`, `bool`, `int`, `float`, `complex`, `str`, `bytes` | Tags `N`, `B`, `I`, `F`, `C`, `s`, `y`. An int is its exact two's-complement bytes (no digit limit, immune to a `__str__` override); a float is its exact 8 bytes, so `-0.0` and NaN payloads differ. `True`, `1`, `1.0` and `"1"` are four different values |
| `enum.Enum` member | Class name, member name **and the member's value** (so unnamed composite flags such as `Flag(8)` and `Flag(16)` differ) |
| `torch.dtype`, `torch.device` | Their string form |
| NumPy scalar | dtype string + bytes (so `np.float32(1)` differs from `np.float64(1)` and from `1.0`) |
| NumPy array (not object dtype) | dtype string + shape + C-order bytes |
| `dict` and other `Mapping`s | Entries sorted by their encoded key; **order never matters**. Keys must be simple values, not tensors |
| `list`, `tuple` (incl. `torch.Size`, namedtuples) | In order. **Lists and tuples hash alike** |
| `set`, `frozenset` | Member digests, sorted; order never matters |
| `dataclass` instance | Class name, then each field name and value in field order |

Anything else raises `UnsupportedValueError` (section 6).

## 5. Layouts and kinds

| Kind | How it is hashed | `fingerprint()` statistics | Notes |
|---|---|---|---|
| Dense strided | Row-major bytes | Over the finite values | Every dtype whose bytes can be viewed: bool, int8-64, uint8-64, float16/bfloat16/32/64, float8, complex |
| Sparse COO | Coalesced, then indices and values | Over the stored values | Never densified (tested with a 10^6 x 10^6 tensor). Equality is **logical**: an uncoalesced tensor with duplicate indices equals its coalesced form |
| CSR, CSC, BSR, BSC | Through their stored components | Over the stored values | Stored layout, not canonicalised: unsorted columns are hashed as stored |
| Quantized | `int_repr` + quantization parameters | Over the dequantized values | PyTorch is deprecating these APIs (see section 11); packed `quint4x2` is hashed through its packed bytes |
| Nested, meta, `mkldnn` | **Not supported** | n/a | Raise `UnsupportedTensorError`; see below |
| Any other layout | **Not supported** | n/a | Raise `UnsupportedTensorError` naming the layout |

Unsupported-tensor errors (`UnsupportedTensorError`, a subclass of `UnsupportedValueError` and of
`TypeError`; the `kind` attribute says why):

| `kind` | Message says |
|---|---|
| `nested` | pass the component tensors or call `.to_padded_tensor(...)` first |
| `meta` | a meta tensor holds no data |
| `mkldnn` | call `.to_dense()` first |
| `dtype` | the bytes of that dtype cannot be read |
| `subclass` | a wrapper tensor subclass (for example a fake tensor) has no readable bytes |
| `quantized` | that quantized tensor cannot be read |

Other `UnsupportedValueError` kinds: `value:<TypeName>` (no defined meaning, including
`value:MaskedArray`, because a masked array's mask would be ignored), `value:ndarray[object]`,
`key` (a tensor or array used as a dictionary key), `cycle`, `depth` (nested too deeply for Python's
recursion limit) and `size` (a single string or bytes value over 4 GiB).

## 6. Values without a defined meaning

Before P1, an unknown object was hashed through `repr()`. That was wrong in both directions: a
truncated `repr` of a large tensor hid real changes, and an object without `__repr__` hashed by
its memory address and looked different every run. Now such a value raises
`UnsupportedValueError` with `kind = "value:<TypeName>"` and the advice to convert it to tensors,
numbers, strings, lists, dicts or a dataclass of those. NumPy arrays of Python objects, dictionary
keys that are tensors, and cyclic structures raise too (`kind` `value:ndarray[object]`, `key`, `cycle`).

Things you may find in a batch that need converting first: PyTorch Geometric `Data` objects, PIL
images, custom classes. Pass `td.step(step, batch=<a dict or dataclass of tensors>)` instead.

## 7. `fingerprint()` statistics

`sum`, `abs_sum`, `l2`, `max_abs`, `nan_count`, `inf_count` are magnitude indicators, computed in
float64 over the finite values. They are not an exact record and are not part of the hash.

- Integers above 2^53 lose precision in the statistics (the hash is exact).
- Complex: the statistics use elements whose real and imaginary parts are both finite; `sum` is the
  real part of the sum; `nan_count`/`inf_count` count elements with a NaN/infinite part. (Before P1 a
  single NaN made a complex `sum` NaN.)
- Sparse: over the stored values. Quantized: over the dequantized values (over `int_repr` if the
  dtype cannot be dequantized).
- A few exotic dtypes (`int4`, `bits8`, ...) cannot be converted to float64. Their hash is still
  valid; the statistics are zero and `stats_unavailable` says why, so `fingerprint()` and
  `hash_nested()` agree on what is supported.
- The statistics are computed in blocks of 2^20 elements, so a huge tensor needs only a few
  megabytes of temporary memory beyond the tensor itself.

## 8. Cost and host copies

- **One device-to-host transfer per tensor per call.** A CPU tensor is hashed in place (zero copy
  through a memoryview). A CUDA tensor is transferred to the host once, and `fingerprint()` reuses
  that copy for both the hash and the statistics (the test counts calls to the transfer function,
  which is a no-op for CPU tensors, so on a GPU this is **unverified**). A sparse tensor costs one
  transfer per component (indices and values).
- A non-contiguous tensor is also made contiguous once **in host memory**, a second copy of that
  tensor (peak host memory about twice its size). An `expand`ed tensor is materialised in full before
  hashing: hashing an expanded view of 800 MB logical size allocated about 800 MB more, measured.
- Measured on the development CPU (Windows 11, torch 2.15.0+cpu, median of 7 runs after 2 warm-ups,
  noisy machine), pre-P1 code versus P1:

| Case | Before (ms) | After (ms) | After / before |
|---|---|---|---|
| `hash_nested`, 1 tensor of 1 MB | 1.65 | 1.72 | 1.04 |
| `hash_nested`, 1 tensor of 16 MB | 14.57 | 13.54 | 0.93 |
| `hash_nested`, 1 tensor of 128 MB | 98.35 | 105.37 | 1.07 |
| `hash_nested`, 40 tensors of 1 MB | 31.52 | 37.27 | 1.18 |
| `hash_nested`, 200 tensors of 4 KB | 7.84 | 9.31 | 1.19 |
| `fingerprint()` of a 4 MB tensor | 39.38 | 27.67 | 0.70 |
| 100 x `fingerprint()` of a 16 KB tensor | 56.88 | 60.24 | 1.06 |

The small cost per tensor (about 8 microseconds) comes from the longer, self-describing header.
`fingerprint()` of a large tensor is faster because it now uses the same parallel hasher as
`hash_nested`. Run-to-run noise on this machine is visible in the ranges the measurement printed
(for example 90-206 ms for the 128 MB case); treat differences of a few percent as noise. No GPU
number was measured.

## 9. Recording behaviour and compatibility

- Each run's `meta.json` records `fingerprint_version` (2) and the format details. A run with no
  stamp is format 1.
- `compare` refuses to compare runs with different versions (status `incomparable`, exit code 2).
  Two format-1 runs still compare with each other.
- `replay` refuses a run recorded in an older format and tells you to record it again.
- **Recording never crashes training.** A value that cannot be fingerprinted is stored as an
  `unhashable:<kind>` marker instead of a hash, and the reason is written to `meta.json["unhashable"]`.
  Two markers are equal, so **a difference in such a value cannot be detected**; `compare` therefore
  adds a warning ("... could not be fingerprinted ...; differences there are not detected"), shown by
  the CLI, the terminal summary and the HTML report.
- The fine (replay) recorder stores a placeholder fingerprint for such an output. `find_divergence`
  treats it as neither a match nor a difference, and the replay result carries `unhashable_outputs`.
- `benchmarks/baseline_v0/` holds the pre-P1 measurement files unchanged.

## 10. Where the definition lives

| What | Where |
|---|---|
| The format and every entry point | `src/torch_diverge/fingerprint.py` |
| Equality, invariance, format oracle, sparse, quantized, unsupported kinds, values | `tests/unit/test_fingerprint_semantics.py` (includes an independent re-implementation of the dense format) |
| Recorder safety, version stamping, warnings | `tests/unit/test_fingerprint_integration.py` |
| Earlier tests, unchanged | `tests/unit/test_fingerprint.py` |

## 11. Known limitations and unverified points

- **No GPU was available.** Everything was tested on CPU. Hashing of CUDA tensors, sparse CUDA
  tensors and their host copies is untested. PyTorch's documentation says nothing about whether
  `coalesce()` is deterministic on CUDA, so a sparse CUDA fingerprint could in principle pick up
  non-determinism from the coalesce itself. This is **unverified**.
- PyTorch is moving quantization to `torchao`; creating quantized tensors already emits a
  deprecation warning and the documentation says `torch.ao.quantization` may be deleted. Quantized
  support is best effort.
- A reviewer saw one unexplained segfault on this Windows build when quantized, meta, nested and
  mkldnn tensors were created in the same process. It was not reproduced in this project's tests
  and its cause was not isolated.
- Tensor subclasses (for example `DTensor`) and devices such as `xla` or `mps` are untested.
- Uninitialised memory (`torch.empty` and friends) is hashed like any other tensor; whether that can
  cause a false divergence is an open question from the Phase 0 audit (M-12), not addressed here.
- Hashing is by stored bits: two NumPy arrays with the same values but different byte order differ,
  and an aligned structured NumPy dtype is hashed including its padding bytes.
- A `bool` tensor whose bytes are not 0 or 1 (possible only through a `view` from integer data) is
  outside the contract: a strided copy normalises such bytes, a contiguous tensor keeps them, so the
  same logical tensor can hash differently.
- Sparse identity is the **stored** layout. A COO tensor is coalesced first, but PyTorch's
  `is_coalesced()` flag is trusted (a tensor built with a wrong `is_coalesced=True` is hashed as
  stored), explicit zeros are kept, and for the compressed layouts the index dtype and the order of
  columns within a row are part of the hash, even when the dense values are equal.
- Statistics and hashes of very large tensors need the whole tensor in host memory (see section 8).
- The contract was attacked by an independent tester (random structures against the independent
  reference, many threads, views, lazy conjugate and negation, sparse, quantized, containers); the
  defects that found are fixed and pinned by tests. Fork safety could not be exercised on Windows.

## 12. Sources (PyTorch 2.15 documentation, read 2026-11-10)

Pages were read through a summarising fetch tool, so quotes may be paraphrased; "silent" means the
page says nothing on the point.

| Fact used | Source |
|---|---|
| `coalesce()` returns a coalesced copy; coalesced means unique, sorted indices; `indices()`/`values()` need a coalesced tensor | <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.coalesce.html>, <https://docs.pytorch.org/docs/2.15/sparse.html> |
| Compressed layouts and their accessors; block size is derivable from `values().shape` (no accessor is documented) | <https://docs.pytorch.org/docs/2.15/sparse.html> |
| `int_repr`, `q_scale`, `q_zero_point`, `q_per_channel_*`, `dequantize`; deprecation notice | <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.int_repr.html>, <https://docs.pytorch.org/docs/2.15/quantization-support.html>, <https://docs.pytorch.org/docs/2.15/quantization.html> |
| `Tensor.view(dtype)` rules (last stride 1, divisibility) | <https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html> |
| Meta tensors cannot be copied to the CPU | <https://docs.pytorch.org/docs/2.15/meta.html> |
| `.to`, `.clone`, `.contiguous` and NaN payload / signed zero | Silent. Verified by experiment on 2.15.0: `clone`, `.to(same dtype)` and `contiguous` preserve every bit; arithmetic (`+0`, a float64 round trip) does not, which is why bytes are hashed directly |
| Determinism of `coalesce()` on CUDA, sparse CUDA `.to('cpu')`, packed quantized dtypes | Silent |
