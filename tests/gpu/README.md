# GPU suite (phase P7)

Real-GPU checks for torch-diverge. They need CUDA and are skipped without it
(`pytest -m "not gpu"` is the CPU run).

| Script cause | What is real | Expected diagnosis |
|---|---|---|
| `atomic` | float32 `Tensor.index_add_` with many duplicate destinations (GNN neighbourhood sum) | ATOMIC_ACCUM, module `agg`, op `aten::index_add_`, fix verified |
| `cudnn` | two convs, `cudnn.benchmark=True` | CUDNN_ALGO on a convolution op, when the runs diverge (probabilistic) |

## Run on Colab or Kaggle

1. `python scripts/make_bundle.py` (writes `dist/torch-diverge-bundle.zip`).
2. Open `torch_diverge_gpu_suite.ipynb` on a T4 runtime and run all cells.
3. Save the notebook with its outputs next to this file. That is the evidence for P7; do not
   edit the outputs by hand.

The notebook first runs `tests/gpu/record_environment.py`, which writes `environment.json` (GPU model, compute capability, driver, Python, torch, CUDA and cuDNN versions, test configuration). Without CUDA it writes `valid_gpu_evidence: false` and exits 1; such results are not GPU validation. Each `torch-diverge run` also exports a `.tdcapsule`; `gpu_results.zip` holds the capsules and `environment.json`. The notebook is committed without outputs.

Or, on any machine with a CUDA GPU: `pip install -e ".[dev]" && pytest -q -m gpu tests/gpu -s`.

## Results (first real run)

Source: `results/` (the `gpu_results.zip` downloaded from the notebook). The run was on Colab
(a CUDA GPU; the zip does not record the GPU model or the torch/cuDNN versions, so those are
not stated here: TODO add them from the notebook's own output cells).

| Test | Outcome |
|---|---|
| `test_index_add_atomic_accumulation_is_detected_and_verified` | passed |
| `test_cudnn_benchmark_divergence_is_detected_and_verified` | passed (diverged on the first attempt) |
| `test_deterministic_script_has_no_divergence` | passed |

3 passed in 190 s (`results/gpu_pytest_output.txt`).

- `atomic`: first divergence at step 0, module `agg`, op `aten::index_add_` (forward pass),
  ATOMIC_ACCUM. The replay is bitwise identical with `use_deterministic_algorithms(True)`, so the
  fix is verified for that step (a full run was not re-checked). The difference is small: |l2 delta|
  1.1e-6 in the pytest run and 1.8e-6 in
  the separate `torch-diverge run` (each run differs), on values up to about 40.7.
- `cudnn`: first divergence at step 0, module `conv1`, op `aten::convolution_backward` (backward
  pass), CUDNN_ALGO. The replay is bitwise identical with `benchmark=False,
  deterministic=True`, so the fix is verified for that step (a full run was not re-checked).
  |l2 delta| 7.1e-12 on values up to 1.4e-3
  (from the `torch-diverge run` output).
- Each case is one pair of runs, not a statistic.
