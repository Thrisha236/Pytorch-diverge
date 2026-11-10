# Benchmark results

Every number below is generated from a measurement file by `benchmarks/render_results.py`; none is estimated or typed by hand. Missing measurements are marked TODO.

## 1. Seeded-fixture metrics (CPU)

Measured 2026-11-03T15:58:16+05:30 on Windows-11-10.0.26200-SP0, torch 2.15.0+cpu (CPU). Source: `benchmarks/fixture_metrics.json`, produced by `benchmarks/fixture_metrics.py`.

Each fixture runs twice and the pair is diagnosed. Expectations are the injected fault. Fixtures marked *simulated* imitate GPU behaviour on CPU (see `tests/fixtures/cause_train.py`); the data/seeding fixtures and the noisy-step fixtures are real. All fixtures are small scripts written for this project, so these numbers show the pipeline works on known faults, not how it performs on real training code.

| Metric | All fixtures | Non-simulated only |
|---|---|---|
| Detection: right divergent step | 10/10 | 5/5 |
| Localisation: reported op and module are the injected ones | 7/7 | 2/2 |
| Classification: correct cause | 10/10 | 5/5 |
| Fix check came out as expected | 10/10 | 5/5 |

Localisation is scored only where a single injected op exists. "Fix check as expected" is `True` for causes with an automatic fix and `False` for the UNKNOWN_OP fixtures, whose noise survives deterministic mode by construction.

"Fix verified" is the tool's own flag and is narrower than it sounds: for the data and seeding causes it checks one recorded field (batch or RNG hash), for op-level causes it checks two replays of one step, and for ATOMIC_ACCUM a PyTorch "no deterministic implementation" error also counts. In a separate check during the Phase 0 audit (not part of this measurement file) the shuffle fix made the batches match while RNG, parameters and gradients still differed at every step. See `docs/IMPROVEMENT_AUDIT.md`, finding C-02.

| Case | Simulated | Step (exp / got) | Cause (exp / got) | Op, module (got) | Fix verified (exp / got) | Seconds |
|---|---|---|---|---|---|---|
| workers | no | 0 / 0 | DATA_WORKERS / DATA_WORKERS | -, - | True / True | 72.3 |
| shuffle | no | 0 / 0 | DATA_SHUFFLE / DATA_SHUFFLE | -, - | True / True | 39.8 |
| seeding | no | 0 / 0 | SEEDING / SEEDING | -, - | True / True | 38.8 |
| cudnn | yes | 0 / 0 | CUDNN_ALGO / CUDNN_ALGO | aten::convolution, blk | True / True | 58.1 |
| atomic | yes | 0 / 0 | ATOMIC_ACCUM / ATOMIC_ACCUM | aten::index_add_, blk | True / True | 58.9 |
| atomic_raises | yes | 0 / 0 | ATOMIC_ACCUM / ATOMIC_ACCUM | aten::index_add_, blk | True / True | 49.0 |
| cublas | yes | 0 / 0 | CUBLAS / CUBLAS | aten::addmm, blk | True / True | 64.0 |
| unknown | yes | 0 / 0 | UNKNOWN_OP / UNKNOWN_OP | aten::mul, blk | False / False | 86.9 |
| noise_step_2 | no | 2 / 2 | UNKNOWN_OP / UNKNOWN_OP | aten::add, noise | False / False | 91.6 |
| noise_step_4 | no | 4 / 4 | UNKNOWN_OP / UNKNOWN_OP | aten::add, noise | False / False | 80.4 |

## 2. Real GPU (first run)

Source: `tests/gpu/results/` (downloaded from the notebook run on Colab; the GPU model and torch/cuDNN versions were not recorded, TODO). One pair of runs per case. "Fix verified" here means two replays of one step were bitwise identical with the fix applied; a full run was not re-checked.

| Script | Divergence | Module | Op | Pass | Cause | Fix verified | l2 delta |
|---|---|---|---|---|---|---|---|
| atomic | step 0 | agg | aten::index_add_ | forward | ATOMIC_ACCUM | True | 1.77e-06 |
| cudnn | step 0 | conv1 | aten::convolution_backward | backward | CUDNN_ALGO | True | 7.15e-12 |

## 3. Overhead (CPU, synthetic model)

Measured 2026-11-03T16:29:14+05:30 on Windows-11-10.0.26200-SP0 (8 logical CPUs, 4 torch threads), torch 2.15.0+cpu, CPU only. Model: synthetic MLP 256-1024-1024-10, 1323018 parameters, Adam, batch 128. Each configuration: median of 35 timed steps, repeated 3 times in interleaved order; the table shows the median of the repeats and, in brackets, the range. Source: `benchmarks/overhead.json`, produced by `benchmarks/overhead.py`. This machine is noisy (see the ranges) and the model is small; ratios will differ on real models and on GPU, and have not been measured there.

| Mode | ms / step | Slowdown | Disk per step |
|---|---|---|---|
| No recording | 35.9 (32-44) | 1.0x | - |
| Coarse, checkpoint every step | 98.7 (93-118) | 2.8x (2.6-3.3) | 15.03 MiB |
| Coarse, checkpoint every 10 steps | 77.1 (60-91) | 2.2x (1.7-2.5) | 1.28 MiB |
| Same, before the hashing speed-up (serial hashing), every step | 201.5 (193-299) | 5.6x (5.4-8.3) | 15.03 MiB |
| Same, before the hashing speed-up (serial hashing), every 10 steps | 156.8 (125-223) | 4.4x (3.5-6.2) | 1.28 MiB |

- Hashing speed-up, measured in the same run: slowdown with a checkpoint every step 5.6x -> 2.8x, every 10 steps 4.4x -> 2.2x. The hashing now splits large tensors into chunks hashed on a thread pool (same blake2b, same result for any thread count).
- Fine recording of one step (module hooks + op log, 120 entries): 1645 ms vs 48.3 ms plain.
- A full `replay_step` (two script launches, including interpreter and torch start-up): 21.4 s.

## 4. Real repositories

TODO: not done. Each case study needs the repo downloaded, its licence checked, and a GPU run; none of that has happened, so every cell is empty on purpose.

| Repo | Licence checked | Cause found | Time to diagnosis | Fix restored bitwise reproducibility |
|---|---|---|---|---|
| nanoGPT-style character model | TODO | TODO | TODO | TODO |
| torchvision ResNet on CIFAR-10 | TODO | TODO | TODO | TODO |
| PyTorch Geometric GNN | TODO | TODO | TODO | TODO |
| Hugging Face BERT fine-tune | TODO | TODO | TODO | TODO |

To add one: instrument its training loop with `td.auto` / `td.step`, run `torch-diverge run train.py --steps N -- <args>` on a GPU, keep `diagnosis.json` and `report.html` under `benchmarks/case_studies/<repo>/`, and record the wall-clock time from the start of the command to the verified fix.
