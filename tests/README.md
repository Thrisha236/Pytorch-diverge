# Tests

Run the CPU suite with `pytest -q -m "not gpu"`. GPU tests are marked `gpu` and need a CUDA device;
they were not run for any phase after the first GPU session recorded in `gpu/README.md`.

| Area | Files | What they pin |
|---|---|---|
| Fingerprints | `unit/test_fingerprint*.py` | The format v3 definition, sparse and quantized layouts, unsupported kinds, recorder safety and format versioning |
| State and checkpoints | `unit/test_state_checkpoint.py`, `unit/test_checkpoint_roundtrip.py` | Registry, safe checkpoint format 2, equality after a real save and restore |
| Replay security | `unit/test_replay_security.py` | A run directory is data: stored commands never run, paths, tags, environment |
| Run integrity | `unit/test_run_integrity*.py`, `unit/test_compare.py` | Statuses, exit codes, what each recorded field detects |
| Operation tracing | `unit/test_fine.py`, `unit/test_dispatch.py`, `unit/test_causal_traced.py` (second half) | Hooks, dispatch mode, input capture before in-place ops, uninitialised memory, writes the version counter misses |
| Replay and instrumentation reliability | `unit/test_p4_step_context.py`, `unit/test_p4_cleanup.py`, `unit/test_p4_inplace.py`, `unit/test_p4_capabilities.py`, `unit/test_p4_outside_changes.py`, `unit/test_p4_failures.py` | Explicit loss, cleanup after exceptions, in-place activations, capability gating, changes outside `td.step`, failure messages |
| P4 final review | `unit/test_p4_final.py`, `unit/test_p4_review_fixes.py` | Atomic replay output, conservative capabilities, hung and interrupted replays, restoration wording, report redaction, sitecustomize chaining and fix-applied detection |
| Fix verification | `unit/test_verification_record.py`, `unit/test_diagnose.py`, parts of `unit/test_run_integrity.py` | The verification record: applied, cause supported, step replay, complete-run agreement; the hypothesis lab |
| Causal analysis | `unit/test_causal.py`, `unit/test_causal_traced.py`, `unit/test_causal_classify.py`, `unit/test_causal_e2e.py`, `unit/test_causal_arguments.py`, `unit/test_partial_init.py` | See below |

## Causal-analysis tests

Six layers, from most controlled to most realistic:

1. `test_causal.py`: hand-built operation logs. The intended answer is unambiguous: one
   introducer, propagation, repeated calls, branching, reordering, ambiguous swaps, forward and
   backward, several inputs and outputs, unsupported tensors, missing records, identical runs, list
   caps, and the defects found by review (arity mismatch, dropped or inserted calls, timing).
2. `test_causal_traced.py`: small real models traced twice in one process. The non-determinism is
   `torch.randn` with a generator seeded from OS entropy: an op with no tensor inputs, standing in
   for a racing kernel. Also pins the tracer itself (in-place ops, `out=`, foreach/fused/batch-norm
   writes, uninitialised memory, recursive modules, second backward pass).
3. `test_causal_classify.py`: the classifier uses a candidate only at high or medium confidence.
4. `test_causal_e2e.py`: `torch-diverge run` and `replay` as subprocesses on
   `fixtures/entropy_train.py` (a true introducer) and `fixtures/noisy_train.py` (a constant tensor
   made by NumPy: the traced add only receives it, so no introducer is claimed).
5. `test_causal_arguments.py`: non-tensor arguments. Same tensors with a different `dim`, `keepdim`,
   scalar or dtype must not be an introducer; canonical forms are exact and never `repr`-based.
7. `test_causal_hardening.py`: invocation mismatches, generator state, the four outcomes, reads of
   undefined memory.
6. `test_partial_init.py`: `torch.empty` buffers that are unwritten, fully written, partly written,
   viewed, completed later, written through strided slices, reused at the same address.

These are **self-authored fixtures and CPU simulations of non-determinism**. They show the analysis
separates an introducer from propagation when the trace has the evidence; they are not evidence
about real GPU kernels.
