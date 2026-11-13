# Changelog

All notable changes. The project is alpha; nothing here has been published to PyPI.

## Unreleased (0.0.1 development)

### Added
- Reproducibility capsule: `torch-diverge capsule export|validate|inspect` and `run --capsule`.
  A hash-checked zip of findings and fingerprints; no weights, data, tensor values or commands; never
  extracted or executed. See `docs/capsule.md`.
- `python -m torch_diverge`.
- Verification record: `cause_confirmed`, `candidate_fix_applied`, `replay_match`, `full_run_match`,
  `fix_verified`; `verify_hypotheses` for testing candidate fixes side by side.
- `td.step(...) as ctx` with `ctx.record_loss`, `capture_loss`, `td.close()`, state registry
  (`td.register_state`, scheduler / scaler / EMA support), capability checks before replay.
- Causal analysis of the replayed step: aligned operations, first candidate introducer, propagated
  differences, confidence, outcomes.
- GPU notebook records the environment (`tests/gpu/record_environment.py`) and exports capsules.
- End-to-end demo in `examples/demo/` (`docs/demo.md`) and `docs/debugmode.md`.
- CI reproducibility gate for the pytest plugin: `--td-report-dir`, reports, exit codes 1 (divergence)
  and 70 (infrastructure error), a GitHub Actions workflow and examples (`docs/ci.md`).

### Changed
- HTML and terminal reports now redact the working and home directories in every text field.
- "Fix verified" now requires that the fix was applied, the cause was supported, the step replays
  identically, and two complete runs agree on every recorded field. Previously one hash field or a
  single replay was enough, and PyTorch refusing a non-deterministic op counted as a repair.
- Checkpoints hold tensors and plain values and are loaded with `weights_only=True`; `replay`
  never executes the command stored in a run directory (supply `--script` or a command after `--`).
- Fingerprint format 3 (logical value, dtype, shape, layout); older runs must be re-recorded.
- Reports hide script arguments and home directories by default.
- A hypothesis that ran no replay no longer says the step "replays identically".

### Fixed
- Empty or non-overlapping runs reported as identical; sparse tensors crashing recording;
  in-place activations crashing replay; leaked hooks after exceptions; stale verification directories.
  See `docs/IMPROVEMENT_AUDIT.md` for the full ledger.

### Known limitations
See the README. In particular: no GPU run of this version exists, and the demo is a CPU simulation.
