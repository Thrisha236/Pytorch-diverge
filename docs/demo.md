# End-to-end demonstration

Everything below is real output of `python examples/demo/run_demo.py`, run on a CPU (Windows,
CPU-only PyTorch). Paths are shortened. **This is a CPU simulation**: `demo::flaky_scale` is a custom
operator that draws noise from OS entropy to stand in for a racing GPU kernel. It is not evidence
about real GPU behaviour (see `tests/gpu/README.md` for that).

## Commands (from a clean checkout)

```bash
python -m venv .venv
.venv/bin/pip install -e .            # Windows: .venv\Scripts\pip install -e .
.venv/bin/python examples/demo/run_demo.py --out demo_out
```

It takes a few minutes (every step is a real subprocess). Exit code 0 means both scenarios behaved as
described below.

## What it shows

| Stage | Where in the output |
|---|---|
| Two runs of the same small CNN | each `torch-diverge run` records run A and run B |
| Controlled injected divergence | scenario 1: weights initialised without a seed; scenario 2: a non-deterministic kernel switched on at step 3 |
| First divergent step | "First divergence at step 0" / "at step 3" |
| Operation-level causal analysis | scenario 2: last matching op `aten::mean`, first candidate introducer `demo::flaky_scale`, 42 propagated ops |
| Cause classification | SEEDING; UNKNOWN_OP (no rule matches a custom kernel, and says so) |
| Candidate-fix testing and full-run verification | scenario 1 verified; scenario 2 honestly not verified; step 4 tests two candidates, neither works |
| HTML and JSON reports | `demo_out/<scenario>/report.html`, `diagnosis.json` |
| Capsule export, validation, inspection | scenario 2 `--capsule`, then step 3 |

Open `demo_out/kernel_bug/report.html` in a browser for the HTML report. No screenshots are
committed: none were captured, and the terminal output below is the evidence.

## Output

```text
=== 1. A controlled seeding bug: the weights are initialised without a seed ===

$ torch-diverge run examples\demo\train_demo.py --steps 5 --out demo_out\seed_bug -- --bug seed
Recording run A and run B of examples\demo\train_demo.py ...
Comparing runs ...
First divergence at step 0. Cause: SEEDING. Fix verified: rerun both runs with the fix (compared rng_hash and then every field).
  Evidence: RNG state differs at the start of the step.
  Suggested fix: Call a seed-everything helper (random, numpy, torch) at startup.
  Fix verified: Two complete runs with the fix are bitwise identical on every recorded field.
    cause confirmed by experiment: confirmed
    candidate fix applied in the process: yes
    two complete runs agree on every field with the fix: yes
JSON: demo_out\seed_bug\diagnosis.json   HTML: demo_out\seed_bug\report.html

=== 2. A controlled non-deterministic kernel at step 3 ===

$ torch-diverge run examples\demo\train_demo.py --steps 6 --out demo_out\kernel_bug --capsule demo_out\kernel_bug\case.tdcapsule -- --bug kernel --bug-step 3
Recording run A and run B of examples\demo\train_demo.py ...
Comparing runs ...
First divergence at step 3, in <root>, operation demo::flaky_scale. Cause: UNKNOWN_OP. Fix not verified: replay the step twice with the fix.
  Evidence: demo::flaky_scale diverged and matched no specific rule; deterministic mode does not remove the divergence.
  Causal analysis (67 operations aligned; traced 67 in run A and 67 in run B): DIVERGENCE_FOUND, confidence high.
    Last matching operation: aten::mean (<root>, forward pass, call 0) at ~\OneDrive\Documents\Pytorch-debugger\examples\demo\train_demo.py:35 in forward
    First candidate introducer: demo::flaky_scale (<root>, forward pass, call 0) at ~\OneDrive\Documents\Pytorch-debugger\examples\demo\train_demo.py:37 in forward
      inputs equal, outputs differ (|l2 delta| 6.15e-05)
    Propagated differences (43): aten::view, aten::addmm, aten::view, aten::view, aten::_log_softmax and 38 more
    Note: 2 operation(s) received different inputs but produced identical outputs (the difference was absorbed)
    Not available: backward operations have no Python source location
  Suggested fix: Inspect the op, its module and the stack trace; try torch.use_deterministic_algorithms(True) as a generic test.
  Fix not verified: The replays still differ with the fix applied.
    cause confirmed by experiment: not confirmed
    candidate fix applied in the process: yes
    two replays of the step agree with the fix: no
    two complete runs agree on every field with the fix: not checked
  Stack of the divergent op:
    ~\OneDrive\Documents\Pytorch-debugger\examples\demo\train_demo.py:72 in <module>
    ~\OneDrive\Documents\Pytorch-debugger\examples\demo\train_demo.py:63 in main
    ~\OneDrive\Documents\Pytorch-debugger\examples\demo\train_demo.py:37 in forward
JSON: demo_out\kernel_bug\diagnosis.json   HTML: demo_out\kernel_bug\report.html
Capsule: demo_out\kernel_bug\case.tdcapsule

=== 3. The capsule: check it and read it without extracting anything ===

$ torch-diverge capsule validate demo_out\kernel_bug\case.tdcapsule
Capsule is valid (10 files, every hash matches).

$ torch-diverge capsule inspect demo_out\kernel_bug\case.tdcapsule
torch-diverge capsule 9ccaafed4df277a0befff22c4644fee1 (schema 1.0, created 2026-11-13T07:04:47Z, torch-diverge 0.0.1)
Runs: A 04662b6357bd55b4, B 839b2c4035bc0194; fingerprint format 3
Comparison: diverged, first divergence at step 3
Differing records: param_hash, grad_hash, optimizer_state_hash, loss
Cause: UNKNOWN_OP. demo::flaky_scale diverged and matched no specific rule; deterministic mode does not remove the divergence.
Operation: demo::flaky_scale in <root> (introducer_candidate)
Causal analysis (67 operations aligned; traced 67 in run A and 67 in run B): DIVERGENCE_FOUND, confidence high.
  Last matching operation: aten::mean (<root>, forward pass, call 0) at train_demo.py:35 in forward
  First candidate introducer: demo::flaky_scale (<root>, forward pass, call 0) at train_demo.py:37 in forward
    inputs equal, outputs differ (|l2 delta| 6.15e-05)
  Propagated differences (43): aten::view, aten::addmm, aten::view, aten::view, aten::_log_softmax and 38 more
  Note: 2 operation(s) received different inputs but produced identical outputs (the difference was absorbed)
  Not available: backward operations have no Python source location
Fix verified: no. The replays still differ with the fix applied.
  cause confirmed by experiment: not confirmed
  candidate fix applied in the process: yes
  two replays of the step agree with the fix: no
  two complete runs agree on every field with the fix: not checked
Files: 10 (every hash checked)
Excluded: model weights, checkpoints and optimizer or RNG state; batches, datasets and tensor values (only fingerprints and magnitude statistics); the training command and script arguments; absolute paths (reduced to file names)

=== 4. Candidate fixes for the kernel bug, tested side by side ===
  seed_everything: fix_verified=False full_run=diverged - No replay of the step was run, and the runs still differ at step 3 (param_hash, grad_hash, optimizer_state_hash, loss): the fix did not make the runs reproducible.
  deterministic_algorithms: fix_verified=False full_run=diverged - No replay of the step was run, and the runs still differ at step 3 (param_hash, grad_hash, optimizer_state_hash, loss): the fix did not make the runs reproducible.

Reports: demo_out\seed_bug\report.html   demo_out\kernel_bug\report.html
Exit codes of the two `run` commands: 1 and 1 (1 = the runs diverge)
```

## Reading it

- Scenario 1 ends "Fix verified": the cause was confirmed by experiment, the seeding fix ran in the
  process, and two complete runs with it agree on every recorded field.
- Scenario 2 is deliberately *not* fixed. Neither seeding nor deterministic mode can remove noise
  drawn from OS entropy, and torch-diverge says "not verified" instead of guessing. The useful
  result is the location: the operation, its module and the source line.
- The capsule in step 3 was validated and read without being extracted.
