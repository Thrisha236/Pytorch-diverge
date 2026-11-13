# torch-diverge

**Same code, same seed, different results?** torch-diverge runs your training twice, finds the
first step and the operation where the runs split apart, names the cause, and tests a candidate
fix by rerunning. What each rerun actually checks is stated per cause (see Limitations).

Real output from this repo's `tests/fixtures/noisy_train.py` fixture, which injects
non-deterministic noise into one op at step 3 (stack frames omitted, paths shortened):

```text
$ torch-diverge run tests/fixtures/noisy_train.py --steps 5 -- --noise-step 3
Recording run A and run B of tests/fixtures/noisy_train.py ...
Comparing runs ...
First divergence at step 3, in noise, operation aten::add. Cause: UNKNOWN_OP. Fix not verified: replay the step twice with the fix.
  Evidence: aten::add diverged and matched no specific rule; deterministic mode does not remove the divergence.
  Suggested fix: Inspect the op, its module and the stack trace; try torch.use_deterministic_algorithms(True) as a generic test.
  Fix not verified: The replays still differ with the fix applied.
  Stack of the divergent op:
    tests/fixtures/noisy_train.py:40 in forward
    ...
```

For a diagnosed and verified fix on a real GPU, see [tests/gpu/README.md](tests/gpu/README.md).

<!-- TODO: demo GIF (record a real `torch-diverge run` session; none has been recorded yet) -->

Status: alpha, not yet on PyPI. See [Results](#results) for what has and has not been measured.

**Try it in two minutes, on a CPU:** `python examples/demo/run_demo.py` runs a seeding bug and a
non-deterministic-kernel bug end to end and shows every output. See [docs/demo.md](docs/demo.md).

## Architecture

```text
 your training script  (td.auto + td.step)
        |
        |  torch-diverge run: the script is started twice, as run A and run B
        v
 +------------------+  hashes + checkpoint every step   +-----------------------+
 |  coarse recorder | --------------------------------> |  run directories A, B |
 +------------------+                                   +-----------+-----------+
                                                                    |
                                   compare: first differing step <--+
                                                  |
                      ENV / DATA / SEEDING are decided from the records
                                                  | inside the step
                                                  v
                       replay the step twice from run A's checkpoint
                       (a subprocess of YOUR script, with an operation trace)
                                                  |
                          causal analysis: last matching op, first candidate
                          introducer, propagated ops, confidence
                                                  |
                       classify (rules + experiments) -> candidate fix
                                                  |
                       verify: fix applied? cause confirmed? step replays?
                       two complete runs identical on every field?
                                                  |
                    diagnosis.json  +  report.html  +  (optional) .tdcapsule
```

Module map and data formats: [docs/architecture.md](docs/architecture.md).

## Install

Until the first release, install from a checkout:

```bash
pip install -e ".[dev]"
```

Requires Python 3.10+ and PyTorch 2.x. A CPU install of PyTorch is enough for everything except the
GPU suite. The command line is available as `torch-diverge` and as `python -m torch_diverge`.

```bash
python -m venv .venv
.venv/bin/pip install -e .            # on Windows: .venv\Scripts\pip install -e .
.venv/bin/torch-diverge --help
```

## Use it

Add two lines to your training loop. They do nothing unless torch-diverge started the process.

```python
import torch_diverge as td

td.auto(model=model, optimizer=optimizer)           # once, after building both
# Extra state (scheduler, AMP scaler, EMA, generators, counters) is named explicitly, see
# docs/state_and_checkpoints.md:  td.auto(..., scheduler=sched, scaler=scaler, ema=ema)
for step, batch in enumerate(loader):
    with td.step(step, batch=batch):                # records fingerprints around one step
        loss = model(batch).loss
        loss.backward()
        optimizer.step(); optimizer.zero_grad()
```

Optionally report the loss explicitly instead of letting the tool find it:

```python
with td.step(step, batch=batch) as ctx:
    loss = model(batch).loss
    ctx.record_loss(loss)                           # exact, no patching of Tensor.backward
```

(`td.auto(..., capture_loss="explicit")` turns the automatic detection off entirely;
`td.close()` stops recording and removes the recorder's hooks.)

Then run the script twice and diagnose, in one command (arguments for your script go after `--`):

```bash
torch-diverge run train.py --steps 30 --out runs -- --lr 0.01
```

This writes `runs/A`, `runs/B`, `runs/diagnosis.json` and `runs/report.html`. Exit codes: 0 if the
runs are identical, 1 if they diverge or recorded different steps, 2 on an error or if they cannot
be compared (for example a run recorded nothing because the script never called `td.auto`).

| Command | What it does |
|---|---|
| `torch-diverge run SCRIPT [--steps N] [--ckpt-every K] [--out DIR] -- ARGS` | record twice, compare, replay, classify, verify, report |
| `torch-diverge compare runs/A runs/B` | compare two recorded runs (coarse level) |
| `torch-diverge replay runs/ --step 7 --script train.py [--timeout S] -- ARGS` | replay one step twice and find the first divergent op; you supply the script, the command stored in a run directory is never executed; refuses configurations that cannot be replayed |
| `torch-diverge report runs/ [--html FILE]` | show the saved diagnosis and write the HTML report |

Python API for the stages of a diagnosis (the CLI is built on these):

```python
from pathlib import Path
from torch_diverge.fixes import Fix
from torch_diverge.verify import verify_hypotheses

# Test several candidate fixes side by side, each in its own processes and directory:
records = verify_hypotheses(
    Path("runs/A"), ["python", "train.py"],
    {"seed": Fix(seed_everything=True), "deterministic": Fix(deterministic_algorithms=True)},
    max_steps=30,
)
for r in records:
    print(r.name, r.fix_verified, r.full_run_result, r.detail)
```

### Sharing a diagnosis: the capsule

```bash
torch-diverge run train.py --steps 30 --out runs --capsule runs/case.tdcapsule -- --lr 0.01
torch-diverge capsule validate runs/case.tdcapsule     # structure and every hash
torch-diverge capsule inspect runs/case.tdcapsule      # read it; nothing is extracted or executed
```

A capsule carries the findings and fingerprints, never weights, data, tensor values or the training
command. Details and safety checks: [docs/capsule.md](docs/capsule.md).

### In pytest

```python
@pytest.mark.reproducible(steps=10)
def test_training_is_deterministic():
    ...  # seed everything, call td.auto(...) and wrap each step in td.step(...)
```

The test body runs twice in-process. A failure names the first divergent step and, when it can,
the cause (ENV, DATA or SEEDING). For a divergence inside a step it points you to
`torch-diverge run`, because finding the operation needs a script to replay.

## How it works

1. **Coarse pass, every step (cheap).** Hashes of the loss, batch, RNG states, parameters,
   gradients and optimizer state, plus a checkpoint (model, optimizer, RNG, batch).
2. **Compare.** The first step where batch, RNG, parameter or gradient hashes differ is step *k*.
   If the environments, batches or RNG states differ at *k*, that is the cause (ENV, DATA,
   SEEDING). Otherwise the divergence is inside the step.
3. **Replay (expensive, one step).** Restore run A's checkpoint at *k* and run step *k* twice with
   module hooks and an aten-level op log. Both replays start from identical state and batch, so
   any difference is non-determinism inside the step. The first differing op is reported with
   its module and pass (forward, backward, optimizer).
4. **Classify and verify.** Rules map the op and environment to a cause. Where possible an
   empirical test decides: replay with `torch.use_deterministic_algorithms(True)`. A candidate fix
   is then tested as a hypothesis in its own processes, and the result is a record, not one flag:
   was the cause supported, did the fix really run, do two replays of the step agree, and do two
   complete runs agree on every recorded field. Only all of them make a fix "verified".

| Cause | Detected when | Fix |
|---|---|---|
| ENV | environment records differ | pin versions and GPU type (reported only) |
| DATA_WORKERS | batches differ, DataLoader has workers and no worker_init_fn or generator | seed workers and the generator |
| DATA_SHUFFLE | batches differ from step 0, shuffle without a generator | seeded generator |
| SEEDING | RNG state differs at step start | seed everything at startup |
| CUDNN_ALGO | divergent op is a convolution/RNN op and `cudnn.benchmark=True` | `benchmark=False`, `deterministic=True` |
| ATOMIC_ACCUM | scatter/index accumulation op that deterministic mode fixes or PyTorch rejects | `use_deterministic_algorithms(True)` |
| CUBLAS | matmul op, deterministic mode on, `CUBLAS_WORKSPACE_CONFIG` unset | set it to `:4096:8` |
| UNKNOWN_OP | none of the above | the op, its module and a stack trace |

## torch-diverge and PyTorch DebugMode

PyTorch's `DebugMode` logs and hashes operations in a region you choose. torch-diverge does not
replace it: it finds *which step* of a long run to look at, makes that step reproducible, finds the
first operation that differs, names the cause and tests a fix. When you want a closer look at that
operation, wrap the replayed step in DebugMode. See [docs/debugmode.md](docs/debugmode.md).

## CI reproducibility gate

Mark tests with `@pytest.mark.reproducible`, run `pytest -m reproducible --td-report-dir td-reports` in
GitHub Actions, and a build fails when training stops being bitwise reproducible. A genuine
divergence exits 1; an infrastructure error (the test raised, nothing was recorded) exits 70. JSON and
HTML reports are uploaded as artifacts: fingerprints only, never data or weights. CPU only; no GPU CI
is claimed. Working workflow, passing and controlled failing examples, and an adoption guide:
[docs/ci.md](docs/ci.md).

## Supported capabilities

| Capability | Status |
|---|---|
| Two-run comparison, first divergent step (loss, batch, RNG, parameters, gradients, optimizer state) | CPU tested; one GPU run on Colab ([tests/gpu/README.md](tests/gpu/README.md)) |
| Single-step replay and operation-level trace | CPU tested; CUDA only in that one Colab run |
| Causes: ENV, DATA_WORKERS, DATA_SHUFFLE, SEEDING, CUDNN_ALGO, ATOMIC_ACCUM, CUBLAS, UNKNOWN_OP | rules unit-tested; seen on a real GPU for ATOMIC_ACCUM and CUDNN_ALGO only |
| Fix verification record (cause, applied, replay, full runs) | CPU tested |
| Reports (terminal, HTML, JSON) and the reproducibility capsule | CPU tested |
| Schedulers, GradScaler, EMA, generators, custom state | via `td.auto(...)` / `td.register_state` |
| `torch.compile`, DataParallel/DDP/FSDP, multi-GPU, TPU/XLA, MPS | refused or out of scope |

## Reading a diagnosis

When the divergence is inside a step, the report shows an **evidence chain** from the two traced
replays: the last operation that matched, the first *candidate introducer* (inputs equal in both
runs, outputs differ), the operations that only *propagate* the difference (an input already
differed), and any operation that could not be aligned. Each carries its input and output
fingerprints, module, pass and source line where known, and the result states its confidence and
what evidence is missing. A candidate is evidence, not proof of the root cause: if every differing
operation already had a differing input, the report says the difference entered from outside the
traced operations and names only the first operation whose output differs. Design:
[docs/architecture.md](docs/architecture.md).

## Limitations

- **Reports hide script arguments and your home directory by default** (HTML and terminal);
  `diagnosis.json` does not, so review it before sharing. `TORCH_DIVERGE_NO_REDACT=1` turns the
  redaction off. What the replay's restored-state check covers (model parameters and buffers only)
  is stated in its output.
- **Replay ends the process right after the step.** The script's `finally` blocks and `atexit`
  handlers do not run during a replay (they could overwrite files of the original run). A model
  with in-place activations is traced through tensor hooks and has no module-level backward
  entries. `torch.compile`d models and DataParallel/DDP/FSDP wrappers are refused; CUDA is
  untested. Model changes made outside `td.step` (a manual weight edit, an EMA swap) are listed
  and warned about, because a replay cannot reproduce them.

- **Causal analysis** needs the operation trace (`TorchDispatchMode`, private API). It compares
  tensor arguments and supported non-tensor arguments (dimensions, flags, scalars, dtypes); an
  argument of an unsupported type makes the call unresolved. Writes made outside traced operations
  (NumPy views, C extensions), partly written `torch.empty` buffers (reported as not comparable),
  and CUDA behaviour are not covered. Operations that cannot be aligned between the two runs are
  reported as unresolved, not guessed.

- **What a fingerprint means.** Tensors are compared by logical value, bit for bit (`+0.0` and
  `-0.0` differ, NaN payloads differ); strides, views and device do not matter. Sparse and
  quantized tensors are supported. Values with no defined fingerprint (nested tensors, PyTorch
  Geometric `Data` objects, custom classes) are recorded as "unhashable" with a warning, and a
  difference in them is **not detected**. Runs recorded before hash format 3 can neither be compared
  with newer runs nor replayed. Full definition: [docs/fingerprint_semantics.md](docs/fingerprint_semantics.md).
- **"Fix verified" means a specific, checkable thing.** The fix must have run in the training
  process (a fix that silently did not apply is detected and never verifies anything), the cause
  must be supported by the experiment, the divergent step must replay identically (op-level
  causes), and two complete recordings with the fix must agree on every recorded field, over the
  steps and seeds that were run. A single matching field is reported as such and is not enough.
  PyTorch raising "no deterministic implementation" confirms the operation as the problem but is
  never a repair. "Verified" still says nothing about other seeds, other hardware or longer runs;
  the full-run check is one pair of runs. Candidate fixes can also be tested side by side with
  `verify_hypotheses` (Python API). Details: [docs/architecture.md](docs/architecture.md).
- **Overhead is real.** Recording hashes model, gradient and optimizer state every step. On a
  small CPU model it was measured at about 2-3x step time (about 5-6x before the hashing was
  parallelised); it has not been measured on GPU or on large models. Checkpointing less often
  (`--ckpt-every`) helps a little and cuts disk use a lot. Details in
  [benchmarks/results.md](benchmarks/results.md).
- **Private API.** Op-level logging uses `TorchDispatchMode`, which is private in PyTorch. All
  of that code is in `recorder/dispatch.py`; if it breaks on a new version the tool falls back to
  module-level results and says so.
- **Replay needs a script** that calls `td.auto` and `td.step`, and the batch at the replayed
  step must match the recorded one. Models with in-place activations such as `ReLU(inplace=True)`
  are replayed with tensor hooks (no module-level backward entries; see above).
- **Heuristics.** A DataLoader `worker_init_fn` or generator that is present is reported as
  present; whether it seeds anything is reported as not verified. Backward-pass module attribution
  is exact for sequential models only.
- **State it is not told about is not restored.** Model, optimizer, RNGs and the batch fingerprint
  are always saved; schedulers, scalers, EMA, generators and counters must be registered. Checkpoints
  hold only tensors and plain values and are loaded without unpickling objects; runs recorded by
  earlier versions must be recorded again to be replayed.
  Details: [docs/state_and_checkpoints.md](docs/state_and_checkpoints.md).
- **Divergence size** in replay comes from output statistics, not a tensor diff.
- Some divergence comes from hardware differences and cannot be fixed; it is reported as ENV.

## Security

Replay executes a script you name on the command line; the command stored in a run directory is
never executed. Checkpoints hold tensors and plain values and are loaded without unpickling objects.
Capsules are never extracted or executed, and are checked against path traversal, symlinks,
oversize members and hash mismatches before anything is read. Not protected against: running a
hostile training script (it is your code), a hostile `sitecustomize`, or a forged capsule with a
consistent manifest (hashes show integrity, not origin). Full list: [docs/security.md](docs/security.md).

## Results

- [benchmarks/results.md](benchmarks/results.md): measured detection, localisation,
  classification, verification and overhead numbers, and the case-study status.
- [docs/architecture.md](docs/architecture.md) section 6: measured CPU cost of the operation trace.
- [tests/gpu/README.md](tests/gpu/README.md): the first real-GPU run. A new GPU run records its own
  hardware and versions with `tests/gpu/record_environment.py`; CPU runs are never presented as GPU
  validation.
- [docs/demo.md](docs/demo.md): a complete demonstration with real output.

## Future work

- A GPU run of the current version, with its environment recorded (the notebook is prepared).
- Real-repository case studies (not done yet, see the benchmark results).
- Multi-GPU (DDP/FSDP), TPU/XLA, Apple MPS and `torch.compile` support.
- Signed capsules; reading `DebugMode` logs as an additional operation trace.

## License

MIT, see [LICENSE](LICENSE).
