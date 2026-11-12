# State and checkpoints (checkpoint format 2)

What a recording saves so that a replay can start from exactly the state a step started from, how
that state is stored, and what torch-diverge does *not* know about.

## 1. What is always saved

Before every checkpointed step (`--ckpt-every`):

| State | Notes |
|---|---|
| Model `state_dict` | Includes buffers (BatchNorm statistics, ...) |
| Optimizer `state_dict` | Includes the learning rate in each param group |
| RNG states | Python `random`, NumPy legacy global, PyTorch CPU, **all** CUDA devices |
| Batch fingerprint | Always. The batch itself is stored only if it is plain tensors and numbers (`save_batch=False` leaves it out) |
| `.grad` of the model's parameters | Only with `td.auto(..., include_grads=True)`; needed for gradient accumulation when a step starts with gradients left by the previous micro-step |

## 2. What you register

torch-diverge does not guess what else a pipeline carries. You name it:

```python
td.auto(model=model, optimizer=opt, scheduler=sched, scaler=scaler, ema=ema_model,
        state={"sampler": my_sampler})           # objects with state_dict()/load_state_dict()
td.register_state("numpy_rng", np.random.default_rng(0))   # NumPy Generator
td.register_state("loader_gen", generator)                 # torch.Generator
td.register_state("accum", get=lambda: n[0], set=lambda v: n.__setitem__(0, v))  # anything
```

`td.auto(model, optimizer)` still works unchanged. Registered components are captured before each
checkpointed step, restored by a replay, and fingerprinted after every step into the step record
(`extra_state_hash`), so a divergence in them is detected like one in the parameters.

Supported without extra code (tested): LR schedulers, `torch.amp.GradScaler`, EMA models (any
module), samplers that have `state_dict()`, NumPy `Generator`, `torch.Generator`, and custom
`get`/`set`. The generators of DataLoaders built after the CLI started a run are registered
automatically (`dataloaderN.generator`); a loader built differently in the replay is tolerated.

A replay stops with a clear message when the registered names differ from the recording, or when a
component could not be saved.

## 3. How it is stored, and why

Checkpoints used to be read with `torch.load(weights_only=False)`, which executes whatever a
pickle file says (audit C-01). Format 2 holds only tensors, numbers, strings, bytes, `None`, and
lists, tuples and dicts of those, and is read with `weights_only=True`:

- Python and NumPy RNG states are converted to that form (a tuple of ints, an `ndarray`) and back;
  the rng fingerprint is unchanged by the round trip (tested).
- A value that cannot be stored this way is **left out and reported** (`dropped` in the
  checkpoint, `state_skipped` in `meta.json`, a replay error naming it). It is never pickled
  silently.
- A component may be registered with `trusted=True`. Its state is pickled into a separate file
  (`ckpt/trusted_<step>.pt`) that a replay reads only with `--trust-checkpoints` (or
  `TORCH_DIVERGE_TRUST_CHECKPOINTS=1`). Use it only for recordings you made yourself.
- A malicious pickle in the checkpoint path is rejected and nothing in it runs (tested with a
  payload that would write a file).
- Writes are atomic (write to a temporary file, then rename).
- The minimum PyTorch version is unchanged: `weights_only=True` needs no allow-list when only
  plain values are stored. Tested on PyTorch 2.15 (CPU) only.

Runs recorded with checkpoint format 1 are not replayed (their checkpoints cannot be read safely);
record them again. Comparing them is unaffected.

## 4. Other changes that come with it

- **More fields decide divergence.** The optimizer-state fingerprint, the registered-state
  fingerprint and the loss are now compared, not only batch, RNG, parameters and gradients (audit
  H-04). A loss is compared bitwise: `0.0` differs from `-0.0`, and a NaN or infinite loss is now
  written to `steps.jsonl` as such (it used to become `null`).
- **Steps between the checkpoint and the replayed step.** With `--ckpt-every > 1` those steps run
  unlogged. A replay now compares the model state it reaches before the target step with the
  recorded state after the previous step, and the two replays with each other
  (`pre_step_state`). A diagnosis says so when the target step does not start from where the
  recording did (audit M-10). The check assumes parameters change only inside `td.step`.
- **Hooks.** `CoarseRecorder.close()` removes the optimizer hook; a second `td.auto()` closes the
  first recorder (audit M-08).
- **`torch-diverge replay` never runs a stored command** (audit H-01). A run directory can come
  from someone else, and its `meta.json` holds a command line. That command is information only:
  replay needs a script you supply (`--script train.py -- <args>`, or a full command after `--`).
  See [security.md](security.md).

## 5. DataLoader diagnosis

A `worker_init_fn` or a generator that exists does **not** prove anything is seeded. Reports now
list, per loader, which of these are present or absent and state that the seed behaviour is
**not verified** (`LoaderInfo.seed_behaviour` is `"unknown"` when recorded). A fix is verified
only by the rerun that compares batches; see the README for what that does and does not show.

## 6. What this does not do

- It does not know about state it was not told about: a second model/optimizer (GAN), custom
  schedulers without `state_dict`, random state inside C extensions, an iterator's position inside
  an epoch. A replay runs the earlier steps for real, so such state can differ between the two
  replays; `pre_step_state` is the signal.
- Only tested on CPU. CUDA RNG states are saved and restored through the same code but that path
  has not been run.
- Gradient accumulation is supported by saving `.grad` and registering the position; there is no
  automatic detection of an accumulation loop.
