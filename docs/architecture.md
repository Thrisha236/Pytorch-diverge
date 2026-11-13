# Architecture

How torch-diverge turns two training runs into a diagnosis, and where each piece lives. Status of
the design is stated per part; nothing here has been run on a GPU except where `tests/gpu` says so.

## 1. The workflow

```
 your script (td.auto + td.step)
        |  run twice (CLI: torch-diverge run)
        v
 [1 coarse recorder]  per step: fingerprints of batch, RNG, parameters+buffers, gradients,
        |             optimizer state, registered state, loss  + a checkpoint before the step
        v
 [2 compare]          first step where a recorded field differs (or ENV / DATA / SEEDING decides)
        v
 [3 replay]           restore the checkpoint, run the step twice with operation tracing
        v
 [4 causal analysis]  align the two traces, separate the introducer from propagation
        v
 [5 classify + verify] name a cause from rules and an experiment, test a candidate fix by rerunning
        v
 [6 report]           terminal, JSON, self-contained HTML
```

| Part | Module | Notes |
|---|---|---|
| Fingerprints | `fingerprint.py` | One definition, format v3: [fingerprint_semantics.md](fingerprint_semantics.md) |
| Run storage and checkpoints | `store.py`, `checkpoint.py`, `state.py` | Format 2, registered state: [state_and_checkpoints.md](state_and_checkpoints.md) |
| Coarse recorder | `recorder/coarse.py` | Cheap per-step records, optimizer hook, DataLoader probe |
| Operation tracing | `recorder/fine.py`, `recorder/dispatch.py` | Only for the replayed step. Private PyTorch API lives in `dispatch.py` |
| Comparison | `compare.py` | Status (identical / diverged / step_mismatch / incomparable) and exit codes |
| Replay | `replay.py` | Subprocess re-run of a supplied script: [security.md](security.md) |
| Causal analysis | `causal.py` | Section 3 |
| Classification and verification | `classify.py`, `verify.py`, `fixes.py` | Rules plus a deterministic-mode experiment |
| Reports | `report/` | Terminal, JSON (`diagnosis.json`), HTML |

## 2. What the tracer records for each operation

`FineRecorder` installs module hooks and a `TorchDispatchMode` (`dispatch.op_tracing`) for one
step. For every aten operation that returns tensors it stores a `FineEntry`:

| Field | Meaning |
|---|---|
| `name`, `overload` | `aten::add`, `aten::add.Tensor` |
| `phase`, `module`, `module_call` | forward / backward / optimizer; the innermost module (the parent shows as `<root>`); which call of that module it ran in (backward: which backward visit) |
| `inputs` | Fingerprints of the tensor arguments, taken **before** the op runs, so an in-place op is not blamed on its own result |
| `arguments` | Canonical text of the non-tensor arguments by schema name (`dim`, `keepdim`, `alpha`, dtype, ...), see below |
| `outputs` | Fingerprints of the returned tensors |
| `site` | The innermost Python line outside torch (forward only: a backward op has no Python line of its own) |

Fingerprints carry shape, dtype, layout and the BLAKE2b hash plus magnitude statistics. Raw tensor
data is never stored.

Three properties of the tracer matter for correctness:

- **Non-tensor arguments.** Two calls with the same tensors but a different `dim`, `keepdim`,
  scalar or dtype are not one operation that produced different results. Supported values (None,
  bool, int, float as its exact bits, complex, str, dtype, device, layout, memory format, and lists
  or tuples of those) get an exact canonical text; arbitrary objects are never compared by
  `repr`: they are recorded as `unsupported:<type>`, which the analysis treats as "cannot be
  compared" (the call is unresolved), never as equal. A Python scalar such as the `2.0` in
  `x * 2.0` reaches the tracer as an argument (`other`), not as a tensor, so `x * 2.0` against
  `x * 3.0` is a difference in arguments. Arguments that differ while the tensor inputs match make
  the call an `INVOCATION_MISMATCH` ("the operation was called differently"), never an introducer
  and not a propagation either: the cause is upstream (a code path or a value computed from earlier
  data). Trailing default arguments are not passed to the tracer, which is the same in both runs.
- **Random-number state.** A random operation (anything with a `generator` argument, plus `rand`,
  `randn`, `normal`, `bernoulli`, `dropout` and similar that use the default generator) records the
  state of the generator it is about to consume, read with `get_state()` before it runs: an
  explicit `torch.Generator`, or the default CPU generator. It is an input of the operation: if it
  differs between the runs the operation is `PROPAGATED_DIVERGENCE` ("the random-number generator
  state differs"), never an introducer, which is why a `torch.randn` seeded from OS entropy is not
  a model of a racing kernel. Only the CPU is supported; on any other device the state is recorded
  as unsupported and the operation is `UNRESOLVED_ALIGNMENT`, and the report says so. The list of
  random operations is a name list, so a random op missing from it is treated as deterministic.
- **Uninitialised and partially initialised memory.** Memory that `empty` allocated holds whatever
  the allocator left, which used to cause false divergences (audit M-12). The tracer keeps, per
  such storage, the byte ranges that traced writes have covered. A tensor is then one of: *nothing
  it shows was written* (`uninitialized`, equal on both sides by construction), *everything it
  shows was written* (fingerprinted normally), or *part of it was written* (`partially_initialized`,
  **not comparable**: an operation that reads it is unresolved, and the report says so). Only
  writes through a dense tensor (a contiguous tensor or a permutation of one) add coverage, so a
  buffer filled through strided slices (`t[:, :2].fill_(0)`) stays not comparable until a dense
  write covers it; any write whose position is unknown makes the rest of the buffer "partial". The
  tracker errs towards "not comparable", never towards "initialised". Writes that bypass the
  traced operations (NumPy views of the buffer) are not seen.
- **Fingerprint cache.** An input is usually an earlier output, so a fingerprint is reused while
  nothing has written to the tensor. "Written" is decided by the version counter *and* by the
  traced ops themselves: the op schema says which arguments an op writes into (`Tensor(a!)`,
  `out=`), and a few ops that write without saying so (batch norm's running statistics) are
  listed in `dispatch.py`. The version counter alone is not enough: `_foreach_*_`, fused
  optimizer ops and batch norm do not bump it under a dispatch mode, and the counter of an `out=`
  tensor only moves after the op returns. A tensor an op writes into counts as one of its
  outputs, so an op that returns nothing (`_foreach_add_`) still has an effect on record. The cache
  holds weak references only (a strong reference makes PyTorch add `detach` ops to the trace).
  Writes the tracer cannot see (NumPy views of a tensor, C extensions, undeclared writers other
  than the listed ones) can leave a stale fingerprint; `cache_fingerprints=False` recomputes every
  fingerprint at about twice the cost.

## 3. Causal analysis

`causal.analyze(log_a, log_b)` aligns the operations of the two replays and labels each one.

**Identity, not position.** Operations are grouped by `(phase, module, operation, module call)`.
When both runs executed the group the same number of times, the n-th call is paired with the n-th.
When the counts differ, a position pairing would shift every later call, so the calls are diffed
on their exact evidence (input and output hashes) and only calls inside a stretch that differs in
length stay unpaired ("missing in run A/B"). Paired operations must be compatible (same overload,
number of tensors, shapes and dtypes), otherwise they are unresolved ("the runs took different
paths here"). A non-matching pair whose inputs and outputs exactly equal those of a *different*
call in the other run, whose own partner does not match it, is unresolved too ("execution order
differs"): the tool does not pick between two ways of pairing them. For a shared module the
"call" is the forward call index; in the backward pass it is the backward *visit* index, which runs
in the opposite order.

| Label | Meaning |
|---|---|
| `MATCHING` | outputs equal (a difference in the inputs that was absorbed is noted) |
| `DIVERGENCE_INTRODUCER_CANDIDATE` | tensor inputs, arguments and random state equal, outputs differ |
| `PROPAGATED_DIVERGENCE` | a tensor input or the random-number state already differed |
| `INVOCATION_MISMATCH` | tensor inputs equal, non-tensor arguments differ: called differently |
| `UNRESOLVED_ALIGNMENT` | cannot be paired confidently, a tensor or argument could not be compared, inputs were not recorded, or the op reads memory that was never completely written |

**Outcome and confidence are separate.** `CausalAnalysis.outcome` is one of `IDENTICAL`,
`DIVERGENCE_FOUND` (a candidate introducer exists), `INCONCLUSIVE` (differences or missing
evidence but no operation can be named; this includes reading uninitialised memory and
invocation mismatches only) and `NOT_COMPARABLE` (no operation trace, or nothing could be aligned).
`confidence` (`high`, `medium`, `low`) belongs to a `DIVERGENCE_FOUND` finding only and is `null`
otherwise; it is never used to express an outcome.

**Result.** `CausalAnalysis` holds the outcome, the last matching operation, the first candidate
and any others, the propagated, invocation-mismatch and unresolved operations (lists capped at 25,
with totals), notes, and what evidence is missing.

**Confidence** is `high` when nothing is unresolved and the order of operations agrees; `medium`
when other operations are unresolved or the order differs; `low` when an unresolved operation
precedes the candidate, another call of the same operation in its group is unresolved (the pairing
may be shifted), a difference was already present before it (it may be a second source), or the
order differs and an operation exists in one run only. It is a statement about the alignment and
the evidence, not a probability. The classifier only replaces "the first operation whose output
differs" with the candidate at `high` or `medium` confidence.

**What it cannot say.** A candidate is evidence, not proof: its inputs matched *as far as the
tracer can see*. An operation that was not traced, or a tensor changed by a write the tracer cannot
see, is invisible. If every differing operation already had a differing input the outcome is
`INCONCLUSIVE` ("the difference entered from outside the traced operations", for example a
parameter or a constant tensor that differs), and the classifier falls back to the first operation
whose output differs and says so (`attribution: first_difference`).

## 4. Where the result is used

- `ReplayResult.causal` holds the analysis; `first_divergent_op` / `first_divergent_module` keep
  their earlier meaning (first output difference by position) for compatibility.
- `classify()` names the introducer candidate when there is one and records
  `attribution`, `attribution_confidence` and `attribution_note` on the `Classification`.
- The terminal output, `torch-diverge replay` output and the HTML report show the chain: last
  matching operation, first candidate with its input/output fingerprints, propagated operations,
  unresolved operations, notes and missing evidence.

## 5. Not covered yet

CUDA (nothing was run on a GPU), `torch.compile`, and distributed training. Data-dependent control
flow that changes the number of calls of an operation is handled by the evidence diff, but calls
with no exact counterpart stay unresolved and lower the confidence. When the inputs differ and the
outputs do not (a difference absorbed, for example by a ReLU), the call is `MATCHING` and the
analysis may report `IDENTICAL` with a note; the outcome describes outputs. Backward operations that
run after a module's backward hook and before the next one are attributed to the last module
visited. Random operations on a device other than the CPU are unresolved. A few
limits of the recorder are also listed in the README. See
[limitations in the README](../README.md#limitations).

## 7. Diagnosis and fix verification (P5)

A candidate fix is a **hypothesis** tested in its own processes. `Verification` (and the
`Hypothesis` record under `hypotheses`) answers separate questions instead of one flag:

| Field | Question |
|---|---|
| `cause_confirmed` | Did the experiment support the cause, beyond the rule that suggested it? (`confirmed`, `not_confirmed`, `unknown`) |
| `candidate_fix_applied` | Did the fix run in the training process? It is stamped by the startup hook; a child that could not load it is detected and refuses to verify |
| `replay_match` | Do two replays of the divergent step agree with the fix applied? (op-level causes) |
| `full_run_match` | Do two complete recordings with the fix agree on every recorded field at every step? |
| `fix_verified` (= `verified`) | Applied, and cause supported, and the step replays identically where that applies, and the full runs agree |

Order and cost: the cheap checks go first. A replay that still differs, or PyTorch raising "no
deterministic implementation", stops the test before the two full runs (the record says so). A
data or seeding fix is tested by the two full runs themselves: the field behind the cause must
match, and then every field must. The result of a failed or crashed run with the fix is recorded
(`full_run_result: raised`), not hidden.

Consequences that differ from earlier versions: a data or seeding fix that makes only the batch or
RNG field match is `not verified` (with the remaining differing field named); an ATOMIC_ACCUM case
where PyTorch refuses the op is `cause confirmed` but `not verified`. `Verification.verified` is
kept (it equals `fix_verified`), and older `diagnosis.json` files load with the new fields empty.

**Hypothesis Verification Lab.** `verify_hypotheses(run_a, command, {"name": Fix, ...})` tests
several candidate fixes independently, each in its own directory and processes, and returns one
`Hypothesis` per candidate (explanation, evidence, proposed change, whether it was applied, replay
result, full-run result, verified). Nothing is verified before its own complete-run comparison
exists, and one candidate failing does not affect the others. It is a Python function, not a CLI
command. Out of scope: a catalogue of generated hypotheses, repeated trials for probabilistic
races (a single pair of runs can match by chance), and verification on GPU.

## 6a. Recording and replay reliability (P4)

**The step context and the loss.** `with td.step(i, batch=b) as ctx:` yields a `StepContext`;
`ctx.record_loss(loss)` stores the loss of the step (a number or a one-element tensor; anything else
raises `ValueError`; the last call in a step wins; NaN and infinity are kept). Without it the
recorder falls back to the first scalar `.backward()` runs on, which patches `Tensor.backward` for the
duration of the step (`capture_loss="auto"`, the default, unchanged behaviour). With
`td.auto(..., capture_loss="explicit")` nothing is patched and only reported losses are recorded.
When nothing is recording, `record_loss` does nothing and never touches the loss.
The plain `with td.step(...):` form works as before.

**Cleanup.** Whatever happens inside a step (an exception, `KeyboardInterrupt`, `SystemExit`), the
`Tensor.backward` patch is restored, the step is not recorded, the dispatch mode ends, and the fine
recorder's module, optimizer and tensor hooks are removed. `td.close()` removes the coarse recorder's
optimizer hook and forgets the recorder; a second `td.auto()` does the same for the first. Opening a
step inside a step raises `RuntimeError` and leaves nothing behind.

**In-place activations.** Full module backward hooks wrap a module's output in a view, so a later
in-place op such as `ReLU(inplace=True)` raises. For models that contain in-place modules the fine
recorder (`backward_hooks="auto"`) hooks the outputs of each module instead and attributes
backward operations from there. A tensor is identified by its autograd node, not by the Python
object: an in-place module returns the tensor its input module already returned but with a new
node, so it gets its own hook, while a parent that returns its child's output (same node) does not;
the innermost module that produced a node owns it. One call of a module is one backward visit
however many of its outputs receive a gradient. The price is stated in the replay result and the
report: module-level *backward* entries are not recorded for such models. `backward_hooks="module"`
forces the old mode (it fails on in-place modules), `"tensor"` forces the new one, and the
`TORCH_DIVERGE_BACKWARD_HOOKS` environment variable sets it for a replay.

In-place operations written inside `forward()` (`x += y`, `F.relu(x, inplace=True)`) cannot be
found in advance. A replay that fails on one (the module-backward-hook error) is repeated once
with tensor hooks automatically and says so in its notes; recording is unaffected.

**A refusal keeps the comparison.** When `replay` cannot run because the configuration is
unsupported, `torch-diverge run` still writes the report with the comparison result and a note
saying why the step could not be traced (exit 1: the runs diverge). Recording such a model also
emits a warning at `td.auto` time.

**Capabilities.** At record time `capabilities.check_capabilities` stores in `meta.json` what the
configuration supports: operation tracing, in-place activations, a `torch.compile`d model, a
DataParallel/DistributedDataParallel/FSDP wrapper, the device (CPU supported, CUDA *untested*),
and meta/sparse/quantized parameters. `replay` reads them before starting any process: an
`unsupported` one refuses with the reason; `limited` and `untested` ones are carried into the result
(`capability_notes`) and printed. Runs recorded before this existed are not blocked.
Detection is conservative: `torch.jit.script`/`trace` models (also as a submodule), a compiled
`forward` method, and real wrapper classes under any subclass name (DataParallel, DDP, FSDP1/2)
are `unsupported`; a class whose name suggests a wrapper that torch-diverge has never seen
(`...Wrapper`, `...Engine`, `...Parallel`, `...Sharded`, `...Offload`) is `untested`, not
`supported`. Detection is by class and attribute, so a wrapper with an unrelated name and no
tell-tale attribute is still treated as a plain module.

**What a restored state proves.** Before it runs the step, a replay compares the model state it
reached with the state the recording had after the previous step. The result says exactly what
that covers (`restoration_notes`): *model parameters and buffers matched*; optimizer state,
random-number state and registered state are restored from the checkpoint but not compared. When
there is no recorded previous state, or it could not be fingerprinted, the result says the
restoration **could not be verified** rather than implying it was. A mismatch adds no reassurance
and sets `pre_step_state`. Changes recorded as made outside `td.step` between the checkpoint and the
replayed step are listed.

**Outside-step mutation paths, and what is and is not seen.**

| Path | Seen? |
|---|---|
| In-place or optimizer updates of parameters and buffers through PyTorch (version counter) | yes |
| A forward pass outside `td.step` that updates BatchNorm statistics | yes |
| `param.data.mul_()`, `param.data = ...`, writes through a NumPy view | no |
| Optimizer state, learning rate, scheduler, GradScaler, RNG, data order changed outside the step | no (RNG and registered state are compared per step by the recorder, but not attributed to "outside") |
| Anything before step 0 | no |

**Replay output.** The step log and the replay result are written to a temporary file, flushed,
fsynced and renamed into place, so a reader or the `os._exit(0)` that follows never sees a partial
file.

**State changed outside `td.step`.** A replay restores a checkpoint taken inside the step, so it
cannot reproduce what happened between steps. The recorder compares the version counters of the
parameters and buffers at the end of one step with those at the start of the next; steps that
began after a change are listed in `meta.json["outside_step_changes"]`, and `compare` warns that
operations outside `td.step` are not traced, so a divergence caused there cannot be localised by
replay. The most common cause is `optimizer.step()` called after the `with td.step` block, which
flags every step. (A replay of the flagged step itself is not unfaithful: its checkpoint is taken
at the start of the step and already contains the change.) Only parameters and buffers are
checked: optimizer state, learning rates, RNG and data changes outside the step, `.data` and NumPy
writes, and anything before step 0 are not. A step that raised and was caught by the loop is not
reported as an outside change.

**Replay processes.** A replay ends with `os._exit(0)` right after it has written the step's log
(stdout and stderr flushed first), so the script's own `finally` blocks, `atexit` handlers and final
checkpoint saves cannot run and overwrite files from the original run (audit M-11). Failures are
reported in terms of what to do: a timeout (`--timeout`), a command that cannot start, a script that
never reached the step (how to call `td.auto` and `td.step`), an in-place/backward-hook conflict,
out of memory, and an import error each get a sentence, with the original error text kept below it.

## 6. Measured tracing cost (CPU, this repository's `bench_trace` harness)

One training step (forward, backward, SGD with momentum) traced by `FineRecorder`, medians of 15
repeats, three interleaved rounds, torch 2.15.0+cpu on a Windows laptop; absolute times depend on
the machine and the figures below are ratios of medians. The last two rounds were re-run after the
non-tensor argument capture and the partial-initialisation tracker were added; the spread between
rounds (10-30%) is larger than the cost of those additions.

| Model | Untraced step | Before P3 (outputs only) | P3, default (cache on) | P3, cache off |
|---|---|---|---|---|
| MLP, 90 ops | 2.2-3.8 ms | 108-127 ms | 125-184 ms (about 1.0-1.5x; one slow round) | 218-270 ms (about 2x) |
| Small CNN, 95 ops | 5.3-7.5 ms | 166-206 ms | 143-154 ms (about 0.8x: within noise of 1x) | 290-367 ms (about 1.8x) |

Tracing is only ever on for the replayed step, twice. These are CPU numbers; no GPU measurement
exists.
