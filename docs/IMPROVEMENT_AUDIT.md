# torch-diverge: Phase 0 technical audit

Date: 2026-11-10. Repository state audited: commit `23802d5` on `main` (8 commits). No source
code was modified in this phase. New files in this phase are all under `docs/`.

Related documents: `docs/CLAUDE_CODE_CAPABILITY_INVENTORY.md`, `docs/EXISTING_TOOLS_AND_DIFFERENTIATION.md`.

## 0. Summary

The project works end to end on the cases it was built for, and the architecture is sound enough to
evolve rather than rewrite. The audit nevertheless found real defects, several of which make
previously reported results look stronger than the evidence supports.

The most important findings:

1. **"Fix verified" is overstated** (C-02). For the data and seeding causes the tool only checks that
   one hash field matches. I re-ran the shuffle case: after the "verified" fix the batches match but
   RNG, parameters and gradients still differ at every step. For ATOMIC_ACCUM, PyTorch raising its
   "no deterministic implementation" error is counted as a verified fix.
2. **Checkpoints are unpickled with `weights_only=False`** (C-01), and `replay` re-executes whatever
   command is stored in a run directory's `meta.json` (H-01). A run directory received from someone
   else is effectively code.
3. **Empty or non-overlapping runs are reported as identical** with exit code 0 (C-03), and the pytest
   plugin passes when run B records fewer steps or crashes early.
4. **Sparse tensors crash recording** (H-02) and **in-place activations such as `ReLU(inplace=True)`
   crash replay** (H-03), which includes every torchvision ResNet.
5. **PyTorch 2.15 already ships `DebugMode`**, with per-op tensor hashes and `check_hash_mismatches`
   to compare two runs (confirmed by me on the installed torch). The operation-level comparison is
   therefore not original. The project's value is the training-level workflow around it.
6. **The headline "10/10" fixture result is largely circular**: the classifier and the fixtures were
   written by the same developer, and 5 of the 10 fixtures simulate GPU behaviour on CPU.
7. **Performance, measured independently** (section 11): coarse recording costs about 1.7x to 4x step
   time depending on model size and checkpoint interval, mostly `torch.save` and the five hashes. Fine
   tracing is about 33-45x slower than a plain step, 98% of it in `fingerprint()`. Over 85% of replay
   time is Python and `import torch` start-up. No GPU figure exists.

What is verified as accurate: the previously reported counts (10/10, 7/7, 2.75x vs 5.62x, 142 CPU
tests collected plus 3 GPU) match the stored measurement files. The weakness is what those numbers
mean, not how they were computed. See section 2.

## 1. Method and evidence levels

Six read-only roles were planned: PyTorch Systems Engineer, Architecture Reviewer, Testing/QA
Engineer, Security Reviewer, Research/Documentation Engineer, Performance Engineer. All six reports
were received; the Performance Engineer ran last, on an idle machine (section 11).
Subagents returned text only and edited nothing. Their reports are treated as claims. I reconciled
them and re-ran the most important ones myself.

Evidence tags used below:

| Tag | Meaning |
|---|---|
| **[ME]** | I reproduced it myself during this phase |
| **[AGENT-RUN]** | A reviewer reported running it; I did not reproduce it |
| **[READ]** | Established by reading the code |
| **[GPU-UNVERIFIED]** | Concerns CUDA behaviour; this machine has no GPU |
| **[UNVERIFIED]** | Could not be confirmed (said so explicitly) |

**Reliability note on the reports.** The architecture reviewer's `file:line` references were wrong
(it cited `pytest_plugin.py:853` for a 104-line file). Every line number in this document was
re-checked against the files with `grep -n`. One PyTorch-reviewer claim (uninitialised `aten::empty`
output causing false divergence, see M-12) could not be reproduced by me and is marked UNVERIFIED.

## 2. Baseline: reported figures versus the files

| Reported figure | Check | Result |
|---|---|---|
| ~2,100 lines of package source | `cat src/**/*.py \| wc -l` | 2,141 lines total, 1,758 non-blank. Consistent |
| 142 passing CPU tests, 3 GPU | `pytest --collect-only` | 142 CPU + 3 GPU collected. Passing status: see 2.1 |
| 10/10 detection, 10/10 cause, 7/7 localisation, 10/10 fix check | Recomputed from `benchmarks/fixture_metrics.json` | Matches |
| 5 of 10 fixtures simulated | Same file | 5 simulated: cudnn, atomic, atomic_raises, cublas, unknown (an earlier summary said four; five is correct) |
| Only 2 of 10 fixtures inject a non-zero step | Same file | noise_step_2, noise_step_4. The other 8 diverge at step 0, so step detection is barely tested |
| Overhead 5.6x to 2.8x (every step), 4.4x to 2.2x (every 10) | `benchmarks/overhead.json` | 5.62x to 2.75x and 4.37x to 2.15x, ranges 2.60-3.29 and 1.66-2.53 |
| Two real-GPU diagnoses verified | `tests/gpu/results/*/diagnosis.json` | ATOMIC_ACCUM (agg, `aten::index_add_`) and CUDNN_ALGO (conv1, `aten::convolution_backward`); GPU model not recorded |

### 2.1 Baseline test run

Run on 2026-11-10, commit `23802d5`, Windows 11, Python 3.12.10, torch 2.15.0+cpu, no GPU:

| Check | Result |
|---|---|
| `pytest -q -m "not gpu" -p no:cacheprovider` | **142 passed, 3 deselected, in 1004.71 s (16 min 44 s)** |
| `python -m ruff check .` | All checks passed |
| `python -m mypy src` | Success: no issues found in 20 source files |
| GPU tests | **Not run here** (no CUDA on this machine). They were last run on Colab, results in `tests/gpu/results/` |

Earlier, with the library versions GitHub's Python 3.10 resolves (torch 2.14.1, NumPy 2.2.6), the same
suite also passed (142 passed, about 24 minutes), and GitHub Actions run #3 on this commit was green
(5 min 36 s on Linux). Those are recorded in the project history, not re-run in this phase.

### 2.2 Earlier statements that this audit shows to be overstated

These are in the README, `benchmarks/results.md` or the project review document, not in code. They
should be corrected when the related phase lands (documentation phase P11 at the latest):

- "Fix verified" for DATA_WORKERS, DATA_SHUFFLE and SEEDING (C-02).
- The cause table in the README states detection rules as if they were reliable (H-08).
- The 10/10 metric without saying that the fixtures are circular (section 6, T-01).
- The review document lists `llm-rewind` as an existing tool, copied from SPEC.md. Nothing by that
  name could be found (see the tools document).

## 3. Current architecture

```
CLI run / pytest marker
   | record_run() x2: subprocess(script) with TORCH_DIVERGE_OUT / _CKPT_EVERY / _MAX_STEPS  (verify.py:64)
   v
script: td.auto(model, opt) -> CoarseRecorder;  with td.step(i, batch=b): ...        (__init__.py:40,65)
   |  per step: RNG capture; checkpoint(model, optimizer, rng, batch) BEFORE the step;
   |  step record (hashes) AFTER it                                                   (recorder/coarse.py)
   v
runs/A, runs/B   (RunStore: env.json, meta.json{command, ckpt_every, dataloaders}, steps.jsonl, ckpt/*.pt)
   v
compare_runs (compare.py:63): first step where batch/rng/param/grad hash differ.
   triage: any env_diff -> ENV; batch -> DATA; rng -> SEEDING; else needs replay
   v
replay_step (replay.py): re-runs the script twice with TORCH_DIVERGE_REPLAY_* env vars.
   ReplayRecorder restores the latest checkpoint <= step, runs to the target step under
   FineRecorder (module hooks + TorchDispatchMode op log), writes a log, sys.exit(0).
   find_divergence compares the two logs by position.
   v
classify (classify.py:133): rules + op-name substring hints + a deterministic-mode probe
   v
verify_fix (verify.py:104): data/seeding -> rerun both runs with the fix, compare ONE field;
   op causes -> replay twice with the fix.  Result: Verification(verified: bool | None)
   v
Diagnosis -> diagnosis.json + report.html (Jinja2) + terminal
```

**Global state.** `td._recorder` (module global; the pytest plugin resets it directly,
`pytest_plugin.py:47,54`); `coarse._LOADERS` (module list, never cleared, `coarse.py:28`);
`DataLoader.__init__` is wrapped twice, once by the probe (`coarse.py:31`) and once by the fix
(`fixes.py:80-98`, not idempotent); `torch.Tensor.backward` is replaced for the length of each step
(`coarse.py:132,136`).

**Environment-variable protocol.** Record: `TORCH_DIVERGE_OUT`, `_CKPT_EVERY`, `_MAX_STEPS`.
Replay: `_REPLAY_RUN`, `_REPLAY_STEP`, `_REPLAY_LOG`, `_REPLAY_STACK_SEQ`. Fix: `TORCH_DIVERGE_FIX`
(JSON) and a `PYTHONPATH` prefixed with `src/torch_diverge/_site` (`fixes.py:57-62`).

**On-disk formats** (none has a schema version): `steps.jsonl` (StepRecord), `env.json` (EnvInfo),
`meta.json` (free-form dict), `ckpt_<step>.pt` (pickle: step, model, optimizer, rng, batch),
`replay/step_N[.probe|.fixed|_stack|_runK].json`, `diagnosis.json`.

## 4. What is already correct (preserve)

- Private PyTorch API is confined to `recorder/dispatch.py` with an `available()` fallback.
- The empirical probe (replay under deterministic mode) is a better basis than name lists.
- Fingerprints are bitwise and verified equal for transposed vs contiguous tensors, views with
  storage offsets, stride-0 expands and channels-last [AGENT-RUN]; NaN payloads, +0.0 vs -0.0 and
  bf16-vs-fp16 identical bytes all hash differently [AGENT-RUN]. bf16, fp16, bool, complex64 and fp8
  do not crash [AGENT-RUN].
- Chunked parallel hashing equals serial hashing for a fixed chunk size; the thread pool is
  pid-guarded [AGENT-RUN]. (Changing `_CHUNK` changes the hash, see L-01.)
- Checkpoints are written before the step, with a batch-hash guard on restore.
- Fine-recorder logs of a deterministic model are identical across runs; shared and repeated modules,
  branching models and modules with no grad-requiring input work; hooks are removed in `finally`
  [AGENT-RUN].
- Fixes are generated locally and validated with pydantic; `report` never executes anything from
  `diagnosis.json` [READ].
- `_prepare_run_dir` refuses to delete a non-empty directory with no torch-diverge markers (hardening
  needed, M-06).
- HTML report: Jinja2 autoescape is on for every expression, there is no `|safe`, no script, no
  external resource [READ]. Subprocess calls use list argv without a shell; no `eval`/`exec`
  [READ].
- Pydantic models ignore unknown fields, so purely additive fields stay loadable by older readers.
- GradScaler unscales before `optimizer.step`, so the recorded gradient hash sees unscaled gradients
  [AGENT-RUN].

## 5. Defects and weaknesses

Severity reflects impact on the correctness of results, safety of the user's machine/data, or
credibility of claims. Fix phase refers to the roadmap in section 9.

### Critical

| ID | Finding | Evidence | Where | Fix phase |
|---|---|---|---|---|
| **C-01** | Checkpoints are loaded with `weights_only=False`, so unpickling can run arbitrary code. No trust check anywhere. Reached from `replay` and `verify` inside the user's training process. PyTorch's own docs say never to load untrusted data and flipped the default to `True` in 2.6 | [READ] + docs | `store.py:96`; `replay.py:130` | P2 |
| **C-02** | **Verification conflates different claims.** (a) Data/seeding fixes verify one hash field only. After the DATA_SHUFFLE fix the batches match but rng, param and grad hashes still differ at steps 0, 1, 2 **[ME]**. (b) ATOMIC_ACCUM counts PyTorch's "no deterministic implementation" error as `verified=True` (the suggested fix would make training raise). (c) Op-level fixes are verified by a two-process replay of one step, not a full run. (d) Both probe replays are of run A; run B is never replayed. (e) A single trial of a probabilistic race can match by chance | (a) [ME]; (b)-(e) [READ] | `verify.py:33-38,118-160`; `classify.py:179` | P5 (interim wording fix in P0.5) |
| **C-03** | **Empty or non-overlapping runs are "identical", exit 0.** B with no steps gives `diverged=False, steps_compared=0, length_mismatch=(3, 0)` **[ME]**. The pytest plugin only checks that run A recorded steps, so it passes when B is shorter or crashed | [ME] + [READ] | `compare.py:63-74`; `pytest_plugin.py:95-101` | P0.5 |

### High

| ID | Finding | Evidence | Where | Fix phase |
|---|---|---|---|---|
| **H-01** | `replay` runs the command stored in `meta.json` without showing or confirming it. A received run directory can execute arbitrary commands (argv[0] attacker-controlled; cwd is the caller's) | [READ] | `cli.py:169-174`; `replay.py:183` | P2 / P0.5 |
| **H-02** | Sparse tensors crash recording: `hash_nested(sparse_coo)` raises "unsupported memory format option Contiguous"; `fingerprint()` raises `NotImplementedError` on sparse COO and `RuntimeError` on quantized **[ME]**. `Embedding(sparse=True)` with `SparseAdam` crashed `optimizer.step()` through the recorder hook [AGENT-RUN]. Op logging has no error containment, so one failure aborts the whole replay subprocess. (`hash_nested` does handle quantized tensors, `fingerprint` does not **[ME]**.) | [ME]/[AGENT-RUN] | `fingerprint.py:45,126-146`; `coarse.py:100,147-149`; `fine.py:114` | P1 |
| **H-03** | Full backward hooks fail on in-place ops: `Sequential(Linear, ReLU(inplace=True), Linear)` raises "Output 0 of BackwardHookFunction is a view and is being modified inplace" under `FineRecorder` **[ME]**. Torchvision ResNets use in-place ReLU. The limitation is only in a docstring; the user gets a replay failure, not a fallback | [ME] | `recorder/fine.py:147-148` | P4 |
| **H-04** | `optimizer_state_hash` and `loss` are recorded but never compared. Runs differing only in those give `first_divergence = None` **[ME]**. An LR-scheduler or scaler divergence appears one step later as a parameter difference, replays from run A, may not reproduce, and ends as "did not reproduce" | [ME] | `compare.py:15` | P2 |
| **H-05** | `hash_nested` falls back to `repr()` for unknown objects. A dataclass batch holding a 5,000-element tensor with one changed element hashes **equal** (`repr` truncates); two identical objects without `__repr__` hash **different** (address in repr) **[ME]**. Misses real DATA divergences and invents false ones; any `set` of strings varies with `PYTHONHASHSEED` [READ] | [ME] | `fingerprint.py:146` | P1 |
| **H-06** | The training batch is saved inside every checkpoint (default every step). Replay only needs its hash, which already exists as `batch_hash`. A run directory shared for debugging ships the training data and widens the pickle surface | [READ] | `coarse.py:118`; `replay.py:131` | P2 |
| **H-07** | `diagnosis.json` / `report.html` contain the absolute interpreter and script paths, **all script arguments** (may carry API keys or dataset paths), full stack file paths and up to 2,000 characters of raw child stderr. The local demo report really contains `C:\Users\<name>\...` (untracked, not in git) | [READ] + file seen | `verify.py:47,177`; `replay.py:189`; `fine.py:45-51` | P9 / P7 |
| **H-08** | Classification rules overreach. CUDNN_ALGO fires on any conv-like op when `benchmark=True`, regardless of `cudnn.deterministic` and without evidence; conv non-determinism with `benchmark=False` falls to UNKNOWN_OP (and a test locks that in). The CUBLAS rule describes a state in which, on CUDA >= 10.2, PyTorch raises instead of diverging silently [GPU-UNVERIFIED]. ATOMIC hints are substrings: `"conv"` also matches `_convert_weight_to_int4pack` **[AGENT-RUN]**, and the lists miss cumsum, index_copy, put_, bincount, histc, upsample/pool backward, scatter_, ctc_loss, einsum, `_scaled_mm`, SDPA ops. **Any** `env_diff`, including patch-level `python`, `numpy` or `os` strings, makes the result ENV and hides a real data bug | [READ] + [AGENT-RUN] (hint lists) | `classify.py:25-30,161,165`; `compare.py:81` | P5 |
| **H-09** | The environment is captured once, at `td.auto()` time, before the script usually sets `cudnn.benchmark` or deterministic mode. Classifier rules read those stale values (false negatives for CUDNN_ALGO); `diff_env` can miss real differences | [READ] | `coarse.py:87`; `env.py:27-41` | P5 |
| **H-10** | The probe and the deterministic fix set only `deterministic_algorithms`. On CUDA >= 10.2 that makes any cuBLAS matmul raise a message that the `_NONDETERMINISTIC` regex does not match, so the whole diagnosis would abort with a generic `ReplayError` for almost any model with a matmul | [GPU-UNVERIFIED] | `verify.py:38`; `fixes.py:44-55`; `replay.py:35,187` | P5 |
| **H-11** | Loss capture patches `Tensor.backward` globally and takes the first scalar. With GradScaler it records the scaled loss (151.28 for a loss of about 0.148); `torch.autograd.backward(loss)` records `None`; process-global, not thread-safe; `float(t.detach())` forces a GPU sync | [AGENT-RUN] | `coarse.py:122-136` | P4 |
| **H-12** | `compare` (and `run`) on a run without `env.json` (the script never called `td.auto`) raises `FileNotFoundError`, a traceback with exit 1, the same code as "diverged" **[ME]**. `compare` also creates the directory first (`RunStore.__init__` calls `mkdir`) | [ME] | `compare.py:63ff`; `cli.py:66`; `store.py:46` | P0.5 |

### Medium

| ID | Finding | Evidence | Where |
|---|---|---|---|
| M-01 | `fingerprint().hash` mixes in dtype but **not shape**: `fingerprint(x).hash == fingerprint(x.reshape(4,3)).hash` is `True` **[ME]**; `hash_nested` does include shape. The docstring "equality of two tensors is equality of `hash`" is wrong. `find_divergence` compares hashes only | [ME] | `fingerprint.py:37-45`; `replay.py:75` |
| M-02 | `sitecustomize` shadows any existing one (conda, Colab, coverage). Its failures print to stderr, which `record_run` discards on success, so if the child cannot import `torch_diverge` the fix is silently not applied and verification can still say "verified" if the runs match by chance | [READ] | `_site/sitecustomize.py:14`; `fixes.py:57-62`; `verify.py:82-86` |
| M-03 | Child processes inherit `TORCH_DIVERGE_OUT`, `_FIX`, `_REPLAY_*` and the modified `PYTHONPATH`; any Python grandchild (DataLoader worker re-import, subprocess) re-runs sitecustomize and, if it calls `td.auto()`, records into the same run directory | [READ] | `verify.py:74-80`; `replay.py:175-181` |
| M-04 | No timeouts anywhere in the CLI path; a hung script hangs the tool. `capture_output=True` buffers all output in memory; `text=True` uses the locale encoding with strict errors (UnicodeDecodeError on Windows cp1252) | [READ] | `verify.py:70,82-83`; `replay.py:183`; `cli.py` |
| M-05 | `td.auto` takes one model and one optimizer. A second model/optimizer (GAN), scheduler, GradScaler, EMA, non-parameter tensor state and `.grad` carried across accumulation steps are neither recorded nor restored. Replay runs earlier steps "for real", so such state can differ between the two replays and be blamed on the target step | [READ] + checkpoint keys confirmed | `coarse.py:111-119`; `replay.py:129-134` |
| M-06 | `_prepare_run_dir` deletes any directory that merely contains a file named `env.json` or `steps.jsonl`. A symlink makes `rmtree` raise an uncaught `OSError`; junction behaviour on Python 3.10/3.11 is [UNVERIFIED] | [READ] | `cli.py:73-79,113` |
| M-07 | `RunStore.__init__` creates directories, so `report` on a received `diagnosis.json` creates `<run_a>/ckpt` anywhere writable | [READ] | `store.py:46`; `report/html.py` |
| M-08 | Only the first `optimizer.step()` per `td.step` is hashed, on one optimizer; the pre-hook is never removed (two recorders gave 2 hooks) | [AGENT-RUN] | `coarse.py:93-100` |
| M-09 | The recorder initialises CUDA: `get_device_name(0)` in `capture_env()` and `get_rng_state_all()` every step (all visible GPUs) | [GPU-UNVERIFIED] | `env.py:33`; `coarse.py:58` |
| M-10 | When `ckpt_every > 1`, steps from the restore step to the target run unlogged, so non-determinism there is blamed on the target step's first op | [READ] | `replay.py:156-160` |
| M-11 | `sys.exit(0)` inside the step context lets the user's `finally`/`atexit`/`except BaseException` run or swallow it (final checkpoint saves, logger flushes can overwrite files during a replay) | [READ] | `replay.py:153` |
| M-12 | `aten::empty*` outputs are fingerprinted, so uninitialised memory could produce a false "first divergent op". The PyTorch reviewer reported different hashes; **I could not reproduce it** with an allocator-dirtying test. Allocator-dependent; keep as a hypothesis to test in P1/P3 | [UNVERIFIED] | `recorder/dispatch.py`; `fine.py:114` |
| M-13 | Operation alignment is by list position; after the first structural difference it can report a spurious divergence. `FineEntry` stores outputs only (no input fingerprints), so an introducer cannot be told from a propagated difference. Backward ops are attributed to the module whose backward pre-hook fired last, which is approximate for branching models; `named_modules()` keeps one name per shared module | [READ] | `replay.py:75`; `fine.py:75,122` |
| M-14 | Step ids key records and checkpoints. Epoch-local counters (0..N per epoch) silently overwrite records and checkpoints; duplicate step ids are not detected | [READ] (QA) | `compare.py:33`; `store.py` |
| M-15 | No on-disk format carries a schema or hash-algorithm version. A fingerprint change (P1) makes old `steps.jsonl` hashes incomparable with new ones with no way to detect it | [READ] | `store.py` |

### Low

L-01 Changing `_CHUNK` changes `hash_nested` output (format detail, undocumented). L-02 Complex tensors
containing NaN give `sum=nan` because the complex path skips the finite filter (`fingerprint.py:49-60`)
[AGENT-RUN]. L-03 Backward `call_index` runs in reverse relative to forward. L-04 `in_backward()` falls
back silently if `_current_graph_task_id` is missing (all backward ops labelled forward, no
`fallback_reason`). L-05 The `_NONDETERMINISTIC` regex is duplicated (`replay.py:35`,
`classify.py:73`). L-06 `DataLoader.__init__` wrappers lack `functools.wraps`; hard-coded argument
positions (12/10) will drift. L-07 `-0.0` vs `0.0` hash differently: correct for bitwise equality but
undocumented and untested. L-08 `SystemExit(0)` can be swallowed by `except BaseException` (untested).
L-09 `record_run`/`verify_fix` reuse `run_a/verify/{A,B}` without cleaning, so a second `diagnose()`
appends to old records. L-10 `env.json` records GPU name and OS string. L-11 CI has no `permissions:`
block and uses tag-pinned actions (`ci.yml`). L-12 README says "about 5-6x before"; the JSON says
5.6x and 4.4x.

## 6. Test and evidence quality

**T-01 Circular fixtures.** `cause_train.py` cudnn/atomic/cublas/unknown feed an OS-entropy operand
gated on exactly the switch the classifier reads (`cudnn.benchmark`, deterministic mode,
`CUBLAS_WORKSPACE_CONFIG`). `atomic_raises` hand-writes the error string the regex looks for.
`unknown` and the noise fixtures hit the catch-all. "Fix check as expected" counts a failed fix as
success for unknown/noise. The honest headline is the non-simulated 5/5, and even that is "the
pipeline works on bugs designed for it". Independent evidence would be: third-party training code,
fixtures written blind by someone else, many repeated real-GPU runs with hardware recorded, negative
controls and mutation testing of classifier rules.

**T-02 Real-GPU evidence is thin.** Two cases, one pair each, on an unrecorded Colab GPU. CUBLAS,
UNKNOWN_OP-on-GPU and ENV have none. The cuDNN test skips when nothing diverges, so CI would show
"skipped", not a failure.

**T-03 Weak or order-dependent tests.** `test_ran_exactly_twice` and `test_nothing_leaks` in
`test_pytest_plugin.py` rely on a module global written by the previous test (break under random order
or xdist); the cli tests share a module-scoped fixture; `test_run_rerun_replaces_old_runs` ignores
exit codes; `test_dtypes_and_empty`, `test_requires_grad_ok` and `test_hash_nested_numpy_and_special_dtypes`
only check "no exception" or self-equality; `test_classify` mirrors the if-chain; the backward and
optimizer phases are never classified in a test; HTML escaping is tested for `module` only;
`test_length_mismatch` locks in "not diverged" for unequal lengths.

**T-04 CI.** Ubuntu with Python 3.10 and 3.12 and unpinned latest torch. Missing: Windows/macOS,
Python 3.11, a minimum-torch job (the `TorchDispatchMode` private API is the main risk; `torch>=2.0`
is declared but only 2.14.1 and 2.15.0 were tested), a wheel install test (the editable install
masks packaging mistakes in `_site/` and the template), test timeouts, a GPU job, caching, coverage,
`permissions: contents: read`. The CPU suite takes 16 to 25 minutes because the end-to-end tests
launch many `import torch` subprocesses; a `slow` marker split would allow fast jobs without
removing any test.

## 7. Missing functionality (relative to the V2 requirements)

Not present today: layout-aware fingerprints (sparse/quantized) and a documented equality contract
(P1); scheduler, GradScaler, EMA, extra RNG, DataLoader generator, sampler and custom-state capture
with a safe format (P2); input fingerprints, stable operation signatures, conservative alignment,
introducer/propagated/unresolved states and an evidence chain (P3); `td.step(...) as context` with
`record_loss`, a capability check before deep replay and in-place handling (P4); separate evidence
fields and confidence levels (P5); a tracer interface and an optional DebugMode backend (P6); a
capsule format (P7); an experiment ledger for independent candidate fixes (P8); evidence-versus-
heuristic report sections (P9); held-out fixtures and real third-party evaluations (P10).

## 8. Security summary

The security reviewer's 13 items reduce to: untrusted pickle (C-01), command execution from data
(H-01), training data in checkpoints (H-06), sensitive data in shareable reports (H-07),
sitecustomize shadowing and silent failure (M-02), environment leakage to grandchildren (M-03),
weak deletion guard (M-06), no timeouts (M-04), write-on-read in `report` (M-07), global
monkeypatches (H-11, L-06), CI hardening (L-11). Already sound: autoescape everywhere, no `shell=True`,
fixes never loaded from data files, `markup=False` where untrusted text is printed.

Mitigations are opt-in or backward compatible: a trust flag for pickle loading with a safe default
format (P2); print and confirm the recorded command, or require `--yes`; a `.torch-diverge-run`
sentinel plus symlink/junction refusal; lazy directory creation; redaction by default with
`--include-paths`/`--include-command` opt-ins; scrubbing arguments that look like secrets.

## 9. Recommended roadmap

### 9.1 Order, and the one adjustment I recommend

The requested order is P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11. The audit supports it with **one
inserted step and three scheduling notes**:

- **Insert P0.5 "Foundations" before P1.** Three small, independent fixes (C-03, H-12, plus the
  interim honesty wording for C-02) and a frozen copy of current benchmark outputs. They are not
  features; they stop later benchmarks and reports from resting on false "identical" and "verified"
  results. It also holds the optional tooling (project skills, hooks) that needs your permission
  (section 9.3).
- **P1 must add a hash-version field** (an additive field on the stored records) and make `compare`
  refuse to mix versions, because P1 changes hash values (M-15). Regenerate stored benchmark outputs
  after P1.
- **P2 and P4 both change `CoarseRecorder`, `ReplayRecorder`, `StepRecord` and `__init__.py`.** Do them
  back to back, not in parallel.
- **P3 needs input fingerprints**, so the tracer interface (an additive seam) is introduced inside P3
  and reused by P6, not left to P6.
- P5's result model should land before P8 and P9, as in the requested order.

### 9.2 Per-phase plan

| Phase | Problem solved | Files modified | New files | Tests and acceptance |
|---|---|---|---|---|
| **P0.5** (optional, needs approval) | C-03, H-12, C-02 wording, frozen baseline | `compare.py`, `cli.py`, `store.py` (lazy mkdir), `pytest_plugin.py`, `verify.py` (detail text only), `README.md` wording | `benchmarks/baseline_v0/` (copy of current JSON) | Zero-overlap and length-mismatch tests; missing-`env.json` exits 2 with a message; pytest plugin fails when B is short; existing tests unchanged |
| **P1** Fingerprinting | H-02, H-05, M-01, L-01, L-02, L-07, M-12 (test) | `fingerprint.py`, `store.py` (+`hash_version`), `compare.py` (refuse mixed), `recorder/coarse.py` and `fine.py` (contain failures, never crash training) | `docs/fingerprint_semantics.md` | The P1 prompt's list: same tensor, one-bit, small float change, non-contiguous, transposed, NaN payload, +/-0, dtype-only differences, empty, sparse, quantized, chunk sizes and thread counts. Unsupported layouts raise a clear error or record an "unfingerprintable" marker; no silent densify; old tests pass |
| **P2** State and checkpoints | C-01, H-04, H-06, M-05, M-08, M-10 | `recorder/coarse.py`, `replay.py`, `store.py`, `__init__.py` (optional kwargs only), `compare.py` (compare optimizer state and loss) | `state.py` (registry), `checkpoint.py` (v2 format) | One restore test per registered component; safe loader (`weights_only=True`, JSON for RNG, no pickled batch); trusted-pickle path behind an explicit flag; open question: raising the minimum torch version (section 12) |
| **P3** Causal analysis | M-13 | `recorder/dispatch.py` (callback gets inputs), `recorder/fine.py`, `replay.py`, `classify.py` | `causal.py`, `recorder/tracer.py` | Six fixtures (introducer, propagation, reordering, repeated modules, branching, ambiguous alignment); a propagated op is never reported as the confirmed origin |
| **P4** Replay API | H-03, H-11, M-09, M-11 | `__init__.py` (StepContext), `recorder/coarse.py`, `replay.py`, `recorder/fine.py` | `capabilities.py` | Old `td.step` form still works; `record_loss` tested with GradScaler; in-place ReLU gives a fallback or a clear message; capability check before deep replay; hooks removed on exception |
| **P5** Diagnosis and verification | C-02, H-08, H-09, H-10, M-02 | `classify.py`, `verify.py`, `env.py`, `report/*`, `cli.py` | `results.py` | Separate `cause_confirmed`, `candidate_fix_applied`, `replay_match`, `full_run_match`, `fix_verified`; a deterministic-mode exception never counts as repair; fix-applied marker; keep `verified` as a derived field for old JSON readers |
| **P6** DebugMode backend | Overlap with PyTorch | `recorder/tracer.py` | `recorder/debugmode.py` | Feature detection, version gate, fallback to the dispatch backend; the "private API only in dispatch.py" rule extended to this file; overhead and output comparison of both backends |
| **P7** Capsule | Shareable evidence without data | `store.py`, `cli.py` (new subcommands only) | `capsule/` | Export, inspect, validate, integrity check, corruption detection; no raw data or weights by default |
| **P8** Hypothesis lab | Independent candidate tests | `fixes.py` (additive fields) | `lab/` | One candidate per subprocess; append-only ledger; nothing marked verified before a result exists |
| **P9** Reports | Evidence vs heuristic | `report/html.py`, `terminal.py`, template | none | Sections from the requirement list; all untrusted text escaped; redaction defaults |
| **P10** Validation | T-01, T-02, T-04 | `benchmarks/*`, `.github/workflows/ci.yml` | `tests/heldout/`, case-study folders | Held-out suite (Appendix A); repeated trials with medians and ranges; real examples subject to licences; environment recorded with every GPU result |
| **P11** Documentation | 2.2 corrections | README, SPEC, CLAUDE.md, docs/* | `CHANGELOG.md`, `docs/architecture.md`, `usage.md`, `limitations.md`, `benchmark_results.md` | Built wheel tested in a clean environment; no unsupported claims; no publishing |

### 9.3 Claude Code tooling (needs your permission, not done in Phase 0)

Proposed under P0.5, none created yet: project skills `project-audit`, `pytorch-api-research`,
`quality-gates`, `benchmark-evaluation`, `security-review`, `release-readiness` under `.claude/skills/`;
project hooks (ruff on edited files, protected-file guard, targeted-test reminder); a `slow` pytest
marker split so hooks and quick checks can run in seconds. Hooks change how every later edit and
command behaves, so they need your approval.

## 10. Existing behaviour that must remain unchanged

`td.auto(model, optimizer)` and `td.step(step, batch=None)` as a context manager; `td.__version__`
and the `td._recorder` global (the plugin and tests reset it); the `ENV_*` constants, `SITE_DIR`,
`SUGGESTED_FIX`, string-valued `Cause`, `Fix` fields, `RunStore` methods, `compare_runs`,
`replay_step`, `diagnose`, `record_run` signatures; CLI commands `run|compare|replay|report` with
their options and exit codes (0 identical, 1 diverged, 2 error); the `reproducible(steps, ckpt_every)`
marker and `gpu` marker; JSON fields consumed by `benchmarks/*.py` and the committed GPU results
(`classification.{cause,op,module,fix,probe}`, `verification.{verified,method,detail}`,
`replay.first_divergent_op.*`, `compare.*`); `StepRecord` and fingerprint field names. All current
passing tests stay unchanged.

## 11. Performance

Measured by the Performance Engineer on 2026-11-10 on an idle but not quiet machine: Windows 11, 8
logical CPUs (torch used 4 threads), torch 2.15.0+cpu, Python 3.12, **no GPU**, `psutil` not
installed. Every figure is a median with its range over at least 5 interleaved rounds after warm-up;
run-to-run noise was 5-15% (single steps up to 2x). The measurement scripts live in the scratchpad,
not in the repository. **No GPU number was measured.**

### 11.1 Coarse recorder (one MLP + Adam, batch 128)

Slowdown versus an uninstrumented step, by model size and checkpoint interval:

| Parameters | `ckpt_every=1` | `ckpt_every=5` | `ckpt_every=20` | Checkpoint file |
|---|---|---|---|---|
| 0.3M | 4.04x [3.77-4.44] | 2.39x [2.28-2.71] | 2.37x [2.35-2.62] | 4.0 MB |
| 1.3M | 2.95x [2.86-3.19] | 1.82x [1.77-1.88] | 1.78x [1.77-1.80] | 16.0 MB |
| 10M | 3.05x [2.86-3.94] | 1.83x [1.65-1.93] | 1.70x [1.55-1.89] | 121 MB |

This independent run agrees with the earlier benchmark (2.75x at 1.3M) within noise. Disk per step at
`ckpt_every=1` is about 12 times the parameter bytes (parameters plus Adam's two state tensors). With
rare checkpoints the floor is about 1.7-2.4x, which is the five hashes taken every step.

Where the time goes at 10M parameters (650 ms recorded step versus 224 ms uninstrumented):

| Component | ms | Share |
|---|---|---|
| `torch.save` of the checkpoint | 275.6 | 42% |
| Optimizer-state hash | 68.7 | 10.6% |
| Model-state hash | 35.7 | 5.5% |
| Gradient hash | 34.5 | 5.3% |
| RNG capture + hash, batch hash, `steps.jsonl` append | 1.95 / 2.1 / 1.5 | under 1% each |
| `Tensor.backward` wrapper | about 0.005 | negligible on CPU |

### 11.2 Hashing

`hash_nested` as shipped reaches about 1,325-1,431 MB/s on 16-128 MB tensors against about 355-360
MB/s with the parallel path disabled (about 4x). The 256 KiB chunk and 8 workers are close to optimal;
1 MiB chunks measured 5-25% better at 8 workers but inside the noise at 16 MB, and a chunk-size change
alters every hash value (a format break, see L-01). **Many small tensors are slow:** about 45 us of
fixed Python cost per tensor leaf, so 200 tensors of 4 KB run at only 90-100 MB/s. Real models have
hundreds to thousands of small tensors (biases, norms, Adam step counters); the synthetic MLPs
(3-6 tensors) hide this.

### 11.3 Fine tracing (replay only)

| | MLP 1.3M | Conv net (5,514 params, BN) |
|---|---|---|
| Plain step | 27.5 ms | 34.6 ms |
| Under `FineRecorder.record()` | 906 ms | 1,570 ms |
| Slowdown | about 33x | about 45x |
| Log entries (op + module) | 121 | 172 |
| With a hash-only fingerprint | 353 ms | 521 ms |
| Hooks + dispatch mode alone | 32 ms | 40 ms |

About 98% of the traced-step cost is `fingerprint()` (about 7 ms per op): float64 statistics are about
60-70% of it and the serial hash plus a `.tobytes()` copy about 20-30%. A hash-only fingerprint cuts the
traced step 2.6-3x (measured). The standalone parallel hash is 2.6-3.8x faster than the serial one,
so roughly 150-250 ms per traced step looks plausible, but that figure is an **estimate**, not a measured
end-to-end run. Dropping the statistics loses the magnitude fields the report uses, so the consumers in
`classify.py` and `compare.py` must be checked first.

### 11.4 Checkpoint serialisation

`torch.save` runs at about 0.5 GB/s and is 4-5x slower than `torch.load` (10M: 253.6 ms save, 58.3 ms
load). The time is serialisation, not disk (BytesIO is no faster). The batch adds under 0.5 MB and no
measurable time. Checkpointing is the largest single component at every model size (33-42%).

### 11.5 Replay launch

`import torch` takes about 5.0 s and `import torch_diverge` adds about 0.2 s; the first optimizer
construction adds a measured 3.0 s lazy import. One `replay_step` on the noisy fixture took 17.4 s
(`[17.30-17.66]`) against 8.6 s for the plain script, so **over 85% of replay time is interpreter and
import start-up, paid once per replay process**. The two replays currently run one after another.

### 11.6 Memory

For the 10M-parameter model, the Python-level peak (tracemalloc) was 0.66 MB for a recorded step against
0.003 MB for a plain step; hashing is zero-copy and the state dicts are views, so no extra tensors are held
between steps. **Process RSS was not measurably different and is reported as not measured** (no
`psutil`; the sampler could not resolve the difference).

### 11.7 GPU transfer and synchronisation inventory (read from code, UNVERIFIED)

Let N = tensors in `state_dict`, S = optimizer state tensors (about 2 per parameter for Adam), G =
gradient tensors, B = batch tensors, O = ops per step. Every hashed tensor is copied to the host with a
blocking `.to("cpu")` (`fingerprint.py:33-34`, `fingerprint.py:129`).

- Coarse recorder per step: B copies for the batch (`coarse.py:109`), G for gradients (`coarse.py:100`),
  N for model state (`coarse.py:147`), S for optimizer state (`coarse.py:149`); `get_rng_state_all()`
  (`coarse.py:58`); one hard sync from `float(t.detach())` in the backward wrapper (`coarse.py:128`).
- On checkpoint steps `torch.save` (`store.py:90`) copies the same CUDA tensors to the host again, so
  data crosses PCIe about twice: roughly 2 x (N + S + B + G) syncs on checkpoint steps.
- Fine tracing: one blocking copy per op output (`dispatch.py:58-59` -> `fine.py:97` ->
  `fingerprint.py:48`), plus the module-level entries. Per-op synchronisation serialises the whole
  step, so tracing a GPU step is expected to cost far more than the 33-45x seen on CPU. **Not measured.**
- Replay restore hashes the batch twice (`replay.py:123,131`) and calls `set_rng_state_all`
  (`coarse.py:67`).

### 11.8 New findings and ranked optimisation proposals

| ID | Finding | Severity |
|---|---|---|
| P-01 | Fine-trace cost is dominated by `fingerprint()` statistics (98%), not by hooks or dispatch | Medium |
| P-02 | About 45 us of Python overhead per tensor leaf in `hash_nested` hurts models with many small tensors | Medium |
| P-03 | Over 85% of replay time is process start-up, and both replays run sequentially | Medium |
| P-04 | `torch.save` every step is 33-42% of the recorded step | Medium |

| # | Proposal | Evidence | Risk | Validated on | Natural phase |
|---|---|---|---|---|---|
| 1 | Hash-only fingerprint in the traced pass; compute full statistics on demand for the divergent op | 2.6-3x measured on CPU | Low for exact detection; loses magnitude data unless a second pass is added | CPU | P1 / P3 |
| 2 | Use the parallel chunked hasher inside `fingerprint()` instead of the serial `_hash_bytes` | 2.6-3.8x standalone | Low to moderate: changes fingerprint hashes (needs the P1 hash version) | CPU | P1 |
| 3 | Trace at module granularity first, then descend only into the first divergent module | Module entries are far cheaper than op entries | Moderate: could miss an earlier divergent op if mishandled | CPU | P3 / P4 |
| 4 | Run the two replays concurrently | About 17 s to about 9 s (estimate, untested) | Low to moderate: contention may perturb non-deterministic kernels | CPU | P4 / P5 |
| 5 | Background, crash-safe checkpoint writing (snapshot, temp file, atomic rename, flush on exit) | Serialisation is 33-42% of the step | Moderate. The owner previously declined asynchronous writing, so this needs fresh approval | CPU for serialisation; GPU for overlap | P2 |
| 6 | Hash the host copy that `torch.save` already makes, so each tensor crosses PCIe once | About 2x less D2H traffic (UNVERIFIED) | Low to moderate | GPU | P2 |
| 7 | Batch D2H copies (pinned, non-blocking, one stream sync) | Removes N-1 syncs per hash (UNVERIFIED) | Low for correctness; needs extra device memory | GPU | P1 / P2 |
| 8 | Device-side checksum as a pre-filter only, always followed by an exact check on mismatch | Large expected GPU gain (UNVERIFIED) | High: not cryptographic, not comparable with CPU-recorded hashes | GPU | P10, optional |
| 9 | Hash caching keyed on `_version` and `data_ptr` | Helps only frozen layers and buffers | Moderate: `_version` can be bypassed, giving a silently wrong hash | CPU | Deferred |
| 10 | Batch tiny tensors into one buffer before hashing | Removes the 45 us per-leaf cost | Low if dtype and shape tokens stay; changes hashes | CPU | P1 |
| 11 | Raise `_CHUNK` to 1 MiB | 5-25% gain, inside the noise | Breaks all recorded hashes | CPU | Only with another hash-format change |
| 12 | Sampled hashing as an opt-in diagnostic | Estimates cost on very large models | Can miss divergences; never a substitute for exact verification | CPU | Optional |

### 11.9 Not measured

Any GPU timing; the recorder's RSS; a roughly 3 ms unattributed residual at 0.3M parameters; why
statistics run about 2.4x slower inside the dispatch mode than standalone; a full fine-trace step with the
parallel hash (the 150-250 ms figure is an estimate); the concurrent-replay speed-up; the physical core
count (4x parallel scaling suggests 4 physical cores, an inference).

## 12. Decisions needed from you

1. Approve the roadmap, including the inserted **P0.5** (or tell me to start straight at P1).
2. P2's safe checkpoint format wants `torch.load(weights_only=True)` with an allow-list, which is
   stable from torch 2.4/2.6 onwards, while the package declares `torch>=2.0`. Raise the minimum
   version, or keep a custom non-pickle format that works on older torch? (I recommend raising to a
   version we actually test, and adding a minimum-version CI job.)
3. Permission to create the project skills and hooks (section 9.3).
4. The `torch-diverge-project-review.docx` contains statements this audit corrects (section 2.2). Do
   you want a corrected copy now or at P11?
5. The Phase 1 prompt refers to "the approved audit". Please confirm approval, with any changes, before
   I start P1.

## Implementation log

### P0.5 Foundations (done 2026-11-10, uncommitted)

Approved scope only; the optional skills and hooks were **not** created (no permission given).

| Finding | What changed | Evidence |
|---|---|---|
| C-03 | `CompareResult` gains `status` (identical / diverged / incomparable / step_mismatch), `reason`, `steps_only_in_a`, `steps_only_in_b` (all additive; `status` is derived when absent, so old `diagnosis.json` files load). New `compare.exit_code()`: identical 0, diverged 1, step_mismatch 1, incomparable 2, unknown 2. `compare` and `run` use it; terminal, HTML and the pytest plugin handle the new statuses; the plugin now fails if either run recorded no steps or the step sets differ | 34 new fast tests and 5 new end-to-end tests (39 in total) |
| H-12 | `compare_runs` on a run with no recording raises `MissingRecordingError` (a `FileNotFoundError` subclass, so old `except FileNotFoundError` still works); the CLI prints a message mentioning `td.auto` and exits 2 | tests incl. "no traceback" and `run` on a script that never records |
| M-07 | `RunStore` no longer creates directories on construction; writers create them. `compare` on a mistyped path creates nothing | tests |
| C-02 (wording only) | `Verification.method`/`detail` now state what was checked (batch or RNG field only; one step, not a full run; the ATOMIC_ACCUM error confirms the op but does not show the fix works). **`verified` booleans are unchanged.** README, `benchmarks/render_results.py` and `tests/gpu/README.md` reworded to match | 3 monkeypatched unit tests |
| Baseline | `benchmarks/baseline_v0/` holds byte-identical copies of the measurement files as of `23802d5` (live JSON verified identical to them) | SHA-256 recorded in its README |

Behaviour changes to be aware of (all deliberate, all fix a false pass or a crash):
- `compare`/`run` now exit **1** (not 0) when the runs recorded different steps, and **2** when
  there is nothing to compare, instead of printing "identical" and exiting 0.
- `meta.json` was added to the markers that identify a directory as a torch-diverge run, so a second
  `run` after a script that never called `td.auto` is not refused (`cli.py`, `_RUN_MARKERS`).
- Error messages in `compare`, `run` and `replay` no longer print literal `[red]` tags.

Known limits left for later phases: duplicate step ids in one run are still collapsed by step number
(a run with steps `[0, 0, 1]` compares as identical to `[0, 1]`; finding M-14); `verified` semantics
(C-02) and everything else in sections 5-9 are untouched.

Independent review of the diff (read-only subagent): no blocking bugs; one cosmetic defect (the literal
`[red]` tags), one robustness point (`exit_code` on an unknown status) and several missing tests, all
addressed above.

### P1 Tensor fingerprinting correctness (done 2026-11-10, uncommitted)

Spec of the result: `docs/fingerprint_semantics.md`. Hash format was version 2 when P1 was committed and is version 3 after P1.1 (below).

| Finding | What changed | Evidence |
|---|---|---|
| H-02 | Sparse (COO coalesced; CSR, CSC, BSR, BSC through their components) and quantized tensors are fingerprinted without densifying (a 10^6 x 10^6 sparse tensor is hashed in milliseconds). Nested, meta, mkldnn and wrapper subclasses raise a clear `UnsupportedTensorError`. Recorders store an `unhashable:<kind>` marker instead of crashing the training run; `compare` warns that such fields cannot be compared | tests incl. `Embedding(sparse=True)` + `SparseAdam` training |
| H-05 | The `repr()` fallback is gone. Supported: None, bool, int (exact, unbounded), float (exact bits), complex, str, bytes, enums (with value), dtype, device, NumPy scalars and arrays, dicts, lists, tuples, sets, dataclasses. Anything else raises `UnsupportedValueError`. A change inside a large tensor held by a dataclass is now detected | tests |
| M-01 | `fingerprint().hash` is the same definition as `hash_nested()`; shape and layout are part of it | tests incl. an independent reference implementation of the format |
| L-01 | Leaf size is documented as part of the format; thread count and task grouping are tested to be scheduling only | tests (workers 1/2/8 x grouping 1/2/5; 300 random structures) |
| L-02 | Complex statistics ignore non-finite elements | test |
| L-07 | `-0.0` vs `0.0` and NaN payloads are documented and tested for float32/64/16/bf16 | tests |
| M-15 | Runs record `fingerprint_version`; `compare` marks runs of different versions `incomparable`; `replay` refuses an older run | tests |
| New (found by review) | Unnamed composite flags hashed equal; masked arrays, huge ints, unset dataclass fields, exotic dtypes (`int4`...), wrapper tensor subclasses and very deep nesting raised raw exceptions; `compare` reported a false DATA cause when only one run had an unhashable field; replay of a run with an unhashable batch raised the wrong exception type; the statistics needed about 4.7x the tensor size in memory | all fixed, each pinned by a test |

Not done in P1 (stays open): M-12 (does hashing uninitialised `torch.empty` memory cause a false
divergence? still unreproduced), GPU behaviour of any of this (no GPU), and the performance
proposals beyond the hashing path (P-01, P-03, P-04).

Independent checks of the diff (two read-only subagents): one adversarial tester (random structures
against the independent reference, threads, views, lazy conjugate/negation, sparse, quantized,
containers, mutation and global state) and one diff reviewer. Both findings lists were addressed
above or documented as limits in section 11 of the semantics document.

### P1.1 Fingerprint semantics hardening (done 2026-11-11, uncommitted; hash format v3)

Starting point verified first: HEAD `6bd9ba2`, P1 as two commits (`de6fc1b`, `6bd9ba2`), no co-author
trailer on any commit since `b5d1fe5`, working tree clean except the untracked
`torch-diverge-project-review.docx` (left alone). P0.5 re-checked: C-03, H-12, M-07 (lazy mkdir) and the C-02
wording are in and covered by 39 passing tests. **H-01 (replay runs the command stored in `meta.json`
without confirmation) was never part of P0.5 and is still open; it is scheduled for P2.**

| Open point from P1 | Decision | Format effect |
|---|---|---|
| Non-canonical bool bytes | A bool is a logical value: any non-zero byte hashes as True (tensors and NumPy arrays). Valid bools hash as before apart from the version tag | v3 |
| Wrong `is_coalesced=True` | Verified: a COO tensor that claims to be coalesced but is not is coalesced like any other; out-of-range indices are rejected | v3 |
| Sparse logical vs representation identity | Structure is identity (explicit zeros, index dtype, layout kind); invalid and redundant representations are normalised: duplicate COO entries summed, order within a compressed row sorted, malformed tensors rejected | v3 |
| Format compatibility | `HASH_VERSION` 2 to 3. v2 runs are `incomparable` with v3 runs and cannot be replayed (existing mechanism, now tested for v2/v3) | n/a |
| Test counts | See below | n/a |

Found by the independent reviewer and fixed: my first version of the compressed check rejected
unsorted rows, which `sparse @ sparse` produces, so real matmul outputs would have been marked
unhashable. Unsorted rows are now sorted instead (fuzzed against a sorted reference: 0 mismatches in
300 random products). Also fixed: NumPy bool arrays, and `coalesce()` raising on dtypes it does not
support (now `UnsupportedTensorError`).

Test-count reconciliation (collected items; a parametrised function counts once per case): P1 reported
"108 semantics + 23 integration + 22 original". Those were collected items: 55, 23 and 16 test
functions respectively. The unfiltered baseline before P1 was 315 collected (312 passed + 3 GPU
deselected, after P1); P1.1 adds the 47 items of `test_fingerprint_v3.py`.

Still open: GPU behaviour (not run, no GPU); PyTorch's `coalesce()` can rewrite a negative index in an
unflagged COO tensor before it can be range-checked (reading raw indices needs a private API);
M-12 unreproduced.

### P2 Complete state and checkpointing (done 2026-11-12, uncommitted; checkpoint format 2)

Spec of the result: `docs/state_and_checkpoints.md`.

| Finding | What changed | Evidence |
|---|---|---|
| C-01 | Checkpoints are read with `weights_only=True`; format 2 holds tensors and plain values only; what cannot be stored is dropped and reported; trusted pickle is a separate file read only with `--trust-checkpoints` | test with a pickle payload that would write a file: refused, nothing runs |
| H-06 | The batch is stored only when it is plain tensors/numbers, can be omitted (`save_batch=False`), and replay verifies against the stored batch fingerprint | tests |
| M-05 | Registry (`td.register_state`, `td.auto(scheduler=, scaler=, ema=, state=)`) for schedulers, GradScaler, EMA, samplers, NumPy and torch generators, custom get/set; DataLoader generators auto-registered; optional `.grad` checkpointing | one restore test per component; end-to-end replay of a script using scheduler, NumPy generator, EMA and a counter |
| H-04 | Optimizer-state fingerprint, registered-state fingerprint and loss are compared. A NaN/inf loss is now kept in `steps.jsonl` (it was written as `null`) | tests |
| M-10 | Replay checks the state before the target step against the recording and between the two replays (`pre_step_state`); diagnoses carry a note | end-to-end tests incl. a noisy step between checkpoint and target |
| M-08 | `CoarseRecorder.close()`; a second `td.auto()` closes the first recorder | tests |
| H-01 | `replay` no longer executes the command stored in `meta.json` (shown as information only); the user supplies `--script` or a command after `--`. A first version with a `--yes` prompt was replaced because a prompt is not a security boundary. Commands, environment, tags, steps and paths are validated; scripts inside the run directory are refused | `tests/unit/test_replay_security.py` |
| DataLoader wording | Loaders are described as generator/hook present or absent, seed behaviour not verified | tests |

Not done in P2: M-11 (`sys.exit` inside the step context; P4), multiple models/optimizers (GANs)
beyond registering them by hand, CUDA RNG restore (the code path exists but nothing ran on a GPU), and
the minimum PyTorch version question did not need an answer because format 2 needs no allow-list.

### P3 Causal divergence analysis (done 2026-11-12, uncommitted)

Design and limits: `docs/architecture.md`. New: `causal.py`; input, overload, module-call and source
capture in `recorder/fine.py` and `recorder/dispatch.py`; `ReplayResult.causal`; attribution fields
on `Classification`; evidence chain in the terminal, `replay` and HTML output.

| Finding | What changed | Evidence |
|---|---|---|
| M-13 | The first operation whose *output* differs is no longer reported as the origin when its inputs already differed. Operations are labelled matching / introducer candidate / propagated / unresolved, aligned by identity, with confidence and missing evidence | 45 synthetic, 23 traced-model, 5 end-to-end and 4 classifier tests |
| M-12 | `aten::empty*` and views of unwritten memory are recorded as `uninitialized`. Hashing them made two identical runs differ: the existing `test_identical_runs_give_identical_logs` failed once inputs were also hashed | tests |
| New | Ops that write without bumping the version counter (`_foreach_*_`, fused optimizers, batch-norm statistics, `out=`) were hidden by a version-keyed cache; found by an independent reviewer and fixed by tracking schema-declared writes | tests |

Independent reviews (three read-only agents: PyTorch semantics, QA, architecture) found, and this
phase fixed: a crash on an output-arity mismatch; quadratic time in the swap check; a false
"swapped calls" verdict on repeated identical calls; a false introducer after a dropped or inserted
call (alignment is now a diff on exact evidence within a group); zero-output ops reading as
identical; the classifier trusting low-confidence candidates; stale cache hits after writes the
version counter does not see; `out=` outputs recorded as the pre-op value; recursive-module and
second-backward call labelling; the private `_version` access outside `dispatch.py`.

Measured tracing cost: `docs/architecture.md` section 6 (CPU only). Not done: CUDA (nothing run on a
GPU), `torch.compile`, partially written `empty` buffers, writes through NumPy views, and
undeclared writers beyond batch norm.

#### P3 follow-ups: non-tensor arguments and partially initialised buffers

| Item | What changed | Evidence |
|---|---|---|
| Scalar and non-tensor arguments | `recorder/arguments.py` gives exact canonical text for supported values; the analysis compares them. Same tensors with a different `dim`, flag, scalar or dtype is `PROPAGATED_DIVERGENCE` (or unresolved when the shape changes), never an introducer. Unsupported objects are never compared by `repr` and make the call unresolved. Arguments are part of the evidence used to pair calls | `tests/unit/test_causal_arguments.py`: the `torch.sum(dim=...)` case, eight other operators, canonical-form tests, synthetic cases |
| Partially initialised `torch.empty` buffers | Per-storage tracking of written byte ranges (dense writes only); partly written tensors are `partially_initialized` and not comparable, untouched ones `uninitialized`, fully written ones fingerprinted. Conservative where a write's position is unknown | `tests/unit/test_partial_init.py`: fully uninitialised, fully written, partially written, views into partial buffers, a complete write after a partial one, strided and padded cases, address reuse |

#### P3 semantic hardening (second follow-up)

| Change | Detail |
|---|---|
| `INVOCATION_MISMATCH` | Matching tensor inputs with different non-tensor arguments is its own label and is neither an introducer nor propagation |
| Random-number state | CPU generator state (explicit or default) is read before every random op and compared as an input. Equal state and a differing output can still be an introducer; differing state is propagation. Other devices: unresolved, stated in the report. **Consequence:** an OS-seeded `torch.randn` no longer models a racing kernel, so the fixtures now use a custom operator (`tests/fixtures/noisy_op.py`) with a non-deterministic kernel |
| Outcomes | `IDENTICAL`, `DIVERGENCE_FOUND`, `INCONCLUSIVE`, `NOT_COMPARABLE`; `confidence` is only set for a finding (replaces `status` and `confidence: none`) |
| Undefined memory | An op that reads an uninitialised or partly written buffer is unresolved (not matching, not an introducer); overwrites (`copy_`, `fill_`, `zero_`, `out=`) and view-only ops are not reads |
| Tests | `tests/unit/test_causal_hardening.py` (26) plus updates to the P3 tests for the new outcomes and the new noise source |

Ledger of the independent reviews (three read-only agents) against the final code:

| Reviewer finding | Status |
|---|---|
| PT-1 foreach / fused / batch-norm writes leave stale cache hits | Fixed (schema-declared writes, listed undeclared writers); test |
| PT-2 `out=` ops record the pre-op value | Fixed; test |
| PT-3 metadata in-place ops on `empty` record garbage | Fixed; test |
| PT-4 writes that bypass the version counter | `.data`/dispatched writes fixed; NumPy views, `p.data = ...` assignment and C extensions remain **unseen** (documented) |
| PT-5 recursive modules get the wrong call index | Fixed; test |
| PT-6 `_bwd_module` stale across backward passes | Fixed per pass (backward task id); within one pass the last-visited module still owns ops until the next hook (documented) |
| PT-7 partially written `empty` buffers hash garbage | Fixed by the coverage tracker above |
| QA-1 crash on output-arity mismatch | Fixed; test |
| QA-2 quadratic swap check | Fixed (bounded scan); timing test at 20,000 operations |
| QA-3 repeated identical calls flagged as swapped | Fixed; test |
| QA-4 / ARCH-1 / ARCH-2 shifted occurrence pairing, false introducer, cascade | Fixed (diff on exact evidence within a group, low confidence when the group has unresolved calls); tests |
| QA-5 zero-output ops read as identical | Fixed; test |
| QA-6 absorbed difference gives status `identical` | **By design**: status describes outputs; a note says inputs differed. Documented |
| QA-7 B-only timeline under reordering | Fixed (low confidence); test |
| ARCH-3 classifier uses low-confidence candidates | Fixed (high/medium only); tests |
| ARCH-4 backward "call N" label | Fixed ("backward visit N") |
| ARCH-5 confidence gaps | Propagation before the candidate and same-group unresolved calls now lower it; `none` still means both "identical" and "no claim" (documented) |
| ARCH-6 private API outside `dispatch.py`; `causal.py` imports `recorder.fine` | `_version` moved to `dispatch.py`. The import is **kept**: the data classes depend on `fingerprint.py`, which imports torch anyway (documented) |
| ARCH-7 wording and markup | Fixed |

### P4 Replay and instrumentation reliability (done 2026-11-13, uncommitted)

Design: `docs/architecture.md` section 6a.

| Finding | What changed | Evidence |
|---|---|---|
| H-11 | `ctx.record_loss(loss)` records the loss explicitly; `capture_loss="explicit"` removes the `Tensor.backward` patch; `record_loss` is a no-op (no GPU sync) when nothing records | `tests/unit/test_p4_step_context.py` |
| H-03 | In-place modules no longer break the fine recorder: backward operations are attributed through tensor hooks, and the missing module-level backward entries are stated | `tests/unit/test_p4_inplace.py` (incl. a ResNet-style block and a noisy kernel found in an in-place model) |
| M-11 | A replay process ends with `os._exit(0)` after writing the step log, so user `finally`/`atexit` code cannot overwrite files | `tests/unit/test_p4_cleanup.py` (real subprocess with a marker file) |
| M-09 / capability check | `capabilities.py`: refuse `torch.compile`, parallel wrappers, meta parameters and unknown devices before starting a replay; carry limited/untested ones into the result | `tests/unit/test_p4_capabilities.py` |
| Outside-step changes | Version counters compared between steps; `meta.json["outside_step_changes"]` and a `compare` warning | `tests/unit/test_p4_outside_changes.py` |
| Failed replays | Timeout, start failure, never-reached-step, in-place conflict, OOM and import errors are explained; `replay --timeout` | `tests/unit/test_p4_failures.py` |
| Hook cleanup | Exceptions, `KeyboardInterrupt` and `SystemExit` leave no patch, hook or dispatch mode behind; nested steps refused; `td.close()` | `tests/unit/test_p4_cleanup.py`, `test_p4_step_context.py` |

Independent reviews of P4 (read-only agents: PyTorch semantics, QA) and what happened to each
confirmed finding:

| Finding | Status |
|---|---|
| Tensor-hook mode never gave an in-place module its own backward (first hook won on the shared tensor object) | Fixed: hooks are keyed by autograd node; tests for `Sequential`, a ResNet block and the module owning `threshold_backward` |
| In-place ops written inside `forward()` crash and were reported as supported; the hint was wrong | Fixed: the replay is repeated once with tensor hooks (`TORCH_DIVERGE_BACKWARD_HOOKS`), the hint is accurate, the limit of the static check is stated; test with a real replay |
| Multi-output modules: only the first output hooked | Fixed (all outputs, one visit per call); test |
| `_td_hooked` attribute left on user tensors and parameters, lost attribution on re-recording | Fixed (no attribute; per-recording node table); tests |
| `td.close()` unused; the pytest plugin leaked an optimizer hook per run | Fixed; test, including after `KeyboardInterrupt` |
| A capability refusal discarded the whole diagnosis | Fixed: the comparison is reported with a note; warning at record time; CLI test |
| In-place `model.compile()` not detected | Fixed; test. Not fixed: `torch.jit.script`, a compiled `forward` attribute, parallel wrappers recognised by class name only (a user class with the same name is refused, a subclass with another name passes) |
| Outside-step warning text over-warned; an aborted, caught step was flagged; detection gaps | Text rewritten, aborted step no longer flagged; gaps documented |
| `record_loss` rejected NumPy scalars / arrays, confusing complex error | Fixed; tests |
| Weak tests (vacuous hook assertions, loose exit code, unrelated scaler test) | Tightened or replaced |
| `--timeout` only on `replay`; timeout text does not say which process | Not fixed (documented) |
| Missing tests: replay killed by KeyboardInterrupt, a hung replay killed by `--timeout`, `_finish_process` flush, old JSON loading, optimizer-state/lr/`.data` outside changes | Not added; listed as open |

#### P4 final reliability review

| Item | Outcome |
|---|---|
| `os._exit(0)` after recording | The step log and the replay result are written atomically (temporary file, flush, fsync, rename); a test reads the log from inside the exit hook and a real replay leaves only complete files |
| Capability detection | `torch.jit.script`/`trace`, compiled `forward`, wrapper subclasses under other names: unsupported. Unknown wrapper-looking classes: untested. Residual: a wrapper with an unrelated name and no tell-tale attribute |
| Hung replay / KeyboardInterrupt | Real subprocess tests: a hung replay is stopped by `--timeout` and the process is gone; a script interrupted during the replay is reported as interrupted; Ctrl-C in the parent propagates and leaves no partial result |
| State mutated outside `td.step` | The replay says what the pre-step check covers (parameters and buffers only) and says "could not be verified" when it cannot check; unsupported mutation paths are tabulated in `architecture.md` |
| H-07 (paths, arguments in reports) | Resolved for the HTML report and terminal output (command reduced to names plus a count of hidden arguments; home and working directories replaced; `TORCH_DIVERGE_NO_REDACT=1` to disable). `diagnosis.json` stays unredacted and says so |
| M-02 (`sitecustomize` shadowing) | Resolved: the shadowed hook is run; a fix that did not apply in the child is detected in both replays and recorded runs and blocks verification |

### P5 Diagnosis and fix verification (2026-11-13)

| Finding | What changed | Evidence |
|---|---|---|
| C-02 (a) data fixes verified on one field | Verified only if two complete runs with the fix agree on every field; the single matching field is reported as such | `tests/unit/test_verification_record.py`, updated `test_run_integrity.py` |
| C-02 (b) ATOMIC_ACCUM error counted as verified | `cause_confirmed` but `fix_verified: false`: the fix makes training raise | tests |
| C-02 (c) op-level fixes verified by one replay | A matching replay now also needs two complete runs that agree | tests |
| C-02 (d)/(e) probe replays only run A; single probabilistic trial | **Not changed**: the probe still replays run A, and one pair of runs can match by chance; stated in the README and the architecture notes | docs |
| M-02 / H-10 (fix silently not applied) | The fix-applied stamp is checked in replays and in recorded runs | P4 final tests |
| Result model | `cause_confirmed`, `candidate_fix_applied`, `replay_match`, `full_run_match`, `fix_verified`, `hypotheses`; `verified` kept as a derived field | tests |
| Hypothesis lab | `verify_hypotheses`: independent candidates, one record each | tests |

## Appendix A: held-out fixture suite (design)

Blind-written fixtures, never read by whoever writes classifier rules. "Real on CPU" means the
fault is real, not simulated.

| Name | Injects | Expected | Real on CPU? |
|---|---|---|---|
| early / mid / late data divergence | Different `Generator` seed from step N | DATA at step N | Yes |
| rng_dropout_late | Extra RNG draws in an eval phase in one run | SEEDING at that step | Yes |
| worker_numpy_aug | NumPy augmentation in 4 workers, torch seeded, no `worker_init_fn` | DATA_WORKERS | Yes |
| generator_present_unseeded | Generator passed but unseeded | DATA (not WORKERS/SHUFFLE) | Yes |
| lr_scheduler_state | Scheduler with random warm-up | Divergence at the scheduler step (missed today, H-04) | Yes |
| custom_generator | Module-level unseeded `torch.Generator` for dropout masks | SEEDING | Yes |
| grad_accum_race | Noise on one of 4 micro-batches | UNKNOWN_OP at the right micro-step | Yes (injected) |
| amp_bf16_cpu | CPU autocast, deterministic | Identical (negative control) | Yes |
| inplace_ops | `ReLU(inplace=True)`, `x.add_()` noise | Clear message or fallback, not a wrong op | Yes |
| branching_resnet | Noise on one branch of a two-branch block | Module = that branch | Yes |
| propagated_noise | Noise in layer 1, large downstream differences | First op is layer 1, not the loudest | Yes |
| ambiguous_alignment | Epoch-local step numbers; B resumes at a different offset | Clear error or warning, not "identical" | Yes |
| env_masks_data | Python micro-version differs plus a data bug | Both reported | Yes |
| deterministic_control_x5 | Clean script run 5 times | Identical every time | Yes |
| gpu_atomic_repeat | `index_add_` / `scatter_add_` / `bincount`, 10+ pairs | ATOMIC_ACCUM | GPU |
| gpu_cudnn_benchmark_off | conv, `benchmark=False`, `deterministic=False` | Ideally CUDNN_ALGO; today UNKNOWN_OP | GPU |
| gpu_cublas_real | Matmul with deterministic mode and no workspace config | PyTorch raises; test the error path | GPU |
| gpu_ops_outside_hints | upsample backward, cumsum | ATOMIC_ACCUM or UNKNOWN_OP with a verified fix | GPU |

Each GPU fixture should run 10 or more pairs and record the GPU model, torch, CUDA and cuDNN versions.

## Appendix B: untested edge cases (from the QA review)

**Fingerprint/hash:** custom-object batch with large tensors; object without `__repr__`; NaN payloads;
complex with NaN; sparse and quantized; mixed-type dict keys; `diff_stats` shape mismatch.
**Store:** truncated last JSONL line; corrupt `.pt`; missing `env.json`; concurrent append.
**Coarse recorder:** duplicate step ids; `batch=None`; nested `td.step`; exception inside the step;
`max_steps=0`; two optimizer steps per step; gradient accumulation; no `backward` call.
**Replay:** step with no earlier checkpoint (only two cases tested); script with `except BaseException`;
batch drift between restore and target; a non-reproducing race; subprocess timeout; Windows `spawn`
workers. **Fine recorder:** tied modules; module called twice; non-tensor outputs; `torch.compile`.
**Compare:** zero overlap; duplicate steps; `None` vs hash for `batch_hash`; env_diff only in `os`/`python`;
B longer than A. **Classify:** backward and optimizer-phase ops; "matches" probe on a non-accumulation
op; `error_op=None`; `has_generator` true but unseeded. **Fixes:** positional `worker_init_fn`;
`batch_sampler`; `DataLoader` subclass overriding `__init__`; repeated `apply_startup`.
**Verify:** failing-script paths; `verified=False` for data fixes; a fix that makes runs identical vs
one that fixes only the field. **CLI:** nonexistent script; crashing script; `--steps 0`;
`--ckpt-every 0`; missing directories; corrupt `diagnosis.json`. **Report:** NaN loss; very long
stacks; `module=None`; escaping of evidence and stack fields. **pytest plugin:** B shorter than A;
parametrised tests; exception in the body; xdist.

## Appendix C: reconciliation of reviewer disagreements

| Item | Resolution |
|---|---|
| Architecture reviewer's line numbers | Wrong; all lines in this document were re-checked with grep |
| "About 1,600 lines of source" (architecture reviewer) | Measured 1,758 non-blank / 2,141 total |
| `aten::empty` uninitialised-memory false divergence (PyTorch reviewer, "confirmed") | Not reproduced by me; kept as M-12 [UNVERIFIED] |
| Security reviewer "nothing executed" vs findings | Accepted as [READ]; the points I could cheaply test (`RunStore` mkdir, `compare` crash, weights_only line) were confirmed |
| QA reviewer item 15 ("README overstates 5-6x") | Valid minor nit (L-12) |
| Research reviewer: pages read through a summarising fetch tool | Marked "partly verified" in the tools document; the DebugMode facts were re-checked by me by introspection |

Independent review of P5 (read-only agent) and what happened to each confirmed finding:

| Finding | Status |
|---|---|
| `verify_hypotheses` reused stale `verify/` directories from an earlier call | Fixed: each candidate gets a fresh `verify/lab-<name>` directory; test |
| `ckpt_every` was not forwarded to the verification runs | Fixed; test |
| Exceptions in the full-run comparison escaped the verification record | Fixed: reported as "not checked" with the reason; test |

### Final integration sprint (2026-11-13)

| Item | What changed | Evidence |
|---|---|---|
| Reproducibility Capsule | `capsule.py`, `torch-diverge capsule export|validate|inspect`, `run --capsule`. A zip with a whitelisted member set, a SHA-256 manifest and a deterministic id. It is never extracted and nothing in it is executed. Datasets, model weights, tensor values and commands are excluded. Hostile archives (traversal, absolute names, symlinks, zip bombs, duplicates, oversize) are refused. | `tests/unit/test_capsule.py` (54 tests, including schema-version compatibility) |
| GPU notebook | Records GPU model, Python, torch, CUDA and cuDNN versions and the test configuration through `tests/gpu/record_environment.py`; exports capsules; carries no outputs. A CPU machine writes `valid_gpu_evidence: false`. | `tests/unit/test_gpu_environment.py` |
| End-to-end demo | `examples/demo/` and `docs/demo.md`: two scenarios, reports, a capsule and a side-by-side fix test. A CPU simulation, not GPU evidence. | Real output in `docs/demo.md` |

Still no GPU run of this tree: the only GPU results are the earlier Colab run described in `tests/gpu/README.md`.

### CI reproducibility gate and H-07 / M-02 review (2026-11-13)

| Item | What changed | Evidence |
|---|---|---|
| CI gate | `--td-report-dir`: per-test `diagnosis.json` and `report.html`, `summary.json`, step summary; exit 1 for divergence, 70 for infrastructure errors without a divergence; nothing changes without the option | `tests/unit/test_ci_gate.py` |
| Workflow and examples | `.github/workflows/reproducibility.yml`, `examples/ci/`, `docs/ci.md`; CPU only | `tests/unit/test_ci_workflow.py` |
| H-07 (found in this review) | Free-text fields (verification detail, evidence, suggested fix, warnings) were not redacted in the HTML report or the terminal output. Now every text field of the report model is redacted | `tests/unit/test_p4_final.py` (two new tests, failing before) |
| H-07 (remaining) | `diagnosis.json` of a `run` stays unredacted by design; secrets echoed inside other text are not recognised | `docs/security.md` |
| M-02 (remaining) | `-S` / `-I` / `PYTHONNOUSERSITE` children skip the hook: detected, verification blocked | `docs/security.md` |
