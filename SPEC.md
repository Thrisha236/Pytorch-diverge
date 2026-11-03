
SPEC: torch-diverge
A PyTorch training divergence debugger
How to use this with Claude Code: put this spec in the repo root as SPEC.md, add the CLAUDE.md file from §11, then build one phase per session using the phase prompts. Don’t ask for the whole project in one go.
1. Overview
One-line pitch: “Same code, same seed, different results?” torch-diverge runs your training twice, finds the first step and the exact operation where the runs split apart, names the cause, and proves the fix works.
Goals:
Find the first divergent training step with low overhead.
Pinpoint the module and low-level PyTorch operation that caused it.
Classify the cause into a known category and verify a fix automatically by rerunning.
Install with pip install, run from the command line, and integrate with pytest.
Non-goals for v1: multi-GPU training (DDP/FSDP), TPU/XLA, Apple MPS, and frameworks other than PyTorch. List these as future work in the README.
2. Problem and gap
Existing tool
What it does
What it can’t do
torch.use_deterministic_algorithms(True)
Raises an error for operations that have no deterministic version
Doesn’t tell you which operation affected your results, and often slows training
torchdetscan
Static linter that flags known non-deterministic functions in source code
Doesn’t run the code, so it can’t confirm any operation actually caused a divergence
llm-rewind
Finds where two LLM-agent runs diverge
Works on API calls, not tensors inside a model
Manual debugging
Print losses and compare by eye
Takes hours to days
The gap: no open tool runs training, localises the divergence to a specific operation, and verifies the fix. That is this project.
3. User stories and interface
As an ML engineer, I run torch-diverge run train.py --steps 30 and get “first divergence at step 7, in model.gnn.conv2, operation aten::index_add_, cause: atomic-add on GPU. Fix verified: torch.use_deterministic_algorithms(True).”
As a researcher, I add two lines of code to my training loop and get an HTML report.
As a library maintainer, I add a pytest marker that fails CI if training becomes non-reproducible.
Python API:
import torch_diverge as tdtd.auto(model=model, optimizer=optimizer)   # reads env vars set by the CLI; no-op otherwisefor step, batch in enumerate(loader):    with td.step(step, batch=batch):         # records fingerprints around one step        loss = model(batch).loss        loss.backward()        optimizer.step(); optimizer.zero_grad()
CLI:
torch-diverge run train.py --steps 30 [--ckpt-every 1] [--out runs/]torch-diverge compare runs/A runs/Btorch-diverge replay runs/ --step 7            # fine-grained replay of one steptorch-diverge report runs/ --html report.html
pytest:
@pytest.mark.reproducible(steps=10)def test_training_is_deterministic(): ...
4. Architecture
            +------------ run A ------------+   +------------ run B ------------+train.py -> | Coarse Recorder (every step)  |   | Coarse Recorder (every step)  |            | loss, param hash, batch hash, |   |                               |            | RNG-state hash, checkpoints   |   |                               |            +--------------+----------------+   +--------------+----------------+                           +----------> Comparator <-----------+                                          |  first divergent step k                                          v                     Triage: did the batches or RNG states differ at step k?                        yes -> data/seeding cause (no replay needed)                        no  -> Replayer: load run A's checkpoint at k-1,                               run step k twice with the Fine Recorder                               (module hooks + dispatch-mode op log)                                          |  first divergent op                                          v                           Cause Classifier -> Fix Verifier (rerun with fix)                                          v                              Reporter (terminal + JSON + HTML)
Key design idea (explain this in interviews): a cheap coarse pass on every step finds the step, then an expensive fine pass runs on that one step only. Both fine replays start from the same checkpoint and the same batch, so any divergence must come from non-determinism inside that step. That’s what makes the diagnosis rigorous rather than a guess.
5. Tech stack and repo layout
Stack: Python 3.10+, PyTorch 2.x, typer (CLI), rich (terminal output), pydantic v2 (schemas), hashlib.blake2b (hashing), jinja2 (HTML report), pytest, ruff, mypy, packaging with hatch or uv. Run CI on GitHub Actions (free for public repos) and GPU tests on Colab or Kaggle.
torch-diverge/|-- SPEC.md  CLAUDE.md  README.md  pyproject.toml|-- src/torch_diverge/|   |-- __init__.py          # auto(), step(), public API|   |-- env.py               # environment capture|   |-- fingerprint.py       # tensor hashing and statistics|   |-- recorder/coarse.py   # per-step records + checkpoints|   |-- recorder/fine.py     # module hooks + op log|   |-- recorder/dispatch.py # ALL private-API (TorchDispatchMode) code isolated here|   |-- store.py             # on-disk format (JSONL + .pt checkpoints)|   |-- compare.py           # alignment + first-divergence search|   |-- replay.py            # one-step replay from checkpoint|   |-- classify.py          # cause rules|   |-- verify.py            # fix verification reruns|   |-- report/              # terminal, JSON, HTML templates|   |-- cli.py|   `-- pytest_plugin.py|-- tests/unit/  tests/gpu/  tests/fixtures/    # seeded-bug training scripts`-- benchmarks/                                 # real-repo case studies + results.md
6. Component specs
6.1 Environment capture (env.py)
Record: torch, CUDA and cuDNN versions; GPU name; torch.backends.cudnn.benchmark and .deterministic; torch.are_deterministic_algorithms_enabled(); the CUBLAS_WORKSPACE_CONFIG env var; Python, NumPy and OS versions. If the two runs have different environments, the report says so first.
6.2 Fingerprint (fingerprint.py)
For each tensor: shape, dtype, device, a blake2b hash of the raw bytes (bitwise identity), plus sum, abs_sum, l2, max_abs, and NaN/Inf counts. Move tensors to CPU only for hashing, with detach(). Equality is the hash. Statistics give the magnitude of the difference (max_abs_diff, relative L2).
6.3 Coarse recorder
On each td.step, save:
a step record {step, loss, batch_hash, rng_hash (torch CPU, CUDA, numpy, python), param_hash, grad_hash, optimizer_state_hash, wall_time};
a checkpoint every --ckpt-every steps: model state_dict, optimizer state, all RNG states, and the batch itself.
The default is 1 checkpoint per step, because debugging runs are short (10–50 steps). Store records as JSONL and checkpoints as .pt.
6.4 Comparator
Align steps A and B by step number. The first step where any of batch_hash, rng_hash, param_hash or grad_hash differs is step k. Triage at k in this order:
Environment differs → ENV cause.
batch_hash differs → DATA cause.
rng_hash at step start differs → SEEDING cause.
Otherwise → in-step non-determinism, so send it to the replayer.
6.5 Replayer and fine recorder
Load run A’s checkpoint from step k−1, restore all RNG states and the batch, and execute step k twice. For each execution, record:
Module level: register_forward_hook and register_full_backward_hook on every submodule. Key each record by (phase, module_qualname, call_index) and keep a global sequence counter for execution order.
Op level: a TorchDispatchMode subclass that fingerprints the output of every aten operation, with its operation name, sequence number, and the module active at the time.
The first sequence number whose output hash differs is the divergent operation. Report its name, its module, whether it happened in the forward or backward pass, and the size of the difference.
6.6 The private-API rule
TorchDispatchMode lives under torch.utils._python_dispatch, which is private. Keep all of that code in recorder/dispatch.py, behind a small interface. If it breaks on a new PyTorch version, the tool falls back to module-level results and says so in the report.
7. Cause taxonomy and classification rules
Cause ID
Detected when
Suggested fix
How the fix is verified
ENV
Environment records differ
Pin versions and use the same GPU type
n/a (reported only)
DATA_WORKERS
Batch hash differs and num_workers > 0 with no seeded worker_init_fn or generator
Seed workers and pass a seeded torch.Generator
Rerun both runs with the patch; batch hashes match
DATA_SHUFFLE
Batch hash differs from step 0 and the sampler isn’t seeded
Seeded generator for the sampler
Same
SEEDING
RNG state differs at step start
Call a seed-everything helper at startup
Same
CUDNN_ALGO
Divergent op is a convolution or RNN operation and cudnn.benchmark=True
benchmark=False, deterministic=True
Replay step k twice with the flags set; outputs match
ATOMIC_ACCUM
Divergent op is a scatter/index accumulation (e.g. index_add_, scatter_add_, index_put_ with accumulate, embedding backward)
torch.use_deterministic_algorithms(True), or a deterministic alternative
Replay; outputs match, or PyTorch raises a “no deterministic implementation” error, which is itself the confirmation
CUBLAS
Divergent op is a matmul and CUBLAS_WORKSPACE_CONFIG is unset while deterministic mode is on
Set CUBLAS_WORKSPACE_CONFIG=:4096:8
Replay
UNKNOWN_OP
None of the above
Show the op, its module and a stack trace
Try deterministic mode as a generic test
Important rule: the classifier uses an empirical test wherever possible. It reruns the replay with torch.use_deterministic_algorithms(True); if PyTorch raises an error naming an operation, that name is ground truth. Don’t hardcode a long list of “known bad ops” as the main logic. Keep the list only as a hint and update it from the PyTorch docs for the installed version.
8. Build phases (one Claude Code session per phase)
Phase
Deliverable
Acceptance criteria
P0 Scaffold
Repo, packaging, CI, ruff, mypy, empty modules
pip install -e . works; CI is green
P1 Fingerprint + env
fingerprint.py, env.py with unit tests
Same tensor gives the same hash; a change of 1e-7 gives a different hash; tests pass on CPU
P2 Coarse recorder + store
td.step, JSONL + checkpoints
A CPU toy MLP run writes records; checkpoints reload bit-exactly
P3 Comparator + triage
compare.py, torch-diverge compare
Fixtures injecting DATA and SEEDING faults are classified correctly on CPU
P4 Replay + fine recorder
replay.py, module hooks, dispatch op log
A fixture with an injected noisy op is localised to that exact module and op
P5 Classifier + verifier
classify.py, verify.py
Each cause in §7 has a fixture that is detected and verified
P6 CLI + reports
run, replay, report, HTML template
One command gives a terminal summary, JSON and HTML
P7 GPU suite
tests/gpu/ notebooks for Colab/Kaggle
Real index_add_ and cuDNN-benchmark divergences are detected on a T4
P8 Benchmarks + release
5–10 real repos, benchmarks/results.md, PyPI release, README with GIF
Results table filled with measured numbers only
9. Testing
CPU unit tests: most CPU operations are deterministic, so inject non-determinism with a test-only module (for example, adding noise from an unseeded generator). This makes CI meaningful without a GPU.
Seeded-bug fixtures (tests/fixtures/): one small training script per cause: unseeded DataLoader workers with NumPy augmentation; an unseeded shuffle; a missing seed for dropout; conv with cudnn.benchmark=True; a GNN-style index_add_; a time-based seed.
GPU tests: run on free Colab or Kaggle GPUs and commit the notebook outputs as evidence.
Real-repo benchmark candidates: a nanoGPT-style character model, a torchvision ResNet on CIFAR-10, a PyTorch Geometric GNN (heavy on scatter operations), and a small Hugging Face BERT fine-tune. Check each repo’s licence and write each up as a case study.
10. Metrics to report (measured, never estimated)
Detection: fraction of seeded fixtures where the right step is found (target: all of them).
Localisation: fraction where the reported op is the injected one.
Classification and verification: fraction with the correct cause and a passing fix check.
Overhead: coarse-mode slowdown per step, fine-replay time, and disk use per step.
Real repos: causes found, time to diagnosis, and whether the fix restored bitwise reproducibility.
11. Working with Claude Code
CLAUDE.md (put at the repo root):
# Project: torch-diverge — see SPEC.md (source of truth)## Rules- Build ONLY the current phase from SPEC.md §8. Stop when its acceptance criteria pass.- Write tests first for every new function; run `pytest -q` and `ruff check` before finishing.- Never fabricate benchmark numbers or results; leave TODO placeholders instead.- All private PyTorch API usage lives in src/torch_diverge/recorder/dispatch.py only.- Keep the public API exactly as in SPEC.md §3 unless I approve a change.- CPU tests must pass without a GPU; GPU tests are marked @pytest.mark.gpu.- Small, reviewable commits with clear messages, one per logical change.- If a spec detail is ambiguous, ask me before choosing.## Commands- install: pip install -e ".[dev]"- test: pytest -q -m "not gpu"- lint: ruff check . && mypy src
Phase prompts (paste one per session):
P0: “Read SPEC.md and CLAUDE.md. Do Phase P0 only: scaffold the repo layout in §5 with pyproject, CI workflow, ruff and mypy config. Show me the tree and stop.”
P1: “Do Phase P1. Implement fingerprint.py and env.py per §6.1–6.2 with tests first. Run the tests and show me the results.”
P2–P8: “Do Phase Pn from SPEC.md §8. Before coding, list the files you’ll touch and the tests you’ll write. Then implement, run the tests, and report against the acceptance criteria.”
Review prompt after each phase: “Review this phase’s diff against SPEC.md. List bugs, spec mismatches and missing tests. Don’t fix them yet.”
Tips: keep SPEC.md updated when you change the design, review every diff yourself (interviewers will ask about any line), and commit after each green phase.
12. Risks and deliverables
Risks: dispatch-mode API changes (mitigated by the isolation in §6.6); large models make checkpoint-per-step heavy (add --ckpt-every and a --max-steps guard); some divergence comes from hardware differences that can’t be fixed (classified as ENV).
Deliverables for your resume: PyPI package, README with a demo GIF, benchmarks/results.md with real case studies, and a short blog post titled something like “Finding the one op that broke reproducibility in X.”
Suggested timeline: about 8–10 weeks. Spend roughly 70% of the time on testing and evaluation, not features; that’s what interviewers probe. Before starting, check the current PyTorch version, since it changes.
