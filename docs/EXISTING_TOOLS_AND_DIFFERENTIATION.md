# Existing tools and what torch-diverge adds

Research date: 2026-11-10. PyTorch checked: **2.15.0+cpu** (installed in the project `.venv`), plus
the official 2.15 documentation. No GPU was available.

**How reliable this document is.** Web pages were read through a fetch tool that summarises them
with a smaller model, and several tools were found only as search-result snippets. Each row says
which. "Introspected" means it was run against the installed torch 2.15.0 (I re-checked the DebugMode
facts myself). Where something could not be verified it says so; nothing here is filled in from
memory. Introduction versions of most APIs were **not** found in the docs, so they are not stated.

## 1. PyTorch's own capabilities (official sources)

| Capability | What it does | Status | Overlap with torch-diverge | Verified? |
|---|---|---|---|---|
| `torch.use_deterministic_algorithms(mode, *, warn_only=False)` | Makes ops use deterministic algorithms or raise `RuntimeError`; `warn_only=True` warns instead. Also turns on Inductor deterministic mode | Public, documented | The candidate fix and the classification probe | Partly. Doc: <https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html>. The doc warns it may not make an application reproducible. Introduction version not found |
| `torch.are_deterministic_algorithms_enabled`, `is_deterministic_algorithms_warn_only_enabled`, `set_deterministic_debug_mode` | Query and set the flags | Public | Used for environment capture | Partly (introspected) |
| `torch.utils.deterministic.fill_uninitialized_memory` | In deterministic mode, fills uninitialised memory (default `True`, costs speed) | Public | Removes one source of "uninitialised memory" divergence | Yes for default and note: <https://docs.pytorch.org/docs/2.15/notes/randomness.html> |
| `CUBLAS_WORKSPACE_CONFIG` | cuBLAS workspace setting; the CUDA note describes the `:SIZE:COUNT` format | Environment variable | Candidate fix | Partly: <https://docs.pytorch.org/docs/2.15/notes/cuda.html>. The commonly quoted `:4096:8` value was **not** seen on the part of the page that was read |
| `torch.backends.cudnn.deterministic` / `.benchmark` | Restrict cuDNN convolution algorithms; stop algorithm choice varying | Public | Candidate fix | Yes: randomness note. It says `deterministic` affects only cuDNN convolutions |
| Randomness note | States that complete reproducibility is **not guaranteed across releases, commits or platforms**; documents `worker_init_fn` and a seeded `torch.Generator` for DataLoader | Documentation | Sets the scope of any claim we make | Yes: <https://docs.pytorch.org/docs/2.15/notes/randomness.html> |
| **`torch.utils._debug_mode.DebugMode`** | A dispatch-mode that logs ops hierarchically with optional per-op tensor hashes, input hashes, stack traces and `nn.Module` scopes; `save_logs`, `load_logs`, **`check_hash_mismatches(logs1, logs2, compare_inputs=False)`** compares two runs | **Underscore-private; the official tutorial calls it a prototype and says it needs PyTorch 2.10+** | **Very high.** It does per-op hashing and run-to-run comparison, which is the core of our fine-grained step | Yes: tutorial <https://docs.pytorch.org/tutorials/recipes/debug_mode_tutorial.html>. Introspected on 2.15.0 and confirmed by me: module `torch/utils/_debug_mode/__init__.py`, methods `log_tensor_hashes`, `check_hash_mismatches`, `save_logs`, `load_logs`, `debug_string` all present. Stack-trace behaviour in 2.15 not confirmed beyond one tiny CPU run |
| DebugMode vs `torch.compile` | Tutorial shows eager vs compiled comparison and Triton kernel logs | Prototype | Only for compile; our replay is eager | Partly (tutorial only; not run) |
| `torch.utils._python_dispatch.TorchDispatchMode` | Intercepts every dispatcher-level op | Underscore-private; not found on the public `torch.overrides` page that was checked | It is our op-logging mechanism | Partly. Treat as an unstable API |
| `torch.autograd.set_detect_anomaly` | Finds the backward origin of NaN (has `check_nan` in 2.15) | Public | Low: does not compare runs | Partly (introspected only) |
| `torch.utils.checkpoint` `determinism_check` | Compares recomputed tensors' shape, dtype and device (not values), `use_reentrant=False` only | Public | Low to moderate | Yes: <https://docs.pytorch.org/docs/2.15/checkpoint.html> |

## 2. Other tools and projects

| Tool | What it does | Overlap | Verified? |
|---|---|---|---|
| `torchdetscan` | Static linter for non-deterministic PyTorch calls (search snippet: supports PyTorch 1.6 to 2.3, a single 0.1 release) | Low: static, not runtime | Partly. The PyPI page could not be fetched; <https://pypi.org/project/torchdetscan> |
| PyTorch Lightning `Trainer(deterministic=...)` | Switches PyTorch deterministic mode (`'warn'` for warnings) | Moderate: sets flags, does not localise | Partly (search result, page not fetched) |
| TorchTitan "numerics-debugging" skill (third party) | Captures per-op activations through DebugMode and diffs two runs into an HTML report | **High**: close to our diffing idea | Partly (search snippet only) |
| AMD Primus determinism guide | `PRIMUS_DETERMINISTIC=1`, advises disabling compile for strict determinism | Low | Partly (snippet only) |
| `triton-blackhole` | Numerical bisection of Triton kernel drift against a PyTorch reference | Low to moderate | Partly (snippet only) |
| MosaicML Composer `reproducibility.py` | Seeding utilities | Unknown | No: appeared in a search result only; content not read |
| **`llm-rewind`** | Named in SPEC.md as a competitor | n/a | **No. Nothing by that name was found.** Do not cite it |
| NVIDIA tools (compute-sanitizer, Nsight, cuBLAS reproducibility docs) | n/a | n/a | **Not researched** |
| Hugging Face Accelerate, Determined AI | n/a | n/a | **Not searched** |

## 3. Where torch-diverge adds value (and what is only inference)

The statements below are limited to what the sources support. Items marked *(inference)* are my
reading of the sources, not something a source says.

- It works at the **training-run level**: it records per-step fingerprints for a whole run, finds the
  first divergent step, then replays only that step from a checkpoint. DebugMode as documented is an
  op-log you wrap around code you choose; step bisection is not part of it *(inference)*.
- It **classifies a cause and tests candidate corrections** by rerunning. `check_hash_mismatches`
  returns a list of mismatching outputs and does not classify or test fixes *(inference)*.
- It builds on, and should cite, `use_deterministic_algorithms` and DebugMode rather than replace them.

## 4. Claims torch-diverge must avoid

- "First" or "only" operation-level numerical debugger or run-diffing tool. PyTorch 2.10+ ships a
  prototype that does per-op hashing and cross-run comparison, with an official tutorial.
- "Guarantees reproducibility" or "makes training deterministic". PyTorch's own note disclaims
  cross-release, cross-commit and cross-platform reproducibility.
- "Novel hash-based divergence localisation". DebugMode offers norm and XOR-hash options.
- "Supports `torch.compile`" unless it is tested. Our replay is eager only.
- Anything about `llm-rewind`, NVIDIA tools, Accelerate or Determined (not verified).
- That private APIs (`TorchDispatchMode`, `DebugMode`, `torch._C._current_graph_task_id`) are stable
  or version-independent.
- Exact "since version X" statements for hooks, `TorchDispatchMode` or `get_rng_state_all` (not sourced).

Safe wording: "torch-diverge complements `torch.use_deterministic_algorithms` and DebugMode by
adding step-level bisection, checkpoint replay, cause classification and tested corrections.
Results are scoped to the PyTorch version and platform tested."

## 5. Version facts for APIs this project uses

| API | Finding | Verified? |
|---|---|---|
| `torch.load` `weights_only` | Default changed from `False` to `True` in **PyTorch 2.6** (release notes: "closing the loop on the deprecation that started in 2.4"). 2.15 signature: `weights_only: bool \| None = None`; docs: "Never load data from an untrusted source". `weights_only=True` allows tensors, primitives, dicts and types registered with `torch.serialization.add_safe_globals()` | Yes: <https://github.com/pytorch/pytorch/releases/tag/v2.6.0>, <https://docs.pytorch.org/docs/2.15/generated/torch.load.html>. Introspected: default `None` |
| `Module.register_full_backward_pre_hook` | Exists in 2.15 docs, no "new in" note | Partly; introduction version not found |
| `Optimizer.register_step_pre_hook` / `post_hook` | Exist in 2.15 docs, signature `hook(optimizer, args, kwargs)` | Partly; introduction version not found |
| `torch.cuda.get_rng_state_all` | Public, exists | Partly; introduction version not found |
| `torch._C._current_graph_task_id` | Private C binding; exists in 2.15.0; no docs | **No** documented guarantee; do not rely on it across versions |
| `TorchDispatchMode` | Exists in 2.15.0 | Introduction version not found |

The project declares `torch>=2.0` but has only been tested on torch 2.14.1 and 2.15.0. A
minimum-version claim is therefore **not established** and a minimum-torch CI job is recommended
in the audit.
