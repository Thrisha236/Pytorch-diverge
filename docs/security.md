# Security and checkpoint trust model

torch-diverge runs your training script several times and reads files it wrote earlier. Both
steps can be abused if a run directory comes from someone else, so the rules are strict.

## What is trusted

| Thing | Trusted? | Why |
|---|---|---|
| The training script you pass to `run` or `replay --script` | Yes | You chose it; it runs with your permissions, exactly as if you ran it yourself |
| A command you type after `--` | Yes | Same |
| A run directory (`meta.json`, `steps.jsonl`, `ckpt/`) | **No** | It can come from anyone |
| The command stored in `meta.json` | **Never executed** | Shown as information only |
| A script inside the run directory | **Refused** | A run directory is data, not code |
| Checkpoint files | Read without unpickling objects | See below |
| Pickled custom state (`trusted=True`) | Only with `--trust-checkpoints` | You vouch for the file |

## Replay

`torch-diverge replay RUN_DIR --step N --script train.py -- <script args>`

- There is no way to replay with the stored command. A `--yes` prompt was tried first and removed:
  a confirmation is not a security boundary.
- The command is built as an argument list and run without a shell, so shell metacharacters in an
  argument are ordinary text.
- Every argument must be a non-empty string without NUL; the step must be a non-negative
  integer; the tag that names result files may only contain letters, digits, `.`, `_` and `-`; the
  run directory must be a directory.
- Extra environment variables (used to apply a candidate fix) are checked; names that torch-diverge
  sets itself (`TORCH_DIVERGE_REPLAY_*`, `TORCH_DIVERGE_TRUST_CHECKPOINTS`, `TORCH_DIVERGE_OUT`)
  cannot be overridden.
- Checkpoint file names must be exactly `ckpt_<digits>.pt` and regular files; stray files cannot
  crash or redirect a replay.
- Tests: `tests/unit/test_replay_security.py`.

## Checkpoints

- Format 2 holds tensors, numbers, strings, bytes, `None`, and lists, tuples and dicts of those. It
  is read with `torch.load(weights_only=True)`; a file that holds anything else is refused with an
  error and nothing in it runs (tested with a payload that would write a file).
- Older checkpoints (format 1) are not loaded at all.
- State that cannot be stored this way is left out and reported. It can be registered with
  `trusted=True`, which pickles it into a separate file read only with `--trust-checkpoints`. Only
  do that for recordings you made yourself.
- Writes are atomic (temporary file, then rename).

## What this does not protect against

- **Your own script.** It is executed. A replay of a script you do not trust is as unsafe as
  running it.
- **A malicious run directory read by `compare` or `report`.** These read JSON only and render
  HTML with escaping on, but they have not been fuzzed. Do not open an HTML report of an
  untrusted run in an environment you cannot afford to lose.
- **`diagnosis.json` is not redacted (audit H-07: resolved for shared outputs, one file remains).**
  The HTML report, the terminal output, the pytest-plugin reports and capsules are redacted by default.
  The command is shown as the interpreter and script names plus a count of hidden arguments, and the
  working and home directories are replaced by `.` and `~` in every text field (evidence, details,
  warnings, notes, stacks), not just in the fields a template remembers to filter. Set
  `TORCH_DIVERGE_NO_REDACT=1` to turn that off. **Remaining risk:** the `diagnosis.json` written by
  `torch-diverge run` is the working record and holds the full command, absolute paths and every
  script argument, because `report`, `replay` and `capsule export` read it. Mitigation: share the HTML
  report or a capsule instead (`torch-diverge run ... --capsule`), never the runs directory. The
  redaction replaces only the working and home directories: a secret in a script argument is hidden
  in reports because arguments are hidden, but a secret that appears inside another text field (for
  example a token echoed in an exception message) is not recognised.
- **Fix verification and `sitecustomize` (audit M-02, resolved).** The startup hook that applies a
  candidate fix now also runs any `sitecustomize` it shadows (conda, Colab, coverage), reporting
  its failure instead of hiding it, and a fix that did not actually apply in the child process
  (the hook could not import torch_diverge) is detected and refuses to "verify" anything.
  **Remaining risks:** a user `sitecustomize` runs with the user's privileges, as it always did; a
  child started with `-S`, `-I` or `PYTHONNOUSERSITE` does not load the hook, which is detected by
  the fix-applied stamp and blocks verification, but the fix is then simply not tested. Child
  processes still inherit the `TORCH_DIVERGE_*` variables (audit M-03, open).
- Nothing was reviewed for Windows-specific path tricks beyond what the tests above cover.
