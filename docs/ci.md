# CI reproducibility gate

Fail a pull request when training stops being bitwise reproducible, keep the evidence as a build
artifact, and tell a real regression apart from a broken pipeline.

**CPU only.** The shipped workflow runs on a standard GitHub-hosted Linux runner. It does not test
GPU determinism and nothing here claims GPU CI support. A GPU gate would need your own GPU runner and
has not been tried.

## What you get

| Outcome | pytest exit code | Meaning |
|---|---|---|
| `reproducible` | 0 | the two runs of every designated test were bitwise identical on every recorded field |
| `diverged` | **1** | a genuine regression: the runs differ (first divergent step and fields are in the report) |
| `infrastructure_error` | **70** | the check could not be carried out (the test raised, no steps were recorded, the runs could not be compared); says nothing about determinism |

Exit 70 is used only with `--td-report-dir` and only when no test diverged. If anything diverged
the exit code stays 1. Without `--td-report-dir` the plugin behaves as before (pytest's own codes).

For each designated test the gate writes `td-reports/<test>/diagnosis.json` and `report.html`, and
`td-reports/summary.json` for the session. When `GITHUB_STEP_SUMMARY` is set it also adds a table to
the job summary.

## Adopting it in your repository

1. **Install** torch-diverge next to pytest in the job (it is not on PyPI yet, so install from a
   checkout, a git URL or a wheel you built):

   ```bash
   python -m venv .venv
   .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
   .venv/bin/pip install pytest "torch-diverge @ git+https://github.com/<owner>/<repo>"
   ```

2. **Write the designated tests.** A test is designated by the `reproducible` marker. It runs twice
   in one process; it must seed everything itself, call `td.auto(...)` once and wrap each step in
   `td.step(...)`:

   ```python
   import pytest
   import torch_diverge as td

   @pytest.mark.reproducible(steps=20)
   def test_training_is_reproducible():
       seed_everything(0)                       # your helper
       model, optimizer, loader = build_small_setup()
       td.auto(model=model, optimizer=optimizer)
       for step, batch in zip(range(20), loader):
           with td.step(step, batch=batch) as ctx:
               loss = model(batch).loss
               ctx.record_loss(loss)
               loss.backward(); optimizer.step(); optimizer.zero_grad()
   ```

   Keep it small (a few dozen steps on a reduced model and synthetic or tiny data): it runs twice
   and records fingerprints at every step. Do not download datasets inside it.

3. **Add the workflow.** Copy [.github/workflows/reproducibility.yml](../.github/workflows/reproducibility.yml)
   and change the paths: run `pytest <your tests> -m reproducible --td-report-dir td-reports`. Keep
   `if: always()` on the upload step so the reports exist when the gate fails.

4. **Make it required.** In the repository's branch protection, require the "Reproducibility tests"
   job. Treat exit 70 as "fix the pipeline", exit 1 as "a change made training non-deterministic".

5. **When it fails with a divergence**, open `report.html` from the artifact: it names the first
   divergent step and the differing records and, when the cause is in the inputs, the cause (ENV, DATA,
   SEEDING). To find the operation inside the step, run `torch-diverge run <your script>` locally; the
   in-process plugin cannot replay.

## The example in this repository

| File | Purpose | Expected result |
|---|---|---|
| `examples/ci/test_reproducibility.py` | passing example (two designated tests) | exit 0 |
| `examples/ci/regression_demo.py` | **controlled failure**: noise injected at step 2 | exit 1, `diverged` at step 2 |
| `examples/ci/infrastructure_demo.py` | **controlled infrastructure error** | exit 70, no report |

The two demo files are not named `test_*.py`, so a normal `pytest examples/ci` does not collect them.
The `gate-self-check` job runs them by name and fails unless the exit codes are exactly 1 and 70, which
proves the gate catches a regression and keeps the two failure kinds apart.

Run it locally:

```bash
pytest examples/ci -m reproducible --td-report-dir td-reports            # exit 0
pytest examples/ci/regression_demo.py --td-report-dir td-reports-regression   # exit 1
pytest examples/ci/infrastructure_demo.py --td-report-dir td-reports-infra     # exit 70
```

## What is uploaded, and what is not

The artifact contains only `summary.json`, `diagnosis.json` and `report.html`. They hold fingerprints,
magnitudes, step numbers, the differing record names and the test node ids. They contain no datasets,
model weights, checkpoints, batches, tensor values, training command or script arguments, and the
home and working directories are replaced by `~` and `.`. The workflow uploads from explicit file
patterns, so a stray checkpoint in the workspace cannot be picked up. `permissions` is `contents: read`
and the workflow uses no secrets. Test names and environment-difference values (library versions) do
appear in the files; review them if your repository is private and the artifact is shared.

## Limits

- A pass is evidence for the seeds, steps, model and machine the test used, not a proof of
  reproducibility in general; the check compares two runs in one process on one runner.
- Hardware-dependent divergence (different CPU or GPU types) cannot be seen by running twice on the
  same machine.
- The plugin finds the step, not the operation; use `torch-diverge run` for that.
- The plugin does not cover `pytest-xdist` workers writing to the same report directory.
