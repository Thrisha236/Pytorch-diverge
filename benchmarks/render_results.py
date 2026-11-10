"""Build benchmarks/results.md from the measured JSON files. Nothing is typed in by hand.

    python benchmarks/render_results.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
GPU = ROOT / "tests" / "gpu" / "results"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else None


def frac(n: int, d: int) -> str:
    return f"{n}/{d}" if d else "n/a"


def fixture_section() -> list[str]:
    data = load(BENCH / "fixture_metrics.json")
    if data is None:
        return ["## 1. Seeded-fixture metrics", "", "Not measured yet: run `python benchmarks/fixture_metrics.py`.", ""]
    res = data["results"]
    m = data["machine"]

    def count(rows: list[dict], key: str) -> str:
        scored = [r for r in rows if r[key] is not None]
        return frac(sum(1 for r in scored if r[key]), len(scored))

    real = [r for r in res if not r["case"]["simulated"]]
    lines = [
        "## 1. Seeded-fixture metrics (CPU)",
        "",
        f"Measured {m['date']} on {m['platform']}, torch {m['torch']} (CPU). Source: "
        "`benchmarks/fixture_metrics.json`, produced by `benchmarks/fixture_metrics.py`.",
        "",
        "Each fixture runs twice and the pair is diagnosed. Expectations are the injected fault. "
        "Fixtures marked *simulated* imitate GPU behaviour on CPU (see `tests/fixtures/cause_train.py`); "
        "the data/seeding fixtures and the noisy-step fixtures are real. All fixtures are small "
        "scripts written for this project, so these numbers show the pipeline works on known "
        "faults, not how it performs on real training code.",
        "",
        "| Metric | All fixtures | Non-simulated only |",
        "|---|---|---|",
        f"| Detection: right divergent step | {count(res, 'detected')} | {count(real, 'detected')} |",
        f"| Localisation: reported op and module are the injected ones | "
        f"{count(res, 'localised')} | {count(real, 'localised')} |",
        f"| Classification: correct cause | {count(res, 'cause_correct')} | {count(real, 'cause_correct')} |",
        f"| Fix check came out as expected | {count(res, 'fix_check_as_expected')} | "
        f"{count(real, 'fix_check_as_expected')} |",
        "",
        "Localisation is scored only where a single injected op exists. \"Fix check as expected\" "
        "is `True` for causes with an automatic fix and `False` for the UNKNOWN_OP fixtures, whose "
        "noise survives deterministic mode by construction.",
        "",
        "\"Fix verified\" is the tool's own flag and is narrower than it sounds: for the data and "
        "seeding causes it checks one recorded field (batch or RNG hash), for op-level causes it "
        "checks two replays of one step, and for ATOMIC_ACCUM a PyTorch \"no deterministic "
        "implementation\" error also counts. In a separate check during the Phase 0 audit (not part "
        "of this measurement file) the shuffle fix made the batches match while RNG, parameters and "
        "gradients still differed at every step. See `docs/IMPROVEMENT_AUDIT.md`, finding C-02.",
        "",
        "| Case | Simulated | Step (exp / got) | Cause (exp / got) | Op, module (got) | Fix verified (exp / got) | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in res:
        c, g = r["case"], r["got"]
        lines.append(
            f"| {c['name']} | {'yes' if c['simulated'] else 'no'} | {c['step']} / {g['step']} | "
            f"{c['cause']} / {g['cause']} | {g['op'] or '-'}, {g['module'] or '-'} | "
            f"{c['verified']} / {g['verified']} | {r['seconds']} |"
        )
    lines.append("")
    return lines


def gpu_section() -> list[str]:
    lines = ["## 2. Real GPU (first run)", ""]
    rows = []
    for name in ("runs_atomic", "runs_cudnn"):
        d = load(GPU / name / "diagnosis.json")
        if d is None:
            continue
        c, v = d["classification"], d["verification"]
        op = d["replay"]["first_divergent_op"]
        rows.append(
            f"| {name.removeprefix('runs_')} | step {d['compare']['step']} | {c['module']} | {c['op']} | "
            f"{op['phase']} | {c['cause']} | {v['verified']} | {op['l2_delta']:.3g} |"
        )
    if not rows:
        return lines + ["Not measured yet: see `tests/gpu/README.md`.", ""]
    return lines + [
        "Source: `tests/gpu/results/` (downloaded from the notebook run on Colab; the GPU model and "
        "torch/cuDNN versions were not recorded, TODO). One pair of runs per case. \"Fix verified\" "
        "here means two replays of one step were bitwise identical with the fix applied; a full run "
        "was not re-checked.",
        "",
        "| Script | Divergence | Module | Op | Pass | Cause | Fix verified | l2 delta |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def overhead_section() -> list[str]:
    d = load(BENCH / "overhead.json")
    if d is None:
        return ["## 3. Overhead", "", "Not measured yet: run `python benchmarks/overhead.py`.", ""]
    m, base = d["machine"], d["baseline"]
    fine, rep = d["fine_single_step"], d["replay_two_process"]
    mb = 1024 * 1024

    def row(label: str, key: str) -> str:
        r = d[key]
        return (
            f"| {label} | {r['median_step_ms']:.1f} ({r['min_step_ms']:.0f}-{r['max_step_ms']:.0f}) | "
            f"{r['slowdown_x']:.1f}x ({r['slowdown_min_x']:.1f}-{r['slowdown_max_x']:.1f}) | "
            f"{r['disk_bytes_per_step'] / mb:.2f} MiB |"
        )

    new1, new10 = d["coarse_ckpt_every_1"], d["coarse_ckpt_every_10"]
    old1, old10 = d["legacy_hash_ckpt_every_1"], d["legacy_hash_ckpt_every_10"]
    return [
        "## 3. Overhead (CPU, synthetic model)",
        "",
        f"Measured {m['date']} on {m['platform']} ({m['cpu_count']} logical CPUs, "
        f"{m['torch_threads']} torch threads), torch {m['torch']}, CPU only. Model: {d['model']}. "
        f"Each configuration: median of {d['steps_timed']} timed steps, repeated {d['repeats']} times "
        "in interleaved order; the table shows the median of the repeats and, in brackets, the range. "
        "Source: `benchmarks/overhead.json`, produced by `benchmarks/overhead.py`. This machine is "
        "noisy (see the ranges) and the model is small; ratios will differ on real models and on "
        "GPU, and have not been measured there.",
        "",
        "| Mode | ms / step | Slowdown | Disk per step |",
        "|---|---|---|---|",
        f"| No recording | {base['median_step_ms']:.1f} ({base['min_step_ms']:.0f}-{base['max_step_ms']:.0f}) | 1.0x | - |",
        row("Coarse, checkpoint every step", "coarse_ckpt_every_1"),
        row("Coarse, checkpoint every 10 steps", "coarse_ckpt_every_10"),
        row("Same, before the hashing speed-up (serial hashing), every step", "legacy_hash_ckpt_every_1"),
        row("Same, before the hashing speed-up (serial hashing), every 10 steps", "legacy_hash_ckpt_every_10"),
        "",
        f"- Hashing speed-up, measured in the same run: slowdown with a checkpoint every step "
        f"{old1['slowdown_x']:.1f}x -> {new1['slowdown_x']:.1f}x, every 10 steps "
        f"{old10['slowdown_x']:.1f}x -> {new10['slowdown_x']:.1f}x. The hashing now splits large tensors "
        "into chunks hashed on a thread pool (same blake2b, same result for any thread count).",
        f"- Fine recording of one step (module hooks + op log, {fine['log_entries']} entries): "
        f"{fine['fine_step_ms']:.0f} ms vs {fine['plain_step_ms']:.1f} ms plain.",
        f"- A full `replay_step` (two script launches, including interpreter and torch start-up): "
        f"{rep['replay_step_wall_s']:.1f} s.",
        "",
    ]


def repos_section() -> list[str]:
    return [
        "## 4. Real repositories",
        "",
        "TODO: not done. Each case study needs the repo downloaded, its licence checked, and a "
        "GPU run; none of that has happened, so every cell is empty on purpose.",
        "",
        "| Repo | Licence checked | Cause found | Time to diagnosis | Fix restored bitwise reproducibility |",
        "|---|---|---|---|---|",
        "| nanoGPT-style character model | TODO | TODO | TODO | TODO |",
        "| torchvision ResNet on CIFAR-10 | TODO | TODO | TODO | TODO |",
        "| PyTorch Geometric GNN | TODO | TODO | TODO | TODO |",
        "| Hugging Face BERT fine-tune | TODO | TODO | TODO | TODO |",
        "",
        "To add one: instrument its training loop with `td.auto` / `td.step`, run "
        "`torch-diverge run train.py --steps N -- <args>` on a GPU, keep `diagnosis.json` and "
        "`report.html` under `benchmarks/case_studies/<repo>/`, and record the wall-clock time from "
        "the start of the command to the verified fix.",
        "",
    ]


def main() -> None:
    lines = [
        "# Benchmark results",
        "",
        "Every number below is generated from a measurement file by `benchmarks/render_results.py`; "
        "none is estimated or typed by hand. Missing measurements are marked TODO.",
        "",
        *fixture_section(),
        *gpu_section(),
        *overhead_section(),
        *repos_section(),
    ]
    out = BENCH / "results.md"
    out.write_text("\n".join(lines), encoding="utf8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
