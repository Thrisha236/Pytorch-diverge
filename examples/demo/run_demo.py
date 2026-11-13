"""The complete demonstration, in one command:

    python examples/demo/run_demo.py [--out demo_out]

It trains the same small CNN twice under torch-diverge in two scenarios, writes the reports, exports
a capsule, checks it, and tests several candidate fixes side by side. Every step is a real
subprocess; nothing is mocked. See docs/demo.md for what the output means.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def cli(*args: str) -> int:
    """Run a torch-diverge command and show its output."""
    command = [sys.executable, "-m", "torch_diverge", *args]
    print("\n$ torch-diverge " + " ".join(args), flush=True)
    return subprocess.run(command, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("demo_out"))
    args = parser.parse_args()
    out: Path = args.out
    script = str(HERE / "train_demo.py")

    print("=== 1. A controlled seeding bug: the weights are initialised without a seed ===")
    code_seed = cli("run", script, "--steps", "5", "--out", str(out / "seed_bug"), "--", "--bug", "seed")

    print("\n=== 2. A controlled non-deterministic kernel at step 3 ===")
    capsule = out / "kernel_bug" / "case.tdcapsule"
    code_kernel = cli(
        "run", script, "--steps", "6", "--out", str(out / "kernel_bug"), "--capsule", str(capsule),
        "--", "--bug", "kernel", "--bug-step", "3",
    )

    print("\n=== 3. The capsule: check it and read it without extracting anything ===")
    cli("capsule", "validate", str(capsule))
    cli("capsule", "inspect", str(capsule))

    print("\n=== 4. Candidate fixes for the kernel bug, tested side by side ===")
    from torch_diverge.fixes import Fix
    from torch_diverge.verify import verify_hypotheses

    records = verify_hypotheses(
        out / "kernel_bug" / "A",
        [sys.executable, script, "--bug", "kernel", "--bug-step", "3"],
        {"seed_everything": Fix(seed_everything=True),
         "deterministic_algorithms": Fix(deterministic_algorithms=True)},
        max_steps=6,
    )
    for r in records:
        print(f"  {r.name}: fix_verified={r.fix_verified} full_run={r.full_run_result} - {r.detail}")

    print(f"\nReports: {out / 'seed_bug' / 'report.html'}   {out / 'kernel_bug' / 'report.html'}")
    print(f"Exit codes of the two `run` commands: {code_seed} and {code_kernel} (1 = the runs diverge)")
    return 0 if (code_seed, code_kernel) == (1, 1) else 2


if __name__ == "__main__":
    raise SystemExit(main())
