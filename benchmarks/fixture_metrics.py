"""Detection / localisation / classification / verification over the seeded-bug fixtures.

    python benchmarks/fixture_metrics.py     ->  benchmarks/fixture_metrics.json

Each case runs a fixture script twice and diagnoses the pair. Expectations are the ground
truth of the injected fault (what each fixture's docstring says). The op-level fixtures in
cause_train.py are CPU simulations of GPU behaviour, flagged "simulated" in the output; the
real-GPU results come from tests/gpu. Takes about 15 minutes.
"""

import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from _common import FIXTURES, ROOT, machine_info, save

from torch_diverge.verify import diagnose, record_run


@dataclass
class Case:
    name: str
    script: str
    args: list[str]
    step: int  # step at which the fault is injected
    cause: str
    verified: bool  # should the automatic fix check pass?
    op: str | None = None  # injected op (substring), when the fault is a single op
    module: str | None = None
    simulated: bool = False


CASES = [
    Case("workers", "cause_train.py", ["--cause", "workers"], 0, "DATA_WORKERS", True),
    Case("shuffle", "cause_train.py", ["--cause", "shuffle"], 0, "DATA_SHUFFLE", True),
    Case("seeding", "cause_train.py", ["--cause", "seeding"], 0, "SEEDING", True),
    Case("cudnn", "cause_train.py", ["--cause", "cudnn"], 0, "CUDNN_ALGO", True,
         "conv", "blk", True),
    Case("atomic", "cause_train.py", ["--cause", "atomic"], 0, "ATOMIC_ACCUM", True,
         "aten::index_add_", "blk", True),
    Case("atomic_raises", "cause_train.py", ["--cause", "atomic_raises"], 0, "ATOMIC_ACCUM",
         True, "aten::index_add_", "blk", True),
    Case("cublas", "cause_train.py", ["--cause", "cublas"], 0, "CUBLAS", True,
         "aten::addmm", "blk", True),
    Case("unknown", "cause_train.py", ["--cause", "unknown"], 0, "UNKNOWN_OP", False,
         "aten::mul", "blk", True),
    Case("noise_step_2", "noisy_train.py", ["--steps", "5", "--noise-step", "2"], 2,
         "UNKNOWN_OP", False, "aten::add", "noise"),
    Case("noise_step_4", "noisy_train.py", ["--steps", "6", "--noise-step", "4"], 4,
         "UNKNOWN_OP", False, "aten::add", "noise"),
]


def run_case(case: Case) -> dict[str, object]:
    cmd = [sys.executable, str(FIXTURES / case.script), *case.args]
    tmp = Path(tempfile.mkdtemp(prefix="td-bench-"))
    t0 = time.perf_counter()
    try:
        a = record_run(cmd, tmp / "A")
        b = record_run(cmd, tmp / "B")
        d = diagnose(a, b, cmd)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    c, v = d.classification, d.verification
    got = {
        "diverged": d.compare.diverged,
        "step": d.compare.step,
        "cause": c.cause.value if c else None,
        "op": c.op if c else None,
        "module": c.module if c else None,
        "verified": v.verified if v else None,
    }
    return {
        "case": asdict(case),
        "got": got,
        "detected": got["step"] == case.step,
        "localised": (
            None if case.op is None
            else bool(got["op"] and case.op in got["op"] and got["module"] == case.module)
        ),
        "cause_correct": got["cause"] == case.cause,
        "fix_check_as_expected": got["verified"] is case.verified,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    results = []
    for case in CASES:
        print(f"running {case.name} ...", flush=True)
        results.append(run_case(case))
        print(f"  {results[-1]['got']}", flush=True)
    save(ROOT / "benchmarks" / "fixture_metrics.json", {"machine": machine_info(), "results": results})


if __name__ == "__main__":
    main()
