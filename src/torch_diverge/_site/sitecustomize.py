"""Applies a torch-diverge fix at interpreter startup, in the script and in spawned workers.

torch-diverge puts this directory on PYTHONPATH only for fix-verification and probe runs.
"""

import os
import sys

if os.environ.get("TORCH_DIVERGE_FIX"):
    try:
        from torch_diverge.fixes import apply_from_env

        apply_from_env(startup=True)
    except Exception as exc:  # noqa: BLE001  never break interpreter startup
        print(f"torch-diverge: could not apply the fix: {exc}", file=sys.stderr)
