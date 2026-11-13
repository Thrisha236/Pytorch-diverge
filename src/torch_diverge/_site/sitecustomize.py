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


def _run_the_sitecustomize_we_shadow() -> None:
    """Python imports only the first `sitecustomize` on sys.path. This one comes first, so run the
    next one (a conda, Colab or coverage hook) too, instead of silently replacing it."""
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        folder = os.path.abspath(entry or ".")
        if folder == here:
            continue
        path = os.path.join(folder, "sitecustomize.py")
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as handle:
                code = compile(handle.read(), path, "exec")
            exec(code, {"__name__": "sitecustomize", "__file__": path})  # noqa: S102
        except Exception as exc:  # noqa: BLE001
            print(f"torch-diverge: the sitecustomize at {path} failed: {exc}", file=sys.stderr)
        return


_run_the_sitecustomize_we_shadow()
