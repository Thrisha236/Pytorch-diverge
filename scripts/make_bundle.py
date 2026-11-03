"""Zip the project for upload to Colab / Kaggle (there is no PyPI release before phase P8).

    python scripts/make_bundle.py        ->  dist/torch-diverge-bundle.zip

The bundle holds what the GPU notebook needs: the package source, the GPU tests and fixtures.
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["pyproject.toml", "README.md", "src", "tests/gpu", "tests/fixtures"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def main() -> None:
    out = ROOT / "dist" / "torch-diverge-bundle.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in INCLUDE:
            base = ROOT / item
            files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
            for path in files:
                rel = path.relative_to(ROOT)
                if SKIP_PARTS & set(rel.parts) or path.suffix in {".pyc", ".egg-info"}:
                    continue
                zf.write(path, rel.as_posix())
    print(f"wrote {out} ({out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
