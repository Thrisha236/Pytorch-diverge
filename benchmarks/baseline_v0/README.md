# Frozen baseline v0

Copies of the measurement outputs exactly as they were at commit `23802d5`, taken in Phase P0.5
**before any code change**. They are the reference for later phases, which change the fingerprint
hash format (P1), the checkpoint format (P2) and the result model (P5) and will therefore regenerate
the live files in `benchmarks/`. Do not edit or regenerate these three files.

| File | SHA-256 (first 16 hex) | Measured |
|---|---|---|
| `fixture_metrics.json` | `dd8dd2efa3c0d5d6` | 2026-11-03, CPU, torch 2.15.0+cpu |
| `overhead.json` | `dd2a6ffc73ba12a6` | 2026-11-03, CPU, synthetic MLP |
| `results.md` | `5e56a821b5c2e4eb` | rendered from the two files above plus `tests/gpu/results/` |

The hashes were computed on the files as checked out on Windows, which uses CRLF line endings; the
same files with LF endings (as on Linux) give different SHA-256 values although the content is the
same. The real-GPU evidence is already frozen in `tests/gpu/results/` and was not copied.

What these files are: measurements of the pre-P1 code. Their hash values and "fix verified" flags use
the old definitions described in `docs/IMPROVEMENT_AUDIT.md` (findings C-02, H-05, M-01).
