# Project: torch-diverge — see SPEC.md (source of truth)

## Rules
- Build ONLY the current phase from SPEC.md §8. Stop when its acceptance criteria pass.
- Write tests first for every new function; run `pytest -q` and `ruff check` before finishing.
- Never fabricate benchmark numbers or results; leave TODO placeholders instead.
- All private PyTorch API usage lives in src/torch_diverge/recorder/dispatch.py only.
- Keep the public API exactly as in SPEC.md §3 unless I approve a change.
- CPU tests must pass without a GPU; GPU tests are marked @pytest.mark.gpu.
- Small, reviewable commits with clear messages, one per logical change.
- If a spec detail is ambiguous, ask me before choosing.

## Commands
- install: pip install -e ".[dev]"
- test: pytest -q -m "not gpu"
- lint: ruff check . && mypy src
