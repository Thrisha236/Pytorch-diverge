from pathlib import Path

import toy
from rich.console import Console

from torch_diverge.causes import Cause
from torch_diverge.classify import Classification
from torch_diverge.compare import CompareResult, step_table
from torch_diverge.report import (
    headline,
    load_diagnosis,
    print_diagnosis,
    render_html,
    save_diagnosis,
)
from torch_diverge.store import RunStore
from torch_diverge.verify import Diagnosis, Verification


def _op_diag(module: str = "model.gnn.conv2", **kw: object) -> Diagnosis:
    return Diagnosis(
        compare=CompareResult(diverged=True, step=7, differing_fields=["param_hash"],
                              needs_replay=True, steps_compared=10),
        classification=Classification(
            cause=Cause.ATOMIC_ACCUM,
            evidence="aten::index_add_ is an accumulation op.",
            suggested_fix="Call torch.use_deterministic_algorithms(True).",
            step=7, module=module, op="aten::index_add_",
            stack=["train.py:12 in forward"],
        ),
        verification=Verification(
            verified=True, method="replay the step twice with the fix", detail="Bitwise identical."
        ),
        **kw,  # type: ignore[arg-type]
    )


def _text(d: Diagnosis) -> str:
    console = Console(record=True, width=200)
    print_diagnosis(console, d)
    return console.export_text()


def test_headline_identical() -> None:
    d = Diagnosis(compare=CompareResult(diverged=False, steps_compared=10))
    assert "bitwise identical" in headline(d) and "10" in headline(d)


def test_headline_op_level() -> None:
    h = headline(_op_diag())
    assert "step 7" in h and "model.gnn.conv2" in h and "aten::index_add_" in h
    assert "ATOMIC_ACCUM" in h and "verified" in h.lower()


def test_headline_unverified_and_data_causes() -> None:
    d = _op_diag()
    assert d.verification is not None
    d.verification.verified = False
    assert "not verified" in headline(d).lower()
    data = Diagnosis(
        compare=CompareResult(diverged=True, step=0, cause=Cause.DATA),
        classification=Classification(cause=Cause.DATA_SHUFFLE, evidence="e", suggested_fix="f", step=0),
    )
    h = headline(data)
    assert "step 0" in h and "DATA_SHUFFLE" in h and " in " not in h.split("Cause")[0]


def test_terminal_has_all_sections() -> None:
    text = _text(_op_diag())
    for needle in ("First divergence at step 7", "model.gnn.conv2", "aten::index_add_",
                   "ATOMIC_ACCUM", "use_deterministic_algorithms", "train.py:12", "verified"):
        assert needle in text, needle


def test_terminal_reports_env_and_note() -> None:
    d = Diagnosis(
        compare=CompareResult(diverged=True, step=1, cause=Cause.ENV,
                              env_diff={"torch": ("2.0", "2.1")}),
        classification=Classification(cause=Cause.ENV, evidence="e", suggested_fix="f"),
        note="did not reproduce",
    )
    text = _text(d)
    assert "torch" in text and "2.0" in text and "did not reproduce" in text


def test_html_is_self_contained_and_escaped() -> None:
    html = render_html(_op_diag(module="<script>alert(1)</script>"))
    assert html.lstrip().lower().startswith("<!doctype html")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>alert(1)" not in html
    assert "http://" not in html and "https://" not in html
    for needle in ("step 7", "ATOMIC_ACCUM", "aten::index_add_", "train.py:12"):
        assert needle in html, needle


def test_html_identical_runs() -> None:
    html = render_html(Diagnosis(compare=CompareResult(diverged=False, steps_compared=4)))
    assert "bitwise identical" in html


def test_step_table_and_html_rows(tmp_path: Path) -> None:
    toy.run(tmp_path / "A", steps=4, seed=0)
    toy.run(tmp_path / "B", steps=4, seed=1)
    rows = step_table(RunStore(tmp_path / "A").read_steps(), RunStore(tmp_path / "B").read_steps())
    assert [r.step for r in rows] == [0, 1, 2, 3]
    assert rows[0].differing and "rng_hash" in rows[0].differing
    d = _op_diag(run_a=str(tmp_path / "A"), run_b=str(tmp_path / "B"))
    html = render_html(d)
    assert html.count("<tr") >= 5  # header + 4 steps


def test_save_load_roundtrip(tmp_path: Path) -> None:
    d = _op_diag()
    path = save_diagnosis(d, tmp_path / "diagnosis.json")
    assert load_diagnosis(path) == d
    assert load_diagnosis(tmp_path) == d  # a directory works too
