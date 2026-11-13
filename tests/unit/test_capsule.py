"""The Reproducibility Capsule: a portable, versioned diagnostic export that carries evidence
(fingerprints, causal analysis, verification record) and nothing executable or private.

Reading a capsule never extracts or executes anything: names are validated before any member is
read, sizes are bounded while reading, and every file is checked against the manifest's hashes.
"""

from __future__ import annotations

import hashlib
import json
import stat
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
import torch
from test_run_integrity import _make_run
from typer.testing import CliRunner

from torch_diverge.capsule import (
    SCHEMA_VERSION,
    Manifest,
    export_capsule,
    inspect_capsule,
    validate_capsule,
)
from torch_diverge.causes import Cause
from torch_diverge.classify import Classification
from torch_diverge.cli import app
from torch_diverge.compare import CompareResult
from torch_diverge.fixes import Fix
from torch_diverge.report import save_diagnosis
from torch_diverge.store import RunStore
from torch_diverge.verify import Diagnosis, Hypothesis, Verification

HOME = str(Path.home())


def make_runs(tmp_path: Path) -> Path:
    """A `torch-diverge run` output directory: A/, B/ and diagnosis.json, with private-looking data."""
    out = tmp_path / "runs"
    for side in ("A", "B"):
        run = _make_run(out / side, [0, 1, 2], param_hash="p" + side)
        RunStore(run).write_meta({
            "fingerprint_version": 3, "checkpoint_format": 2, "ckpt_every": 1,
            "command": [sys.executable, f"{HOME}/secret_project/train.py", "--api-key=abc123"],
            "capabilities": [{"name": "device", "status": "supported", "detail": "CPU"}],
        })
        RunStore(run).save_checkpoint(0, {"step": 0, "model": {"w": torch.ones(64, 64)}, "batch": torch.ones(8)})
    hyp = Hypothesis(name="fix", cause="SEEDING", fix=Fix(seed_everything=True), fix_verified=True,
                     candidate_fix_applied=True, full_run_match=True, full_run_result="identical")
    d = Diagnosis(
        compare=CompareResult(diverged=True, step=1, differing_fields=["param_hash"], needs_replay=True),
        classification=Classification(
            cause=Cause.SEEDING, evidence="RNG state differs", suggested_fix="seed everything", step=1,
            stack=[f"{HOME}\\secret_project\\train.py:40 in forward", f"{HOME}/secret_project/model.py:8 in step"],
        ),
        verification=Verification(
            verified=True, method="m", detail="d", cause_confirmed="confirmed",
            candidate_fix_applied=True, full_run_match=True, fix_verified=True, hypotheses=[hyp],
        ),
        note=f"see {HOME}/secret_project/runs",
        run_a=str(out / "A"), run_b=str(out / "B"),
        command=[sys.executable, f"{HOME}/secret_project/train.py", "--api-key=abc123"],
    )
    save_diagnosis(d, out / "diagnosis.json")
    return out


def names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        return z.namelist()


def read(path: Path, member: str) -> str:
    with zipfile.ZipFile(path) as z:
        return z.read(member).decode("utf8")


def rewrite(path: Path, edit: Any) -> Path:
    """Copy `path` with `edit(members: dict[str, bytes])` applied, keeping the manifest as is."""
    with zipfile.ZipFile(path) as z:
        members = {n: z.read(n) for n in z.namelist()}
    edit(members)
    out = path.with_name("edited-" + path.name)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in members.items():
            z.writestr(n, data)
    return out


@pytest.fixture
def capsule(tmp_path: Path) -> Path:
    return export_capsule(make_runs(tmp_path), tmp_path / "case.tdcapsule")


# ------------------------------------------------------------------ what goes in, what stays out


def test_the_capsule_holds_the_evidence_files(capsule: Path) -> None:
    got = set(names(capsule))
    assert {"manifest.json", "README.txt", "diagnosis.json", "evidence/steps_A.jsonl",
            "evidence/steps_B.jsonl", "evidence/env_A.json", "evidence/env_B.json",
            "evidence/meta_A.json", "evidence/meta_B.json", "evidence/verification.json"} <= got


def test_nothing_private_or_executable_is_included(capsule: Path) -> None:
    got = names(capsule)
    assert not any("ckpt" in n or n.endswith((".pt", ".pth", ".py", ".sh", ".exe", ".dll")) for n in got)
    blob = "".join(read(capsule, n) for n in got)
    assert "abc123" not in blob and "--api-key" not in blob  # script arguments
    assert "secret_project" not in blob or "train.py" in blob  # paths reduced to file names
    assert HOME not in blob and HOME.replace("\\", "/") not in blob
    assert '"command"' not in blob and sys.executable not in blob
    assert capsule.stat().st_size < 200_000  # a 64x64 weight tensor and a batch were not packed


def test_the_diagnosis_keeps_its_meaning_without_the_command_or_paths(capsule: Path) -> None:
    d = json.loads(read(capsule, "diagnosis.json"))
    assert "command" not in d and d["run_a"] == "A" and d["run_b"] == "B"
    assert d["classification"]["cause"] == "SEEDING" and d["verification"]["fix_verified"] is True
    assert d["classification"]["stack"] == ["train.py:40 in forward", "model.py:8 in step"]
    assert d["note"] == "see runs"


def test_the_recorded_meta_drops_the_command_but_keeps_the_settings(capsule: Path) -> None:
    meta = json.loads(read(capsule, "evidence/meta_A.json"))
    assert "command" not in meta and meta["fingerprint_version"] == 3 and meta["capabilities"]


def test_the_step_records_are_fingerprints_and_losses_only(capsule: Path) -> None:
    rows = [json.loads(line) for line in read(capsule, "evidence/steps_A.jsonl").splitlines()]
    assert [r["step"] for r in rows] == [0, 1, 2]
    assert set(rows[0]) == {"step", "loss", "batch_hash", "rng_hash", "param_hash", "grad_hash",
                            "optimizer_state_hash", "wall_time", "extra_state_hash"}


def test_steps_can_be_left_out(tmp_path: Path) -> None:
    path = export_capsule(make_runs(tmp_path), tmp_path / "small.tdcapsule", include_steps=False)
    assert not any(n.startswith("evidence/steps_") for n in names(path))
    assert validate_capsule(path).ok


def test_export_needs_a_diagnosis(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="diagnosis.json"):
        export_capsule(tmp_path / "empty", tmp_path / "x.tdcapsule")


# ------------------------------------------------------------------ the manifest


def test_the_manifest_is_versioned_and_describes_the_case(capsule: Path) -> None:
    m = json.loads(read(capsule, "manifest.json"))
    assert m["schema_version"] == SCHEMA_VERSION == "1.0"
    assert m["fingerprint_version"] == 3 and m["divergence_step"] == 1 and m["cause"] == "SEEDING"
    assert m["fix_verified"] is True and m["tool_version"]
    assert set(m["runs"]) == {"A", "B"} and all(len(v) == 16 for v in m["runs"].values())
    assert len(m["capsule_id"]) == 32 and m["created_utc"].endswith("Z")
    assert {f["path"] for f in m["files"]} == set(names(capsule)) - {"manifest.json"}
    assert m["excluded"] and any("weights" in e for e in m["excluded"])


def test_an_untouched_capsule_validates(capsule: Path) -> None:
    report = validate_capsule(capsule)
    assert report.ok and report.problems == [] and isinstance(report.manifest, Manifest)


def test_the_same_inputs_give_the_same_capsule_id(tmp_path: Path) -> None:
    out = make_runs(tmp_path)
    a = validate_capsule(export_capsule(out, tmp_path / "a.tdcapsule")).manifest
    b = validate_capsule(export_capsule(out, tmp_path / "b.tdcapsule")).manifest
    assert a is not None and b is not None and a.capsule_id == b.capsule_id


# ------------------------------------------------------------------ integrity


def test_a_modified_file_is_detected(capsule: Path) -> None:
    edited = rewrite(capsule, lambda m: m.__setitem__("diagnosis.json", m["diagnosis.json"] + b" "))
    report = validate_capsule(edited)
    assert not report.ok and any("diagnosis.json" in p and "hash" in p for p in report.problems)


def test_a_missing_file_is_detected(capsule: Path) -> None:
    edited = rewrite(capsule, lambda m: m.pop("evidence/steps_A.jsonl"))
    assert any("missing" in p and "steps_A" in p for p in validate_capsule(edited).problems)


def test_an_unlisted_file_is_detected(capsule: Path) -> None:
    edited = rewrite(capsule, lambda m: m.__setitem__("evidence/extra.json", b"{}"))
    assert any("not listed" in p for p in validate_capsule(edited).problems)


def test_a_tampered_manifest_hash_is_detected(capsule: Path) -> None:
    def edit(m: dict[str, bytes]) -> None:
        data = json.loads(m["manifest.json"])
        data["files"][0]["sha256"] = "0" * 64
        m["manifest.json"] = json.dumps(data).encode()

    assert not validate_capsule(rewrite(capsule, edit)).ok


def test_a_changed_capsule_id_is_detected(capsule: Path) -> None:
    def edit(m: dict[str, bytes]) -> None:
        data = json.loads(m["manifest.json"])
        data["capsule_id"] = "f" * 32
        m["manifest.json"] = json.dumps(data).encode()

    assert any("capsule_id" in p for p in validate_capsule(rewrite(capsule, edit)).problems)


# ------------------------------------------------------------------ hostile archives


def crafted(tmp_path: Path, entries: dict[str, bytes], info: dict[str, Any] | None = None) -> Path:
    path = tmp_path / "hostile.tdcapsule"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in entries.items():
            zi = zipfile.ZipInfo(name)
            for key, value in (info or {}).get(name, {}).items():
                setattr(zi, key, value)
            z.writestr(zi, data)
    return path


@pytest.mark.parametrize("bad", [
    "../escape.json", "evidence/../../escape.json", "/etc/passwd", "C:/Windows/x.json",
    "evidence\\..\\x.json", "evidence/a.py", "evil.py", "evidence/sub/dir.json", "manifest.json/../x",
    "~/x.json", "evidence/", "diagnosis.JSON",
])
def test_unsafe_or_unexpected_member_names_are_refused_before_anything_is_read(
    tmp_path: Path, bad: str
) -> None:
    path = crafted(tmp_path, {"manifest.json": b"{}", bad: b"payload"})
    report = validate_capsule(path)
    assert not report.ok and any("unsafe or unexpected" in p for p in report.problems)
    assert list(tmp_path.glob("**/escape.json")) == [] and not (tmp_path.parent / "escape.json").exists()


def test_a_symbolic_link_member_is_refused(tmp_path: Path) -> None:
    link = {"evidence/link.json": {"external_attr": (stat.S_IFLNK | 0o777) << 16}}
    path = crafted(tmp_path, {"manifest.json": b"{}", "evidence/link.json": b"/etc/passwd"}, link)
    assert any("link" in p for p in validate_capsule(path).problems)


def test_a_zip_bomb_is_refused_without_inflating_it(tmp_path: Path) -> None:
    path = tmp_path / "bomb.tdcapsule"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", b"{}")
        z.writestr("evidence/big.json", b"0" * 120_000_000)
    report = validate_capsule(path)
    assert not report.ok and any("too large" in p or "compression ratio" in p for p in report.problems)


def test_a_header_that_lies_about_the_size_is_still_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("torch_diverge.capsule.MAX_MEMBER_BYTES", 1000)
    path = crafted(tmp_path, {"manifest.json": b"{}", "evidence/steps_A.jsonl": b"x" * 5000})
    assert any("too large" in p for p in validate_capsule(path).problems)


def test_too_many_members_are_refused(tmp_path: Path) -> None:
    path = crafted(tmp_path, {"manifest.json": b"{}", **{f"evidence/f{i}.json": b"{}" for i in range(80)}})
    assert any("too many" in p for p in validate_capsule(path).problems)


def test_duplicate_members_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "dup.tdcapsule"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("manifest.json", b"{}")
        z.writestr("manifest.json", b'{"schema_version": "1.0"}')
    assert any("duplicate" in p for p in validate_capsule(path).problems)


@pytest.mark.parametrize("content", [b"", b"not a zip", b"PK\x03\x04garbage"])
def test_files_that_are_not_capsules_are_reported_not_crashed_on(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "x.tdcapsule"
    path.write_bytes(content)
    report = validate_capsule(path)
    assert not report.ok and report.manifest is None
    assert validate_capsule(tmp_path / "missing.tdcapsule").problems


def test_a_capsule_cannot_smuggle_a_command_even_with_consistent_hashes(
    tmp_path: Path, capsule: Path
) -> None:
    """An attacker who also fixes the manifest hashes still cannot add a command."""
    from torch_diverge.capsule import FileEntry, _capsule_id

    def edit(m: dict[str, bytes]) -> None:
        d = json.loads(m["diagnosis.json"])
        d["command"] = ["python", "evil.py"]
        m["diagnosis.json"] = json.dumps(d).encode()
        manifest = json.loads(m["manifest.json"])
        for entry in manifest["files"]:
            entry["sha256"] = hashlib.sha256(m[entry["path"]]).hexdigest()
            entry["size"] = len(m[entry["path"]])
        manifest["capsule_id"] = _capsule_id([FileEntry(**e) for e in manifest["files"]])
        m["manifest.json"] = json.dumps(manifest).encode()

    report = validate_capsule(rewrite(capsule, edit))
    assert not report.ok and report.problems == [
        "diagnosis.json: contains a command (capsules never carry executable commands)"
    ]


def test_inspecting_never_creates_files_or_extracts(tmp_path: Path, capsule: Path) -> None:
    before = sorted(p.name for p in tmp_path.rglob("*"))
    text = inspect_capsule(capsule)
    assert sorted(p.name for p in tmp_path.rglob("*")) == before
    assert "SEEDING" in text and "step 1" in text and "fix verified" in text.lower()


def test_inspecting_an_invalid_capsule_says_why_and_shows_no_content(tmp_path: Path, capsule: Path) -> None:
    edited = rewrite(capsule, lambda m: m.__setitem__("diagnosis.json", b'{"classification": "SECRET"}'))
    text = inspect_capsule(edited)
    assert "NOT VALID" in text and "SECRET" not in text


# ------------------------------------------------------------------ schema compatibility


def _with_manifest(capsule: Path, change: Any) -> Path:
    def edit(m: dict[str, bytes]) -> None:
        data = json.loads(m["manifest.json"])
        change(data)
        m["manifest.json"] = json.dumps(data).encode()

    return rewrite(capsule, edit)


def test_a_newer_major_version_is_refused_with_a_clear_message(capsule: Path) -> None:
    report = validate_capsule(_with_manifest(capsule, lambda d: d.update(schema_version="2.0")))
    assert not report.ok and any("schema version 2.0" in p and "supports 1.x" in p for p in report.problems)


def test_an_older_major_version_is_refused_too(capsule: Path) -> None:
    report = validate_capsule(_with_manifest(capsule, lambda d: d.update(schema_version="0.9")))
    assert not report.ok and any("schema version 0.9" in p for p in report.problems)


def test_a_newer_minor_version_is_read_with_a_warning_and_unknown_fields_dropped(capsule: Path) -> None:
    report = validate_capsule(
        _with_manifest(capsule, lambda d: d.update(schema_version="1.7", future_field={"x": 1}))
    )
    assert report.ok and any("1.7" in w and "future_field" in w for w in report.warnings)


def test_an_unknown_field_in_a_current_version_manifest_is_a_problem(capsule: Path) -> None:
    report = validate_capsule(_with_manifest(capsule, lambda d: d.update(surprise=1)))
    assert not report.ok and any("surprise" in p for p in report.problems)


@pytest.mark.parametrize("version", ["", "1", "one.two", "1.0.0", None, 1.0])
def test_a_malformed_version_is_refused(capsule: Path, version: Any) -> None:
    report = validate_capsule(_with_manifest(capsule, lambda d: d.update(schema_version=version)))
    assert not report.ok and any("schema_version" in p for p in report.problems)


def test_a_manifest_missing_a_required_field_is_refused(capsule: Path) -> None:
    report = validate_capsule(_with_manifest(capsule, lambda d: d.pop("capsule_id")))
    assert not report.ok and any("capsule_id" in p for p in report.problems)


def test_a_different_fingerprint_format_is_noted_not_hidden(capsule: Path) -> None:
    report = validate_capsule(_with_manifest(capsule, lambda d: d.update(fingerprint_version=2)))
    assert any("fingerprint format 2" in w for w in report.warnings)


# ------------------------------------------------------------------ the command line


def test_the_cli_exports_inspects_and_validates(tmp_path: Path) -> None:
    out = make_runs(tmp_path)
    target = tmp_path / "cli.tdcapsule"
    runner = CliRunner()
    res = runner.invoke(app, ["capsule", "export", str(out), "--out", str(target)])
    assert res.exit_code == 0 and target.exists() and "capsule_id" in res.output.lower().replace(" ", "_")
    res = runner.invoke(app, ["capsule", "validate", str(target)])
    assert res.exit_code == 0 and "valid" in res.output.lower()
    res = runner.invoke(app, ["capsule", "inspect", str(target)])
    assert res.exit_code == 0 and "SEEDING" in res.output and "Excluded" in res.output


def test_the_cli_reports_an_invalid_capsule_with_exit_code_2(tmp_path: Path, capsule: Path) -> None:
    edited = rewrite(capsule, lambda m: m.__setitem__("diagnosis.json", b"{}"))
    runner = CliRunner()
    assert runner.invoke(app, ["capsule", "validate", str(edited)]).exit_code == 2
    assert runner.invoke(app, ["capsule", "inspect", str(edited)]).exit_code == 2
    assert runner.invoke(app, ["capsule", "export", str(tmp_path / "nowhere")]).exit_code == 2


def test_the_existing_commands_are_unchanged() -> None:
    res = CliRunner().invoke(app, ["--help"])
    for command in ("run", "compare", "replay", "report", "capsule"):
        assert command in res.output
    assert "--capsule" in CliRunner().invoke(app, ["run", "--help"]).output


def test_the_hash_of_a_file_is_the_one_in_the_manifest(capsule: Path) -> None:
    m = json.loads(read(capsule, "manifest.json"))
    entry = next(f for f in m["files"] if f["path"] == "diagnosis.json")
    data = read(capsule, "diagnosis.json").encode("utf8")
    assert entry["sha256"] == hashlib.sha256(data).hexdigest() and entry["size"] == len(data)
