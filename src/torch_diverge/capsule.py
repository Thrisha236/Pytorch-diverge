"""The Reproducibility Capsule: a portable, versioned export of a diagnosis.

A capsule is a zip file with a fixed, small set of members: a manifest, a README, the diagnosis
(`diagnosis.json`), and an `evidence/` folder holding the per-step fingerprints of both runs, the
environment records, the recorded settings, the causal analysis and the verification record. It
carries evidence, never material: no model weights or checkpoints, no batches or datasets, no
tensor values, no optimizer or RNG state, no training command or script arguments, and no absolute
paths (reduced to file names). It can be attached to an issue without sharing the training data.

Reading one is safe by construction. A capsule is never extracted and nothing in it is executed:
member names are checked against a whitelist before any member is read, sizes are bounded while
reading (a header cannot lie about them), links and duplicates are refused, every file is compared
with the hash in the manifest, and the manifest schema is validated. See docs/capsule.md.
"""

from __future__ import annotations

import hashlib
import json
import re
import stat
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from torch_diverge.fingerprint import HASH_VERSION
from torch_diverge.report.redact import redact_text
from torch_diverge.store import RunStore, StepRecord

SCHEMA_VERSION = "1.0"
_SUPPORTED_MAJOR, _SUPPORTED_MINOR = 1, 0

MAX_MEMBERS = 64
MAX_MEMBER_BYTES = 50_000_000
MAX_TOTAL_BYTES = 200_000_000
_MAX_RATIO = 200  # declared size / compressed size, beyond this a member is a bomb

_ALLOWED = re.compile(r"README\.txt|manifest\.json|diagnosis\.json|evidence/[A-Za-z0-9_.-]+\.jsonl?")
_META_KEYS = (
    "fingerprint_version", "fingerprint", "checkpoint_format", "ckpt_every", "capabilities",
    "dataloaders", "unhashable", "state_skipped", "outside_step_changes", "fix_applied",
)
EXCLUDED = [
    "model weights, checkpoints and optimizer or RNG state",
    "batches, datasets and tensor values (only fingerprints and magnitude statistics)",
    "the training command and script arguments",
    "absolute paths (reduced to file names)",
]


class FileEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str
    size: int


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str
    capsule_id: str
    created_utc: str
    tool_version: str
    fingerprint_version: int | None = None
    checkpoint_format: int | None = None
    runs: dict[str, str]
    status: str
    divergence_step: int | None = None
    cause: str | None = None
    outcome: str | None = None
    fix_verified: bool | None = None
    files: list[FileEntry]
    excluded: list[str]


class CapsuleReport(BaseModel):
    ok: bool
    problems: list[str] = []
    warnings: list[str] = []
    manifest: Manifest | None = None


# ------------------------------------------------------------------ scrubbing

_PREFIXED_PATH = re.compile(r"(?:[A-Za-z]:|~|\.)(?:[\\/][^\s\\/:\"'<>|]+)+")
_ABSOLUTE_PATH = re.compile(r"(?:[\\/][^\s\\/:\"'<>|]+){2,}")


def _clean(text: str) -> str:
    """Home and working directories replaced, then every remaining path reduced to its last name."""
    text = redact_text(text, enabled=True)
    for pattern in (_PREFIXED_PATH, _ABSOLUTE_PATH):
        text = pattern.sub(lambda m: re.split(r"[\\/]", m.group(0))[-1], text)
    return text


def _scrub(value: Any) -> Any:
    if isinstance(value, str):
        return _clean(value)
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items() if k not in ("command", "argv")}
    return value


def _dump(data: Any) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _capsule_id(entries: list[FileEntry]) -> str:
    text = "\n".join(f"{e.path}:{e.sha256}" for e in sorted(entries, key=lambda e: e.path))
    return _sha(text.encode("utf8"))[:32]


# ------------------------------------------------------------------ export


def _run_dirs(runs_dir: Path, diag: dict[str, Any]) -> dict[str, Path | None]:
    found: dict[str, Path | None] = {}
    for label, key in (("A", "run_a"), ("B", "run_b")):
        candidates = [runs_dir / label, Path(diag[key]) if diag.get(key) else None]
        found[label] = next((c for c in candidates if c is not None and c.is_dir()), None)
    return found


def export_capsule(runs_dir: str | Path, out: str | Path, include_steps: bool = True) -> Path:
    """Write a capsule for the diagnosis in `runs_dir` (the directory `torch-diverge run` wrote).

    `include_steps=False` leaves the per-step fingerprint files out (a smaller capsule that still
    carries the diagnosis and the verification record).
    """
    from torch_diverge import __version__
    from torch_diverge.verify import Diagnosis

    runs_dir = Path(runs_dir)
    diag_file = runs_dir / "diagnosis.json" if runs_dir.is_dir() else runs_dir
    if not diag_file.is_file():
        raise FileNotFoundError(f"no diagnosis.json in {runs_dir}; run `torch-diverge run` first")
    diagnosis = Diagnosis.model_validate_json(diag_file.read_text(encoding="utf8"))
    data = diagnosis.model_dump(mode="json")
    dirs = _run_dirs(diag_file.parent, data)
    data.update(run_a="A", run_b="B")

    members: dict[str, bytes] = {"diagnosis.json": _dump(_scrub(data))}
    run_ids: dict[str, str] = {}
    fingerprint_version: int | None = None
    checkpoint_format: int | None = None
    for label, run in dirs.items():
        seed = label.encode()
        if run is not None:
            store = RunStore(run)
            steps = store.read_steps()
            lines = b"".join((r.model_dump_json() + "\n").encode("utf8") for r in steps)
            seed += lines
            if include_steps and steps:
                members[f"evidence/steps_{label}.jsonl"] = lines
            if (run / "env.json").is_file():
                env = json.loads((run / "env.json").read_text(encoding="utf8"))
                members[f"evidence/env_{label}.json"] = _dump(_scrub(env))
                seed += _dump(env)
            if (run / "meta.json").is_file():
                meta = json.loads((run / "meta.json").read_text(encoding="utf8"))
                kept = {k: meta[k] for k in _META_KEYS if k in meta}
                members[f"evidence/meta_{label}.json"] = _dump(_scrub(kept))
                fingerprint_version = fingerprint_version or kept.get("fingerprint_version")
                checkpoint_format = checkpoint_format or kept.get("checkpoint_format")
        run_ids[label] = _sha(seed)[:16]
    causal = diagnosis.replay.causal if diagnosis.replay else None
    if causal is not None:
        members["evidence/causal.json"] = _dump(_scrub(causal.model_dump(mode="json")))
    if diagnosis.verification is not None:
        members["evidence/verification.json"] = _dump(
            _scrub(diagnosis.verification.model_dump(mode="json"))
        )
    members["README.txt"] = _README.encode("utf8")

    entries = [FileEntry(path=p, sha256=_sha(b), size=len(b)) for p, b in sorted(members.items())]
    cause = (
        diagnosis.classification.cause.value if diagnosis.classification
        else (diagnosis.compare.cause.value if diagnosis.compare.cause else None)
    )
    manifest = Manifest(
        schema_version=SCHEMA_VERSION, capsule_id=_capsule_id(entries),
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        tool_version=__version__, fingerprint_version=fingerprint_version,
        checkpoint_format=checkpoint_format, runs=run_ids, status=str(diagnosis.compare.status),
        divergence_step=diagnosis.compare.step, cause=cause,
        outcome=causal.outcome if causal else None,
        fix_verified=diagnosis.verification.fix_verified if diagnosis.verification else None,
        files=entries, excluded=EXCLUDED,
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, payload in [("manifest.json", _dump(manifest.model_dump(mode="json"))), *sorted(members.items())]:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, payload)
    return out


_README = """torch-diverge reproducibility capsule

This archive is evidence about a training-divergence diagnosis, not the training itself.

It contains: manifest.json (what is here, with SHA-256 hashes), diagnosis.json (the diagnosis:
first divergent step, operation-level evidence, cause, candidate-fix results), and evidence/ (per
step fingerprints of both runs, environment records, recorded settings, causal analysis and the
verification record).

It does not contain model weights, checkpoints, batches, datasets, tensor values, the training
command or script arguments, or absolute paths. It contains nothing to run: never execute anything
you find in an archive. Inspect it with `torch-diverge capsule inspect FILE` and check it with
`torch-diverge capsule validate FILE`; neither extracts or executes anything.
"""


# ------------------------------------------------------------------ validation


def _read_bounded(z: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    """The member's bytes, reading at most MAX_MEMBER_BYTES + 1 whatever its header claims."""
    with z.open(info) as handle:
        data = handle.read(MAX_MEMBER_BYTES + 1)
    if len(data) > MAX_MEMBER_BYTES:
        raise ValueError(f"{info.filename}: too large")
    return data


def _has_key(tree: Any, key: str) -> bool:
    if isinstance(tree, dict):
        return key in tree or any(_has_key(v, key) for v in tree.values())
    if isinstance(tree, list):
        return any(_has_key(v, key) for v in tree)
    return False


def _structure(z: zipfile.ZipFile) -> list[str]:
    problems: list[str] = []
    infos = z.infolist()
    if len(infos) > MAX_MEMBERS:
        return [f"too many members ({len(infos)}; at most {MAX_MEMBERS})"]
    seen: set[str] = set()
    total = 0
    for info in infos:
        name = info.filename
        if name in seen:
            problems.append(f"duplicate member {name!r}")
        seen.add(name)
        if not _ALLOWED.fullmatch(name):
            problems.append(f"unsafe or unexpected member name {name!r}")
            continue
        mode = info.external_attr >> 16
        if mode and stat.S_ISLNK(mode):
            problems.append(f"{name}: a link is not allowed")
        if info.file_size > MAX_MEMBER_BYTES:
            problems.append(f"{name}: too large ({info.file_size} bytes)")
        elif info.compress_size and info.file_size > 1_000_000 and (
            info.file_size / info.compress_size > _MAX_RATIO
        ):
            problems.append(f"{name}: compression ratio too high (a zip bomb)")
        total += info.file_size
    if total > MAX_TOTAL_BYTES:
        problems.append(f"total size too large ({total} bytes)")
    return problems


def _parse_manifest(raw: bytes, problems: list[str], warnings: list[str]) -> Manifest | None:
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        problems.append(f"manifest.json is not valid JSON: {exc}")
        return None
    if not isinstance(data, dict):
        problems.append("manifest.json must hold an object")
        return None
    version = data.get("schema_version")
    match = re.fullmatch(r"(\d+)\.(\d+)", version) if isinstance(version, str) else None
    if match is None:
        problems.append(f"manifest schema_version {version!r} is not of the form MAJOR.MINOR")
        return None
    major, minor = int(match.group(1)), int(match.group(2))
    if major != _SUPPORTED_MAJOR:
        problems.append(
            f"capsule schema version {version} is not supported "
            f"(this torch-diverge supports {_SUPPORTED_MAJOR}.x)"
        )
        return None
    unknown = sorted(set(data) - set(Manifest.model_fields))
    if unknown and minor > _SUPPORTED_MINOR:
        warnings.append(
            f"capsule schema {version} is newer than {SCHEMA_VERSION}; ignoring unknown "
            f"field(s): {', '.join(unknown)}"
        )
        data = {k: v for k, v in data.items() if k in Manifest.model_fields}
    elif unknown:
        problems.append(f"unknown field(s) in the manifest: {', '.join(unknown)}")
        return None
    try:
        return Manifest.model_validate(data)
    except ValidationError as exc:
        problems.append(
            "manifest does not match the schema: "
            + "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        )
        return None


def validate_capsule(path: str | Path) -> CapsuleReport:
    """Check a capsule without extracting or executing anything."""
    problems: list[str] = []
    warnings: list[str] = []
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        return CapsuleReport(ok=False, problems=[f"not a readable capsule: {exc}"])
    with z:
        problems += _structure(z)
        if problems:
            return CapsuleReport(ok=False, problems=problems)
        by_name = {i.filename: i for i in z.infolist()}
        if "manifest.json" not in by_name:
            return CapsuleReport(ok=False, problems=["manifest.json is missing"])
        try:
            manifest = _parse_manifest(_read_bounded(z, by_name["manifest.json"]), problems, warnings)
            if manifest is None:
                return CapsuleReport(ok=False, problems=problems, warnings=warnings)
            if manifest.fingerprint_version not in (None, HASH_VERSION):
                warnings.append(
                    f"recorded with fingerprint format {manifest.fingerprint_version}; this "
                    f"torch-diverge uses {HASH_VERSION}, so its hashes cannot be compared with "
                    "new runs"
                )
            listed = {e.path for e in manifest.files}
            for entry in manifest.files:
                if not _ALLOWED.fullmatch(entry.path) or entry.path == "manifest.json":
                    problems.append(f"manifest lists an unsafe or unexpected path {entry.path!r}")
                elif entry.path not in by_name:
                    problems.append(f"{entry.path}: listed in the manifest but missing")
                else:
                    payload = _read_bounded(z, by_name[entry.path])
                    if _sha(payload) != entry.sha256 or len(payload) != entry.size:
                        problems.append(f"{entry.path}: hash does not match the manifest")
                    elif entry.path.endswith((".json", ".jsonl")):
                        _check_content(entry.path, payload, problems)
            for name in sorted(set(by_name) - listed - {"manifest.json"}):
                problems.append(f"{name}: not listed in the manifest")
            if manifest.capsule_id != _capsule_id(manifest.files):
                problems.append("capsule_id does not match the listed files")
        except ValueError as exc:
            problems.append(str(exc))
        except (zipfile.BadZipFile, OSError, RuntimeError, zipfile.LargeZipFile) as exc:
            problems.append(f"unreadable member: {exc}")
    return CapsuleReport(ok=not problems, problems=problems, warnings=warnings, manifest=manifest)


def _check_content(name: str, payload: bytes, problems: list[str]) -> None:
    try:
        trees = (
            [json.loads(line) for line in payload.decode("utf8").splitlines() if line.strip()]
            if name.endswith(".jsonl") else [json.loads(payload)]
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        problems.append(f"{name}: not valid JSON ({exc})")
        return
    if any(_has_key(t, "command") or _has_key(t, "argv") for t in trees):
        problems.append(f"{name}: contains a command (capsules never carry executable commands)")


# ------------------------------------------------------------------ inspection


def inspect_capsule(path: str | Path) -> str:
    """A readable summary of a capsule. Nothing is extracted or executed; an invalid capsule is
    reported as such and none of its content is shown."""
    report = validate_capsule(path)
    if not report.ok or report.manifest is None:
        return "Capsule is NOT VALID, so its content is not shown:\n" + "\n".join(
            f"  - {p}" for p in report.problems
        )
    from torch_diverge.causal import format_chain
    from torch_diverge.report.terminal import verification_lines
    from torch_diverge.verify import Diagnosis

    m = report.manifest
    with zipfile.ZipFile(path) as z:
        diagnosis = Diagnosis.model_validate_json(
            _read_bounded(z, z.getinfo("diagnosis.json")).decode("utf8")
        )
    lines = [
        (
            f"torch-diverge capsule {m.capsule_id} (schema {m.schema_version}, "
            f"created {m.created_utc}, torch-diverge {m.tool_version})"
        ),
        f"Runs: A {m.runs.get('A')}, B {m.runs.get('B')}; fingerprint format {m.fingerprint_version}",
        f"Comparison: {m.status}"
        + (f", first divergence at step {m.divergence_step}" if m.divergence_step is not None else ""),
    ]
    if diagnosis.compare.differing_fields:
        lines.append("Differing records: " + ", ".join(diagnosis.compare.differing_fields))
    if diagnosis.classification:
        c = diagnosis.classification
        lines.append(f"Cause: {c.cause.value}. {c.evidence}")
        if c.op or c.module:
            lines.append(f"Operation: {c.op or '?'} in {c.module or '?'} ({c.attribution or 'n/a'})")
    if diagnosis.replay and diagnosis.replay.causal:
        lines += format_chain(diagnosis.replay.causal)
    if diagnosis.verification:
        v = diagnosis.verification
        verdict = {True: "yes", False: "no", None: "not applicable"}[v.fix_verified]
        lines.append(f"Fix verified: {verdict}. {v.detail}")
        lines += [f"  {line}" for line in verification_lines(v)]
    lines.append(f"Files: {len(m.files)} (every hash checked)")
    lines.append("Excluded: " + "; ".join(m.excluded))
    lines += [f"Warning: {w}" for w in report.warnings]
    return "\n".join(lines)


__all__ = [
    "SCHEMA_VERSION", "CapsuleReport", "Manifest", "StepRecord", "export_capsule",
    "inspect_capsule", "validate_capsule",
]
