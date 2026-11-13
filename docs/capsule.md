# Reproducibility capsule

A capsule is one `.tdcapsule` file (a zip) that carries the evidence of a diagnosis so it can be
attached to an issue or sent to a colleague without sending the model, the data, or anything
executable.

```bash
torch-diverge run train.py --steps 30 --out runs --capsule runs/case.tdcapsule -- --lr 0.01
torch-diverge capsule export runs --out case.tdcapsule     # from an existing runs directory (--no-steps leaves out per-step fingerprints)
torch-diverge capsule validate case.tdcapsule              # check structure and every hash
torch-diverge capsule inspect case.tdcapsule               # read the findings, extract nothing
```

## Contents

| Member | Holds |
|---|---|
| `manifest.json` | schema version, capsule id, run ids, creation time, torch-diverge version, fingerprint version, every member with its SHA-256 and size |
| `diagnosis.json` | comparison, classification, replay result and verification record (command and argv removed, text redacted) |
| `evidence/steps_A.jsonl`, `steps_B.jsonl` | per-step fingerprints and statistics of each run (unless `--no-steps`) |
| `evidence/env_*.json`, `meta_*.json` | environment records and a whitelist of run metadata |
| `evidence/causal.json`, `verification.json` | operation-level evidence and the candidate-fix record, when present |
| `README.txt` | a plain-text note that nothing inside is to be executed |

The capsule id is derived from the contents, so identical evidence gives an identical id.

## Never included

Model weights and checkpoints, optimizer and RNG state, batches and datasets, tensor values (only
fingerprints and magnitude statistics), the training command and script arguments, and absolute
paths (reduced to file names). Text fields are redacted as in the reports.

## Safety of reading one

`validate` and `inspect` never extract the archive and never execute anything in it. Before any
member is read they refuse:

- names that are absolute, contain `..`, backslashes, drive letters or `~`;
- symbolic-link members, duplicate names, members not on the whitelist;
- more members, or more declared/actual uncompressed bytes, than the limits (zip-bomb guard);
- files whose hash or size differs from the manifest, listed files that are missing, unlisted files;
- a manifest that is malformed, or whose capsule id does not match its contents;
- a command or executable field anywhere in the evidence.

## Schema versions

`schema` is `major.minor`. A different major version is refused. A newer minor version is read, with
a warning that fields may be ignored. A malformed version is refused.

## Limits

A capsule is evidence, not a reproduction kit: to reproduce, the recipient needs your code. The hashes
prove that the evidence was not altered after export; they do not prove who created it (there is no
signature).
