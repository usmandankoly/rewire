"""The freeze: fingerprints of everything fixed before the first call, and the
amendment log (Methods, Pre-specification; Supplementary Note 1; plan G11).

`write` records the SHA-256 of every frozen file in freeze/fingerprints.json.
`verify` recomputes them; classification and analysis refuse to run on any
difference. The freeze refuses to proceed without the origin audit, which the
Methods say precedes classification. `amend` appends a dated entry to
freeze/amendments.jsonl; an amendment never edits a fingerprint in place.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from rewire import provenance

FROZEN_GLOBS = (
    "sample/final_sample.csv", "sample/draw_settings.json", "sample/draw_plan.csv",
    "sample/finalise_by_stratum.csv", "sample/ranked_positives.csv", "sample/ranked_negatives.csv",
    "artifacts/inputs.parquet", "artifacts/assignments.csv", "artifacts/blocks.json",
    "prompts/templates.yaml", "lists/*.txt", "lists/*.csv",
    "cues/generated/*.json", "cues/reviewed/*.json", "cues/*.csv", "cues/*.sha256",
    "measures/*.csv", "audits/*.csv",
    "config/*.yaml", "uv.lock", "pyproject.toml",
    "code/rewire/**/*.py",
)
# The origin audit was withdrawn on 15 November 2026, before classification
# (study notebook; Methods, Creator origin), so it is not required.
REQUIRED = ("audits/negatives_audit.csv", "artifacts/inputs.parquet",
            "artifacts/assignments.csv", "artifacts/blocks.json", "cues/reviewed/australia.json",
            "measures/cfst.csv", "config/models.yaml")


def frozen_files(root: Path) -> list[Path]:
    files: set[Path] = set()
    for pattern in FROZEN_GLOBS:
        files.update(p for p in root.glob(pattern) if p.is_file() and not p.name.endswith(".provenance.json"))
    return sorted(files)


def missing_required(root: Path) -> list[str]:
    return [name for name in REQUIRED if not (root / name).is_file()]


def fingerprints(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): provenance.sha256_of(path) for path in frozen_files(root)}


def write(root: Path, note: str) -> Path:
    missing = missing_required(root)
    if missing:
        raise AssertionError("the freeze refuses to proceed; missing: " + ", ".join(missing))
    body = {"frozen_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "note": note, "files": fingerprints(root)}
    folder = root / "freeze"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "fingerprints.json"
    if path.is_file():
        raise AssertionError("freeze/fingerprints.json already exists; a change needs an amendment, not a new freeze")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(body, handle, indent=1, sort_keys=True)
        handle.write("\n")
    return path


def load(root: Path) -> dict:
    with open(root / "freeze" / "fingerprints.json", encoding="utf-8") as handle:
        return json.load(handle)


def amendments(root: Path) -> list[dict]:
    path = root / "freeze" / "amendments.jsonl"
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


FROZEN_ROOTS = frozenset(Path(pattern).parts[0] for pattern in FROZEN_GLOBS)


def withdrawable(name: str) -> bool:
    """Whether an amendment may withdraw this path's fingerprint.

    Only a path no glob covers. An amendment that names a file outside
    FROZEN_GLOBS records a fingerprint that `fingerprints` can never produce,
    and `verify` then reports it missing for the rest of the study; that
    happened on 19 November 2026, when amendment 20 named
    tests/test_descriptives.py. Withdrawal corrects such an entry without
    editing the log. It cannot reach a study file: a path under any frozen
    glob's own directory, and uv.lock and pyproject.toml, stay frozen whatever
    an amendment says, so this cannot be used to drop a prompt, a cue file, a
    measure, a config file or a line of code out of the freeze unnoticed.
    """
    parts = Path(name).parts
    return bool(parts) and parts[0] not in FROZEN_ROOTS


def effective_fingerprints(root: Path) -> dict[str, str]:
    """The frozen fingerprints, updated by every recorded amendment in order."""
    frozen = dict(load(root)["files"])
    for entry in amendments(root):
        frozen.update(entry.get("files", {}))
        for name in entry.get("withdrawn", []):
            if withdrawable(name):
                frozen.pop(name, None)
    return frozen


def refused_withdrawals(root: Path) -> list[str]:
    """Withdrawals an amendment asked for and the freeze did not allow."""
    return sorted({name for entry in amendments(root)
                   for name in entry.get("withdrawn", []) if not withdrawable(name)})


def verify(root: Path) -> list[str]:
    """Files that differ from, are missing from, or were added since the freeze
    (as amended). An empty list means the freeze holds."""
    frozen = effective_fingerprints(root)
    current = fingerprints(root)
    refused = [f"withdrawal refused, the file stays frozen: {name}"
               for name in refused_withdrawals(root)]
    problems = [f"changed: {name}" for name, digest in frozen.items() if current.get(name) not in (None, digest)]
    problems += [f"missing: {name}" for name in frozen if name not in current]
    problems += [f"added: {name}" for name in current if name not in frozen]
    return sorted(problems + refused)


def amend(root: Path, text: str, files: list[str] | None = None,
          withdrawn: list[str] | None = None) -> dict:
    """Record an amendment with the current fingerprints of the files it names."""
    entry = {"at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "text": text,
             "files": {name: provenance.sha256_of(root / name) for name in (files or []) if (root / name).is_file()}}
    if withdrawn:
        entry["withdrawn"] = list(withdrawn)
    folder = root / "freeze"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "amendments.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry
