"""python -m rewire check: the data match the run specification (step 2 of the
execution order).

READS the master file and the sample. WRITES results/check_report.json with
its provenance record, and nothing else. It prints every specification check,
then an observed section: the sample's columns, the values of its marker
columns, the per-stratum counts, and an inventory of the sample folder and
the cue files, so later stages can be written against what is actually there.

Exit status 0 only if every check passes.
"""
from __future__ import annotations

import json
from pathlib import Path

from rewire import config, provenance
from rewire.data import load


def _root(argv: list[str]) -> Path:
    if "--root" in argv:
        return Path(argv[argv.index("--root") + 1]).resolve()
    return config.REPO_ROOT


def folder_inventory(folder: Path, max_header: int = 110) -> list[str]:
    """Name, size and, for a small text file, the header line of every file."""
    lines = []
    if not folder.is_dir():
        return [f"  (missing: {folder})"]
    for path in sorted(folder.iterdir()):
        if path.is_dir():
            n = sum(1 for _ in path.iterdir())
            lines.append(f"  {path.name}/  ({n} entries)")
            continue
        size = path.stat().st_size
        note = ""
        if path.suffix.lower() in (".csv", ".json", ".txt") and size < 50 * 1024 * 1024:
            with open(path, encoding="utf-8", errors="replace") as handle:
                header = handle.readline().strip()
                rows = sum(1 for _ in handle) if path.suffix.lower() == ".csv" else ""
            note = f" | rows {rows}" if rows else ""
            note += f" | head: {header[:max_header]}"
        lines.append(f"  {path.name}  ({size:,} bytes{note})")
    return lines


def main(argv: list[str]) -> int:
    root = _root(argv)
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    expected = load.expected_from_config(study)

    out = []
    say = out.append
    say("[1] Run specification")
    master = load.load_master(root, paths)
    sample = load.load_sample(root, paths)
    checks = load.specification_checks(master, sample, expected)
    for check in checks:
        say(f"  [{'PASS' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
    failures = [check.name for check in checks if not check.ok]

    say("[2] Observed (for the record; nothing here passes or fails)")
    say("  sample columns: " + ", ".join(sample.columns))
    for column in ("tier", "bucket", "decision", "decision_source", "asr_status", "in_target"):
        if column in sample.columns:
            counts = sample[column].value_counts(dropna=False)
            say(f"  {column}: " + "; ".join(f"{value} {count}" for value, count in counts.items()))
    if {"tier", "stratum", "decision", "N_h"} <= set(sample.columns):
        secondary = sample[sample["tier"] == "secondary"]
        if len(secondary):
            say("  secondary stratum: " + "; ".join(sorted(set(secondary["stratum"]))))
        primary = sample[sample["tier"] == "primary"]
        say("  per-stratum counts (stratum positives negatives | N_h positives negatives):")
        for stratum, rows in primary.groupby("stratum"):
            positives = rows[rows["decision"] == "INCLUDE"]
            negatives = rows[rows["decision"] == "EXCLUDE"]
            say(f"    {stratum}  {len(positives)} {len(negatives)} | "
                f"{int(positives['N_h'].max()) if len(positives) else '-'} "
                f"{int(negatives['N_h'].max()) if len(negatives) else '-'}")
    else:
        say("  (per-stratum counts skipped: a needed column is missing)")

    say("[3] Sample folder")
    out.extend(folder_inventory(root / paths["sample_folder"]))
    say("[4] Cue files (generated)")
    out.extend(folder_inventory(root / paths["cues_generated"]))

    results = root / paths["results"]
    results.mkdir(parents=True, exist_ok=True)
    report = results / "check_report.json"
    with open(report, "w", encoding="utf-8") as handle:
        json.dump({"checks": [{"name": check.name, "ok": bool(check.ok), "detail": check.detail}
                              for check in checks], "failures": failures}, handle, indent=1)
        handle.write("\n")
    provenance.record(report, "check", [root / paths["master"], root / paths["sample"]], root,
                      settings={"expected": {k: v for k, v in expected.items()}})
    say(f"RESULT: {'PASSED' if not failures else 'FAILED: ' + '; '.join(failures)}")
    print("\n".join(out))
    return 1 if failures else 0
