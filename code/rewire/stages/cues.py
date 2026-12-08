"""python -m rewire cues: rebuild the reviewed cue files and check them (A17).

READS cues/generated/ and cues/table3_corrections.csv. WRITES cues/reviewed/
(one file per study country), cues/cue_change_log.csv,
cues/generated_fingerprints.sha256, tables/supp_table3_cue_review.csv and
results/cue_files_report.json, each table and report with provenance.

A reviewed file that already exists with the same content is kept; one with
different content stops the stage. Nothing is written to cues/reviewed/ unless
every check of the review record passes.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from rewire import config, provenance
from rewire.data import load
from rewire.design import review


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    expected = config.load("cues", root / "config")

    master = load.load_master(root, paths)
    sample = load.load_sample(root, paths)
    load.require(master, sample, load.expected_from_config(study))
    countries = sorted(sample[sample["tier"] == "primary"]["country"].str.lower().unique())

    generated_dir = root / paths["cues_generated"]
    reviewed_dir = root / paths["cues_reviewed"]
    table_path = root / "cues" / "table3_corrections.csv"
    raw, generated = {}, {}
    for country in countries:
        path = generated_dir / f"{country}.json"
        with open(path, encoding="utf-8") as handle:
            raw[country] = json.load(handle)
        generated[country] = list(raw[country]["cues"])
    corrections = review.load_corrections(table_path)

    out, failures = [], []
    say = out.append
    say("[1] Rebuild: the generated files with the corrections of Supplementary Table 3")
    reviewed = review.apply(generated, corrections)
    say("[2] Checks against the review record (Supplementary Methods 6)")
    for name, ok, detail in review.checks(generated, reviewed, corrections, expected):
        say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            failures.append(name)
    found = review.ratios(generated, corrections)
    say("  all length ratios: " + "; ".join(f"{label} {value:.2f}" for value, label in found))

    say("[3] Files")
    if failures:
        say("  nothing written to cues/reviewed/ because a check failed")
    else:
        reviewed_dir.mkdir(parents=True, exist_ok=True)
        kept, written = 0, 0
        for country in countries:
            corrected_cues = sorted(row["cue"] for row in corrections if row["country"] == country)
            body = {**raw[country], "cues": reviewed[country],
                    "review": {"date": expected["review_date"], "corrected_cues": corrected_cues,
                               "rebuilt_on": expected["rebuilt_on"],
                               "rebuilt_from": "cues/generated and Supplementary Table 3"}}
            text = json.dumps(body, ensure_ascii=False, indent=2) + "\n"
            path = reviewed_dir / f"{country}.json"
            if path.is_file():
                if path.read_text(encoding="utf-8") == text:
                    kept += 1
                    continue
                failures.append(f"cues/reviewed/{country}.json exists with different content; not overwritten")
                continue
            path.write_text(text, encoding="utf-8")
            written += 1
        say(f"  cues/reviewed: written {written}, already there and identical {kept}")

        log_path = root / "cues" / "cue_change_log.csv"
        with open(log_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["country", "cue", "flag", "problem", "original", "corrected", "length_ratio",
                             "source"])
            for row in corrections:
                original = generated[row["country"]][row["cue"] - 1]
                writer.writerow([row["country"], row["cue"], row["flag"], row["problem"], original,
                                 row["corrected"], f"{len(row['corrected']) / len(original):.2f}",
                                 "original from cues/generated; correction from Supplementary Table 3"])
        fingerprints = root / "cues" / "generated_fingerprints.sha256"
        fingerprints.write_text("".join(f"{provenance.sha256_of(generated_dir / f'{c}.json')}  generated/{c}.json\n"
                                        for c in countries), encoding="utf-8")
        tables = root / paths["tables"]
        tables.mkdir(parents=True, exist_ok=True)
        table3 = tables / "supp_table3_cue_review.csv"
        with open(table3, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["country", "cue", "flag", "problem", "corrected"])
            for row in corrections:
                writer.writerow([row["country"], row["cue"], row["flag"], row["problem"], row["corrected"]])
        inputs = [table_path] + [generated_dir / f"{c}.json" for c in countries]
        for path in (log_path, table3):
            provenance.record(path, "cues", inputs, root)
        say("  written: cue_change_log.csv, generated_fingerprints.sha256, supp_table3_cue_review.csv")

    results = root / paths["results"]
    results.mkdir(parents=True, exist_ok=True)
    report = results / "cue_files_report.json"
    with open(report, "w", encoding="utf-8") as handle:
        json.dump({"failures": failures, "corrections": len(corrections),
                   "length_ratios": {label: round(value, 4) for value, label in found}}, handle, indent=1)
        handle.write("\n")
    provenance.record(report, "cues", [table_path], root)
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
