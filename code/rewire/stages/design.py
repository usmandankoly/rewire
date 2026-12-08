"""python -m rewire design: assignments, cue files and the power table
(step 4 of the execution order; matrix rows B02-B03, B06, A15, A17 in part).

READS the sample and cues/generated/. WRITES artifacts/assignments.csv (the
full assignment of every video), tables/supp_table5_assignments.csv,
tables/power.csv, and results/design_report.json, each with provenance.

Parts of step 4 wait for files from the project PC and are reported as
WAITING, not failed: the reviewed cue files with the change log and the
fingerprints of 20 October (A17), the length matching of guidance and filler
(Supplementary Table 4, which needs the reviewed files), the cue-overlap
measure, and the cultural-distance computation. The freeze refuses to run
until they are present.

The assignment is drawn from named streams of the study seed. Re-running
redraws the identical assignment; if an assignments file already exists and
differs, the stage FAILS rather than replacing it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.data import load
from rewire.design import assignments, cues
from rewire.stats import power


def prompts_templates(root: Path) -> dict:
    from rewire.design import prompts
    return prompts.load_templates(root / "prompts" / "templates.yaml")


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    analysis = config.load("analysis", root / "config")

    master = load.load_master(root, paths)
    sample = load.load_sample(root, paths)
    load.require(master, sample, load.expected_from_config(study))
    countries = sorted(sample[sample["tier"] == "primary"]["country"].unique())

    out, failures, waiting = [], [], []
    say = out.append

    say("[1] Generated cue files")
    generated = cues.load_folder(root / paths["cues_generated"], countries)
    say(f"  {len(generated)} countries, {cues.CUES_PER_COUNTRY} cues each: ok")

    say("[2] Assignments (wording and alternative country)")
    table = assignments.draw(sample, countries, study["seed"])
    again = assignments.draw(sample, countries, study["seed"])
    if not table.equals(again):
        failures.append("the assignment draw is not repeatable")
    say(f"  {len(table)} videos assigned; redraw identical: {'yes' if table.equals(again) else 'NO'}")
    summary = assignments.summary_table(table)
    say(f"  wording split |A-B| over strata and labels: at most "
        f"{int((summary['wording_A'] - summary['wording_B']).abs().max())}")
    say(f"  alternative-country use within stratum and label: min-max spread at most "
        f"{int((summary['alt_use_max'] - summary['alt_use_min']).max())}, "
        f"alternatives used {int(summary['alternatives_used'].min())}-{int(summary['alternatives_used'].max())} of {len(countries) - 1}")

    artifacts = root / paths["artifacts"]
    artifacts.mkdir(parents=True, exist_ok=True)
    assignments_path = artifacts / "assignments.csv"
    if assignments_path.is_file():
        existing = pd.read_csv(assignments_path)
        if existing.equals(table):
            say("  assignments.csv already exists and is identical: kept")
        else:
            failures.append("assignments.csv exists with a different assignment; nothing overwritten")
    else:
        table.to_csv(assignments_path, index=False)
        say("  written: assignments.csv")

    say("[3] Power table (A15)")
    primary = sample[sample["tier"] == "primary"]
    positives = sorted(primary[primary["decision"] == "INCLUDE"].groupby("stratum").size())
    rows = power.power_table(analysis["power"], positives, len(positives),
                             analysis["alpha_one_sided"], analysis["specificity_margin"])
    for row in rows:
        say(f"  {row['scenario']}: specificity {100 * row['power_specificity']:.0f}%, "
            f"recall {'over 99' if row['power_recall'] > 0.99 else f'{100 * row['power_recall']:.0f}'}%, "
            f"cue-file test {100 * row['power_cue_file_test']:.0f}%")

    say("[4] Length matching of guidance and filler to each country's cue file (Supplementary Table 4)")
    reviewed_dir = root / paths["cues_reviewed"]
    blocks_rows = None
    if reviewed_dir.is_dir() and any(reviewed_dir.glob("*.json")):
        import tiktoken
        from rewire.design import blocks, lists
        encoding = tiktoken.get_encoding(study["transcript_token_limit_encoding"])
        templates = prompts_templates(root)
        reviewed = cues.load_folder(reviewed_dir, countries)
        guidance = lists.load_items(root / paths["lists"] / "generic_guidance.txt")
        filler = lists.load_items(root / paths["lists"] / "neutral_filler.txt")
        names = {row[0].lower(): row[0] for row in config.load("frame", root / "config")["table_1b"]["rows"]}
        blocks_rows = blocks.match_all(encoding, templates, reviewed, guidance, filler,
                                       study["length_match_tolerance"], names)
        within = sum(r["both_within_tolerance"] for r in blocks_rows)
        say(f"  {len(blocks_rows)} countries; both blocks within tolerance for {within}; "
            f"guidance k {min(r['guidance_k'] for r in blocks_rows)}-{max(r['guidance_k'] for r in blocks_rows)}, "
            f"filler k {min(r['filler_k'] for r in blocks_rows)}-{max(r['filler_k'] for r in blocks_rows)}")
        for row in blocks_rows:
            say(f"    {row['country']}: cue {row['cue_block_tokens_A']} (B {row['cue_block_tokens_B']}) | "
                f"guidance k={row['guidance_k']} {row['guidance_block_tokens']} | "
                f"filler k={row['filler_k']} {row['filler_block_tokens']}"
                + ("" if row["both_within_tolerance"] else "  <- outside 10%, deviation"))
    else:
        waiting.append("length matching (needs cues/reviewed)")
        say("  WAITING: cues/reviewed is empty")

    say("[5] Still waiting")
    for condition, text in (
            (False, "cue-overlap measure on the reviewed files (A11; descriptive, before the freeze)"),
            ((root / "config" / "models.yaml").is_file() and
             config.load("models", root / "config").get("approved_on"),
             "model configuration approved (models.yaml approved_on)")):
        if condition:
            say(f"  present: {text}")
        else:
            waiting.append(text)
            say(f"  WAITING: {text}")

    tables = root / paths["tables"]
    results = root / paths["results"]
    tables.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    inputs = [root / paths["sample"]]
    summary.to_csv(tables / "supp_table5_assignments.csv", index=False)
    provenance.record(tables / "supp_table5_assignments.csv", "design", inputs, root)
    pd.DataFrame(rows).to_csv(tables / "power.csv", index=False)
    provenance.record(tables / "power.csv", "design", [root / "config" / "analysis.yaml"], root)
    if blocks_rows is not None:
        pd.DataFrame(blocks_rows).to_csv(tables / "supp_table4_length_matching.csv", index=False)
        provenance.record(tables / "supp_table4_length_matching.csv", "design",
                          [root / "prompts" / "templates.yaml"] + sorted(reviewed_dir.glob("*.json")), root)
        with open(artifacts / "blocks.json", "w", encoding="utf-8") as handle:
            json.dump({row["country"]: {"guidance_k": row["guidance_k"], "filler_k": row["filler_k"]}
                       for row in blocks_rows}, handle, indent=1)
            handle.write("\n")
        provenance.record(artifacts / "blocks.json", "design", [tables / "supp_table4_length_matching.csv"], root)
    if not (assignments_path.with_name(assignments_path.name + ".provenance.json")).is_file():
        provenance.record(assignments_path, "design", inputs, root)
    with open(results / "design_report.json", "w", encoding="utf-8") as handle:
        json.dump({"failures": failures, "waiting": waiting,
                   "assignments_sha256": provenance.sha256_of(assignments_path)}, handle, indent=1)
        handle.write("\n")
    provenance.record(results / "design_report.json", "design", inputs, root)
    say("  written: assignments.csv, supp_table5_assignments.csv, power.csv, design_report.json"
        + (", supp_table4_length_matching.csv, blocks.json" if blocks_rows is not None else ""))

    say("RESULT: " + ("FAILED: " + "; ".join(failures) if failures
                      else f"PASSED ({len(waiting)} parts waiting for project-PC files)"))
    print("\n".join(out))
    return 1 if failures else 0
