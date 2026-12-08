"""python -m rewire inputs: assemble and store every model input (A05-A06;
step 3 of the execution order).

READS the master file, the sample and the transcript files (all read-only).
WRITES artifacts/inputs.parquet (the stored inputs; never in git),
results/inputs_report.json, results/missing_transcripts.csv (counts by class
and reason; no text) and tables/table2_quality.csv, each with provenance.

Checks against the frozen figures (config/frame.yaml, transcripts): 2,355
negatives and 383 positives without a transcript, the 383 splitting into 35
no-speech and 348 unrecorded. The context-limit check against each
classifier runs at the budget stage with the model configuration (gap G8).

Exit status 0 only if every check passes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.data import inputs, load, transcripts


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    frozen = config.load("frame", root / "config")["transcripts"]

    master = load.load_master(root, paths)
    sample = load.load_sample(root, paths)
    load.require(master, sample, load.expected_from_config(study))

    import tiktoken
    encoding = tiktoken.get_encoding(study["transcript_token_limit_encoding"])
    stores = {1: transcripts.TranscriptStore(root / paths["transcripts_positives"]),
              0: transcripts.TranscriptStore(root / paths["transcripts_negatives"])}
    master_rows = master.set_index(["video_id", "country"]).to_dict("index")

    out, failures = [], []
    say = out.append

    say("[1] Transcript folders")
    for label, name in ((1, "positives"), (0, "negatives")):
        store = stores[label]
        files = sum(1 for folder in store.folders.values() for p in folder.glob("*.json"))
        say(f"  {name}: {len(store.folders)} country folders, {files} .json files")

    rows, empty_reasons, status_disagreements = [], [], 0
    for video in sample.to_dict("records"):
        key = (video["video_id"], video["country"])
        master_row = {**master_rows[key], "video_id": video["video_id"], "country": video["country"]}
        if video["tier"] == "secondary":
            record = transcripts.Transcript(video["video_id"], video["asr_status"], "", None, None, None)
        else:
            found = stores[1 if video["decision"] == "INCLUDE" else 0].find(video["video_id"], video["country"])
            record, disagreement = transcripts.reconcile(video["asr_status"], found)
            if disagreement:
                status_disagreements += 1
            if record.status != "ok":
                empty_reasons.append({"class": "positives" if video["decision"] == "INCLUDE" else "negatives",
                                      "status": record.status, "reason": record.reason or ""})
        rows.append(inputs.build_row(video, master_row, record, encoding, study))
    table = pd.DataFrame(rows)
    primary = table[table["tier"] == "primary"]

    say("[2] Reconciliation with the sample and the frozen figures")

    def check(name, observed, wanted):
        ok = observed == wanted
        say(f"  [{'PASS' if ok else 'FAIL'}] {name}: observed {observed}, specification {wanted}")
        if not ok:
            failures.append(name)

    for decision, name, without in (("EXCLUDE", "negatives", frozen["negatives_without"]),
                                    ("INCLUDE", "positives", frozen["positives_without"])):
        videos = primary[primary["label"] == (1 if decision == "INCLUDE" else 0)]
        check(f"primary {name} without a usable transcript",
              int((videos["transcript_status"] != "ok").sum()), without)
    positives = primary[primary["label"] == 1]
    check("positives recorded as no speech", int((positives["transcript_status"] == "no_speech").sum()),
          frozen["positives_no_speech"])
    check("positives with no recorded reason", int((positives["transcript_status"] == "unrecorded").sum()),
          frozen["positives_unrecorded"])
    check("every primary video the sample marks ok has a usable transcript file",
          status_disagreements, 0)

    say("[3] Observed, for the record")
    for label, name in ((0, "negatives"), (1, "positives")):
        counts = primary[primary["label"] == label]["transcript_status"].value_counts()
        say(f"  {name} by status: " + "; ".join(f"{k} {v}" for k, v in counts.items()))
    reasons = pd.DataFrame(empty_reasons)
    if len(reasons):
        top = reasons.groupby(["class", "status", "reason"]).size().sort_values(ascending=False)
        say("  reasons recorded (top 12): " + " | ".join(
            f"{c}/{s}/{r or '-'}: {n}" for (c, s, r), n in top.head(12).items()))
    say("  quality (primary): " + "; ".join(f"{k} {v}" for k, v in
                                            primary["quality"].value_counts().items()))
    say("  length classes (primary): " + "; ".join(f"{k} {v}" for k, v in
                                                   primary["length_class"].value_counts().items()))
    tokens = primary.loc[primary["transcript_status"] == "ok", "transcript_tokens"]
    say(f"  transcript tokens (primary, ok): median {int(tokens.median())}, "
        f"95th {int(tokens.quantile(0.95))}, max {int(tokens.max())}; "
        f"cut at {study['transcript_token_cut']}: {int(primary['transcript_cut'].sum())} videos")
    say(f"  identical inputs (videos sharing a checksum): {int(table['input_sha256'].duplicated().sum())}")
    say("  tags parsing: " + "; ".join(f"{k} {v}" for k, v in table["tags_parse"].value_counts().items()))
    raw_tags = table.loc[table["tags_parse"] == "raw", "tags"]
    if len(raw_tags):
        say(f"  raw tags: {int((raw_tags == '').sum())} empty, "
            f"{int((raw_tags != '').sum())} non-empty "
            f"(of which {int(raw_tags.str.contains(',').sum())} contain a comma)")
    say("  manifest columns seen: " + (json.dumps({**stores[1].manifest_columns(),
                                                   **{f"neg:{k}": v for k, v in stores[0].manifest_columns().items()}})[:600] or "none"))

    artifacts = root / paths["artifacts"]
    results = root / paths["results"]
    tables = root / paths["tables"]
    for folder in (artifacts, results, tables):
        folder.mkdir(parents=True, exist_ok=True)
    inputs_path = artifacts / "inputs.parquet"
    table.to_parquet(inputs_path, index=False)
    source_files = [root / paths["master"], root / paths["sample"]]
    provenance.record(inputs_path, "inputs", source_files, root,
                      settings={"token_cut": study["transcript_token_cut"]})
    missing_path = results / "missing_transcripts.csv"
    (reasons.groupby(["class", "status", "reason"]).size().rename("videos").reset_index()
     if len(reasons) else pd.DataFrame(columns=["class", "status", "reason", "videos"])
     ).to_csv(missing_path, index=False)
    provenance.record(missing_path, "inputs", source_files, root)
    quality_path = tables / "table2_quality.csv"
    (primary.groupby(["stratum", "label", "quality"]).size().rename("videos").reset_index()
     ).to_csv(quality_path, index=False)
    provenance.record(quality_path, "inputs", source_files, root)
    report_path = results / "inputs_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump({"rows": len(table), "failures": failures,
                   "status_counts": {name: primary[primary["label"] == label]["transcript_status"]
                                     .value_counts().to_dict() for label, name in ((1, "positives"), (0, "negatives"))},
                   "quality_counts": primary["quality"].value_counts().to_dict(),
                   "tokens": {"median": float(tokens.median()), "max": int(tokens.max()),
                              "cut": int(primary["transcript_cut"].sum())}},
                  handle, indent=1)
        handle.write("\n")
    provenance.record(report_path, "inputs", source_files, root)
    say(f"  written: inputs.parquet ({len(table)} rows), missing_transcripts.csv, "
        f"table2_quality.csv, inputs_report.json")

    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
