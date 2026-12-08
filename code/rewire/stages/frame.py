"""python -m rewire frame: Tables 1a and 1b, channel structure and the frame
by country (matrix rows A01-A04; step 2 of the execution order).

READS the master file, the sample and sample/finalise_by_stratum.csv. WRITES
tables/table1a_flow.csv, tables/table1b_strata.csv, tables/table1_channels.csv,
tables/supp_table8_frame_by_country.csv and results/channel_structure.json,
each with a provenance record. Extended Data Fig. 1 (the flow figure) is drawn
at the report stage from table1a_flow.csv.

Every recomputed figure is compared with the frozen figure in config/frame.yaml
(and the channel terms also with config/analysis.yaml). Exit status 0 only if
every figure agrees.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.data import frame_tables, load


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    frozen = config.load("frame", root / "config")
    analysis = config.load("analysis", root / "config")

    master = load.load_master(root, paths)
    sample = load.load_sample(root, paths)
    load.require(master, sample, load.expected_from_config(study))
    finalise = pd.read_csv(root / paths["sample_folder"] / "finalise_by_stratum.csv")

    out, mismatches = [], []
    say = out.append

    def compare(name, observed, wanted):
        ok = observed == wanted
        if not ok:
            mismatches.append(f"{name}: recomputed {observed}, frozen {wanted}")
        return "ok" if ok else f"DIFFERS from frozen {wanted}"

    say("[1] Table 1a, recomputed from the master file and the sample")
    flow = frame_tables.flow_counts(master, sample)
    say(f"  corpus videos: {flow['corpus_videos']} "
        f"[{compare('corpus videos', flow['corpus_videos'], frozen['table_1a']['corpus_videos'])}]")
    for step in ("frame", "in_strata", "sample", "secondary"):
        observed = flow[step]
        wanted = frozen["table_1a"][step]
        say(f"  {step}: videos {observed['videos']}, positives {observed['positives']}, "
            f"negatives {observed['negatives']} [{compare(step, observed, wanted)}]")
    outside = frozen["positives_outside_strata"]
    accounted = (frozen["table_1a"]["in_strata"]["positives"] + sum(outside.values())
                 == frozen["table_1a"]["frame"]["positives"])
    say(f"  positives outside the strata ({' + '.join(str(v) for v in outside.values())}) "
        f"account for the rest: {'ok' if accounted else 'DIFFERS'}")
    if not accounted:
        mismatches.append("positives outside the strata do not sum")

    say("[2] Table 1b, recomputed (stratum | sampled positives | negatives replaced | ranks used)")
    strata = frame_tables.table_1b(sample, finalise, frozen["table_1b"]["rows"])
    for row, frozen_row in zip(strata.itertuples(index=False), frozen["table_1b"]["rows"], strict=True):
        wanted = frozen_row[2:]
        observed = [row.frame_positives, row.frame_negatives, row.sampled_positives, row.negatives_replaced]
        say(f"  {row.stratum}  {row.sampled_positives} {row.negatives_replaced} {row.ranks_used} "
            f"[{compare(row.stratum, list(map(int, observed)), list(wanted))}]")
    totals = [int(strata["frame_positives"].sum()), int(strata["frame_negatives"].sum()),
              int(strata["sampled_positives"].sum()), int(strata["negatives_replaced"].sum())]
    say(f"  totals {totals} [{compare('table 1b totals', totals, list(frozen['table_1b']['total']))}]")

    def channel_section(title, structure, wanted_channels, check_analysis):
        say(title)
        for name in ("negatives", "positives"):
            observed = structure[name]
            wanted = wanted_channels[name]
            label = f"{title.split(']')[0].strip('[ ')} {name}"
            say(f"  {name}: {observed['videos']} videos, {observed['channels']} channels, "
                f"{observed['videos_in_repeated_channels']} videos ({observed['share_repeated_pct']}%) in "
                f"channels sampled more than once "
                f"[{compare(label + ' channels', {'channels': observed['channels'], 'share_repeated_pct': observed['share_repeated_pct']}, dict(wanted))}]")
            term_key = "term_" + name
            note = ""
            if check_analysis:
                note = f"; analysis.yaml holds {analysis['power']['channel_term_' + name]}"
                if observed["channel_term"] != round(analysis["power"]["channel_term_" + name], 3):
                    mismatches.append(f"{term_key} differs from config/analysis.yaml")
            say(f"  channel term, {name}: {observed['channel_term']} "
                f"[{compare(label + ' ' + term_key, observed['channel_term'], wanted_channels[term_key])}{note}]")
            say(f"  largest single-channel shares, {name}: "
                + "; ".join(f"{cell['videos']} in {cell['stratum']}" for cell in observed["top_cells"]))
        wanted_largest = wanted_channels["largest_single_channel"]
        largest = structure[wanted_largest["class"]]["largest_single_channel"]
        say(f"  largest single channel: {largest['videos']} videos in {largest['stratum']} "
            f"[{compare(title + ' largest channel', largest, {'stratum': wanted_largest['stratum'], 'videos': wanted_largest['videos']})}]")
        return structure

    structure = channel_section("[3] Channel structure of the final sample (Dependence)",
                                frame_tables.channel_structure(sample, master),
                                frozen["channels"], check_analysis=True)
    ranked_positives = pd.read_csv(root / paths["sample_folder"] / "ranked_positives.csv")
    ranked_negatives = pd.read_csv(root / paths["sample_folder"] / "ranked_negatives.csv")
    drawn = frame_tables.as_drawn_sample(ranked_positives, ranked_negatives,
                                         study["expected_counts"]["negatives_per_stratum"])
    structure_drawn = channel_section("[3b] As first drawn, for the record (the earlier Methods figures)",
                                      frame_tables.channel_structure(drawn, master),
                                      frozen["channels_as_drawn"], check_analysis=False)

    say("[4] Frame by country (Supplementary Table 8)")
    by_country = frame_tables.frame_by_country(master)
    for row in by_country.itertuples(index=False):
        say(f"  {row.country}: records {row.records}, multi-country {row.multi_country_records}, "
            f"frame {row.frame_videos} = {row.frame_positives} positive + {row.frame_negatives} negative")
    sums_ok = (int(by_country["frame_videos"].sum()) == frozen["table_1a"]["frame"]["videos"]
               and int(by_country["records"].sum()) == len(master))
    say(f"  totals agree with Table 1a and the master file: {'ok' if sums_ok else 'DIFFERS'}")
    if not sums_ok:
        mismatches.append("frame-by-country totals")

    tables = root / paths["tables"]
    results = root / paths["results"]
    tables.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    inputs = [root / paths["master"], root / paths["sample"],
              root / paths["sample_folder"] / "finalise_by_stratum.csv",
              root / paths["sample_folder"] / "ranked_positives.csv",
              root / paths["sample_folder"] / "ranked_negatives.csv"]
    flow_rows = [{"step": "corpus_videos", "videos": flow["corpus_videos"], "positives": "", "negatives": ""}]
    flow_rows += [{"step": step, **flow[step]} for step in ("frame", "in_strata", "sample", "secondary")]
    written = {
        tables / "table1a_flow.csv": pd.DataFrame(flow_rows),
        tables / "table1b_strata.csv": strata,
        tables / "table1_channels.csv": frame_tables.channels_by_stratum(sample, master),
        tables / "supp_table8_frame_by_country.csv": by_country,
    }
    for path, table in written.items():
        table.to_csv(path, index=False)
        provenance.record(path, "frame", inputs, root)
    structure_path = results / "channel_structure.json"
    with open(structure_path, "w", encoding="utf-8") as handle:
        json.dump({"final_sample": structure, "as_first_drawn": structure_drawn}, handle, indent=1)
        handle.write("\n")
    provenance.record(structure_path, "frame", inputs, root)
    say(f"  written: {', '.join(sorted(path.name for path in written))}; channel_structure.json")

    say("RESULT: " + ("PASSED" if not mismatches else "FAILED: " + "; ".join(mismatches)))
    print("\n".join(out))
    return 1 if mismatches else 0
