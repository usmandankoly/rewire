"""python -m rewire composition: recall and specificity by stratum, and what selectivity leaves.

READS artifacts/scores_<model>.parquet, the sample and config/*.yaml.
WRITES tables/composition_strata.csv, tables/composition_contrast.csv,
tables/composition_language.csv, tables/sample_characteristics.csv and
results/composition_<model>.json.

Descriptive only. No test, no P value, no interval, no decision; T1-T8 and
their decisions are untouched and are not read here. No classification call is
made. Every rate is printed with its denominator, and every paired difference
with the discordant counts behind it.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.analysis import composition
from rewire.stages import analyse

LIMITS = (
    "Stratum-level recall is agreement with the human screening decisions that define the "
    "reference set, not independently validated cultural accuracy. The stratum's country is the "
    "retrieval target, not a verified creator nationality. Nothing here supports a claim that "
    "the intervention reduced cultural bias.")


def sample_characteristics(root: Path, videos: pd.DataFrame, frame_cfg: dict,
                           missing: dict) -> pd.DataFrame:
    """One row per stratum, from the sample and the frame configuration already on disk."""
    drawn = videos.groupby("stratum").agg(
        sampled_positives=("label", "sum"), videos=("label", "size"),
        channels=("channel_id", "nunique")).reset_index()
    drawn["sampled_negatives"] = drawn["videos"] - drawn["sampled_positives"]
    rows = []
    for country, language, frame_positives, frame_negatives, sampled, replaced in \
            frame_cfg["table_1b"]["rows"]:
        suffix = "english" if str(language).strip().lower() == "english" else "local"
        stratum = f"{str(country).strip().lower()}:{suffix}"
        here = drawn[drawn["stratum"] == stratum]
        row = {"stratum": stratum, "country": country, "language": language,
               "frame_positives": frame_positives, "frame_negatives": frame_negatives,
               "frame_prevalence": frame_positives / (frame_positives + frame_negatives),
               "registered_sampled_positives": sampled, "negatives_replaced": replaced}
        if here.empty:
            row.update({"videos": None, "sampled_positives": None, "sampled_negatives": None,
                        "channels": None})
        else:
            row.update({"videos": int(here["videos"].iloc[0]),
                        "sampled_positives": int(here["sampled_positives"].iloc[0]),
                        "sampled_negatives": int(here["sampled_negatives"].iloc[0]),
                        "channels": int(here["channels"].iloc[0])})
        for model, by_stratum_missing in missing.items():
            row[f"missing_calls_{model}"] = int(by_stratum_missing.get(stratum, 0))
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str]) -> int:
    root = (Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv
            else config.REPO_ROOT)
    paths = config.load("paths", root / "config")
    settings = config.load("analysis", root / "config")
    frame_cfg = config.load("frame", root / "config")
    models = (argv[argv.index("--models") + 1].split(",") if "--models" in argv
              else config.load("models", root / "config")["order"])
    # One contrast per prompt component, the arms and subtraction directions taken from
    # config/analysis.yaml and never restated here.
    contrasts = [(name, settings["tests"][name]["a"], settings["tests"][name]["b"])
                 for name in composition.BARRIERS if name in settings["tests"]]

    out, failures = [], []
    strata_rows, contrast_rows, language_rows = [], [], []
    missing_by_model = {}
    say = out.append
    say("=" * 78)
    say("REWIRE | composition by country-language stratum | DESCRIPTIVE, 2026-11-21")
    say("=" * 78)
    say("[0] What this is")
    say("    The question is not whether a prompt is more selective, which the tests settled,")
    say("    but what its selectivity leaves behind: whether the eligible videos it drops come")
    say("    evenly from the 27 strata or disproportionately from some. Nothing here is tested.")
    say(f"    {LIMITS}")
    say("[0b] What each contrast changes, in the study's own three-barrier terms")
    say("    The mapping says which prompt component a contrast changes. It does NOT say that")
    say("    the component corrected the barrier it was designed for; the numbers decide that.")
    for name, entry in composition.BARRIERS.items():
        say(f"    {name}  {entry['barrier']}: {entry['changes']}")
        if entry["caveat"]:
            say(f"        caveat: {entry['caveat']}")

    videos, _ = analyse.videos_frame(root, paths, frame_cfg, settings)
    # Every prompt the classifier actually answered, not only those a registered test
    # reaches: neutral_filler appears in no test and would otherwise be absent from a
    # table whose purpose is to describe the whole grid.
    for model in models:
        try:
            matrix, _ = analyse.score_matrix(root, paths, model, analyse.MAIN_PART,
                                             analyse.MAIN_MODE)
        except (FileNotFoundError, ValueError) as error:
            failures.append(f"{model}: {error}")
            say(f"    [SKIP] {model}: {error}")
            continue
        table = composition.by_stratum(videos, matrix, sorted(matrix.columns))
        table.insert(0, "model", model)
        strata_rows.append(table)
        missing_by_model[model] = (table.groupby("stratum")[["missing_positives",
                                                             "missing_negatives"]]
                                   .sum().sum(axis=1).to_dict())
        language = composition.language_gap(table)
        language.insert(0, "model", model)
        language_rows.append(language)
        for name, arm_a, arm_b in contrasts:
            block = composition.annotate(
                composition.contrast(videos, matrix, arm_a, arm_b), name)
            block.insert(0, "model", model)
            contrast_rows.append(block)

    if not strata_rows:
        say("RESULT: FAILED -- no classifier's scores are on disk")
        print("\n".join(out))
        return 1
    strata = pd.concat(strata_rows, ignore_index=True)
    contrast_table = pd.concat(contrast_rows, ignore_index=True)
    language = pd.concat(language_rows, ignore_index=True)

    arms = sorted(strata["prompt"].unique())
    say("[1] How widely recall varies across the 27 strata, by prompt")
    say(f"    every prompt in the grid ({len(arms)}), not only those a registered test reaches")
    say("    " + "model".ljust(22) + "prompt".ljust(20) + "lowest".rjust(8) + "median".rjust(8)
        + "highest".rjust(9) + "range".rjust(8) + "s.d.".rjust(8))
    for model in sorted(strata["model"].unique()):
        for arm in arms:
            block = strata[(strata["model"] == model) & (strata["prompt"] == arm)]
            if block.empty:
                continue
            s = composition.spread(block["recall"])
            say("    " + model.ljust(22) + arm.ljust(20)
                + f"{s['lowest']:.3f}".rjust(8) + f"{s['median']:.3f}".rjust(8)
                + f"{s['highest']:.3f}".rjust(9) + f"{s['range']:.3f}".rjust(8)
                + f"{s['standard_deviation']:.3f}".rjust(8))

    for name, arm_a, arm_b in contrasts:
        entry = composition.BARRIERS[name]
        say(f"[2] {name} ({entry['barrier']}): {arm_a} against {arm_b}")
        say(f"    changes {entry['changes']}")
        if entry["caveat"]:
            say(f"    caveat: {entry['caveat']}")
        block = contrast_table[contrast_table["test"] == name]
        changes = composition.spread(block["recall_change"])
        shares = composition.spread(block["share_change"])
        specificity = composition.spread(block["specificity_change"])
        say(f"    across all {changes['strata']} classifier-by-stratum cells, the three "
            f"outcomes together:")
        say(f"      BENEFIT      specificity change  median {specificity['median']:+.4f}  "
            f"({specificity['lowest']:+.4f} to {specificity['highest']:+.4f}, s.d. "
            f"{specificity['standard_deviation']:.4f})")
        say(f"      COST         recall change       median {changes['median']:+.4f}  "
            f"({changes['lowest']:+.4f} to {changes['highest']:+.4f}, s.d. "
            f"{changes['standard_deviation']:.4f})")
        say(f"      CONSEQUENCE  share of surviving reference positives            "
            f"({shares['lowest']:+.4f} to {shares['highest']:+.4f}, s.d. "
            f"{shares['standard_deviation']:.4f})")
        say("      every median is over the same cells; none is a weighted or pooled rate")
        worst = block.nsmallest(min(len(block), 5), "recall_change")
        best = block.nlargest(min(len(block), 5), "recall_change")
        say("    largest losses of reference positives")
        for _, row in worst.iterrows():
            say(f"      {row['model']:<22}{row['stratum']:<22}"
                f"recall {row['recall_b']:.3f} -> {row['recall_a']:.3f} "
                f"({row['recall_change']:+.3f}, s.e. {row['recall_standard_error']:.3f}, "
                f"n = {int(row['positives_compared'])}, retained "
                f"{row['retained_b']:.0f} -> {row['retained_a']:.0f}, share "
                f"{row['share_change']:+.4f}, specificity "
                f"{row['specificity_change']:+.4f})")
        say("    smallest losses")
        for _, row in best.iterrows():
            say(f"      {row['model']:<22}{row['stratum']:<22}"
                f"recall {row['recall_b']:.3f} -> {row['recall_a']:.3f} "
                f"({row['recall_change']:+.3f}, s.e. {row['recall_standard_error']:.3f}, "
                f"n = {int(row['positives_compared'])})")
        english = block[block["language"] == "English"]["recall_change"]
        local = block[block["language"] == "local"]["recall_change"]
        if len(english) and len(local):
            english_spec = block[block["language"] == "English"]["specificity_change"]
            local_spec = block[block["language"] == "local"]["specificity_change"]
            say(f"    by language, recall: English strata {english.mean():+.4f} on average, "
                f"local-language strata {local.mean():+.4f}")
            say(f"    by language, specificity: English strata {english_spec.mean():+.4f}, "
                f"local-language strata {local_spec.mean():+.4f}")

    say("[3] English against local-language strata, within country, every prompt")
    say("    (descriptive across all prompts; the registered T8 is one prompt and is untouched)")
    say("    " + "model".ljust(22) + "prompt".ljust(20) + "recall gap".rjust(12)
        + "specificity gap".rjust(17) + "countries".rjust(11))
    for _, row in language.iterrows():
        say("    " + row["model"].ljust(22) + row["prompt"].ljust(20)
            + f"{row['recall_gap_local_minus_english']:+.4f}".rjust(12)
            + f"{row['specificity_gap_local_minus_english']:+.4f}".rjust(17)
            + str(int(row["countries_with_both"])).rjust(11))

    characteristics = sample_characteristics(root, videos, frame_cfg, missing_by_model)
    folder = root / paths["tables"]
    folder.mkdir(parents=True, exist_ok=True)
    for frame, name in ((strata, "composition_strata.csv"),
                        (contrast_table, "composition_contrast.csv"),
                        (language, "composition_language.csv"),
                        (characteristics, "sample_characteristics.csv")):
        frame.to_csv(folder / name, index=False)
        say(f"  tables/{name}: {len(frame)} row(s)")
    for model in sorted(strata["model"].unique()):
        path = root / paths["results"] / f"composition_{model}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model": model,
                       "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                       "basis": "descriptive stratified summary, 2026-11-21; no test, no decision",
                       "limits": LIMITS,
                       "strata": strata[strata["model"] == model].to_dict("records"),
                       "contrasts": contrast_table[contrast_table["model"] == model]
                       .to_dict("records")}, handle, indent=1)
            handle.write("\n")
        provenance.record(path, "composition",
                          [root / paths["artifacts"] / f"scores_{model}.parquet",
                           root / paths["sample"], root / "config" / "frame.yaml"], root)
    say("[4] Unchanged")
    say("    T1-T8 and every registered decision; no test is run and none is read.")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
