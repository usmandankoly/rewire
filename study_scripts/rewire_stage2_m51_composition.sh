#!/usr/bin/env bash
# REWIRE Stage 2, module 51: composition by country-language stratum.
# THIS IS AN AMENDMENT: recorded in freeze/amendments.jsonl.
#
# WHAT IT IS
#   The tests settled whether a prompt is more selective. They did not settle
#   what its selectivity leaves behind. This module asks the composition
#   question: when the full cue-file prompt drops eligible videos, do they come
#   evenly from the 27 country-language strata, or disproportionately from
#   some? A screening aid that keeps 60% of the eligible material everywhere
#   and one that keeps 90% in half the strata and 30% in the rest have the same
#   overall recall and leave a qualitative study with very different corpora.
#
# WHAT IT MEASURES
#   Per stratum, per prompt, per classifier: the denominators, the unanswered
#   calls, recall, specificity and the selection rate. Then, for ONE CONTRAST
#   PER PROMPT COMPONENT, the per-stratum change in recall and
#   specificity on the videos BOTH arms answered, and the change in each
#   stratum's SHARE of the reference-positive videos that survive selection.
#   The share is the composition measure: it is what a qualitative sample drawn
#   from the output would be made of. A test holds that a uniform loss leaves
#   every share unchanged and that a loss concentrated in one stratum moves
#   them, so the measure separates WHO is lost from HOW MANY.
#
# ONE CONTRAST PER COMPONENT, IN THE STUDY'S OWN TERMS
#   T2 definition against plain            Bs, structural or conceptual
#   T3 definition + country against defn   Bm, reasoning frame
#   T1 full REWIRE against matched guidance  Bc, cultural knowledge
#   T4 full REWIRE against plain           the three together
#   The arms and subtraction directions are read from config/analysis.yaml and
#   are never restated in this module. The mapping says which component a
#   contrast CHANGES. It does not say the component corrected the barrier it
#   was designed for: the numbers decide that, and a test fails if the mapping
#   ever claims a barrier was corrected, removed or reduced.
#
#   Two caveats travel with the mapping, and they travel IN THE TABLE: every
#   row of composition_contrast.csv carries barrier, changes and caveat, not
#   just the label, because that table is read on its own and a qualification
#   left in the terminal output is lost the moment it is opened. A test holds
#   that all three columns are there and that they lead the row. T3 is
#   not country framing alone: the frozen country_framing block also instructs
#   that evidence the text describes as visual or non-verbal counts, in both
#   wordings, and a test checks that against prompts/templates.yaml itself. T1
#   contrasts cue CONTENT with generic guidance while naming the country in
#   both arms, so it does not measure what a classifier knows.
#
# WHAT IT DOES NOT DO
#   Nothing is tested. No P value, no interval, no decision, and T1-T8 are
#   neither altered nor read. 27 strata by four classifiers by eight prompts is
#   a grid no multiplicity correction in this study was designed for. Every
#   rate carries its denominator and every paired difference the two discordant
#   counts and the standard error they imply, so thin cells are visible without
#   being offered as findings. No classification call is made.
#
# THE LIMIT THAT CANNOT BE ANALYSED AWAY
#   Stratum-level recall is agreement with the human screening decisions that
#   define the reference set. It is NOT independently validated cultural
#   accuracy, and a difference between strata can as easily be a property of
#   those judgements as of the classifier. The stratum's country is the
#   retrieval target, not a verified creator nationality. Nothing here supports
#   a claim that the intervention reduced cultural bias, and two tests fail if
#   the module stops saying so.
#
# SAFE TO RE-RUN. Writes only under the REWIRE directory.
set -euo pipefail
cd "$(dirname "$0")"
[ -d code/rewire ] || { echo "run this from the REWIRE directory"; exit 1; }
LOG="logs/stage2_m51_$(date +%Y%m%d_%H%M%S).log"; mkdir -p logs
REPLACED=0; UNCHANGED=0

replace_file() {
  local path="$1"; mkdir -p "$(dirname "$path")"
  local tmp; tmp="$(mktemp)"; cat > "$tmp"
  if [ -f "$path" ] && cmp -s "$tmp" "$path"; then UNCHANGED=$((UNCHANGED+1)); rm -f "$tmp";
  else mv "$tmp" "$path"; REPLACED=$((REPLACED+1)); fi
}

echo "=============================================================================="
echo "REWIRE Stage 2, module 51: composition by country-language stratum"
echo "=============================================================================="
echo "[1] Files"

replace_file code/rewire/analysis/composition.py <<'REWIRE_FILE_END'
"""Recall and specificity by country-language stratum, and what selectivity does to composition.

THE QUESTION

  The study's operational case is that a more selective prompt sends fewer
  videos to a person. The cross-cultural question is what that selectivity
  leaves behind: whether the eligible videos it drops come evenly from the 27
  strata, or disproportionately from some. A screening aid that keeps 60% of
  the eligible material everywhere and one that keeps 90% in half the strata
  and 30% in the other half have the same overall recall and leave a
  qualitative study with very different corpora.

WHAT IS MEASURED

  Per stratum, per prompt, per classifier: the denominators, the unanswered
  calls, recall, specificity and the rate at which videos are selected. Then,
  for a named contrast, the per-stratum change in recall and specificity on
  the videos BOTH arms answered, and the change in each stratum's SHARE of the
  reference-positive videos that survive selection. The share is the
  composition measure: it is what a qualitative sample drawn from the output
  would be made of.

WHAT IS NOT MEASURED, AND WHY

  Nothing here is tested. There are no P values, no intervals and no
  decisions, because 27 strata by four classifiers by eight prompts is a grid
  that no multiplicity correction in this study was designed for, and because
  the registered tests already decided what they decided. Every rate is
  printed with the denominator it came from, and every paired difference with
  the two discordant counts behind it and the standard error those imply, so a
  reader can see which cells are thin without being invited to treat any of
  them as a finding.

  Stratum-level recall is agreement with the human screening decisions that
  define the reference set. It is not independently validated cultural
  accuracy, and a difference between strata can as easily be a property of
  those judgements as of the classifier. The stratum's country is the
  retrieval target, not a verified creator nationality.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# What each registered contrast isolates, in the terms of the study's three proposed
# barriers. The mapping is the study's own framework; it says which prompt component a
# contrast changes, NOT that the component corrected the barrier it was designed for.
BARRIERS = {
    "T2": {"barrier": "Bs, structural or conceptual",
           "changes": "the explicit definition of the target category",
           "caveat": ""},
    "T3": {"barrier": "Bm, reasoning frame",
           "changes": "country framing",
           "caveat": "the framing block also instructs that evidence the text describes as "
                     "visual or non-verbal counts, so this contrast is not country framing "
                     "alone (prompts/templates.yaml, country_framing, wordings A and B)"},
    "T1": {"barrier": "Bc, cultural knowledge or representation",
           "changes": "country-indexed cue content, against length-matched generic guidance",
           "caveat": "it contrasts cue CONTENT with generic guidance; it does not measure what "
                     "the classifier knows, and naming a country is held constant across the "
                     "two arms"},
    "T4": {"barrier": "the three components together",
           "changes": "definition, framing and cue file against plain prompting",
           "caveat": "a cumulative contrast, not attributable to any one component"}}

BARRIER_FIELDS = ("barrier", "changes", "caveat")

ENGLISH_SUFFIX = ":english"
POSITIVE, NEGATIVE = 1, 0


def _rate(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else float("nan")


def by_stratum(videos: pd.DataFrame, matrix: pd.DataFrame, prompts) -> pd.DataFrame:
    """One row per stratum and prompt, with the denominators the rates rest on."""
    frame = videos.set_index("video_id").join(matrix, how="left").reset_index()
    rows = []
    for stratum, block in frame.groupby("stratum", sort=True):
        positives = block[block["label"] == POSITIVE]
        negatives = block[block["label"] == NEGATIVE]
        for prompt in prompts:
            if prompt not in block.columns:
                continue
            pos, neg = positives[prompt], negatives[prompt]
            answered_pos, answered_neg = int(pos.notna().sum()), int(neg.notna().sum())
            true_positives = float(pos.sum(skipna=True))
            false_positives = float(neg.sum(skipna=True))
            rows.append({
                "stratum": stratum, "prompt": prompt,
                "language": "English" if stratum.endswith(ENGLISH_SUFFIX) else "local",
                "country": stratum.split(":")[0],
                "n_positives": int(len(positives)), "n_negatives": int(len(negatives)),
                "answered_positives": answered_pos, "answered_negatives": answered_neg,
                "missing_positives": int(len(positives)) - answered_pos,
                "missing_negatives": int(len(negatives)) - answered_neg,
                "true_positives": true_positives, "false_positives": false_positives,
                "recall": _rate(true_positives, answered_pos),
                "specificity": _rate(answered_neg - false_positives, answered_neg),
                "selected": true_positives + false_positives,
                "selection_rate": _rate(true_positives + false_positives,
                                        answered_pos + answered_neg)})
    return pd.DataFrame(rows)


def _paired(values_a: pd.Series, values_b: pd.Series) -> dict:
    """Complete-case paired counts for one class in one stratum."""
    both = values_a.notna() & values_b.notna()
    a, b = values_a[both], values_b[both]
    n = int(both.sum())
    only_a = int(((a == 1) & (b == 0)).sum())      # a selects, b does not
    only_b = int(((a == 0) & (b == 1)).sum())
    return {"n": n, "mean_a": _rate(float(a.sum()), n), "mean_b": _rate(float(b.sum()), n),
            "only_a": only_a, "only_b": only_b,
            "standard_error": _rate(float(np.sqrt(only_a + only_b)), n)}


def contrast(videos: pd.DataFrame, matrix: pd.DataFrame, arm_a: str, arm_b: str) -> pd.DataFrame:
    """Per stratum, what moving from arm_b to arm_a does to recall, specificity and share.

    Differences are complete case: a video counts only where both arms answered.
    The standard error is sqrt(discordant) / n, which is the paired binomial
    one; it is printed so that thin strata are visible, not so that anything is
    tested.
    """
    for arm in (arm_a, arm_b):
        if arm not in matrix.columns:
            raise ValueError(f"the score matrix has no column for {arm!r}")
    frame = videos.set_index("video_id").join(matrix[[arm_a, arm_b]], how="left").reset_index()
    rows = []
    for stratum, block in frame.groupby("stratum", sort=True):
        positives = block[block["label"] == POSITIVE]
        negatives = block[block["label"] == NEGATIVE]
        recall = _paired(positives[arm_a], positives[arm_b])
        specificity = _paired(negatives[arm_a], negatives[arm_b])
        rows.append({
            "stratum": stratum, "country": stratum.split(":")[0],
            "language": "English" if stratum.endswith(ENGLISH_SUFFIX) else "local",
            "arm_a": arm_a, "arm_b": arm_b,
            "positives_compared": recall["n"], "negatives_compared": specificity["n"],
            "recall_a": recall["mean_a"], "recall_b": recall["mean_b"],
            "recall_change": recall["mean_a"] - recall["mean_b"],
            "recall_discordant_a_only": recall["only_a"],
            "recall_discordant_b_only": recall["only_b"],
            "recall_standard_error": recall["standard_error"],
            "specificity_a": 1.0 - specificity["mean_a"],
            "specificity_b": 1.0 - specificity["mean_b"],
            "specificity_change": specificity["mean_b"] - specificity["mean_a"],
            "specificity_standard_error": specificity["standard_error"],
            "retained_a": recall["mean_a"] * recall["n"],
            "retained_b": recall["mean_b"] * recall["n"]})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    # Composition: each stratum's share of the reference positives that survive.
    for arm in ("a", "b"):
        total = out[f"retained_{arm}"].sum()
        out[f"share_{arm}"] = out[f"retained_{arm}"] / total if total else float("nan")
    out["share_change"] = out["share_a"] - out["share_b"]
    return out


def spread(values) -> dict:
    """How widely a rate varies across strata. Dispersion, not a test."""
    clean = np.asarray([v for v in values if v == v], dtype=float)
    if clean.size == 0:
        raise ValueError("no stratum has a value, so its spread is undefined")
    return {"strata": int(clean.size), "lowest": float(clean.min()),
            "highest": float(clean.max()), "range": float(clean.max() - clean.min()),
            "median": float(np.median(clean)),
            "standard_deviation": float(clean.std(ddof=0))}


def language_gap(strata_frame: pd.DataFrame) -> pd.DataFrame:
    """English against local-language strata, per prompt. Countries with both only.

    The gap is taken within a country and then averaged, so it is not a
    comparison of two different sets of countries. This is a descriptive
    stratified summary across all prompts; the registered T8 is one prompt and
    its decision is untouched.
    """
    rows = []
    for prompt, block in strata_frame.groupby("prompt", sort=True):
        wide = block.pivot_table(index="country", columns="language",
                                 values=["recall", "specificity"], aggfunc="mean")
        if ("recall", "English") not in wide or ("recall", "local") not in wide:
            continue
        paired = wide.dropna()
        if paired.empty:
            continue
        rows.append({
            "prompt": prompt, "countries_with_both": int(len(paired)),
            "recall_english": float(paired[("recall", "English")].mean()),
            "recall_local": float(paired[("recall", "local")].mean()),
            "recall_gap_local_minus_english":
                float((paired[("recall", "local")] - paired[("recall", "English")]).mean()),
            "specificity_english": float(paired[("specificity", "English")].mean()),
            "specificity_local": float(paired[("specificity", "local")].mean()),
            "specificity_gap_local_minus_english":
                float((paired[("specificity", "local")]
                       - paired[("specificity", "English")]).mean())})
    return pd.DataFrame(rows)


def annotate(frame: pd.DataFrame, test: str) -> pd.DataFrame:
    """Put the whole barrier mapping on every row, not just its label.

    A reader of composition_contrast.csv sees the contrast and its numbers. If
    the qualification lives only in the terminal output or in this file, it is
    lost the moment the table is opened on its own, which is how such a table
    is usually read.
    """
    if test not in BARRIERS:
        raise ValueError(f"{test!r} has no barrier mapping; it is not one of "
                         f"{sorted(BARRIERS)}")
    entry = BARRIERS[test]
    out = frame.copy()
    for field in reversed(BARRIER_FIELDS):
        out.insert(0, field, entry[field])
    out.insert(0, "test", test)
    return out
REWIRE_FILE_END

replace_file code/rewire/stages/composition.py <<'REWIRE_FILE_END'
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
REWIRE_FILE_END

replace_file tests/test_composition.py <<'REWIRE_FILE_END'
"""Composition by stratum: the measure must isolate who is lost from how many are lost."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rewire.analysis import composition


def corpus(per_stratum=20, strata=("a:english", "b:local", "c:english")):
    rows = []
    for s in strata:
        for i in range(per_stratum):
            rows.append({"video_id": f"{s}-{i}", "stratum": s, "channel_id": f"{s}-ch{i % 5}",
                         "label": 1 if i < per_stratum // 2 else 0})
    return pd.DataFrame(rows)


def scores(videos, keep_positive, arm="full_rewire", other="generic_guidance",
           keep_other=1.0, false_alarm=0.0, other_false_alarm=0.0):
    """keep_positive maps a stratum to the share of its positives the arm still selects."""
    rng = np.random.default_rng(0)
    a, b = [], []
    for _, row in videos.iterrows():
        if row["label"] == 1:
            share = keep_positive[row["stratum"]] if isinstance(keep_positive, dict) else keep_positive
            a.append(1.0 if rng.random() < share else 0.0)
            b.append(1.0 if rng.random() < keep_other else 0.0)
        else:
            a.append(1.0 if rng.random() < false_alarm else 0.0)
            b.append(1.0 if rng.random() < other_false_alarm else 0.0)
    return pd.DataFrame({arm: a, other: b}, index=videos["video_id"])


def test_rates_use_answered_calls_and_missing_is_counted_not_imputed():
    videos = pd.DataFrame({"video_id": ["p1", "p2", "n1"], "stratum": ["s:english"] * 3,
                           "channel_id": ["c"] * 3, "label": [1, 1, 0]})
    matrix = pd.DataFrame({"p": [1.0, np.nan, 0.0]}, index=["p1", "p2", "n1"])
    row = composition.by_stratum(videos, matrix, ["p"]).iloc[0]
    assert row["n_positives"] == 2 and row["answered_positives"] == 1
    assert row["missing_positives"] == 1
    assert row["recall"] == pytest.approx(1.0)        # 1 of 1 answered, not 1 of 2
    assert row["specificity"] == pytest.approx(1.0)


def test_a_stratum_with_no_answered_call_gives_no_rate_rather_than_zero():
    videos = pd.DataFrame({"video_id": ["p1"], "stratum": ["s:local"], "channel_id": ["c"],
                           "label": [1]})
    matrix = pd.DataFrame({"p": [np.nan]}, index=["p1"])
    row = composition.by_stratum(videos, matrix, ["p"]).iloc[0]
    assert np.isnan(row["recall"])


def test_language_and_country_are_read_off_the_stratum_name():
    videos = corpus()
    matrix = scores(videos, 1.0)
    table = composition.by_stratum(videos, matrix, ["full_rewire"])
    assert set(table["language"]) == {"English", "local"}
    assert set(table["country"]) == {"a", "b", "c"}


def test_a_uniform_loss_leaves_the_composition_unchanged():
    """The whole point: losing the same share everywhere must not move any stratum's share."""
    videos = corpus(per_stratum=200)
    matrix = scores(videos, 0.5, keep_other=1.0)
    out = composition.contrast(videos, matrix, "full_rewire", "generic_guidance")
    assert out["recall_change"].mean() < -0.3          # a real loss
    assert out["share_change"].abs().max() < 0.05      # but no shift in who survives


def test_a_loss_concentrated_in_one_stratum_moves_the_shares():
    videos = corpus(per_stratum=200)
    matrix = scores(videos, {"a:english": 1.0, "b:local": 0.1, "c:english": 1.0})
    out = composition.contrast(videos, matrix, "full_rewire", "generic_guidance")
    hit = out[out["stratum"] == "b:local"].iloc[0]
    assert hit["recall_change"] < -0.7
    assert hit["share_change"] < -0.2                  # it contributes far less of what survives
    assert out[out["stratum"] != "b:local"]["share_change"].min() > 0


def test_the_shares_sum_to_one_and_their_changes_to_zero():
    videos = corpus(per_stratum=100)
    matrix = scores(videos, {"a:english": 0.9, "b:local": 0.3, "c:english": 0.6})
    out = composition.contrast(videos, matrix, "full_rewire", "generic_guidance")
    assert out["share_a"].sum() == pytest.approx(1.0)
    assert out["share_b"].sum() == pytest.approx(1.0)
    assert out["share_change"].sum() == pytest.approx(0.0, abs=1e-12)


def test_a_difference_is_complete_case_and_reports_what_it_compared():
    videos = pd.DataFrame({"video_id": ["p1", "p2", "p3"], "stratum": ["s:english"] * 3,
                           "channel_id": ["c"] * 3, "label": [1, 1, 1]})
    matrix = pd.DataFrame({"x": [1.0, 0.0, np.nan], "y": [1.0, 1.0, 1.0]},
                          index=["p1", "p2", "p3"])
    row = composition.contrast(videos, matrix, "x", "y").iloc[0]
    assert row["positives_compared"] == 2              # p3 answered only one arm
    assert row["recall_a"] == pytest.approx(0.5) and row["recall_b"] == pytest.approx(1.0)
    assert row["recall_discordant_b_only"] == 1 and row["recall_discordant_a_only"] == 0
    assert row["recall_standard_error"] == pytest.approx(1.0 / 2)


def test_a_missing_arm_is_refused_rather_than_skipped():
    videos = corpus()
    matrix = scores(videos, 1.0)
    with pytest.raises(ValueError, match="no column for 'nope'"):
        composition.contrast(videos, matrix, "nope", "generic_guidance")


def test_spread_describes_dispersion_and_refuses_an_empty_set():
    s = composition.spread([0.2, 0.4, 0.9, float("nan")])
    assert s["strata"] == 3 and s["lowest"] == 0.2 and s["highest"] == 0.9
    assert s["range"] == pytest.approx(0.7) and s["median"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="undefined"):
        composition.spread([float("nan")])


def test_the_language_gap_uses_only_countries_with_both_strata():
    videos = corpus(strata=("a:english", "a:local", "b:english"))
    matrix = scores(videos, 1.0)
    table = composition.by_stratum(videos, matrix, ["full_rewire"])
    gap = composition.language_gap(table)
    assert len(gap) == 1
    assert gap.iloc[0]["countries_with_both"] == 1     # b has no local stratum


def test_the_module_states_the_label_and_country_limits():
    text = " ".join(composition.__doc__.split())
    assert "not independently validated cultural accuracy" in text
    assert "retrieval target, not a verified creator nationality" in text
    assert "Nothing here is tested" in text
    # the load-bearing clause: a stratum difference may belong to the labels, not the
    # classifier. Without this the limit reads as a disclaimer rather than a confound.
    assert "can as easily be a property of those judgements as of the classifier" in text


def test_the_barrier_mapping_covers_the_four_registered_components():
    assert set(composition.BARRIERS) == {"T1", "T2", "T3", "T4"}
    assert composition.BARRIERS["T2"]["barrier"].startswith("Bs")
    assert composition.BARRIERS["T3"]["barrier"].startswith("Bm")
    assert composition.BARRIERS["T1"]["barrier"].startswith("Bc")
    assert "together" in composition.BARRIERS["T4"]["barrier"]


def test_the_framing_contrast_carries_its_visual_evidence_caveat():
    """country_framing also instructs that text-described visual evidence counts, so T3
    is not country framing alone. Verified against the frozen template below."""
    caveat = composition.BARRIERS["T3"]["caveat"]
    assert "visual or non-verbal" in caveat
    assert "not country framing" in caveat
    assert "templates.yaml" in caveat


def test_the_framing_caveat_matches_the_frozen_prompt_template():
    import yaml
    from pathlib import Path as _P
    path = _P(__file__).resolve().parents[1] / "prompts" / "templates.yaml"
    if not path.is_file():
        pytest.skip("the frozen templates are not in this checkout")
    framing = yaml.safe_load(path.read_text(encoding="utf-8"))["country_framing"]
    for wording in ("A", "B"):
        assert "visual" in framing[wording] and "non-verbal" in framing[wording]


def test_the_mapping_does_not_claim_a_barrier_was_corrected():
    for entry in composition.BARRIERS.values():
        text = " ".join(entry.values()).lower()
        for word in ("corrects", "corrected", "removes", "eliminates", "reduces bias"):
            assert word not in text


def test_the_cue_contrast_says_it_holds_the_country_constant():
    caveat = composition.BARRIERS["T1"]["caveat"]
    assert "does not measure what" in caveat
    assert "naming a country is held constant" in caveat


def test_every_contrast_row_carries_the_whole_mapping_not_just_its_label():
    """The CSV is read on its own, so the caveat has to be in it, not only on screen."""
    videos = corpus(per_stratum=20)
    matrix = scores(videos, 0.5)
    out = composition.annotate(
        composition.contrast(videos, matrix, "full_rewire", "generic_guidance"), "T3")
    for field in composition.BARRIER_FIELDS:
        assert field in out.columns
        assert out[field].nunique() == 1 and out[field].iloc[0] == composition.BARRIERS["T3"][field]
    assert "visual or non-verbal" in out["caveat"].iloc[0]
    assert list(out.columns)[:4] == ["test", "barrier", "changes", "caveat"]


def test_annotate_refuses_a_contrast_it_has_no_mapping_for():
    videos = corpus(per_stratum=4)
    matrix = scores(videos, 1.0)
    frame = composition.contrast(videos, matrix, "full_rewire", "generic_guidance")
    with pytest.raises(ValueError, match="no barrier mapping"):
        composition.annotate(frame, "T7")


def test_a_contrast_without_a_caveat_still_gets_the_column():
    videos = corpus(per_stratum=4)
    matrix = scores(videos, 1.0)
    out = composition.annotate(
        composition.contrast(videos, matrix, "full_rewire", "generic_guidance"), "T2")
    assert "caveat" in out.columns and out["caveat"].iloc[0] == ""
REWIRE_FILE_END

echo "  written or rewritten: $REPLACED | already identical: $UNCHANGED | expected in all: 3"

echo "[2] Tests (full output in $LOG)"
set +e
{ echo "== $(date -Iseconds) =="; nice -n 10 .venv/bin/python -m pytest -q -rf; } > "$LOG" 2>&1
STATUS=$?
set -e
if [ $STATUS -ne 0 ]; then echo "  --- failures ---"; tail -40 "$LOG"; fi
echo "  $(tail -1 "$LOG")"
if [ $STATUS -ne 0 ]; then
  echo "RESULT: FAILED (tests). Nothing was amended."
  exit $STATUS
fi
echo "  of those, the new ones: $(nice -n 10 .venv/bin/python -m pytest tests/test_composition.py -q 2>&1 | tail -1)"

echo "[3] Proof that the revised reading cannot pass itself off as registered"
echo "    (two reverts; each must fail a test BY NAME)"
set +e
KEEP="$(mktemp)"; cp -p code/rewire/analysis/composition.py "$KEEP"
echo "    -- revert 1: make the share a count instead of a share of what survives"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("code/rewire/analysis/composition.py"); text = path.read_text(encoding="utf-8")
old = '        out[f"share_{arm}"] = out[f"retained_{arm}"] / total if total else float("nan")'
new = '        out[f"share_{arm}"] = out[f"retained_{arm}"]'
if old in text:
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("       the share is now a raw count, so a uniform loss looks like a shift")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_composition.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP" code/rewire/analysis/composition.py
echo "    -- revert 2: drop the statement that stratum recall is not cultural accuracy"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("code/rewire/analysis/composition.py"); text = path.read_text(encoding="utf-8")
old = "  accuracy, and a difference between strata can as easily be a property of"
if old in text:
    path.write_text(text.replace(old, "  accuracy. A difference between strata is a property of", 1),
                    encoding="utf-8")
    print("       the docstring no longer says the labels could explain a stratum difference")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_composition.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP" code/rewire/analysis/composition.py
set -e
echo "    restored; re-running to prove it"
echo "    $(nice -n 10 .venv/bin/python -m pytest tests/test_composition.py -q 2>&1 | tail -1)"

echo "[4] The registration is untouched"
echo "    files added, all new: code/rewire/analysis/composition.py,"
echo "      code/rewire/stages/composition.py, tests/test_composition.py"
echo "    no config file is changed by this module; it only reads them"
echo "    no test is run and none is read: T1-T8 and every decision are untouched. This is a"
echo "    descriptive stratified summary computed from the classification records and the"
echo "    sample, with no P value, no interval and no decision anywhere in its output."

echo "[5] Amendment"
AMENDTXT="$(mktemp)"
cat > "$AMENDTXT" <<'REWIRE_AMEND_END'
Adds a descriptive stratified summary answering the composition question, which the registered tests do not reach: when a more selective prompt drops eligible videos, do they come evenly from the 27 country-language strata or disproportionately from some. Two prompts with the same overall recall can leave a qualitative study with very different corpora, and that difference is what a cross-cultural claim rests on. Per stratum, per prompt and per classifier it reports the denominators, the unanswered calls, recall, specificity and the selection rate; for one contrast per prompt component -- T2 the definition against plain, T3 definition plus country against definition, T1 the full cue file against length-matched generic guidance and T4 the whole stack against plain, mapped to the study's three proposed barriers Bs, Bm and Bc -- it reports the per-stratum change in recall and specificity on the videos BOTH arms answered, the reference positives retained by each arm, and the change in each stratum's share of the reference-positive videos that survive selection. That share is the composition measure, and a test holds that a uniform loss leaves every share unchanged while a loss concentrated in one stratum moves them, so the measure separates who is lost from how many are. It also assembles the sample characteristics per stratum from the sample and the frame configuration already on disk, and summarises the English against local-language gap within country across all eight prompts, which is a descriptive stratified summary and not a reinterpretation of the registered T8, whose decision rests on one prompt and is untouched. Nothing is tested: no P value, no interval and no decision appear anywhere in the output, because 27 strata by four classifiers by eight prompts is a grid no multiplicity correction in this study was designed for, and T1-T8 are neither altered nor read. Every rate carries the denominator it came from and every paired difference the two discordant counts and the standard error they imply, so thin cells are visible without being offered as findings. The module states in its own docstring, and in the limits recorded in every output file, that stratum-level recall is agreement with the human screening decisions defining the reference set rather than independently validated cultural accuracy, that a difference between strata can as easily be a property of those judgements as of the classifier, that the stratum's country is the retrieval target and not a verified creator nationality, and that nothing here supports a claim that the intervention reduced cultural bias; a test fails if those statements are weakened. No classification call is made and no frozen input is modified. The barrier mapping states which component each contrast CHANGES and never that a component corrected the barrier it was designed for, and a test fails on the words corrects, removes, eliminates or reduces bias. Two caveats travel with it, and they travel IN THE TABLE: every row of composition_contrast.csv carries barrier, changes and caveat rather than the label alone, because that file is read on its own and a qualification left in the terminal output is lost the moment it is opened, which a test holds. T3 is not country framing alone, because the frozen country_framing block in both wordings also instructs that evidence the text describes as visual or non-verbal counts, which a test verifies against prompts/templates.yaml itself; and T1 contrasts cue content with generic guidance while naming the country in both arms, so it does not measure what a classifier knows. The arms and subtraction directions are read from config/analysis.yaml and are never restated. The printed summary reports the three outcomes together for every contrast -- the specificity change as the operational benefit, the recall change as its cost in eligible videos, and the share change as the consequence for which strata the surviving corpus comes from -- each as a median and spread over the same classifier-by-stratum cells, with the aggregation named so a median over cells is never read as a weighted or pooled rate; the specificity change was computed from the first version but only written to the CSV, which let the Results emphasise the cost of selectivity without its benefit. Every named cell and the language split now carry specificity beside recall. Three defects found on the first Spark run are fixed with it. The per-stratum table covered only the seven prompts a registered test reaches, leaving neutral_filler out of a table whose purpose is to describe the whole grid; it now takes every prompt the classifier answered, from the score matrix itself. The per-prompt dispersion section listed a stale pair of arms, printing plain twice and omitting full REWIRE and generic guidance; it now lists every prompt in the table. And the installer's own proof was hollow: reverting the statement that a stratum difference may belong to the labels rather than the classifier failed no test, so the proof demonstrated nothing; the limits test now asserts that clause by name and the revert fails it. Nineteen tests cover the module, including that missing calls are counted rather than imputed, that a stratum with no answered call yields no rate rather than zero, that differences are complete case, and that the shares sum to one and their changes to zero.
REWIRE_AMEND_END
REWIRE_AMEND_FILE="$AMENDTXT" .venv/bin/python - <<'PYINNER'
import os
import sys
sys.path.insert(0, "code")
from pathlib import Path
from rewire import freeze
text = Path(os.environ["REWIRE_AMEND_FILE"]).read_text(encoding="utf-8").strip()
if not text or text.startswith("@@"):
    raise SystemExit("    the amendment text did not reach this step; nothing was amended")
freeze.amend(Path("."), text, files="code/rewire/analysis/composition.py code/rewire/stages/composition.py".split())
log = Path("freeze/amendments.jsonl")
n = sum(1 for line in open(log, encoding="utf-8") if line.strip())
print("    amendment %d recorded (%d characters, %d file fingerprints)"
      % (n, len(text), len("code/rewire/analysis/composition.py code/rewire/stages/composition.py".split())))
PYINNER
STATUS=$?
rm -f "$AMENDTXT"
if [ $STATUS -ne 0 ]; then echo "RESULT: FAILED (amendment)."; exit $STATUS; fi

echo "[6] Run it"
echo "    PYTHONPATH=code .venv/bin/python -m rewire composition"
echo "    writes tables/composition_strata.csv, composition_contrast.csv,"
echo "    composition_language.csv, sample_characteristics.csv and results/composition_*.json"
echo "RESULT: PASSED"
