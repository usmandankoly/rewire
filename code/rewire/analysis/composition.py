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
