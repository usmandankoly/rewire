"""The eight tests for one model, from scores (T1-T8, D02).

Methods, Statistical analysis; Supplementary Methods 9. Every setting comes
from config/analysis.yaml and the prompt pairs from its `tests` section. The
bootstrap weights are drawn once per class of videos and reused for every
comparison, so differences between prompts use matching replicates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rewire import rng
from rewire.stats import bootstrap, multiplicity, observational, tests


def _indexers(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int, int, list[str]]:
    strata = sorted(frame["stratum"].unique())
    channels = sorted(frame["channel_id"].unique())
    stratum = frame["stratum"].map({s: i for i, s in enumerate(strata)}).to_numpy()
    channel = frame["channel_id"].map({c: i for i, c in enumerate(channels)}).to_numpy()
    return stratum, channel, len(strata), len(channels), strata


def _weights(stratum, channel, n_strata, n_channels, settings, seed, name):
    home = bootstrap.home_strata(channel, stratum, n_channels, n_strata, rng.stream(f"{name}.home", seed))
    return bootstrap.draw_weights(home, n_strata, settings["bootstrap_replicates"], rng.stream(f"{name}.weights", seed))


OBSERVED, AGAINST, IN_FAVOUR = "observed", "against", "in_favour"

# Methods, Decision rules: "each test is also bounded by resolving every missing
# call against, then in favour of, each prompt". A score is missing as NaN. For a
# recall difference the reported estimate is mean(a) - mean(b) over positives, so
# it is smallest when a's missing scores count as negative calls and b's as
# positive. For a specificity difference the estimate is spec(a) - spec(b) over
# negatives, which is mean(b) - mean(a) of the raw scores, so it is smallest when
# a's missing scores count as positive calls -- false alarms -- and b's do not.
# "Against" therefore means the arm under test is given the worst reading of
# every call it failed to answer and the comparison arm the best.
_RESOLUTION = {
    (AGAINST, "recall"): (0.0, 1.0),
    (IN_FAVOUR, "recall"): (1.0, 0.0),
    (AGAINST, "specificity"): (1.0, 0.0),
    (IN_FAVOUR, "specificity"): (0.0, 1.0),
}


def _resolved(values_a: np.ndarray, values_b: np.ndarray, mode: str, kind: str):
    if mode == OBSERVED:
        return values_a, values_b
    fill_a, fill_b = _RESOLUTION[(mode, kind)]
    a, b = values_a.copy(), values_b.copy()
    a[np.isnan(a)] = fill_a
    b[np.isnan(b)] = fill_b
    return a, b


def _class_tables(videos: pd.DataFrame, score_matrix: pd.DataFrame, settings: dict, seed: int) -> dict:
    per_class = {}
    for label, class_name in ((1, "positives"), (0, "negatives")):
        frame = videos[videos["label"] == label].set_index("video_id")
        frame = frame.join(score_matrix, how="left")
        stratum, channel, n_strata, n_channels, _ = _indexers(frame.reset_index())
        weights = _weights(stratum, channel, n_strata, n_channels, settings, seed, f"bootstrap.{class_name}")
        per_class[label] = (frame, stratum, channel, n_strata, weights)
    return per_class


def _experimental_family(per_class: dict, family: dict, settings: dict, mode: str = OBSERVED) -> dict:
    """The six experimental tests under one resolution of the missing scores.

    The same bootstrap weights are used for every resolution, so a bound and the
    observed estimate differ only in how the unanswered calls were read.
    """
    results: dict[str, dict] = {}
    for name, spec in family.items():
        out = {}
        for label, kind, sign, null in ((1, "recall", 1.0, 0.0),
                                        (0, "specificity", -1.0, -settings["specificity_margin"])):
            frame, stratum, channel, n_strata, weights = per_class[label]
            a, b = _resolved(frame[spec["a"]].to_numpy(dtype=float),
                             frame[spec["b"]].to_numpy(dtype=float), mode, kind)
            out[kind] = tests.paired_comparison(
                a, b, stratum, channel, weights, n_strata,
                null_value=null, level=settings["interval_level"], chunk=settings["bootstrap_chunk"], sign=sign)
        primary = spec.get("primary", False)
        out["p_value"] = tests.cue_file_p_value(out["recall"], out["specificity"]) if primary else out["recall"].p_value
        results[name] = out
    primary_name = next(n for n, s in family.items() if s.get("primary"))
    decisions = multiplicity.experimental_family(
        (primary_name, results[primary_name]["p_value"]),
        {n: results[n]["p_value"] for n in family if n != primary_name}, settings["alpha_one_sided"])
    for name in family:
        results[name]["decision"] = decisions[name]
    return results


def experimental_specs(settings: dict) -> dict:
    return {name: spec for name, spec in settings["tests"].items() if spec["family"] == "experimental"}


def missing_scores(videos: pd.DataFrame, score_matrix: pd.DataFrame) -> int:
    """How many primary video-prompt cells have no score."""
    frame = videos.set_index("video_id").join(score_matrix, how="left")
    return int(frame[list(score_matrix.columns)].isna().to_numpy().sum())


def paired_tests(videos: pd.DataFrame, score_matrix: pd.DataFrame, settings: dict, seed: int) -> dict:
    """T1-T6 for one model: the experimental family, as observed.

    `videos` holds video_id, stratum, channel_id, label (1 positive) for the
    primary videos; `score_matrix` is videos x prompts. A missing score stays
    missing here; the registered bounds are `bounded_tests`.
    """
    per_class = _class_tables(videos, score_matrix, settings, seed)
    return _experimental_family(per_class, experimental_specs(settings), settings, OBSERVED)


def bounded_tests(videos: pd.DataFrame, score_matrix: pd.DataFrame, settings: dict, seed: int) -> dict:
    """Each experimental test with every missing call resolved against, then in
    favour of, each prompt (Methods, Decision rules).

    Returns {test: {"against": {...}, "in_favour": {...}, "same_decision": bool}}
    where each inner mapping holds the recall and specificity differences, the
    P value and the decision under that resolution. With no missing score the
    two bounds equal the observed estimate exactly, and `n_missing` is 0 so a
    caller can say so rather than implying work was done.
    """
    family = experimental_specs(settings)
    n_missing = missing_scores(videos, score_matrix)
    per_class = _class_tables(videos, score_matrix, settings, seed)
    observed = _experimental_family(per_class, family, settings, OBSERVED)
    if n_missing == 0:
        bounds = {AGAINST: observed, IN_FAVOUR: observed}
    else:
        bounds = {mode: _experimental_family(per_class, family, settings, mode)
                  for mode in (AGAINST, IN_FAVOUR)}
    out = {"n_missing": n_missing, "tests": {}}
    for name in family:
        held = observed[name]["decision"].holds
        same = all(bounds[mode][name]["decision"].holds == held for mode in (AGAINST, IN_FAVOUR))
        out["tests"][name] = {
            "observed_recall": observed[name]["recall"].estimate,
            "observed_holds": held,
            "against": {"recall": bounds[AGAINST][name]["recall"].estimate,
                        "specificity": bounds[AGAINST][name]["specificity"].estimate,
                        "p_value": bounds[AGAINST][name]["p_value"],
                        "holds": bounds[AGAINST][name]["decision"].holds,
                        "tested": bounds[AGAINST][name]["decision"].tested},
            "in_favour": {"recall": bounds[IN_FAVOUR][name]["recall"].estimate,
                          "specificity": bounds[IN_FAVOUR][name]["specificity"].estimate,
                          "p_value": bounds[IN_FAVOUR][name]["p_value"],
                          "holds": bounds[IN_FAVOUR][name]["decision"].holds,
                          "tested": bounds[IN_FAVOUR][name]["decision"].tested},
            "same_decision": same,
        }
    return out


def stratum_recall(videos: pd.DataFrame, score_matrix: pd.DataFrame, prompt: str,
                   fill: float | None = None) -> pd.Series:
    """Mean score of the positives in each stratum under one prompt.

    With `fill` None an unanswered call is left out of its stratum's mean, which
    is the observed reading. With `fill` 0.0 or 1.0 every unanswered call is read
    as a negative or a positive call, which is what the registered bound asks for
    on a test that uses one prompt and so has no comparison arm: "against the
    prompt" is the reading that gives it no credit for a call it did not answer.
    """
    frame = videos[videos["label"] == 1].set_index("video_id").join(score_matrix[[prompt]], how="left")
    scores = frame[prompt] if fill is None else frame[prompt].fillna(fill)
    return scores.groupby(frame["stratum"]).mean()


def unanswered_positives(videos: pd.DataFrame, score_matrix: pd.DataFrame, prompt: str) -> int:
    """Positives with no score under one prompt."""
    frame = videos[videos["label"] == 1].set_index("video_id").join(score_matrix[[prompt]], how="left")
    return int(frame[prompt].isna().sum())


def observational_tests(videos: pd.DataFrame, score_matrix: pd.DataFrame, distance: pd.Series,
                        settings: dict, seed: int, fill: float | None = None) -> dict:
    """T7 and T8 for one model: the observational family.

    `distance` maps a country to its cultural distance. T7 uses the English
    strata; T8 the countries with both strata. `fill` is passed to
    `stratum_recall`: None is the observed reading, 0.0 and 1.0 are the two
    registered bounds.
    """
    prompt = settings["tests"]["T7"]["prompt"]
    recall = stratum_recall(videos, score_matrix, prompt, fill)
    english = recall[[s for s in recall.index if s.endswith(":english")]]
    countries = [s.split(":")[0] for s in english.index]
    x = np.array([distance[c] for c in countries], dtype=float)
    y = english.to_numpy(dtype=float)
    distinct = observational.n_distinct(x)
    if distinct >= settings["min_distinct_distance_values"] and not np.isnan(y).any():
        slope, p_distance = observational.slope_permutation_p(x, y, settings["permutations"],
                                                              rng.stream("perm.cfst", seed))
    else:
        slope, p_distance = float("nan"), None
    both = sorted({s.split(":")[0] for s in recall.index if s.endswith(":local")}
                  & {s.split(":")[0] for s in recall.index if s.endswith(":english")})
    gaps = np.array([recall[f"{c}:local"] - recall[f"{c}:english"] for c in both], dtype=float)
    mean_gap, p_gap, nonzero = observational.sign_flip_p(gaps) if len(gaps) else (float("nan"), None, 0)
    descriptive = nonzero < settings["min_nonzero_language_gap"]
    decisions = multiplicity.observational_family(("T7", p_distance), ("T8", p_gap), descriptive,
                                                  settings["alpha_one_sided"])
    return {"T7": {"slope": slope, "p_value": p_distance, "n_strata": int(len(y)), "decision": decisions["T7"],
                   "distinct_distance_values": distinct},
            "T8": {"mean_gap": mean_gap, "p_value": p_gap, "n_countries": int(len(gaps)), "nonzero": nonzero,
                   "descriptive_only": descriptive, "decision": decisions["T8"]}}


def bounded_observational(videos: pd.DataFrame, score_matrix: pd.DataFrame, distance: pd.Series,
                          settings: dict, seed: int) -> dict:
    """T7 and T8 with every unanswered call read as negative, then as positive.

    These two tests use one prompt, so there is no comparison arm to resolve the
    other way: "against the prompt" is a uniform reading of 0 and "in favour" a
    uniform 1. Which way that moves a slope or a gap depends on which strata the
    unanswered calls fall in, so the direction is reported rather than assumed.
    """
    prompt = settings["tests"]["T7"]["prompt"]
    n_missing = unanswered_positives(videos, score_matrix, prompt)
    observed = observational_tests(videos, score_matrix, distance, settings, seed)
    if n_missing == 0:
        bounds = {AGAINST: observed, IN_FAVOUR: observed}
    else:
        bounds = {AGAINST: observational_tests(videos, score_matrix, distance, settings, seed, 0.0),
                  IN_FAVOUR: observational_tests(videos, score_matrix, distance, settings, seed, 1.0)}
    out = {"n_missing": n_missing, "prompt": prompt, "tests": {}}
    for name, key in (("T7", "slope"), ("T8", "mean_gap")):
        held = observed[name]["decision"].holds
        same = all(bounds[mode][name]["decision"].holds == held for mode in (AGAINST, IN_FAVOUR))
        out["tests"][name] = {
            "observed_estimate": observed[name][key],
            "observed_holds": held,
            "against": {"estimate": bounds[AGAINST][name][key],
                        "p_value": bounds[AGAINST][name]["p_value"],
                        "holds": bounds[AGAINST][name]["decision"].holds},
            "in_favour": {"estimate": bounds[IN_FAVOUR][name][key],
                          "p_value": bounds[IN_FAVOUR][name]["p_value"],
                          "holds": bounds[IN_FAVOUR][name]["decision"].holds},
            "same_decision": same,
        }
    return out


def summary_rows(model: str, experimental: dict, observational_results: dict) -> list[dict]:
    rows = []
    for name, result in experimental.items():
        d = result["decision"]
        rows.append({"model": model, "test": name,
                     "recall_difference": result["recall"].estimate,
                     "recall_low": result["recall"].low, "recall_high": result["recall"].high,
                     "specificity_difference": result["specificity"].estimate,
                     "specificity_low": result["specificity"].low, "specificity_high": result["specificity"].high,
                     "p_value": result["p_value"], "threshold": d.threshold, "tested": d.tested, "holds": d.holds})
    for name, result in observational_results.items():
        d = result["decision"]
        rows.append({"model": model, "test": name,
                     "estimate": result.get("slope", result.get("mean_gap")),
                     "p_value": result["p_value"], "threshold": d.threshold, "tested": d.tested, "holds": d.holds})
    return rows
