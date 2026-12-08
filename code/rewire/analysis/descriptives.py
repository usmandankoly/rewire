"""What each prompt does on its own: levels, d' and c, and the trade-off.

The tests are all differences. A difference of -0.50 in recall says nothing
about where either prompt sits, and the registered Measures paragraph asks for
the levels as well:

  levels            Recall is the mean score among the sampled positives and
                    specificity is one minus the mean score among negatives,
                    each averaged over the strata with equal weight -- the
                    same estimand the tests use, so a level and a difference
                    describe the same quantity.

  positive-call     Reported weighted to each stratum's FRAME prevalence, not
  rate              the sample's. The sample over-represents positives by
                    design, so the sample's own positive-call rate would not
                    describe screening anything.

  reference rows    An always-positive, an always-negative and a random
                    (positive with probability 0.5) classifier, computed here
                    rather than written down, so a prompt can be read against
                    them.

  d' and c (D01)    Supplementary Methods 9: d' = z(H) - z(F) and
                    c = -[z(H) + z(F)] / 2, with H the recall and F one minus
                    the specificity. Both rates are the equal-stratum
                    weighted levels (decision of 19 November 2026; the
                    alternative, pooling over videos, would weight strata by
                    their sample sizes and so would not match the tested
                    estimand).

  trade-off         Per experimental test, true positives gained and false
                    positives added per 1,000 screened videos at prevalences
                    of 1%, 5% and 7.8% (Methods, Measures). A specificity
                    GAIN prints as a negative number of false positives
                    added, which is false positives avoided; the sign is kept
                    rather than clamped.

Nothing here is a test. No P value, no threshold and no decision is produced,
and none of these figures can turn a test that did not hold into one that did.

Matrix rows: D01, and the Measures paragraph of the Methods.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rewire import rng
from rewire.stats import bootstrap, sdt, tests

POSITIVE, NEGATIVE = 1, 0


def class_frames(videos: pd.DataFrame, score_matrix: pd.DataFrame, settings: dict, seed: int):
    """One frame per class, sharing a single stratum ordering.

    The ordering is taken from the whole videos frame, not from each class, so
    that stratum i means the same stratum for positives and for negatives. The
    frame-weighted rate combines the two per stratum and would be silently
    wrong if the two orderings differed.
    """
    strata = sorted(videos["stratum"].unique())
    index = {name: position for position, name in enumerate(strata)}
    per_class = {}
    for label, name in ((POSITIVE, "positives"), (NEGATIVE, "negatives")):
        frame = videos[videos["label"] == label].set_index("video_id").join(score_matrix, how="left")
        frame = frame.reset_index()
        stratum = frame["stratum"].map(index).to_numpy()
        channels = sorted(frame["channel_id"].unique())
        channel = frame["channel_id"].map({c: i for i, c in enumerate(channels)}).to_numpy()
        home = bootstrap.home_strata(channel, stratum, len(channels), len(strata),
                                     rng.stream(f"bootstrap.{name}.home", seed))
        weights = bootstrap.draw_weights(home, len(strata), settings["bootstrap_replicates"],
                                         rng.stream(f"bootstrap.{name}.weights", seed))
        per_class[label] = {"frame": frame, "stratum": stratum, "channel": channel,
                            "weights": weights, "n": len(frame)}
    return strata, per_class


def frame_prevalence(frame_cfg: dict, strata: list[str]) -> np.ndarray:
    """Each stratum's prevalence in the frame, in the order `strata` gives.

    config/frame.yaml table_1b rows are
    [Country, Language, frame positives, frame negatives, sampled positives,
    negatives replaced], and the stratum name is country:english or
    country:local in lower case.
    """
    by_name = {}
    for row in frame_cfg["table_1b"]["rows"]:
        country, language, frame_positives, frame_negatives, *_ = row
        positives, negatives = float(frame_positives), float(frame_negatives)
        suffix = "english" if str(language).strip().lower() == "english" else "local"
        by_name[f"{str(country).strip().lower()}:{suffix}"] = positives / (positives + negatives)
    missing = [name for name in strata if name not in by_name]
    if missing:
        raise ValueError(f"config/frame.yaml table_1b has no frame counts for {missing}; "
                         f"the positive-call rate is weighted to the frame and cannot be formed")
    return np.array([by_name[name] for name in strata], dtype=float)


def prompt_levels(videos: pd.DataFrame, score_matrix: pd.DataFrame, frame_cfg: dict,
                  settings: dict, seed: int) -> dict:
    """Every prompt's recall, specificity, call rate, d' and c."""
    strata, per_class = class_frames(videos, score_matrix, settings, seed)
    prevalence = frame_prevalence(frame_cfg, strata)
    n_strata = len(strata)
    half = settings["sdt"]["half_observation"]
    out = {}
    for prompt in sorted(score_matrix.columns):
        positives = per_class[POSITIVE]
        negatives = per_class[NEGATIVE]
        hit_values = positives["frame"][prompt].to_numpy(dtype=float)
        miss_values = negatives["frame"][prompt].to_numpy(dtype=float)
        recall = tests.level(hit_values, positives["stratum"], positives["channel"],
                             positives["weights"], n_strata,
                             interval_level=settings["interval_level"],
                             chunk=settings["bootstrap_chunk"])
        specificity = tests.level(1.0 - miss_values, negatives["stratum"], negatives["channel"],
                                  negatives["weights"], n_strata,
                                  interval_level=settings["interval_level"],
                                  chunk=settings["bootstrap_chunk"])
        hit_by_stratum = tests.stratum_rates(hit_values, positives["stratum"], n_strata)
        false_by_stratum = tests.stratum_rates(miss_values, negatives["stratum"], n_strata)
        out[prompt] = {
            "recall": recall,
            "specificity": specificity,
            "positive_call_rate": _call_rate(hit_by_stratum, false_by_stratum, prevalence),
            "no_valid_run_positives": int(np.isnan(hit_values).sum()),
            "no_valid_run_negatives": int(np.isnan(miss_values).sum()),
            **_discrimination(recall.estimate, specificity.estimate,
                              positives["n"], negatives["n"], half),
        }
    return out


def _call_rate(hit_by_stratum: np.ndarray, false_by_stratum: np.ndarray,
               prevalence: np.ndarray) -> float:
    """Positive calls per video screened, each stratum at its frame prevalence."""
    rate = prevalence * hit_by_stratum + (1.0 - prevalence) * false_by_stratum
    usable = ~np.isnan(rate)
    return float(rate[usable].mean()) if usable.any() else float("nan")


def _discrimination(recall: float, specificity: float, n_positives: int, n_negatives: int,
                    half_observation: float) -> dict:
    if any(value is None or np.isnan(value) for value in (recall, specificity)):
        return {"d_prime": float("nan"), "criterion": float("nan")}
    d_prime, criterion = sdt.dprime_and_c(recall, 1.0 - specificity, n_positives, n_negatives,
                                          half_observation)
    return {"d_prime": d_prime, "criterion": criterion}


def reference_rows(videos: pd.DataFrame, frame_cfg: dict, settings: dict, seed: int) -> dict:
    """The three reference classifiers, computed on the same videos.

    They take the same route as a prompt: a score per video, then the same
    equal-stratum averaging. The random one is drawn from the project's own
    seeded stream, so the row is the same on every run.
    """
    strata = sorted(videos["stratum"].unique())
    index = {name: position for position, name in enumerate(strata)}
    prevalence = frame_prevalence(frame_cfg, strata)
    half = settings["sdt"]["half_observation"]
    draw = rng.stream("reference.random", seed)
    probability = settings["references"]["positive_probability"]
    rows = {}
    for name in ("always_positive", "always_negative", "random_half"):
        out = {}
        for label, key in ((POSITIVE, "recall"), (NEGATIVE, "specificity")):
            frame = videos[videos["label"] == label]
            stratum = frame["stratum"].map(index).to_numpy()
            if name == "always_positive":
                score = np.ones(len(frame))
            elif name == "always_negative":
                score = np.zeros(len(frame))
            else:
                score = (draw.random(len(frame)) < probability).astype(float)
            values = score if label == POSITIVE else 1.0 - score
            means = tests.stratum_rates(values, stratum, len(strata))
            out[key] = float(np.nanmean(means))
            out[f"{key}_by_stratum"] = means
            out[f"n_{key}"] = int(len(frame))
        rows[name] = {
            "recall": out["recall"], "specificity": out["specificity"],
            "positive_call_rate": _call_rate(out["recall_by_stratum"],
                                             1.0 - out["specificity_by_stratum"], prevalence),
            **_discrimination(out["recall"], out["specificity"],
                             out["n_recall"], out["n_specificity"], half),
        }
    return rows


def trade_off(analysis: dict, settings: dict) -> list[dict]:
    """True positives gained and false positives added per 1,000 screened.

    Read from the differences the analyse stage already estimated, not
    recomputed: these are arithmetic on those estimates, and recomputing them
    would risk reporting a trade-off that does not match the test beside it.
    A test the registered procedure did not perform is carried through with
    `tested` false, because the arithmetic is the same and the status is what
    says how it may be read.
    """
    per = settings["tradeoff_per"]
    rows = []
    for name in sorted(analysis["experimental"]):
        result = analysis["experimental"][name]
        recall_difference = result["recall"]["estimate"]
        specificity_difference = result["specificity"]["estimate"]
        for prevalence in settings["tradeoff_prevalences"]:
            rows.append({
                "test": name,
                "prevalence": prevalence,
                "per_screened": per,
                "recall_difference": recall_difference,
                "specificity_difference": specificity_difference,
                "true_positives_gained": per * prevalence * recall_difference,
                "false_positives_added": per * (1.0 - prevalence) * (-specificity_difference),
                "tested": result["decision"]["tested"],
                "holds": result["decision"]["holds"],
            })
    return rows
