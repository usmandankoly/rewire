"""Paired differences in d' and c, with the registered 95% interval.

THE REGISTERED RULE (Methods, Decision rules, verbatim)

  "Recognition, not bias towards positive calls: a gain in the definition step,
   the framing step or the cue-file test counts as better recognition only if d'
   rises (95% interval excluding zero); if only c moves, it is reported as a
   shift towards positive calls."

and the measures it is about (Supplementary Methods 9, verbatim)

  "With H the recall and F one minus the specificity, each averaged equally
   across strata, sensitivity is d' = z(H) - z(F) and criterion is
   c = -[z(H) + z(F)]/2, where z is the standard normal quantile. A rate of
   exactly 0 or 1 is moved by half an observation before transformation: within
   a stratum the count is that stratum's videos of the class, and for the
   overall rate it is all videos of the class."

WHAT THIS ADDS, AND WHAT IT DOES NOT

  The point estimates of d' and c already exist, per prompt, in the describe
  stage. What the registered rule needs and the freeze never had is the
  INTERVAL on the DIFFERENCE. An interval on d' itself excluding zero would say
  only that a prompt separates positives from negatives better than chance,
  which is not what "a gain ... rises" asks.

  Nothing here feeds a registered test, a threshold, a P value or a Holm
  family. The rule qualifies how a recall gain is described; it does not decide
  whether a test holds. So no decision can move, and this module adds no P
  value: the registered wording asks for an interval, and an interval is what
  it gets.

WHY THE DIFFERENCE MUST BE PAIRED

  d'(a) and d'(b) are computed on the same videos and the same channels. Two
  intervals, one per prompt, would describe how each prompt's d' varies across
  resampled channels and would say nothing about whether the DIFFERENCE between
  them is distinguishable from zero: the two arms move together, so their
  difference varies far less than either does. Taking the difference inside each
  replicate keeps that covariance. descriptives.class_frames draws the channel
  weights ONCE per class and every prompt reuses them, so within a replicate
  both arms are read off the same resampled channels; this module relies on that
  and a test holds it.

  The half-observation correction uses the fixed class size, as the registered
  text requires for an overall rate, so it is the same in every replicate.

Matrix rows: E03 and D01 (the interval the registered rule asks for).
"""
from __future__ import annotations

import numpy as np

from rewire.analysis.descriptives import NEGATIVE, POSITIVE, class_frames
from rewire.stats import bootstrap, estimand, sdt

# Reported for each difference, in this order.
RISES = "d' rises, 95% interval excluding zero"
FALLS = "d' falls, 95% interval excluding zero"
UNCLEAR = "the interval on d' includes zero"
NO_GAIN = "no gain to qualify: the recall difference is not positive"


def replicate_rates(part: dict, prompt: str, n_strata: int, chunk: int) -> np.ndarray:
    """One class's equal-stratum rate under one prompt, in every replicate.

    The weights come from `part`, which is why every prompt is read off the
    same resampled channels.
    """
    values = part["frame"][prompt].to_numpy(dtype=float)
    sums, counts = bootstrap.channel_sums(values, part["stratum"], part["channel"],
                                          part["weights"].shape[1], n_strata)
    estimates, _ = bootstrap.replicate_estimates(part["weights"], sums, counts, chunk)
    return estimates


def observed_rate(part: dict, prompt: str, n_strata: int) -> float:
    """The same class and prompt, on the data as drawn.

    Taken through estimand.equal_stratum_mean, the one function the study's
    recall and specificity estimates already go through, so the point estimate
    here is the same number the describe stage reports and not a second
    calculation of it.
    """
    values = part["frame"][prompt].to_numpy(dtype=float)
    estimate, _, _ = estimand.equal_stratum_mean(values, part["stratum"], n_strata)
    return float(estimate)


def _interval(replicates: np.ndarray, level: float) -> tuple[float, float]:
    return bootstrap.percentile_interval(replicates, level)


def _verdict(delta: float, low: float, high: float) -> str:
    if np.isnan(delta) or np.isnan(low) or np.isnan(high):
        return UNCLEAR
    if low > 0.0:
        return RISES
    if high < 0.0:
        return FALLS
    return UNCLEAR


def paired(per_class: dict, n_strata: int, prompt_a: str, prompt_b: str,
           settings: dict) -> dict:
    """d', c and their paired differences for one contrast.

    `prompt_a` is the richer arm, so a positive difference means the arm with
    more supplied to it discriminates better.
    """
    positives, negatives = per_class[POSITIVE], per_class[NEGATIVE]
    half = settings["sdt"]["half_observation"]
    level = settings["interval_level"]
    chunk = settings["bootstrap_chunk"]
    n_positives, n_negatives = positives["n"], negatives["n"]

    out = {"prompt_a": prompt_a, "prompt_b": prompt_b,
           "n_positives": int(n_positives), "n_negatives": int(n_negatives),
           "interval_level": level, "replicates": int(positives["weights"].shape[0])}

    # The point estimates, on the data as drawn.
    for name, prompt in (("a", prompt_a), ("b", prompt_b)):
        hit = observed_rate(positives, prompt, n_strata)
        false_alarm = observed_rate(negatives, prompt, n_strata)
        d_prime, criterion = sdt.dprime_and_c(hit, false_alarm, n_positives, n_negatives, half)
        out[f"recall_{name}"] = hit
        out[f"specificity_{name}"] = 1.0 - false_alarm
        out[f"d_prime_{name}"] = d_prime
        out[f"criterion_{name}"] = criterion

    # The same quantities in every replicate, differenced INSIDE the replicate.
    hit_a = replicate_rates(positives, prompt_a, n_strata, chunk)
    hit_b = replicate_rates(positives, prompt_b, n_strata, chunk)
    false_a = replicate_rates(negatives, prompt_a, n_strata, chunk)
    false_b = replicate_rates(negatives, prompt_b, n_strata, chunk)
    d_a, c_a = sdt.dprime_and_c_arrays(hit_a, false_a, n_positives, n_negatives, half)
    d_b, c_b = sdt.dprime_and_c_arrays(hit_b, false_b, n_positives, n_negatives, half)
    delta_d, delta_c = d_a - d_b, c_a - c_b

    out["delta_d_prime"] = out["d_prime_a"] - out["d_prime_b"]
    out["delta_criterion"] = out["criterion_a"] - out["criterion_b"]
    out["d_prime_low"], out["d_prime_high"] = _interval(delta_d, level)
    out["criterion_low"], out["criterion_high"] = _interval(delta_c, level)
    out["unusable_replicates"] = int(np.isnan(delta_d).sum())
    out["d_prime_verdict"] = _verdict(out["delta_d_prime"],
                                      out["d_prime_low"], out["d_prime_high"])
    out["criterion_moves"] = bool(out["criterion_low"] > 0.0 or out["criterion_high"] < 0.0)
    return out


def recognition_verdict(row: dict, recall_difference: float | None) -> str:
    """The registered rule applied to one contrast.

    The rule qualifies a GAIN. Where the recall difference is not positive there
    is no gain to qualify, and saying "not better recognition" would imply the
    rule had been applied and failed. It is reported as not arising instead.
    """
    if recall_difference is None or np.isnan(recall_difference):
        return "the recall difference is not available, so the rule cannot be applied"
    if recall_difference <= 0.0:
        return NO_GAIN
    if row["d_prime_verdict"] == RISES:
        return "better recognition: d' rises with a 95% interval excluding zero"
    if row["criterion_moves"]:
        return ("a shift towards positive calls: d' does not rise with an interval excluding "
                "zero, and c moves")
    return "neither d' nor c moves with a 95% interval excluding zero"


def contrasts(settings: dict) -> list[dict]:
    """The contrasts to report, registered ones first.

    Read from config/analysis.yaml rather than written out here, so the list can
    be read without reading Python, and checked against the registered wording
    by a test.
    """
    block = settings["recognition"]
    tests = settings["tests"]
    out = []
    for key in block["registered_steps"]:
        spec = tests[key]
        out.append({"key": key, "name": spec["name"], "a": spec["a"], "b": spec["b"],
                    "registered": True})
    for key in block.get("extension_steps", []):
        spec = tests[key]
        out.append({"key": key, "name": spec["name"], "a": spec["a"], "b": spec["b"],
                    "registered": False})
    exploratory = settings.get("exploratory", {}).get("contrasts", {})
    for key in block.get("extension_contrasts", []):
        spec = exploratory[key]
        out.append({"key": key, "name": spec["name"], "a": spec["a"], "b": spec["b"],
                    "registered": False})
    return out


def rows(videos, score_matrix, settings: dict, seed: int,
         recall_differences: dict | None = None) -> list[dict]:
    """Every contrast's paired d' and c for one model."""
    strata, per_class = class_frames(videos, score_matrix, settings, seed)
    n_strata = len(strata)
    recall_differences = recall_differences or {}
    out = []
    for spec in contrasts(settings):
        if spec["a"] not in score_matrix.columns or spec["b"] not in score_matrix.columns:
            raise ValueError(f"{spec['key']}: the score matrix has no column for "
                             f"{spec['a']!r} or {spec['b']!r}")
        row = paired(per_class, n_strata, spec["a"], spec["b"], settings)
        row.update({"key": spec["key"], "name": spec["name"], "registered": spec["registered"]})
        row["recall_difference"] = recall_differences.get(spec["key"])
        row["recognition"] = recognition_verdict(row, row["recall_difference"])
        out.append(row)
    return out


__all__ = ["NEGATIVE", "POSITIVE", "contrasts", "observed_rate", "paired",
           "recognition_verdict", "replicate_rates", "rows",
           "FALLS", "NO_GAIN", "RISES", "UNCLEAR"]
