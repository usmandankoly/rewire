"""The specificity-first reading of the registered tests. ADDS NOTHING TO THE REGISTRATION.

WHAT THIS IS, AND WHAT IT IS NOT

  The registration states one confirmatory rule and this module does not touch
  it: T1 required a recall gain together with specificity noninferiority, it did
  not hold in any classifier, and the gate it controls stays shut. Every
  registered estimate, interval, P value and decision is read from
  results/analysis_<model>.json exactly as the confirmatory stage wrote it and
  is reported unchanged beside everything here.

  What this module adds is a reading of the SAME numbers against the screening
  objective the study was built for: raising specificity, cutting false
  positives and cutting the number of videos a person must watch. That reading
  is a revised analysis specified on 21 November 2026, after the results were
  known. It is labelled as such in every table and in every output file, and it
  is never described as registered.

THE QUESTION IT IS BUILT TO ANSWER

  A prompt that raises specificity has done one of two things: it has separated
  positives from negatives better, or it has merely become harder to please. The
  two are worth very different amounts to a screening operation. Raising a
  threshold is NOT costless -- it gives up recall -- so the question is not
  whether conservatism is free, but whether the intervention offers a better
  exchange of recall for specificity than the comparison arm's own curve already
  offers.

  With one operating point per prompt that comparison needs the equal-variance
  Gaussian model the study already uses for d' and c: moving arm b along its own
  curve to arm a's false-alarm rate would give recall Phi(z(F_a) + d'_b). The
  difference between that and arm a's observed recall is the recall arm a gave
  up WITHOUT buying separation with it.

  This is a model-based quantity, not an observed operating point. These
  classifiers return a label, not a score, so no operating characteristic was
  measured and none can be, and the alternative operating points were never
  observed: the study never tested whether the comparison arm can in fact be
  driven to them. Where d' falls, the curve itself moved inward and
  the quantity is positive by construction; it is reported as a magnitude, with
  that dependence stated, and it decides nothing.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from rewire.analysis.descriptives import NEGATIVE, POSITIVE, class_frames
from rewire.analysis.discrimination import observed_rate, replicate_rates, _interval
from rewire.stats import sdt

REVISED_ON = "2026-11-21"
BASIS = ("revised analysis, specified 2026-11-21 after the results were known; "
         "not registered and not a confirmatory decision")


def threshold_equivalent_recall(false_alarm_a, d_prime_b, half, n_negatives, n_positives):
    """Recall arm b would reach at arm a's false-alarm rate, along b's own curve."""
    false_alarm_a = sdt.adjust_rates(np.asarray(false_alarm_a, dtype=float), n_negatives, half)
    recall = norm.cdf(norm.ppf(false_alarm_a) + np.asarray(d_prime_b, dtype=float))
    return sdt.adjust_rates(recall, n_positives, half)


def operating_counts(recall: float, specificity: float, prevalence: float, per: int) -> dict:
    """What one arm does to a screening queue of `per` videos at this prevalence."""
    positives = per * prevalence
    found = positives * recall
    false_positives = per * (1.0 - prevalence) * (1.0 - specificity)
    reviewed = found + false_positives
    return {"reviewed": reviewed, "found": found, "missed": positives - found,
            "false_positives": false_positives,
            "precision": (found / reviewed) if reviewed > 0 else float("nan")}


def compare(per_class: dict, n_strata: int, prompt_a: str, prompt_b: str, settings: dict) -> dict:
    """One test, read operationally. Paired: both arms share each replicate's channels."""
    positives, negatives = per_class[POSITIVE], per_class[NEGATIVE]
    half = settings["sdt"]["half_observation"]
    n_pos, n_neg = int(positives["n"]), int(negatives["n"])
    chunk, level = settings["bootstrap_chunk"], settings["interval_level"]

    observed = {}
    for name, prompt in (("a", prompt_a), ("b", prompt_b)):
        observed[f"recall_{name}"] = observed_rate(positives, prompt, n_strata)
        observed[f"false_alarm_{name}"] = observed_rate(negatives, prompt, n_strata)
    d_b, _ = sdt.dprime_and_c_arrays(observed["recall_b"], observed["false_alarm_b"],
                                     n_pos, n_neg, half)
    d_a, _ = sdt.dprime_and_c_arrays(observed["recall_a"], observed["false_alarm_a"],
                                     n_pos, n_neg, half)
    equivalent = float(threshold_equivalent_recall(observed["false_alarm_a"], d_b, half,
                                                   n_neg, n_pos))
    out = {"prompt_a": prompt_a, "prompt_b": prompt_b, "basis": BASIS,
           "n_positives": n_pos, "n_negatives": n_neg, "interval_level": level,
           "recall_a": float(observed["recall_a"]), "recall_b": float(observed["recall_b"]),
           "specificity_a": 1.0 - float(observed["false_alarm_a"]),
           "specificity_b": 1.0 - float(observed["false_alarm_b"]),
           "d_prime_a": float(d_a), "d_prime_b": float(d_b),
           "threshold_equivalent_recall": equivalent,
           "recall_given_up_beyond_a_threshold_move": equivalent - float(observed["recall_a"])}

    hit_a = replicate_rates(positives, prompt_a, n_strata, chunk)
    hit_b = replicate_rates(positives, prompt_b, n_strata, chunk)
    false_a = replicate_rates(negatives, prompt_a, n_strata, chunk)
    false_b = replicate_rates(negatives, prompt_b, n_strata, chunk)
    d_b_rep, _ = sdt.dprime_and_c_arrays(hit_b, false_b, n_pos, n_neg, half)
    equivalent_rep = threshold_equivalent_recall(false_a, d_b_rep, half, n_neg, n_pos)
    shortfall = equivalent_rep - sdt.adjust_rates(hit_a, n_pos, half)
    low, high = _interval(shortfall, level)
    out["shortfall_low"], out["shortfall_high"] = float(low), float(high)
    out["unusable_replicates"] = int(np.isnan(shortfall).sum())
    out["replicates"] = int(positives["weights"].shape[0])
    return out


def queue(row: dict, prevalences, per: int) -> list[dict]:
    """The operational consequence of one test, per `per` videos screened."""
    rows = []
    for prevalence in prevalences:
        a = operating_counts(row["recall_a"], row["specificity_a"], prevalence, per)
        b = operating_counts(row["recall_b"], row["specificity_b"], prevalence, per)
        rows.append({
            "prevalence": prevalence,
            "reviewed_a": a["reviewed"], "reviewed_b": b["reviewed"],
            "reviewed_change": a["reviewed"] - b["reviewed"],
            "found_a": a["found"], "found_b": b["found"],
            "found_change": a["found"] - b["found"],
            "false_positives_change": a["false_positives"] - b["false_positives"],
            "precision_a": a["precision"], "precision_b": b["precision"],
            "precision_change": a["precision"] - b["precision"]})
    return rows
