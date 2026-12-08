"""T1-T8 tested under the specificity-first objective. A REVISED analysis, not the registration.

WHAT CHANGES AND WHAT DOES NOT

  The registration asked, for every experimental test, whether RECALL rose,
  with specificity allowed to fall by at most the margin. Those tests ran, T1
  did not hold, the gate shut, and T2-T6 were never formally tested. None of
  that is altered here, and the confirmatory stage's own numbers are reported
  beside these ones.

  The screening objective the study was built for is the other way round: raise
  specificity, cut false positives, cut the number of videos a person must
  watch, and accept a recall cost if it is justified. This module tests THAT.
  For every test the null hypothesis is that the specificity difference is at
  most zero, one-sided, and the alternative is that it is greater. It is a
  revised family, specified on 21 November 2026 after the results were known.

WHY THERE IS NO RECALL MARGIN, AND WHAT FOLLOWS FROM THAT

  A specificity-first rule needs two halves to be a trade: specificity must
  rise AND recall must not fall by more than some margin. The study has never
  set that margin, and inventing one here would be the retrospective rule this
  analysis exists to avoid. So the test is specificity superiority ALONE, and
  the recall cost is reported beside every result as a number, never folded
  into the decision.

  The consequence is stated wherever the decisions are: these tests can
  establish that an arm is more selective. They CANNOT establish that the trade
  is worth making. That judgement needs a recall margin, and whoever sets one
  can read it against the recall losses printed in the same row.

THE REGISTERED MACHINERY IS KEPT, ONLY THE ENDPOINT CHANGES

  Everything procedural is the registration's own: the same four classifiers
  and the same classification records, the same paired channel bootstrap at the
  same number of replicates, the same one-sided alpha, the same Holm
  correction, the same GATEKEEPING SEQUENCE -- T1 first, T2-T6 by Holm only if
  T1 holds -- the same missing-output bounds, and the same across-model rule
  that a claim is made in general only where it holds in every confirmatory
  classifier and in at least three. What changes is the endpoint each test is
  decided on, and nothing else. A revised decision is never called registered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rewire import rng
from rewire.analysis import operational
from rewire.analysis.confirmatory import (AGAINST, IN_FAVOUR, OBSERVED, _class_tables, _resolved,
                                          experimental_specs)
from rewire.stats import multiplicity, observational, tests

SPECIFICITY_NULL = 0.0       # superiority: the difference is at most zero under the null
BASIS = ("revised analysis, specified 2026-11-21 after the results were known: the registered "
         "testing procedure is kept unchanged, including the T1 gate, and only the endpoint is "
         "revised; not registered and not a confirmatory decision")
MULTIPLICITY = ("the registered sequence on a revised endpoint: the primary test decided first at "
                "a one-sided alpha of {alpha}, then Holm over the remaining {k} experimental "
                "tests only if it holds")
LIMIT = ("establishes selectivity only: no recall margin is prespecified, so a holding test does "
         "not establish that the trade is worth making")


def family(per_class: dict, specs: dict, settings: dict, mode: str = OBSERVED) -> dict:
    """Specificity superiority for every experimental test, through the registered gate.

    The gatekeeping sequence is the registration's: the primary test is decided
    first, and T2-T6 enter Holm only if it holds. Only the endpoint differs.
    """
    results: dict[str, dict] = {}
    for name, spec in specs.items():
        out = {}
        for label, kind, sign, null in ((0, "specificity", -1.0, SPECIFICITY_NULL),
                                        (1, "recall", 1.0, 0.0)):
            frame, stratum, channel, n_strata, weights = per_class[label]
            a, b = _resolved(frame[spec["a"]].to_numpy(dtype=float),
                             frame[spec["b"]].to_numpy(dtype=float), mode, kind)
            out[kind] = tests.paired_comparison(
                a, b, stratum, channel, weights, n_strata, null_value=null,
                level=settings["interval_level"], chunk=settings["bootstrap_chunk"], sign=sign)
        # The decision is the specificity half alone. The recall half is carried for
        # reporting and is never allowed to decide anything.
        out["p_value"] = out["specificity"].p_value
        out["basis"], out["limit"] = BASIS, LIMIT
        results[name] = out
    primary_name = next((n for n, s in specs.items() if s.get("primary")), None)
    if primary_name is None:
        raise ValueError("no test is marked primary, so the registered gate cannot be applied")
    decisions = multiplicity.experimental_family(
        (primary_name, results[primary_name]["p_value"]),
        {n: results[n]["p_value"] for n in specs if n != primary_name},
        settings["alpha_one_sided"])
    for name in specs:
        results[name]["decision"] = decisions[name]
    return results


ACROSS_RULE = ("a claim is made in general only where it holds in every confirmatory classifier "
               "and in at least three; otherwise results are stated per classifier")


def across_models(holds_by_model: dict, minimum: int) -> dict:
    """The registered across-model rule, applied to the revised decisions.

    `holds_by_model` maps a classifier to whether the test held in it, and
    `minimum` is config/analysis.yaml's across_models_minimum, which carries the
    registered rule's "at least three" rather than hiding the number here.
    """
    if not holds_by_model:
        raise ValueError("no classifier was given, so no across-model claim can be made")
    held = [m for m, holds in holds_by_model.items() if holds]
    general = len(held) == len(holds_by_model) and len(held) >= minimum
    return {"classifiers": len(holds_by_model), "held_in": sorted(held),
            "general": general,
            "statement": ("holds in every classifier evaluated and in at least "
                          f"{minimum}, so it is stated in general" if general
                          else "stated per classifier"),
            "rule": ACROSS_RULE}


def bounded(per_class: dict, specs: dict, settings: dict) -> dict:
    """The same family under each registered reading of the unanswered calls."""
    return {mode: family(per_class, specs, settings, mode) for mode in (AGAINST, IN_FAVOUR)}


def stratum_specificity(videos: pd.DataFrame, score_matrix: pd.DataFrame, prompt: str,
                        fill: float | None = None) -> pd.Series:
    """Specificity of each stratum under one prompt.

    Mirrors confirmatory.stratum_recall on the negatives. With `fill` None an
    unanswered call is left out. Reading one AGAINST the prompt means reading it
    as a positive call, which is a false alarm, so fill 1.0 is the unfavourable
    bound here and 0.0 the favourable one -- the opposite way round from recall.
    """
    frame = videos[videos["label"] == 0].set_index("video_id").join(score_matrix[[prompt]],
                                                                    how="left")
    scores = frame[prompt] if fill is None else frame[prompt].fillna(fill)
    return 1.0 - scores.groupby(frame["stratum"]).mean()


def observational_specificity(videos: pd.DataFrame, score_matrix: pd.DataFrame,
                              distance: pd.Series, settings: dict, seed: int,
                              fill: float | None = None) -> dict:
    """T7 and T8 asked of specificity instead of recall. ADDITIONAL, not the registered pair.

    The registered T7 and T8 are about recall and are untouched. These ask the
    same two questions of the measure the screening objective cares about, with
    the same permutation and sign-flip procedures and the same Holm pairing.
    """
    prompt = settings["tests"]["T7"]["prompt"]
    spec = stratum_specificity(videos, score_matrix, prompt, fill)
    english = spec[[s for s in spec.index if s.endswith(":english")]]
    countries = [s.split(":")[0] for s in english.index]
    x = np.array([distance[c] for c in countries], dtype=float)
    y = english.to_numpy(dtype=float)
    distinct = observational.n_distinct(x)
    if distinct >= settings["min_distinct_distance_values"] and not np.isnan(y).any():
        slope, p_distance = observational.slope_permutation_p(
            x, y, settings["permutations"], rng.stream("perm.cfst.specificity", seed))
    else:
        slope, p_distance = float("nan"), None
    both = sorted({s.split(":")[0] for s in spec.index if s.endswith(":local")}
                  & {s.split(":")[0] for s in spec.index if s.endswith(":english")})
    gaps = np.array([spec[f"{c}:local"] - spec[f"{c}:english"] for c in both], dtype=float)
    mean_gap, p_gap, nonzero = (observational.sign_flip_p(gaps) if len(gaps)
                                else (float("nan"), None, 0))
    descriptive = nonzero < settings["min_nonzero_language_gap"]
    decisions = multiplicity.observational_family(("T7s", p_distance), ("T8s", p_gap), descriptive,
                                                  settings["alpha_one_sided"])
    return {"T7s": {"name": "Cultural distance, specificity", "slope": slope,
                    "p_value": p_distance, "n_strata": int(len(y)),
                    "distinct_distance_values": distinct, "decision": decisions["T7s"],
                    "basis": BASIS},
            "T8s": {"name": "Language gap, specificity", "mean_gap": mean_gap, "p_value": p_gap,
                    "n_countries": int(len(gaps)), "nonzero": nonzero,
                    "descriptive_only": descriptive, "decision": decisions["T8s"],
                    "basis": BASIS}}


def alongside(result: dict, levels: dict, spec: dict, prevalences, per: int) -> dict:
    """The recall cost, the positive yield and the screening volume for one test."""
    a, b = spec["a"], spec["b"]
    out = {"recall_difference": result["recall"].estimate,
           "recall_low": result["recall"].low, "recall_high": result["recall"].high}
    for prevalence in prevalences:
        arm_a = operational.operating_counts(levels[a]["recall"], levels[a]["specificity"],
                                             prevalence, per)
        arm_b = operational.operating_counts(levels[b]["recall"], levels[b]["specificity"],
                                             prevalence, per)
        key = f"{prevalence:g}"
        out[f"reviewed_change@{key}"] = arm_a["reviewed"] - arm_b["reviewed"]
        out[f"found_change@{key}"] = arm_a["found"] - arm_b["found"]
        out[f"precision_change@{key}"] = arm_a["precision"] - arm_b["precision"]
    return out


def levels_from(per_class: dict, specs: dict) -> dict:
    """Observed recall and specificity per prompt, from the same frames the tests use."""
    prompts = sorted({spec[side] for spec in specs.values() for side in ("a", "b")})
    frame_pos = per_class[1][0]
    frame_neg = per_class[0][0]
    out = {}
    for prompt in prompts:
        out[prompt] = {"recall": float(np.nanmean(frame_pos[prompt].to_numpy(dtype=float))),
                       "specificity": 1.0 - float(np.nanmean(frame_neg[prompt].to_numpy(dtype=float)))}
    return out
