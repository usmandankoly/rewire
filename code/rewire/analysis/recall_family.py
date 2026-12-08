"""The recall endpoint for T2-T6, Holm-corrected without the gate. ADDITIONAL, not confirmatory.

WHY THIS EXISTS

  The registered family was gatekept on T1. T1 did not hold, so T2-T6 were
  never formally tested, and their recall estimates have been reported
  throughout as estimates rather than decisions. The specificity-first family
  (module 49) opened its own gate and decided all six. Presenting only that
  side would leave the registered endpoint undecided while the revised one is
  decided, which reads as a choice of endpoint made to get decisions.

  So this module decides T2-T6 on the ORIGINAL recall endpoint too, with the
  original comparisons, subtraction directions, hypotheses and statistics, and
  with Holm across the five. The two families can then be read side by side.

WHAT IS RECOMPUTED: NOTHING

  Every estimate, interval and P value here is READ from
  results/analysis_<model>.json exactly as the confirmatory stage wrote it. The
  only thing this module computes is the Holm correction over five P values
  that already exist. That is deliberate: the registered numbers must be the
  same numbers, not a second calculation of them.

WHAT THIS IS NOT

  It is not a confirmatory result and it does not reinstate one. The registered
  procedure says these tests are reached only through T1, and T1 did not hold.
  Running them anyway, in a family chosen after seeing that the gate shut,
  carries no study-wide type I error guarantee: Holm controls the error rate
  WITHIN these five tests, not across the decision to run them at all. Every
  output says so, and the registered T1 decision and every historical
  confirmatory decision stand untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

from rewire.stats import multiplicity

GATED_TESTS = ("T2", "T3", "T4", "T5", "T6")
BASIS = ("additional analysis, specified 2026-11-21: the registered recall endpoint, Holm over "
         "T2-T6 WITHOUT the gate, because the registered T1 gate did not open; not confirmatory "
         "and not registered")
LIMIT = ("Holm controls the error rate within these five tests only. The family was run after "
         "the gate was seen to shut, so no study-wide type I error guarantee attaches to it, and "
         "a holding test here does not become a registered finding")


def read_registered(root: Path, results_dir: str, model: str) -> dict:
    """The confirmatory stage's own experimental results, unchanged."""
    path = root / results_dir / f"analysis_{model}.json"
    if not path.is_file():
        raise ValueError(f"results/{path.name} is not there; run the analyse stage first")
    with open(path, encoding="utf-8") as handle:
        body = json.load(handle)
    experimental = body.get("experimental") or {}
    if not experimental:
        raise ValueError(f"results/{path.name} holds no experimental family")
    return experimental


def recall_entries(experimental: dict, tests=GATED_TESTS) -> dict:
    """Estimate, interval and P value per test, taken from the registered record.

    The P value of a non-primary registered test IS its recall P value, because
    the registration decided those tests on recall alone. It is read from the
    recall block where that block carries one, and from the test's own p_value
    otherwise, and a test that carries neither is refused rather than guessed.
    """
    out = {}
    for name in tests:
        entry = experimental.get(name)
        if entry is None:
            raise ValueError(f"the registered record has no {name}")
        recall = entry.get("recall") or {}
        p_value = recall.get("p_value", entry.get("p_value"))
        if p_value is None:
            raise ValueError(f"{name} carries no recall P value, so it cannot be corrected")
        out[name] = {"estimate": recall.get("estimate"), "low": recall.get("low"),
                     "high": recall.get("high"), "p_value": float(p_value),
                     "registered_decision": entry.get("decision") or {}}
    return out


def ungated(entries: dict, alpha: float) -> dict:
    """Holm across the five, with no primary test and no gate."""
    if not entries:
        raise ValueError("no test was given, so there is no family to correct")
    decisions = multiplicity.holm({name: entries[name]["p_value"] for name in entries}, alpha)
    out = {}
    for name, entry in entries.items():
        decision = decisions[name]
        out[name] = {**entry, "holm_threshold": decision.threshold,
                     "additional_decision": "holds" if decision.holds else "not held",
                     "basis": BASIS, "limit": LIMIT}
    return out
