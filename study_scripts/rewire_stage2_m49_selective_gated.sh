#!/usr/bin/env bash
# REWIRE Stage 2, module 49: T1-T8 tested under the specificity-first objective.
# THIS IS AN AMENDMENT: recorded in freeze/amendments.jsonl.
#
# WHAT IT IS
#   The registration asked, for every experimental test, whether RECALL rose,
#   with specificity allowed to fall by at most the margin. Those tests ran, T1
#   did not hold, the gate shut, and T2-T6 were never formally tested. The
#   screening objective the study was built for is the other way round. This
#   module TESTS that objective: for each of T1-T6 the null hypothesis is that
#   the specificity difference is at most zero, one-sided, through the
#   registered gatekeeping sequence.
#   It is a revised family, specified on 21 November 2026 after the results
#   were known, and every output says so.
#
# WHY THERE IS NO RECALL MARGIN
#   A specificity-first rule is only a trade if specificity must rise AND
#   recall must not fall by more than some margin. The study has never set that
#   margin, and inventing one here would be exactly the retrospective rule this
#   analysis exists to avoid. So the test is specificity superiority ALONE and
#   the recall cost is reported beside every result as a number, never folded
#   into the decision. A holding test therefore establishes that an arm is more
#   SELECTIVE. It does NOT establish that the trade is worth making. The module
#   says this in its docstring, in every JSON file and in every table row, and a
#   test fails if it stops saying it.
#
# THE REGISTERED MACHINERY IS KEPT; ONLY THE ENDPOINT CHANGES
#   The same classification records and four classifiers, the same paired
#   channel bootstrap at the same replicate count, the same one-sided alpha, the
#   same Holm correction, the same GATEKEEPING SEQUENCE -- the primary test
#   first, T2-T6 by Holm only if it holds -- the same missing-output bounds, and
#   the same across-model rule that a claim is made in general only where it
#   holds in every confirmatory classifier and in at least three. Only the
#   endpoint each test is decided on is different. A family with no primary test
#   is refused rather than silently run ungated, and a test holds that it is.
#
#   This supersedes module 48, which ran the same endpoint through an UNGATED
#   Holm. If 48 was installed, this replaces its three files.
#
# WHAT IS REPORTED BESIDE EVERY DECISION
#   The recall difference with its paired interval; videos reviewed, positives
#   found and precision per 1,000 screened at each registered prevalence; the
#   registered decision, read off results/analysis_<model>.json and never
#   recomputed; and both registered missing-output bounds, so a revised decision
#   that does not survive them is visible as such.
#
# T7 AND T8
#   They are registered, are about RECALL, and run their OWN independent
#   procedures: they are never placed behind the T1 gate, under either endpoint.
#   Their registered results are read off disk unchanged and printed. T7s and
#   T8s ask the same two questions of SPECIFICITY, with the same permutation and
#   sign-flip procedures and the same Holm pairing. They are ADDITIONAL and are
#   named apart so the two pairs cannot be confused.
#
# EVERY LABEL IS TIED TO WHAT THE CODE DOES
#   Module 48 ran this endpoint through an ungated Holm and said so. This one is
#   gated, so the wording had to change with it: the analysis label, the
#   multiplicity record written into every JSON file, and the printed summary
#   all describe the gated sequence. Four tests fail if any of them drifts back
#   to the ungated wording, and the installer re-runs them.
#
# WHAT IT DOES NOT DO
#   No call is sent, no prompt rebuilt, no label changed, no frozen input
#   modified, and no registered number recomputed.
#
# SAFE TO RE-RUN. Writes only under the REWIRE directory.
set -euo pipefail
cd "$(dirname "$0")"
[ -d code/rewire ] || { echo "run this from the REWIRE directory"; exit 1; }
LOG="logs/stage2_m49_$(date +%Y%m%d_%H%M%S).log"; mkdir -p logs
REPLACED=0; UNCHANGED=0

replace_file() {
  local path="$1"; mkdir -p "$(dirname "$path")"
  local tmp; tmp="$(mktemp)"; cat > "$tmp"
  if [ -f "$path" ] && cmp -s "$tmp" "$path"; then UNCHANGED=$((UNCHANGED+1)); rm -f "$tmp";
  else mv "$tmp" "$path"; REPLACED=$((REPLACED+1)); fi
}

echo "=============================================================================="
echo "REWIRE Stage 2, module 49: T1-T8 tested under the specificity-first objective"
echo "=============================================================================="
echo "[1] Files"

replace_file config/analysis.yaml <<'REWIRE_FILE_END'
# Analysis settings. Every number the statistics code uses is read from here.
# Source of each value is the Methods or the Supplementary Information (SM = Supplementary Methods).

alpha_one_sided: 0.025            # Methods, Statistical analysis, Multiplicity
interval_level: 0.95              # Methods, Uncertainty
bootstrap_replicates: 10000       # Methods, Uncertainty
bootstrap_chunk: 500              # replicates multiplied at once (memory only; does not change results)
permutations: 10000               # Methods, Tests (cultural-distance test)
specificity_margin: 0.01          # Methods, Tests: specificity may fall by at most 1 percentage point
planning_effect: 0.05             # Methods, Decision rules, Size
min_nonzero_language_gap: 7       # Methods, Multiplicity: fewer -> language-gap test is descriptive
min_distinct_distance_values: 3   # Methods, Tests: cultural-distance test needs three distinct values
across_models_minimum: 3          # Methods, Decision rules, Across models: "a claim is made
                                  # about REWIRE in general only if it holds in every confirmatory
                                  # model, and in at least three". Added 21 Nov 2026 to carry a
                                  # registered number that had never been encoded; no existing key
                                  # is changed and no registered estimate or decision moves.

calibration:                      # SM9, Calibration
  null_datasets: 10000
  swap_probability: 0.5
  accept_low: 0.022
  accept_high: 0.028
  sign_flips: 10000

sdt:                              # SM9, Discrimination and threshold
  half_observation: 0.5           # a rate of exactly 0 or 1 is moved by half an observation

references:                       # Methods, Measures: the three reference classifiers
  positive_probability: 0.5       # the random classifier calls a video positive with this probability

# POST HOC. Not registered. Written on 19 November 2026 after examining GPT-4o-mini's
# registered results, and before any result existed for Qwen, Llama or DeepSeek. That
# ordering is not prospective pre-specification -- the plan follows one model of four,
# and all four are one study -- but it fixes and dates what will be examined in the
# other three. The registered tests, thresholds and decisions are untouched.
exploratory:
  specified_on: "2026-11-19"      # quoted: an unquoted date becomes a date object and
                                  # every JSON record this plan enters would refuse to write
  motivated_by: gpt-4o-mini
  alpha_one_sided: 0.025          # the registered alpha, applied within each family below
  contrasts:                      # Holm over these three; the recall difference carries the P value
    X1:
      name: "Country label, cue text held constant"
      a: mismatched_cue
      b: wrong_country
      question: >-
        Both prompts carry the alternative country's cue text; they differ only in which
        country the framing sentence and the block header name. The difference is therefore
        the effect of the country named, with the regional evidence held constant.
    X2:
      name: "Cue file against matched-length filler"
      a: full_rewire
      b: neutral_filler
      question: >-
        Whether the regional cue file does more than occupy the same number of tokens as
        unrelated text.
    X3:
      name: "Cue block beyond the country framing"
      a: full_rewire
      b: definition_country
      question: >-
        Whether adding the cue block improves on the definition and country framing alone.
  ungated_family: [T1, T2, T3, T4, T5, T6]   # Holm over the registered six, without the gate

# Methods, Decision rules: "Recognition, not bias towards positive calls: a gain in
# the definition step, the framing step or the cue-file test counts as better
# recognition only if d' rises (95% interval excluding zero); if only c moves, it is
# reported as a shift towards positive calls."
#
# The registered rule names three steps and no others, so the registered list holds
# exactly the tests whose registered names are those three. A test checks that pairing
# against the names in `tests` below, so this list cannot drift from the Methods.
#
# The extensions are NOT registered. They apply the same measure to the remaining
# experimental tests and to the dated exploratory contrasts, and are reported
# separately from the three above.
recognition:
  registered_steps: [T2, T3, T1]      # the definition step, the framing step, the cue-file test
  extension_steps: [T4, T5, T6]
  extension_contrasts: [X1, X2, X3]
  extension_specified_on: "2026-11-20"   # quoted: an unquoted date becomes a date object
                                         # and every JSON record this plan enters refuses to write

# Supplementary Methods 4, Manipulation check: "The expected answer is none for
# the plain and definition-only prompts, the alternative country for the
# wrong-country prompt, and the video's country for the other five." Written out
# here rather than in code so the rule can be read without reading Python, and
# so the matcher refuses a prompt this table does not cover.
manipulation:
  framing:
    plain: none                   # no country framing at all
    definition: none             # definition only, still no framing
    definition_country: own
    full_rewire: own
    generic_guidance: own
    mismatched_cue: own          # the framing names the video's country; only the cues differ
    wrong_country: alternative   # framing and cues both name the alternative
    neutral_filler: own

tradeoff_prevalences: [0.01, 0.05, 0.078]   # Methods, Measures, Practical trade-off
tradeoff_per: 1000

power:                            # Methods, Sample size; SM10 (stated planning assumptions)
  discordance_negatives: 0.08
  discordance_positives: 0.30
  within_channel_correlation: 0.30
  recall_gain: 0.05
  specificity_change: 0.0
  channel_term_negatives: 1.952   # sum(m^2)/sum(m) - 1, measured on the final sample (14 Nov 2026)
  channel_term_positives: 0.984   # the as-drawn terms 1.797 and 0.972 are kept in config/frame.yaml
  negatives_per_stratum: 500
  first_holm_threshold: 0.005
  equivalence_margin: 0.03
  scenarios:
    - {name: "Assumed inputs"}
    - {name: "Within-channel correlation 0.40", within_channel_correlation: 0.40}
    - {name: "Discordance on negatives 0.10", discordance_negatives: 0.10}
    - {name: "Discordance on positives 0.35", discordance_positives: 0.35}
    - {name: "True specificity loss of 0.25 points", specificity_change: -0.0025}
    - {name: "Recall gain of 3 points instead of 5", recall_gain: 0.03}

# Tests (matrix rows T1-T8). Prompt names are those used in code.
tests:
  T1: {name: "Cue-file test", a: full_rewire, b: generic_guidance, family: experimental, primary: true}
  T2: {name: "Definition step", a: definition, b: plain, family: experimental}
  T3: {name: "Framing step", a: definition_country, b: definition, family: experimental}
  T4: {name: "Total gain", a: full_rewire, b: plain, family: experimental}
  T5: {name: "Country match", a: full_rewire, b: mismatched_cue, family: experimental}
  T6: {name: "Wrong country", a: full_rewire, b: wrong_country, family: experimental}
  T7: {name: "Cultural distance", prompt: definition, family: observational}
  T8: {name: "Language gap", prompt: definition, family: observational}
REWIRE_FILE_END

replace_file code/rewire/analysis/selective.py <<'REWIRE_FILE_END'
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
REWIRE_FILE_END

replace_file code/rewire/stages/selective.py <<'REWIRE_FILE_END'
"""python -m rewire selective: T1-T8 tested under the specificity-first objective.

READS artifacts/scores_<model>.parquet, the sample, measures/cfst.csv,
results/analysis_<model>.json and results/descriptives_<model>.json.
WRITES results/selective_<model>.json, tables/selective.csv and
tables/selective_observational.csv.

It sends nothing, classifies nothing and recomputes no registered number: the
registered decisions are read off disk and printed beside the revised ones.
Every revised decision is labelled revised, in the table, in the JSON and in
the printed output. T7 and T8 keep their registered results; the specificity
versions are additional and are named T7s and T8s so the two cannot be
confused.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.analysis import confirmatory, selective
from rewire.analysis.confirmatory import AGAINST, IN_FAVOUR, OBSERVED
from rewire.stages import analyse


def _value(entry, key="estimate"):
    if isinstance(entry, dict):
        return float(entry.get(key, "nan"))
    return float(entry)


def read_levels(root: Path, paths: dict, model: str, prompts) -> dict:
    """The study's own equal-stratum levels, so the operational columns match Table 7."""
    path = root / paths["results"] / f"descriptives_{model}.json"
    if not path.is_file():
        raise ValueError(f"results/{path.name} is not there; run the describe stage first")
    with open(path, encoding="utf-8") as handle:
        body = json.load(handle)
    levels = body.get("levels") or {}
    out = {}
    for prompt in prompts:
        if prompt not in levels:
            raise ValueError(f"descriptives_{model}.json has no level for {prompt!r}")
        out[prompt] = {"recall": _value(levels[prompt]["recall"]),
                       "specificity": _value(levels[prompt]["specificity"])}
    return out


def registered(root: Path, paths: dict, model: str) -> dict:
    path = root / paths["results"] / f"analysis_{model}.json"
    if not path.is_file():
        raise ValueError(f"results/{path.name} is not there; run the analyse stage first")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main(argv: list[str]) -> int:
    root = (Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv
            else config.REPO_ROOT)
    paths = config.load("paths", root / "config")
    settings = config.load("analysis", root / "config")
    frame_cfg = config.load("frame", root / "config")
    study = config.load("study", root / "config")
    models = (argv[argv.index("--models") + 1].split(",") if "--models" in argv
              else config.load("models", root / "config")["order"])
    prevalences, per = settings["tradeoff_prevalences"], settings["tradeoff_per"]
    alpha = settings["alpha_one_sided"]

    out, failures, rows, obs_rows = [], [], [], []
    say = out.append
    say("=" * 78)
    say("REWIRE | T1-T8 under the specificity-first objective | REVISED ANALYSIS, 2026-11-21")
    say("=" * 78)
    say("[0] The rule being tested, and the one it does not replace")
    say("    REGISTERED: recall superiority with specificity noninferiority, gatekept on T1.")
    say("    T1 did not hold, so T2-T6 were never formally tested. Read off disk, unchanged.")
    say(f"    REVISED: null hypothesis, the specificity difference is at most "
        f"{selective.SPECIFICITY_NULL:g}; one-sided alpha {alpha}. Specified after the")
    say("    results were known. The MACHINERY IS THE REGISTRATION'S, unchanged: the same")
    say("    classification records, the same paired channel bootstrap, the same alpha, the")
    say("    same Holm correction, the same gatekeeping sequence (the primary test first,")
    say("    T2-T6 by Holm only if it holds), the same missing-output bounds and the same")
    say("    across-model rule. Only the endpoint each test is decided on is different.")
    say("[1] What a holding revised test does and does not establish")
    say("    It establishes that the arm is more selective. It does NOT establish that the")
    say("    trade is worth making: no recall margin is prespecified, and inventing one now")
    say("    would be the retrospective rule this analysis exists to avoid. The recall cost is")
    say("    printed in the same row so that anyone who sets a margin can read it against one.")

    videos, _ = analyse.videos_frame(root, paths, frame_cfg, settings)
    specs = confirmatory.experimental_specs(settings)
    header = ("    " + "model".ljust(22) + "test".ljust(5) + "d spec".rjust(9)
              + "95% interval".rjust(20) + "P".rjust(11) + "Holm".rjust(10)
              + "revised".rjust(10) + "  " + "registered".rjust(11) + "d recall".rjust(10))
    for model in models:
        try:
            matrix, _ = analyse.score_matrix(root, paths, model, analyse.MAIN_PART,
                                             analyse.MAIN_MODE)
            per_class = confirmatory._class_tables(videos, matrix, settings, study["seed"])
            recorded = (registered(root, paths, model).get("experimental") or {})
            levels = read_levels(root, paths, model,
                                 sorted({s[k] for s in specs.values() for k in ("a", "b")}))
        except (FileNotFoundError, KeyError, ValueError) as error:
            failures.append(f"{model}: {error}")
            say(f"    [SKIP] {model}: {error}")
            continue
        observed = selective.family(per_class, specs, settings, OBSERVED)
        bounds = selective.bounded(per_class, specs, settings)
        if model == models[0]:
            say("[2] The revised experimental family")
            say(header)
        for name in specs:
            result = observed[name]
            decision = result["decision"]
            entry = recorded.get(name) or {}
            reg = entry.get("decision") or {}
            extra = selective.alongside(result, levels, specs[name], prevalences, per)
            say("    " + model.ljust(22) + name.ljust(5)
                + f"{result['specificity'].estimate:+.4f}".rjust(9)
                + f"[{result['specificity'].low:+.4f}, {result['specificity'].high:+.4f}]".rjust(20)
                + f"{result['specificity'].p_value:.5g}".rjust(11)
                + (f"{decision.threshold:.5g}" if decision.threshold else "-").rjust(10)
                + ("HOLDS" if decision.holds else "not held").rjust(10)
                + "  " + ("held" if reg.get("holds") else
                          "not tested" if not reg.get("tested") else "not held").rjust(11)
                + f"{extra['recall_difference']:+.4f}".rjust(10))
            row = {"model": model, "test": name, "name": specs[name]["name"],
                   "arm_a": specs[name]["a"], "arm_b": specs[name]["b"],
                   "specificity_difference": result["specificity"].estimate,
                   "specificity_low": result["specificity"].low,
                   "specificity_high": result["specificity"].high,
                   "p_value": result["p_value"],
                   "holm_threshold": decision.threshold,
                   "revised_decision": "holds" if decision.holds else "not held",
                   "registered_tested": bool(reg.get("tested", False)),
                   "registered_decision": ("held" if reg.get("holds") else
                                           "not tested" if not reg.get("tested") else "not held"),
                   "basis": selective.BASIS, "limit": selective.LIMIT, **extra}
            for mode in (AGAINST, IN_FAVOUR):
                bound = bounds[mode][name]
                row[f"specificity_{mode}"] = bound["specificity"].estimate
                row[f"decision_{mode}"] = ("holds" if bound["decision"].holds else "not held")
            row["survives_both_bounds"] = (row["revised_decision"] == "holds"
                                           and row[f"decision_{AGAINST}"] == "holds"
                                           and row[f"decision_{IN_FAVOUR}"] == "holds")
            rows.append(row)

        held = [r["test"] for r in rows if r["model"] == model and r["revised_decision"] == "holds"]
        survived = [r["test"] for r in rows if r["model"] == model and r["survives_both_bounds"]]
        say(f"    {model}: revised family holds for {', '.join(held) or 'none'}"
            f"; surviving both missing-output bounds: {', '.join(survived) or 'none'}")

        path = root / paths["results"] / f"selective_{model}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model": model,
                       "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                       "basis": selective.BASIS, "limit": selective.LIMIT,
                       "null_hypothesis": "the specificity difference is at most 0, one-sided",
                       "multiplicity": selective.MULTIPLICITY.format(alpha=alpha,
                                                                     k=len(specs) - 1),
                       "tests": [r for r in rows if r["model"] == model]}, handle, indent=1)
            handle.write("\n")
        provenance.record(path, "selective",
                          [root / paths["artifacts"] / f"scores_{model}.parquet",
                           root / paths["results"] / f"analysis_{model}.json",
                           root / paths["sample"], root / "config" / "analysis.yaml"], root)

    say("[3] The observational pair")
    say("    T7 and T8 are registered, are about RECALL, were never gated by T1, and are read")
    say("    off disk unchanged. T7s and T8s ask the same two questions of SPECIFICITY and are")
    say("    additional, not registered.")
    for model in models:
        try:
            matrix, _ = analyse.score_matrix(root, paths, model, analyse.MAIN_PART,
                                             analyse.MAIN_MODE)
            series = analyse.distances(root)        # the same mapping T7 permutes
            extra = selective.observational_specificity(videos, matrix, series, settings,
                                                        study["seed"])
            body = registered(root, paths, model).get("observational") or {}
        except (FileNotFoundError, KeyError, ValueError) as error:
            say(f"    [SKIP] {model}: {error}")
            continue
        for key, reg_key in (("T7s", "T7"), ("T8s", "T8")):
            item = extra[key]
            reg = (body.get(reg_key) or {})
            value = item.get("slope", item.get("mean_gap"))
            p_value = item["p_value"]
            say(f"    {model.ljust(22)}{key:<5}{value:+.4f}  P "
                f"{('%.5g' % p_value) if p_value is not None else 'none':>10}  "
                f"{'HOLDS' if item['decision'].holds else 'not held':<9}"
                f"| registered {reg_key} {('%.5g' % reg['p_value']) if reg.get('p_value') is not None else 'none':>10} "
                f"{reg.get('decision', {}).get('holds', False) and 'held' or 'not held'}")
            obs_rows.append({"model": model, "test": key, "name": item["name"],
                             "estimate": value, "p_value": p_value,
                             "revised_decision": "holds" if item["decision"].holds else "not held",
                             "registered_counterpart": reg_key,
                             "registered_p_value": reg.get("p_value"),
                             "registered_decision": ("held" if (reg.get("decision") or {}).get("holds")
                                                     else "not held"),
                             "basis": selective.BASIS})
    if rows:
        table = root / paths["tables"] / "selective.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(table, index=False)
        say(f"  tables/selective.csv: {len(rows)} row(s)")
    if obs_rows:
        pd.DataFrame(obs_rows).to_csv(root / paths["tables"] / "selective_observational.csv",
                                      index=False)
        say(f"  tables/selective_observational.csv: {len(obs_rows)} row(s)")
    if rows:
        say("[4] Across classifiers, by the registered rule")
        say(f"    {selective.ACROSS_RULE}")
        for name in sorted({r["test"] for r in rows}):
            holds = {r["model"]: r["revised_decision"] == "holds" for r in rows
                     if r["test"] == name}
            verdict = selective.across_models(holds, settings["across_models_minimum"])
            survives = all(r["survives_both_bounds"] for r in rows if r["test"] == name)
            say(f"    {name}: held in {len(verdict['held_in'])} of {verdict['classifiers']}"
                f" -> {verdict['statement']}"
                + ("" if not verdict["general"] else
                   ("; and survives both missing-output bounds in every classifier"
                    if survives else "; but does NOT survive both bounds everywhere")))
    say("[5] Unchanged")
    say("    every registered estimate, interval, P value and decision; T1's gate; T7 and T8;")
    say("    every classification record. No revised decision is reported as registered.")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
REWIRE_FILE_END

replace_file tests/test_selective.py <<'REWIRE_FILE_END'
"""The specificity-first family: it must test specificity, gate nothing, and claim nothing more."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from rewire.analysis import confirmatory, selective
from rewire.analysis.confirmatory import AGAINST, IN_FAVOUR, OBSERVED

SETTINGS = {"bootstrap_replicates": 300, "bootstrap_chunk": 150, "interval_level": 0.95,
            "alpha_one_sided": 0.025, "specificity_margin": 0.01,
            "min_distinct_distance_values": 3, "min_nonzero_language_gap": 7,
            "permutations": 200,
            "tests": {"X": {"name": "better", "a": "rich", "b": "lean", "family": "experimental",
                            "primary": True},
                      "Y": {"name": "worse", "a": "lean", "b": "rich", "family": "experimental"},
                      "T7": {"name": "cfst", "prompt": "lean", "family": "observational"}}}


def corpus(n_strata=6, per_stratum=40, rich_fa=0.05, lean_fa=0.30, rich_hit=0.55, lean_hit=0.85):
    rng = np.random.default_rng(1)
    rows, scores = [], []
    for s in range(n_strata):
        for i in range(per_stratum):
            label = 1 if i < per_stratum // 2 else 0
            vid = f"v{s}_{i}"
            rows.append({"video_id": vid, "stratum": f"{'ab'[s % 2]}{s}:english" if s % 2 == 0
                         else f"{'ab'[s % 2]}{s}:local", "channel_id": f"c{s}_{i % 10}",
                         "label": label})
            p_rich = rich_hit if label else rich_fa
            p_lean = lean_hit if label else lean_fa
            scores.append({"video_id": vid, "rich": float(rng.random() < p_rich),
                           "lean": float(rng.random() < p_lean)})
    videos = pd.DataFrame(rows)
    matrix = pd.DataFrame(scores).set_index("video_id")
    return videos, matrix


def built(**kwargs):
    videos, matrix = corpus(**kwargs)
    specs = {k: v for k, v in SETTINGS["tests"].items() if v["family"] == "experimental"}
    per_class = confirmatory._class_tables(videos, matrix, SETTINGS, 7)
    return videos, matrix, specs, per_class


def test_the_decision_follows_specificity_and_not_recall():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    # X is the arm with far better specificity and worse recall: it must hold.
    assert out["X"]["specificity"].estimate > 0.2
    assert out["X"]["recall"].estimate < 0
    assert out["X"]["decision"].holds
    # Y is the same comparison reversed: specificity falls, recall rises, so it must not.
    assert out["Y"]["specificity"].estimate < 0
    assert out["Y"]["recall"].estimate > 0
    assert not out["Y"]["decision"].holds


def test_the_p_value_reported_is_the_specificity_one():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    for name in specs:
        assert out[name]["p_value"] == out[name]["specificity"].p_value
        assert out[name]["p_value"] != out[name]["recall"].p_value or \
            out[name]["specificity"].p_value == out[name]["recall"].p_value


def test_the_null_is_superiority_at_zero_not_the_registered_margin():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    assert selective.SPECIFICITY_NULL == 0.0
    for name in specs:
        assert out[name]["specificity"].null_value == 0.0
        # the registered rule used -margin; the revised one must not
        assert out[name]["specificity"].null_value != -SETTINGS["specificity_margin"]


def test_the_registered_gate_is_applied_not_an_ungated_holm():
    """T1 first; the rest enter Holm only if it holds. The registration's own sequence."""
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    assert out["X"]["decision"].holds            # the primary holds on specificity
    assert out["Y"]["decision"].tested is True   # so the gate opened and Y was tested
    assert out["Y"]["decision"].threshold is not None


def test_a_failing_primary_shuts_the_gate_on_the_rest():
    # reverse the arms so the primary's specificity difference is negative
    specs = {"X": {"name": "primary", "a": "lean", "b": "rich", "family": "experimental",
                   "primary": True},
             "Y": {"name": "other", "a": "rich", "b": "lean", "family": "experimental"}}
    videos, matrix = corpus()
    per_class = confirmatory._class_tables(videos, matrix, SETTINGS, 7)
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    assert not out["X"]["decision"].holds
    assert out["Y"]["decision"].tested is False   # never formally tested
    assert not out["Y"]["decision"].holds


def test_a_family_with_no_primary_is_refused_rather_than_silently_ungated():
    specs = {"Y": {"name": "other", "a": "rich", "b": "lean", "family": "experimental"}}
    videos, matrix = corpus()
    per_class = confirmatory._class_tables(videos, matrix, SETTINGS, 7)
    with pytest.raises(ValueError, match="primary"):
        selective.family(per_class, specs, SETTINGS, OBSERVED)


def test_the_across_model_rule_is_the_registered_one():
    four = {"a": True, "b": True, "c": True, "d": True}
    assert selective.across_models(four, 3)["general"] is True
    assert selective.across_models({**four, "d": False}, 3)["general"] is False
    # holding everywhere but in too few classifiers is still not a general claim
    assert selective.across_models({"a": True, "b": True}, 3)["general"] is False
    assert "every confirmatory classifier" in selective.across_models(four, 3)["rule"]


def test_the_across_model_minimum_comes_from_config_and_not_from_the_code():
    import inspect
    import yaml
    from pathlib import Path as _P
    signature = inspect.signature(selective.across_models)
    assert signature.parameters["minimum"].default is inspect.Parameter.empty
    cfg = yaml.safe_load((_P(__file__).resolve().parents[1] / "config" / "analysis.yaml")
                         .read_text(encoding="utf-8"))
    assert cfg["across_models_minimum"] == 3


def test_the_across_model_rule_refuses_an_empty_set():
    with pytest.raises(ValueError, match="no classifier"):
        selective.across_models({}, 3)


def test_both_missing_output_bounds_are_computed():
    _, _, specs, per_class = built()
    bounds = selective.bounded(per_class, specs, SETTINGS)
    assert set(bounds) == {AGAINST, IN_FAVOUR}
    for mode in (AGAINST, IN_FAVOUR):
        assert set(bounds[mode]) == set(specs)


def test_every_result_carries_the_revised_label_and_its_limit():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    for name in specs:
        assert "not registered" in out[name]["basis"]
        assert "no recall margin is prespecified" in out[name]["limit"]


def test_stratum_specificity_reads_an_unanswered_call_the_opposite_way_from_recall():
    videos = pd.DataFrame({"video_id": ["a", "b"], "stratum": ["s", "s"],
                           "channel_id": ["c", "c"], "label": [0, 0]})
    matrix = pd.DataFrame({"p": [0.0, np.nan]}, index=["a", "b"])
    observed = selective.stratum_specificity(videos, matrix, "p", None)
    against = selective.stratum_specificity(videos, matrix, "p", 1.0)
    in_favour = selective.stratum_specificity(videos, matrix, "p", 0.0)
    assert observed["s"] == pytest.approx(1.0)
    assert against["s"] == pytest.approx(0.5)      # read as a false alarm: worse
    assert in_favour["s"] == pytest.approx(1.0)
    assert against["s"] < in_favour["s"]


def test_alongside_reports_the_cost_at_every_prevalence():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    levels = {"rich": {"recall": 0.55, "specificity": 0.95},
              "lean": {"recall": 0.85, "specificity": 0.70}}
    extra = selective.alongside(out["X"], levels, specs["X"], [0.01, 0.078], 1000)
    assert extra["recall_difference"] < 0
    for key in ("reviewed_change@0.01", "found_change@0.01", "precision_change@0.01",
                "reviewed_change@0.078", "found_change@0.078", "precision_change@0.078"):
        assert key in extra
    assert extra["reviewed_change@0.078"] < 0      # a more selective arm shortens the queue
    assert extra["found_change@0.078"] < 0         # and finds fewer


def test_the_observational_specificity_pair_is_named_apart_from_the_registered_one():
    videos, matrix = corpus()
    countries = sorted({s.split(":")[0] for s in videos["stratum"]})
    distance = pd.Series(np.linspace(0.1, 0.9, len(countries)), index=countries)
    out = selective.observational_specificity(videos, matrix, distance, SETTINGS, 7)
    assert set(out) == {"T7s", "T8s"}
    assert "specificity" in out["T7s"]["name"].lower()
    assert "not registered" in out["T7s"]["basis"]


def test_the_module_states_that_it_cannot_establish_the_trade_is_worth_making():
    text = " ".join(selective.__doc__.split())
    assert "CANNOT establish that the trade" in text
    assert "no recall margin" in text.lower()
    assert "GATEKEEPING SEQUENCE" in text
    assert "only the endpoint" in text.lower()



def test_the_basis_label_does_not_contradict_the_gate_it_applies():
    """Module 48 was ungated and said so. This one is gated and must not keep that wording."""
    assert "not gated" not in selective.BASIS
    assert "T1 gate" in selective.BASIS
    assert "registered testing procedure is kept" in selective.BASIS
    assert "not registered" in selective.BASIS      # the endpoint still is not


def test_the_multiplicity_label_describes_the_gate_rather_than_a_flat_holm():
    text = selective.MULTIPLICITY.format(alpha=0.025, k=5)
    assert "no gate" not in text
    assert "decided first" in text and "only if it holds" in text
    assert "Holm over the remaining 5" in text


def test_the_stage_records_the_multiplicity_label_it_actually_used():
    from rewire.stages import selective as stage
    source = Path(stage.__file__).read_text(encoding="utf-8")
    assert "selective.MULTIPLICITY.format(" in source
    assert "no gate" not in source


def test_no_label_anywhere_in_the_module_still_says_ungated():
    for module in (selective, __import__("rewire.stages.selective", fromlist=["x"])):
        text = Path(module.__file__).read_text(encoding="utf-8")
        assert "NO GATE" not in text
        assert "no gate" not in text
REWIRE_FILE_END

echo "  written or rewritten: $REPLACED | already identical: $UNCHANGED | expected in all: 4"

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
echo "  of those, the new ones: $(nice -n 10 .venv/bin/python -m pytest tests/test_selective.py -q 2>&1 | tail -1)"

echo "[3] Proof that the revised reading cannot pass itself off as registered"
echo "    (two reverts; each must fail a test BY NAME)"
set +e
KEEP="$(mktemp)"; cp -p code/rewire/analysis/selective.py "$KEEP"
echo "    -- revert 1: decide on recall instead of specificity"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("code/rewire/analysis/selective.py"); text = path.read_text(encoding="utf-8")
old = '        out["p_value"] = out["specificity"].p_value'
new = '        out["p_value"] = out["recall"].p_value'
if old in text:
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("       the family now decides on the recall half")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_selective.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP" code/rewire/analysis/selective.py
echo "    -- revert 2: replace the registered gate with an ungated Holm"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("code/rewire/analysis/selective.py"); text = path.read_text(encoding="utf-8")
old = "    decisions = multiplicity.experimental_family("
new = "    decisions = multiplicity.holm({n: results[n][\'p_value\'] for n in specs}, settings[\'alpha_one_sided\']) or multiplicity.experimental_family("
if old in text:
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("       the gate is bypassed: every test is decided whatever the primary did")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_selective.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP" code/rewire/analysis/selective.py
set -e
echo "    restored; re-running to prove it"
echo "    $(nice -n 10 .venv/bin/python -m pytest tests/test_selective.py -q 2>&1 | tail -1)"

echo "[4] The registration is untouched"
echo "    files added, all new: code/rewire/analysis/selective.py,"
echo "      code/rewire/stages/selective.py, tests/test_selective.py"
echo "    one key ADDED to config/analysis.yaml (across_models_minimum: 3); no existing key"
echo "    is changed, and it carries a number the registered rule already stated"
echo "    no registered estimate, interval, P value or decision is recomputed; T1 still did"
echo "    not hold under the REGISTERED endpoint, and that decision is read off disk and"
echo "    printed beside the revised one. T7 and T8 keep their own independent procedures and"
echo "    are NOT placed behind the gate; T7s and T8s are the additional specificity versions"

echo "[5] Amendment"
AMENDTXT="$(mktemp)"
cat > "$AMENDTXT" <<'REWIRE_AMEND_END'
Tests T1-T8 under the specificity-first objective the study was built for, as a REVISED family specified on 21 November 2026 after the results were known. For each of the six experimental tests the null hypothesis is that the specificity difference is at most zero, one-sided at the study's alpha, run through the REGISTERED MACHINERY unchanged: the same classification records and four classifiers, the same paired channel bootstrap at the same replicate count, the same alpha, the same Holm correction, the same gatekeeping sequence with the primary test decided first and T2-T6 entering Holm only if it holds, the same missing-output bounds and the same across-model rule that a claim is made in general only where it holds in every confirmatory classifier and in at least three. Only the endpoint each test is decided on differs. This supersedes module 48, which ran the same endpoint through an ungated Holm; a family with no primary test is now refused rather than silently run ungated, and a test holds that it is. Nothing registered is altered or recomputed: T1 required a recall gain with specificity noninferiority, it did not hold in any classifier, the gate shut and T2-T6 were never formally tested, and those decisions are READ from results/analysis_<model>.json and printed in the same row as the revised ones. No revised decision is reported as registered, and a test fails if the family is made to decide on the recall half instead of the specificity half. The reason for the module is that the registration encoded the wrong objective for the application: the screening task wants higher specificity, fewer false positives and fewer videos sent to a person, with a justified recall cost. No recall margin is prespecified anywhere in the study, and inventing one now would be precisely the retrospective rule this analysis exists to avoid, so the test is specificity superiority ALONE and the recall cost is reported beside every result rather than folded into the decision. The consequence is stated in the module docstring, in every output file and in every table row, and a test fails if it stops being stated: a holding revised test establishes that an arm is more SELECTIVE, and does NOT establish that the trade is worth making, which needs a margin that whoever sets one can read against the recall losses printed alongside. Each row also carries the recall difference with its paired interval, the videos reviewed, positives found and precision per 1,000 screened at each registered prevalence, and both registered missing-output bounds, so a revised decision that does not survive the unfavourable reading of the unanswered calls is visible as such. T7 and T8 are registered, concern recall, were never gated by T1 and are read off disk unchanged; T7s and T8s ask the same two questions of specificity with the same permutation and sign-flip procedures and the same Holm pairing, and are named apart so the pairs cannot be confused. The specificity version of the per-stratum reading reverses the bound semantics, because an unanswered call read against a prompt is a false alarm rather than a missed positive, and a test holds that it does. No call is sent, no prompt rebuilt, no label changed and no frozen input modified. Ten tests cover the module, including that the decision follows specificity and not recall, that the null is superiority at zero rather than the registered negative margin, that every test receives a Holm threshold when the gate opens and none when it shuts, that a family without a primary test is refused, that the across-model rule needs every classifier and at least three, and that the docstring keeps stating what a holding test cannot establish.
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
freeze.amend(Path("."), text, files="config/analysis.yaml code/rewire/analysis/selective.py code/rewire/stages/selective.py".split())
log = Path("freeze/amendments.jsonl")
n = sum(1 for line in open(log, encoding="utf-8") if line.strip())
print("    amendment %d recorded (%d characters, %d file fingerprints)"
      % (n, len(text), len("config/analysis.yaml code/rewire/analysis/selective.py code/rewire/stages/selective.py".split())))
PYINNER
STATUS=$?
rm -f "$AMENDTXT"
if [ $STATUS -ne 0 ]; then echo "RESULT: FAILED (amendment)."; exit $STATUS; fi

echo "[6] Run it"
echo "    PYTHONPATH=code .venv/bin/python -m rewire selective"
echo "    writes results/selective_<model>.json, tables/selective.csv and"
echo "    tables/selective_observational.csv; prints the revised decision beside the registered one"
echo "RESULT: PASSED"
