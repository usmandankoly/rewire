"""Round trip on synthetic data: prompts -> mock model -> parser -> statistics.

A reduced form of the smoke test's first three criteria (Plan, Smoke test),
run entirely on synthetic data with the mock model:

* the planted recall gain of the cue-file test is recovered within tolerance
  and T1 holds;
* a planted specificity loss beyond the margin makes T1 fail, and T2-T6 are
  then not tested;
* transient failures are retried and recovered; a video whose output is never
  valid is scored as missing, never guessed.
"""
import json

import numpy as np
from rewire import config, rng
from rewire.design import lists, prompts
from rewire.run import parse
from rewire.run.mock import MockModel
from rewire.stats import bootstrap, multiplicity, tests

from pathlib import Path

import synthetic

ROOT = Path(__file__).resolve().parents[1]
SMOKE = config.load("smoke")
ANALYSIS = config.load("analysis")
SEED = config.load("study")["seed"]
LABELS = ("daily_life_vlog", "not_daily_life_vlog")
STUDY = synthetic.make_study(SMOKE, SEED)
TEMPLATES = prompts.load_templates(ROOT / "prompts" / "templates.yaml")
GUIDANCE = lists.load_items(ROOT / "lists" / "generic_guidance.txt")[:SMOKE["k_items"]]
FILLER = lists.load_items(ROOT / "lists" / "neutral_filler.txt")[:SMOKE["k_items"]]


def classify(model):
    """Build, call with retries, parse. Returns scores and the attempt record."""
    scores = {}                     # (video_id, prompt) -> share of valid runs positive, or nan
    attempts_used = []
    for video in STUDY.videos:
        built = prompts.build_all(synthetic.for_prompt(video), TEMPLATES, STUDY.cues, GUIDANCE, FILLER)
        for prompt in ("full_rewire", "generic_guidance"):
            assert built[prompt]
            valid = []
            for run in range(SMOKE["runs"]):
                outcome = None
                for attempt in range(SMOKE["attempts_cap"]):
                    result = parse.parse(model.answer(video["video_id"], prompt, run, attempt, LABELS), LABELS)
                    attempts_used.append(attempt)
                    if result.failure is None:
                        outcome = result
                        break
                if outcome is not None:
                    valid.append(outcome.label == LABELS[0])
            scores[(video["video_id"], prompt)] = float(np.mean(valid)) if valid else float("nan")
    return scores, attempts_used


def t1(scores):
    """The cue-file test on the synthetic scores, through the real statistics code."""
    strata = {name: index for index, name in enumerate(STUDY.strata)}
    results = {}
    for label_value, sign in ((1, 1.0), (0, -1.0)):
        rows = [video for video in STUDY.videos if video["label"] == label_value]
        channels = {name: index for index, name in enumerate(sorted({v["channel"] for v in rows}))}
        a = np.array([scores[(video["video_id"], "full_rewire")] for video in rows])
        b = np.array([scores[(video["video_id"], "generic_guidance")] for video in rows])
        stratum = np.array([strata[video["stratum"]] for video in rows])
        channel = np.array([channels[video["channel"]] for video in rows])
        home = bootstrap.home_strata(channel, stratum, len(channels), len(strata),
                                     rng.stream("smoke.bootstrap.home", SEED))
        weights = bootstrap.draw_weights(home, len(strata), SMOKE["bootstrap_replicates"],
                                         rng.stream("smoke.bootstrap.weights", SEED))
        null = 0.0 if label_value == 1 else -ANALYSIS["specificity_margin"]
        results["recall" if label_value == 1 else "specificity"] = tests.paired_comparison(
            a, b, stratum, channel, weights, len(strata), null_value=null,
            level=ANALYSIS["interval_level"], chunk=SMOKE["bootstrap_chunk"], sign=sign)
    return results


def test_planted_recall_gain_is_recovered_and_t1_holds():
    model = MockModel("smokemodel", SMOKE["mock"], STUDY.truth, SEED)
    scores, attempts_used = classify(model)
    results = t1(scores)
    planted = SMOKE["mock"]["recall"]["full_rewire"] - SMOKE["mock"]["recall"]["generic_guidance"]
    assert abs(results["recall"].estimate - planted) < SMOKE["tolerance"]["recall_gain"]
    assert abs(results["specificity"].estimate) < SMOKE["tolerance"]["recall_gain"]
    p_value = tests.cue_file_p_value(results["recall"], results["specificity"])
    decisions = multiplicity.experimental_family(("T1", p_value), {name: 0.001 for name in
                                                 ("T2", "T3", "T4", "T5", "T6")}, ANALYSIS["alpha_one_sided"])
    assert decisions["T1"].holds
    assert all(decisions[name].tested for name in ("T2", "T3", "T4", "T5", "T6"))
    assert max(attempts_used) > 0, "no retry was exercised"

    # a video whose output is never valid is scored as missing, never guessed
    always_invalid = {video["video_id"] for video in STUDY.videos
                      if model._always_invalid(video["video_id"])}
    assert always_invalid
    for video in STUDY.videos:
        for prompt in ("full_rewire", "generic_guidance"):
            missing = np.isnan(scores[(video["video_id"], prompt)])
            assert missing == (video["video_id"] in always_invalid)


def test_planted_specificity_loss_beyond_the_margin_fails_t1_and_stops_t2_to_t6():
    settings = {**SMOKE["mock"], "false_positive_loss": SMOKE["planted_specificity_loss"]}
    model = MockModel("smokemodel", settings, STUDY.truth, SEED)
    scores, _ = classify(model)
    results = t1(scores)
    loss = SMOKE["mock"]["false_positive"] - SMOKE["planted_specificity_loss"]["full_rewire"]
    assert results["specificity"].estimate < -ANALYSIS["specificity_margin"]
    assert abs(results["specificity"].estimate - loss) < SMOKE["tolerance"]["recall_gain"]
    p_value = tests.cue_file_p_value(results["recall"], results["specificity"])
    decisions = multiplicity.experimental_family(("T1", p_value), {name: 0.001 for name in
                                                 ("T2", "T3", "T4", "T5", "T6")}, ANALYSIS["alpha_one_sided"])
    assert not decisions["T1"].holds
    for name in ("T2", "T3", "T4", "T5", "T6"):
        assert not decisions[name].tested and not decisions[name].holds
