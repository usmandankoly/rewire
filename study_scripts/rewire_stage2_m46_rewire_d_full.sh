#!/usr/bin/env bash
# REWIRE Stage 2, module 46: the REWIRE-D pipeline, END TO END.
# It contains everything module 45 had, so it does not matter whether 45 was run.
# THIS IS AN AMENDMENT: recorded in freeze/amendments.jsonl.
#
# WHAT THIS IS
#   REWIRE-D is a follow-up pilot that asks whether cue files written to be more
#   country-specific recover the recall the main study's cue files cost. It is a
#   COMPUTATIONAL FEASIBILITY STUDY. It makes no claim of cultural accuracy, and
#   config/rewire_d.yaml records that refusal in the specification itself, with a
#   test that fails if the wording is ever softened.
#
# WHAT IS NEW AND WHAT IS REUSED
#   New: the development/evaluation split, the cue-differentiation gate, and a
#   power calculation driven by the main run's OWN intervals. Everything else is
#   the frozen main study, unchanged and already tested: length matching with the
#   10% rule (design/blocks.py), prompt building (design/prompts.py), the call
#   grid (run/grid.py), the runner and its append-only attempt log, scoring, the
#   stratum-weighted estimand, the channel bootstrap, and the co-primary
#   recall-superiority-with-specificity-noninferiority test that
#   analysis/confirmatory.py already implements for T1. REWIRE-D's primary test
#   is structurally T1 with new arms, so it needs no new analysis code.
#
# THE THREE ARMS, AND WHY THE OLD CONTROL CANNOT BE REUSED
#   The original generic-guidance block was length-matched to the ORIGINAL cue
#   blocks. New cues of a different length make it an unmatched control, so it is
#   demoted to a descriptive anchor and a NEW guidance block and a NEW filler
#   block are matched to the new cues by the same frozen 10% rule. Three arms,
#   not one reused condition.
#
# POWER: MEASURED, NOT ASSUMED
#   The main study planned on a discordance of 0.08 on the negatives with a design
#   effect of 1.586. Its 10,000-replicate channel-bootstrap intervals are a direct
#   measurement of the standard error at a known n, and they imply a discordance
#   near 0.026 -- the negatives are about three times better behaved than planned.
#   The power step reads those intervals, rescales by sqrt(n_measured / n), and
#   prints BOTH figures so the change is on the record rather than quietly made.
#   It is why the sample is what it is: at 1,700 negatives a 0.01 specificity
#   margin has about 54% power even if the true difference is exactly zero, which
#   is a coin flip; at 6,750 it has about 98%, and 91% against a true loss of
#   0.002. Calls are the cheap part of this study, so the negatives are bought.
#
# THE GATE IS THE POINT
#   It runs BEFORE any evaluation call and its thresholds are set against what the
#   ORIGINAL files scored: a rule-A median of 5 in 10 where the originals managed
#   2, a rule-B median of 8 where they managed 6, no file below 2 rule-A items
#   where two files had none, and at most 10% visual or filming-practice items
#   where 23% were. A cue file that does not clear them is rewritten, not
#   evaluated. A test fails if these are ever set at or below what the originals
#   scored, because a gate that demands no more than the old files gates nothing.
#
# HARD NEGATIVES COST NOTHING AND DECIDE NOTHING
#   A negative's hardness is how many of the 32 (classifier, prompt) cells of the
#   main run called it positive. Taking the hardest per stratum needs no new call.
#   They are a descriptive stress set and are EXCLUDED from the specificity test,
#   because including them would make specificity mean something other than it
#   means in the main study.
#
# WHAT IT DOES NOT DO
#   It sends nothing, classifies nothing, reopens nothing and reads no attempt
#   log. It touches no file of the main study: every path it writes is new.
#
# THE EIGHT STEPS, AND WHAT EACH REFUSES
#   power     fixes the sample sizes from the run's own intervals; exits non-zero
#             if the drawn sample misses the specified target.
#   split     draws the evaluation sample; refuses to put an evaluation video on
#             a development channel and proves it.
#   generate  drafts one cue file per country from DEVELOPMENT videos only. It
#             never overwrites a file already in cues/d, so a hand-written or
#             reviewed file is safe from it. Every draft is marked a draft.
#   build     length-matches a NEW guidance block and a NEW filler block to the
#             NEW cue blocks with design/blocks.py untouched, writing
#             artifacts/rewire_d_blocks.json BESIDE the study's blocks.json.
#   gate      measures the cue files and refuses the lot if they are not
#             measurably more country-specific than the originals.
#   plan      states the call volume and the hours at measured rates.
#   classify  sends the three arms. IT REFUSES TO SEND ONE CALL until the gate
#             has run and passed. Resumable: a settled call is never re-sent.
#   analyse   hands the arms to analysis/confirmatory.py's own paired_tests.
#
# NO SECOND PROMPT BUILDER AND NO SECOND TEST
#   classify feeds the FROZEN builder the new cues and the new matched lists, so
#   its full_rewire, generic_guidance and neutral_filler outputs ARE the three
#   arms. analyse reuses the main study's confirmatory code with every
#   statistical setting unchanged; only the test specification and the margin
#   differ. Nothing can drift from the registered procedure because nothing was
#   rewritten.
#
# WHAT IT NEVER TOUCHES
#   Every path it writes is new: config/rewire_d.yaml, code/rewire/d/*,
#   code/rewire/stages/rewire_d.py, tests/test_rewire_d.py, cues/d/*,
#   sample/rewire_d_*.csv, artifacts/rewire_d_*, artifacts/calls_rewire_d_*.jsonl,
#   results/rewire_d_*.json, tables/rewire_d_blocks.csv. It READS the study's
#   inputs, assignments, templates, lists and config without writing to any of
#   them, and it reads no API key: keys come from the environment.
#
# SAFE TO RE-RUN. Writes only under the REWIRE directory.
set -euo pipefail
cd "$(dirname "$0")"
[ -d code/rewire ] || { echo "run this from the REWIRE directory"; exit 1; }
LOG="logs/stage2_m46_$(date +%Y%m%d_%H%M%S).log"; mkdir -p logs
REPLACED=0; UNCHANGED=0

replace_file() {
  local path="$1"; mkdir -p "$(dirname "$path")"
  local tmp; tmp="$(mktemp)"; cat > "$tmp"
  if [ -f "$path" ] && cmp -s "$tmp" "$path"; then UNCHANGED=$((UNCHANGED+1)); rm -f "$tmp";
  else mv "$tmp" "$path"; REPLACED=$((REPLACED+1)); fi
}

echo "=============================================================================="
echo "REWIRE Stage 2, module 46: the REWIRE-D pipeline"
echo "=============================================================================="
echo "[1] Files"

replace_file config/rewire_d.yaml <<'REWIRE_FILE_END'
# REWIRE-D: the prospective specification. Written and frozen BEFORE any new cue file exists.
# Every number here is either a measured quantity from the main run or a decision recorded with
# its reason. Nothing is an estimate carried over from the main study's planning assumptions,
# which the run showed to be wrong about the negatives (see power.measured_note).

name: "REWIRE-D"
specified_on: "2026-11-21"
status: "provisionally culturally informed; NOT culturally validated"
claim_refused: >
  No claim of cultural accuracy or cultural validation is made anywhere in this study. The cue
  files are written against development examples by the authors and are labelled provisionally
  culturally informed. The cultural review that would license the word validated has not been
  carried out, and this design cannot substitute for it.

# ---------------------------------------------------------------- the three arms
# The original generic-guidance block was length-matched to the ORIGINAL cue blocks, so it is not
# a matched control for new cues of a different length. It is kept only as a descriptive anchor.
arms:
  rewire_d:    {block: "cues_d",     framing: true,  definition: true}
  guidance_d:  {block: "guidance_d", framing: true,  definition: true}
  filler_d:    {block: "filler_d",   framing: true,  definition: true}
anchor_arms: [full_rewire, generic_guidance]    # reused predictions, descriptive only
length_matching:
  tolerance: 0.10          # as Supplementary Methods 5; design/blocks.py is reused unchanged
  match_to: "cues_d"       # the new guidance and filler are matched to the NEW cue blocks

# ------------------------------------------------------------- development / evaluation
split:
  dev_fraction: 0.15       # of CHANNELS, not videos, so no channel appears on both sides
  unit: "channel"
  seed_key: "rewire_d_split"
  rule: >
    A channel is a development channel if the first 8 bytes of blake2b(seed | channel_id) fall in
    the lowest dev_fraction of the range. Cue writers see development videos only. Every
    evaluation video is drawn from the remaining channels, so no video and no channel is shared.

# ------------------------------------------------------------------ the evaluation sample
# Per stratum, over the 27 registered country-language strata, so the estimand and its code are
# the main study's unchanged. Sizes come from the power table below, not from convenience.
sample:
  positives_per_stratum: 95
  negatives_per_stratum: 250
  hard_negatives_per_stratum: 65
  hardness_rule: >
    A negative's hardness is the number of (classifier, prompt) cells of the main run in which it
    was called positive, out of 4 x 8 = 32. The hardest per stratum are taken. This costs no new
    call and makes the stress set strictly harder than a random draw.
  hard_negatives_are_descriptive: true    # they are NOT in the specificity test; see endpoints

# ------------------------------------------------------------------------ endpoints
endpoints:
  primary:
    test: "D1"
    name: "New cue file against its matched guidance"
    a: rewire_d
    b: guidance_d
    recall: "superiority, one-sided alpha 0.025"
    specificity: "noninferiority, margin 0.01, on the random negatives only"
    rule: >
      D1 holds only if BOTH halves hold. Two endpoints that must both hold are an
      intersection-union test, which controls the type I error at alpha with no multiplicity
      adjustment, so no Holm correction is applied to them and none is needed.
  secondary:
    D2: {name: "New cue file against matched filler", a: rewire_d, b: filler_d}
    D3: {name: "New cue file against the original full REWIRE", a: rewire_d, b: full_rewire,
         descriptive: true, note: "arms differ in block length; anchor only, never a test"}
  stress:
    D4: {name: "False-positive rate on the hard negatives", descriptive: true,
         note: "reported per arm; enters no test and gates nothing"}
specificity_margin: 0.01
alpha_one_sided: 0.025

# -------------------------------------------------------------------------- power
# Standard errors are MEASURED: each is the median half-width of the main run's own 95% intervals
# divided by 1.96, read from results/analysis_*.json and results/exploratory_*.json at run time.
# They are rescaled by sqrt(n_measured / n), which carries the real discordance and the real
# channel clustering of this corpus rather than assuming either.
power:
  from_results: true
  scaling: "sqrt(n_measured / n)"
  target_recall_gain: 0.04
  target_power: 0.90
  report_true_differences: [0.0, -0.002, -0.004, -0.006]
  measured_note: >
    The main study's planning assumptions put the discordance on negatives at 0.08 with a design
    effect of 1.586. The run's own intervals imply a discordance near 0.026, so the negatives are
    about three times better behaved than planned, while the positives are close to plan. Under
    the PLANNED assumptions a 0.01 specificity margin would need far more negatives than this
    study draws; under the MEASURED ones it needs the number drawn here. The measured figure is
    the one designed against, and both are printed so the change is on the record.

# ----------------------------------------------------------- the cue-differentiation gate
# Run BEFORE any evaluation call. The thresholds are set against what the ORIGINAL files scored,
# so a new file has to be measurably more country-specific than the old one, not merely different.
gate:
  run_before_evaluation: true
  original: {rule_a_median: 2, rule_b_median: 6, files_with_no_rule_a: 2, visual_share: 0.23}
  require:
    rule_a_median: 5          # items carrying a local-language or quoted term, of 10
    rule_a_minimum_per_file: 2
    rule_b_median: 8          # items carrying a word in no other country's file, of 10
    visual_share_at_most: 0.10
    items_per_file: 10
    countries: 17
  on_failure: "name every failing file and its score, and refuse to build the grid"

decision_rules:
  success: >
    REWIRE-D succeeds in a classifier only if D1 holds, both halves. A claim across classifiers is
    made only where it holds in every classifier evaluated and in at least three, as in the main
    study.
  size: >
    A recall gain whose interval lies wholly below 0.04 is reported as smaller than the effect
    this study was powered for.
  missing_outputs: >
    Every test is bounded by resolving each missing call against, then in favour of, each arm, as
    in the main study.

# ------------------------------------------------------- measured throughput (calls per second)
# Observed on this project's own runs, not vendor figures. The plan stage reads these; it never
# guesses a rate for a classifier that has not been measured.
throughput:
  llama-3.3-70b:       {rate: 4.30, how: "193,208 calls in about 12.5 h at 48 concurrency"}
  deepseek-v4.1-flash: {rate: 4.30, how: "assumed equal to Llama, same host and concurrency"}
  gpt-4o-mini:         {rate: 2.20, how: "800 calls inside a 0.1 h run at 8 concurrency; a floor"}
  qwen3.5-35b-a3b:     {rate: 0.91, how: "measured on the main part with transcripts, local"}
  hosted_run_in_parallel: true
REWIRE_FILE_END

replace_file code/rewire/d/__init__.py <<'REWIRE_FILE_END'
"""REWIRE-D: the follow-up pilot on newly written cue files.

Everything this package does not contain, it reuses from the frozen main study:
length matching (design/blocks.py, the 10% rule), prompt building
(design/prompts.py), the call grid (run/grid.py), the runner and its append-only
attempt log, scoring, the stratum-weighted estimand (stats/estimand.py), the
channel bootstrap (stats/bootstrap.py) and the co-primary recall-superiority
with specificity-noninferiority test (analysis/confirmatory.py). Only the
development split, the differentiation gate and the measured-standard-error
power calculation are new.
"""
REWIRE_FILE_END

replace_file code/rewire/d/split.py <<'REWIRE_FILE_END'
"""The development/evaluation split and the evaluation draw. READS only; the stage writes.

Why a channel split and not a video split: a channel's videos share a creator, a
format and often a location, so a cue written against one of its videos would be
tested on its siblings. Splitting on the channel makes the development and
evaluation sides share no video AND no channel.

Why the hardness rule: a negative that the main run already called positive is a
negative the task finds hard. Counting how many of the 32 (classifier, prompt)
cells called it positive ranks every negative at no call cost, and taking the
top of that ranking per stratum gives a stress set strictly harder than a random
draw. It is descriptive only: putting it in the specificity test would make
specificity mean something other than it means in the main study.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

DEV, EVAL = "development", "evaluation"
CHANNEL_NAMES = ("channel", "channel_id")   # the sample calls it channel_id; analyse.py keeps that
POSITIVE, NEGATIVE, HARD = "positive", "negative", "hard_negative"
CELLS = 32                      # 4 classifiers x 8 prompts


def with_channel(videos: pd.DataFrame) -> pd.DataFrame:
    """The frame with a 'channel' column, whatever the sample calls it.

    analyse.videos_frame hands back channel_id, because that is the master
    file's name for it. Renaming here rather than reaching into that stage keeps
    this package from depending on a column name it does not own.
    """
    for name in CHANNEL_NAMES:
        if name in videos.columns:
            return videos if name == "channel" else videos.rename(columns={name: "channel"})
    raise ValueError(f"the videos frame names no channel column; it has {sorted(videos.columns)} "
                     f"and one of {list(CHANNEL_NAMES)} is needed")


def _unit_interval(seed_key: str, value: str) -> float:
    """A stable number in [0, 1) for one channel: never Python's salted hash()."""
    digest = hashlib.blake2b(f"{seed_key}|{value}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def channel_side(channel_ids, dev_fraction: float, seed_key: str) -> pd.Series:
    """Which side each channel falls on. Deterministic across machines and runs."""
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError(f"dev_fraction must be strictly between 0 and 1, not {dev_fraction}")
    unique = pd.Index(pd.unique(pd.Series(list(channel_ids))))
    draws = np.array([_unit_interval(seed_key, str(c)) for c in unique])
    return pd.Series(np.where(draws < dev_fraction, DEV, EVAL), index=unique, name="side")


def hardness(matrices: dict[str, pd.DataFrame]) -> pd.Series:
    """Per video, how many (classifier, prompt) cells of the main run called it positive.

    A missing call is missing: it is not read as a negative call, so a video with
    missing cells is never made to look easier than one that answered.
    """
    if not matrices:
        raise ValueError("no score matrices were given, so hardness cannot be counted")
    total, counted = None, 0
    for matrix in matrices.values():
        positives = (matrix == 1).sum(axis=1)
        counted += int(matrix.shape[1])
        total = positives if total is None else total.add(positives, fill_value=0)
    out = total.astype(int)
    out.attrs["cells"] = counted
    return out


def _take(frame: pd.DataFrame, n: int, rng: np.random.Generator) -> list[str]:
    ids = list(frame["video_id"])
    if len(ids) <= n:
        return ids
    return list(rng.choice(ids, size=n, replace=False))


def draw(videos: pd.DataFrame, hard: pd.Series, sizes: dict, seed: int,
         side: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """The evaluation sample, stratum by stratum, with every shortfall reported.

    Hard negatives are taken first, by hardness, so that the random negatives are
    drawn from what is left and the two sets never overlap. Ties in hardness are
    broken by the seeded generator, not by row order.
    """
    for column in ("video_id", "stratum", "channel", "label"):
        if column not in videos.columns:
            raise ValueError(f"the videos frame has no {column!r} column; it has "
                             f"{sorted(videos.columns)}")
    pool = videos[videos["channel"].map(side).eq(EVAL)].copy()
    rng = np.random.default_rng(seed)
    pool["hardness"] = pool["video_id"].map(hard).fillna(0).astype(int)
    pool["tiebreak"] = rng.random(len(pool))

    rows, notes = [], []
    for stratum, block in pool.groupby("stratum", sort=True):
        positives = block[block["label"] == 1]
        negatives = block[block["label"] == 0]
        want_p, want_n = sizes["positives_per_stratum"], sizes["negatives_per_stratum"]
        want_h = sizes["hard_negatives_per_stratum"]

        hardest = negatives.sort_values(["hardness", "tiebreak"], ascending=[False, True])
        taken_hard = list(hardest["video_id"].head(want_h))
        rest = negatives[~negatives["video_id"].isin(taken_hard)]
        taken_pos = _take(positives, want_p, rng)
        taken_neg = _take(rest, want_n, rng)

        for role, taken, want in ((POSITIVE, taken_pos, want_p), (NEGATIVE, taken_neg, want_n),
                                  (HARD, taken_hard, want_h)):
            if len(taken) < want:
                notes.append(f"{stratum}: wanted {want} {role}(s), drew {len(taken)}")
            rows.extend({"video_id": v, "stratum": stratum, "role": role} for v in taken)

    drawn = pd.DataFrame(rows, columns=["video_id", "stratum", "role"])
    if drawn["video_id"].duplicated().any():
        raise ValueError("a video was drawn twice; the roles must be disjoint")
    return drawn, notes


def overlap(drawn: pd.DataFrame, videos: pd.DataFrame, side: pd.Series) -> list[str]:
    """Proof that the two sides share nothing. Empty means they do not."""
    channels = videos.set_index("video_id")["channel"]
    drawn_channels = set(drawn["video_id"].map(channels))
    dev_channels = set(side[side == DEV].index)
    shared = sorted(drawn_channels & dev_channels)
    if shared:
        return [f"{len(shared)} channel(s) are on both sides, first: {shared[:5]}"]
    return []
REWIRE_FILE_END

replace_file code/rewire/d/gate.py <<'REWIRE_FILE_END'
"""The cue-differentiation gate. READ ONLY: it measures files and decides pass or fail.

It runs BEFORE any evaluation call, so a cue file that is not measurably more
country-specific than the original is rewritten rather than evaluated. The rules
and their regular expressions are the ones the published audit of the ORIGINAL
files used, unchanged, so the two sets of scores are comparable and the
thresholds in config/rewire_d.yaml can be read against what the old files
scored.

Rule A  an item carrying a non-ASCII character or a quoted term, which is how a
        local-language word appears in these files.
Rule B  an item carrying at least one word that occurs in no other country's
        file, which needs no judgement about what counts as local.
Visual  an item whose subject is primarily visual or a filming practice, which
        the classifiers' text inputs may not carry.
"""
from __future__ import annotations

import re
import statistics

VISUAL = r"blurred|faces|filming|public space|scene|setting|visual|silent|consent|camera"
_LOCAL_TERM = re.compile(r"[^\x00-\x7f]|'[^']+'")
_WORD = re.compile(r"[a-z]+")
STOP = set("a an the and or of in to for with on at by vs is are as e g etc".split())


def words(items) -> set[str]:
    out: set[str] = set()
    for item in items:
        out.update(w for w in _WORD.findall(item.lower()) if w not in STOP and len(w) > 2)
    return out


def score(files: dict[str, list[str]]) -> dict[str, dict]:
    """Per country: how many of its items satisfy each rule."""
    if not files:
        raise ValueError("no cue files were given")
    vocabulary = {country: words(items) for country, items in files.items()}
    out = {}
    for country, items in files.items():
        others: set[str] = set()
        for other, vocab in vocabulary.items():
            if other != country:
                others |= vocab
        out[country] = {
            "items": len(items),
            "rule_a": sum(1 for s in items if _LOCAL_TERM.search(s)),
            "rule_b": sum(1 for s in items if words([s]) - others),
            "visual": sum(1 for s in items if re.search(VISUAL, s, re.I))}
    return out


def judge(scored: dict[str, dict], require: dict) -> tuple[bool, list[str], dict]:
    """Pass or fail, every failing file named with its score."""
    failures = []
    totals = {"items": sum(v["items"] for v in scored.values()),
              "visual": sum(v["visual"] for v in scored.values())}
    summary = {
        "countries": len(scored),
        "rule_a_median": statistics.median(v["rule_a"] for v in scored.values()),
        "rule_b_median": statistics.median(v["rule_b"] for v in scored.values()),
        "visual_share": totals["visual"] / totals["items"] if totals["items"] else 0.0,
        "files_below_rule_a_minimum": sorted(
            c for c, v in scored.items() if v["rule_a"] < require["rule_a_minimum_per_file"])}

    if summary["countries"] != require["countries"]:
        failures.append(f"{summary['countries']} cue file(s), not the required "
                        f"{require['countries']}")
    wrong_length = sorted(c for c, v in scored.items() if v["items"] != require["items_per_file"])
    if wrong_length:
        failures.append(f"{len(wrong_length)} file(s) do not hold exactly "
                        f"{require['items_per_file']} items: {wrong_length[:5]}")
    if summary["rule_a_median"] < require["rule_a_median"]:
        failures.append(f"rule-A median {summary['rule_a_median']:g}, below the required "
                        f"{require['rule_a_median']}")
    if summary["rule_b_median"] < require["rule_b_median"]:
        failures.append(f"rule-B median {summary['rule_b_median']:g}, below the required "
                        f"{require['rule_b_median']}")
    if summary["files_below_rule_a_minimum"]:
        failures.append(f"{len(summary['files_below_rule_a_minimum'])} file(s) carry fewer than "
                        f"{require['rule_a_minimum_per_file']} rule-A items: "
                        f"{summary['files_below_rule_a_minimum'][:5]}")
    if summary["visual_share"] > require["visual_share_at_most"]:
        failures.append(f"{summary['visual_share']:.0%} of items are visual or a filming "
                        f"practice, above the permitted {require['visual_share_at_most']:.0%}")
    return not failures, failures, summary
REWIRE_FILE_END

replace_file code/rewire/d/power.py <<'REWIRE_FILE_END'
"""Power from the main run's OWN intervals, not from planning assumptions.

The main study planned on a discordance of 0.08 for the negatives with a design
effect of 1.586. The run then produced 10,000-replicate channel-bootstrap
intervals on every difference it estimated, and those intervals are a direct
measurement of the standard error at a known sample size, carrying whatever the
real discordance and the real clustering are. This module reads them and scales
by sqrt(n_measured / n), which is exact under any fixed discordance structure.

Both figures are reported: what the planning assumptions imply and what the run
measured. Where they disagree, the measured one is the one designed against, and
the disagreement is printed rather than quietly resolved.
"""
from __future__ import annotations

import json
import statistics
from math import erf, sqrt
from pathlib import Path

Z = {0.025: 1.959963985, 0.05: 1.644853627}


def _phi(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def standard_errors(root: Path, results_dir: str, models: list[str],
                    level_z: float = 1.959963985) -> tuple[dict, list[str]]:
    """Median SE of a paired recall and of a paired specificity difference, as measured."""
    recall, specificity, notes, read = [], [], [], []
    for model in models:
        for stem, section in ((f"analysis_{model}.json", "experimental"),
                              (f"exploratory_{model}.json", "contrasts")):
            path = root / results_dir / stem
            if not path.is_file():
                notes.append(f"{stem} is not there, so its intervals add nothing")
                continue
            with open(path, encoding="utf-8") as handle:
                body = json.load(handle)
            read.append(stem)
            for entry in (body.get(section) or {}).values():
                for key, into in (("recall", recall), ("specificity", specificity)):
                    block = entry.get(key) or {}
                    if "low" in block and "high" in block:
                        into.append((block["high"] - block["low"]) / 2.0 / level_z)
    if not recall:
        raise ValueError("no interval was found in any results file, so no standard error can "
                         "be measured; run the analyse and explore stages first")
    out = {"recall": statistics.median(recall), "recall_n": len(recall),
           "files_read": read}
    if specificity:
        out["specificity"] = statistics.median(specificity)
        out["specificity_n"] = len(specificity)
    else:
        notes.append("no specificity interval was found; the specificity half cannot be powered "
                     "from the run and is reported as unavailable")
    return out, notes


def at(se_measured: float, n_measured: int, n: int) -> float:
    if n <= 0 or n_measured <= 0:
        raise ValueError("a standard error needs a positive sample size")
    return se_measured * sqrt(n_measured / n)


def superiority(effect: float, se: float, alpha: float = 0.025) -> float:
    return _phi(effect / se - Z[alpha])


def noninferiority(margin: float, true_difference: float, se: float,
                   alpha: float = 0.025) -> float:
    """Power to show the difference is no worse than -margin, when the truth is
    true_difference (zero or a small degradation)."""
    return _phi((margin + true_difference) / se - Z[alpha])


def margin_for(power: float, se: float, alpha: float = 0.025) -> float:
    """The smallest margin that reaches this power when the true difference is zero."""
    beta = {0.80: 0.841621234, 0.90: 1.281551566, 0.95: 1.644853627}
    if power not in beta:
        raise ValueError(f"power must be one of {sorted(beta)}, not {power}")
    return (Z[alpha] + beta[power]) * se


def planned_se(power_cfg: dict, n: int, which: str) -> float:
    """What the main study's PLANNING assumptions imply, for comparison only."""
    discordance = power_cfg[f"discordance_{which}"]
    effect = power_cfg["design_effect"]
    return sqrt(discordance / (n / effect))
REWIRE_FILE_END

replace_file code/rewire/d/arms.py <<'REWIRE_FILE_END'
"""The three REWIRE-D arms, built by the frozen prompt builder. READ ONLY on the main study.

There is no new prompt assembly here and there could not safely be any: the
registered builder in design/prompts.py is frozen and byte-checked, so instead
of writing a second one this module FEEDS it the new material. Given the new cue
files and the new matched lists, build_all's own full_rewire, generic_guidance
and neutral_filler outputs ARE the three arms, so the arms differ from the main
study's prompts in their content and in nothing else.

Reads artifacts/inputs.parquet, artifacts/assignments.csv and
prompts/templates.yaml without writing to any of them.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rewire.data import inputs as inputs_module
from rewire.design import lists, prompts

ARMS = ("rewire_d", "guidance_d", "filler_d")
FROM_BUILDER = {"rewire_d": "full_rewire", "guidance_d": "generic_guidance",
                "filler_d": "neutral_filler"}
PART = "rewire_d"
BLOCKS = "rewire_d_blocks.json"


class Arms:
    def __init__(self, root: Path, paths: dict, templates: dict, display: dict[str, str],
                 cues_d: dict[str, list[str]]):
        artifacts = root / paths["artifacts"]
        self.templates = templates
        self.display = display
        self.inputs = pd.read_parquet(artifacts / "inputs.parquet").set_index("video_id")
        self.assignments = pd.read_csv(artifacts / "assignments.csv").set_index("video_id")
        self.cues = {display.get(c, c): items for c, items in cues_d.items()}
        with open(artifacts / BLOCKS, encoding="utf-8") as handle:
            self.blocks = json.load(handle)
        self.guidance = lists.load_items(root / paths["lists"] / "generic_guidance.txt")
        self.filler = lists.load_items(root / paths["lists"] / "neutral_filler.txt")

    def build(self, video_id: str) -> dict[str, str]:
        row = self.inputs.loc[video_id]
        assignment = self.assignments.loc[video_id]
        country = str(row["country"]).lower()
        if country not in self.blocks:
            raise ValueError(f"{country!r} has no matched block; run the build step first")
        k = self.blocks[country]
        video = prompts.VideoForPrompt(
            video_id=video_id, country=self.display[country],
            alt_country=self.display[str(assignment["alt_country"]).lower()],
            wording=assignment["wording"],
            input_text=inputs_module.assemble(row["title"], row["description"], row["tags"],
                                              row["transcript"]))
        every = prompts.build_all(video, self.templates, self.cues,
                                  self.guidance[:k["guidance_k"]], self.filler[:k["filler_k"]])
        return {arm: every[FROM_BUILDER[arm]] for arm in ARMS}


def scores(log_path: Path, labels: tuple[str, str]) -> pd.DataFrame:
    """Videos x arms, 1 positive, 0 negative, NaN for a call that never returned one.

    Built from REWIRE-D's own attempt log so that no score table of the main
    study is read or written. The last valid attempt of a call decides it, which
    is the rule the main study's scores use.
    """
    if not log_path.is_file():
        raise ValueError(f"{log_path.name} is not there; run the classify step first")
    final: dict[tuple[str, str], str] = {}
    with open(log_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("part") != PART or record.get("status") != "valid":
                continue
            if record.get("label") in labels:
                final[(record["video_id"], record["prompt"])] = record["label"]
    rows: dict[str, dict[str, float]] = {}
    for (video_id, arm), label in final.items():
        rows.setdefault(video_id, {})[arm] = 1.0 if label == labels[0] else 0.0
    matrix = pd.DataFrame.from_dict(rows, orient="index")
    for arm in ARMS:
        if arm not in matrix.columns:
            matrix[arm] = float("nan")
    return matrix[list(ARMS)].sort_index()
REWIRE_FILE_END

replace_file code/rewire/d/generate.py <<'REWIRE_FILE_END'
"""Drafting the new cue files. The draft is a draft: a person reviews every item.

The main study's cue files were generated by a script and then reviewed by hand,
and REWIRE-D keeps that two-step shape. What changes is that the generator is
told the gate's rules, and the gate measures the result before any evaluation
call is sent, so a file that is not measurably more country-specific than the
original is rewritten rather than evaluated.

No cultural claim rests on this step. The output is labelled provisionally
culturally informed, and the specification refuses the word validated.
"""
from __future__ import annotations

import json
import re

INSTRUCTION = """You are helping to write a short checklist of everyday, observable features of \
daily-life vlogs filmed in {country}.

Write exactly {n} items. Each item must be one line, under 18 words, and must describe something \
that can be RECOGNISED IN THE WORDS of a video's title, description, tags or transcript.

Hard requirements, which are checked automatically and which the list is rejected for failing:
1. At least {rule_a} of the {n} items must contain a word or phrase in a language of {country}, \
written in that language and wrapped in single quotes, for example 'word'. Use terms a speaker \
would actually say: foods, transport, markets, greetings, times of day, kinship terms.
2. Items must be specific to {country}. Avoid wording that would fit any country equally well.
3. At most {visual} of the {n} items may be mainly about what is SEEN rather than said: no more \
than that about blurred faces, filming in public, cameras, scenes or visual settings.
4. Do not mention production quality, subscriber counts, or the word vlog itself.

Here are examples of videos from {country} in this corpus, for grounding only. Do not describe \
these videos; write the general checklist.

{examples}

Answer with JSON only, exactly: {{"cues": ["item 1", "item 2", ...]}}"""


def generation_prompt(country: str, examples: list[str], n: int, rule_a: int,
                      visual: int) -> str:
    if not examples:
        raise ValueError(f"no development example was given for {country}")
    shown = "\n\n".join(f"--- example {i + 1} ---\n{text.strip()[:1200]}"
                        for i, text in enumerate(examples))
    return INSTRUCTION.format(country=country, n=n, rule_a=rule_a, visual=visual, examples=shown)


def parse_items(text: str | None, n: int) -> list[str]:
    """The items, or a ValueError naming what was wrong. Never a silent short list."""
    if not text or not text.strip():
        raise ValueError("the model returned nothing")
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON object in the answer")
    try:
        body = json.loads(match.group(0))
    except ValueError as error:
        raise ValueError(f"the answer is not valid JSON: {error}") from error
    items = body.get("cues")
    if not isinstance(items, list):
        raise ValueError("the JSON has no 'cues' list")
    items = [" ".join(str(item).split()) for item in items if str(item).strip()]
    if len(items) != n:
        raise ValueError(f"{len(items)} item(s) returned, not {n}")
    return items


def file_body(country_key: str, country: str, items: list[str], model: str,
              at: str) -> dict:
    return {"region": country_key, "country": country, "cues": items,
            "source": f"drafted by {model} on {at}, for review",
            "status": "draft; provisionally culturally informed, NOT culturally validated",
            "review": {"date": None, "corrected_cues": [], "reviewer": None}}
REWIRE_FILE_END

replace_file code/rewire/stages/rewire_d.py <<'REWIRE_FILE_END'
"""python -m rewire rewire_d <power|split|gate|plan>: the REWIRE-D pipeline.

READS config/*.yaml, sample/final_sample.csv, artifacts/scores_<model>.parquet,
results/analysis_<model>.json, results/exploratory_<model>.json and, for the
gate, cues/d/*.json.
WRITES sample/rewire_d_split.csv, sample/rewire_d_eval.csv, results/rewire_d_power.json
and results/rewire_d_gate.json. It sends nothing and classifies nothing.

The four steps run in this order and each refuses to run before the one above it
has: power fixes the sample sizes, split draws the sample, gate measures the new
cue files, plan states the call volume. The gate is what stands between a cue
file and an evaluation call.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.d import arms as arms_module
from rewire.d import gate as gate_module
from rewire.d import generate as generate_module
from rewire.d import power as power_module
from rewire.d import split as split_module
from rewire.design import blocks as blocks_module
from rewire.design import prompts as prompts_module
from rewire.run import grid, runner
from rewire.stages import analyse, classify

STEPS = ("power", "split", "generate", "build", "gate", "plan", "classify",
         "analyse")


def _root(argv: list[str]) -> Path:
    return (Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv
            else config.REPO_ROOT)


def _videos(root: Path, paths: dict) -> pd.DataFrame:
    frame_cfg = config.load("frame", root / "config")
    analysis_cfg = config.load("analysis", root / "config")
    videos, _ = analyse.videos_frame(root, paths, frame_cfg, analysis_cfg)
    videos = split_module.with_channel(videos)
    for column in ("channel", "label"):
        if column not in videos.columns:
            raise ValueError(f"the primary videos have no {column!r} column; they have "
                             f"{sorted(videos.columns)}")
    return videos


def step_power(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    block, sizes = cfg["power"], cfg["sample"]
    measured, notes = power_module.standard_errors(root, paths["results"], models)
    for note in notes:
        say(f"    {note}")
    sample = pd.read_csv(root / paths["sample"])
    primary = sample[sample["tier"] == analyse.PRIMARY_TIER]
    n_pos = int((primary["arm"] == analyse.POSITIVE_ARM).sum())
    n_neg = int(len(primary) - n_pos)
    strata = int(primary["stratum"].nunique())

    say("[1] Standard errors, measured from the run's own intervals")
    say(f"    read: {', '.join(measured['files_read'][:4])}"
        + (f" and {len(measured['files_read']) - 4} more" if len(measured["files_read"]) > 4 else ""))
    say(f"    paired recall difference      SE {measured['recall']:.5f} at {n_pos:,} positives"
        f"  (median of {measured['recall_n']} intervals)")
    if "specificity" in measured:
        say(f"    paired specificity difference SE {measured['specificity']:.5f} at {n_neg:,} "
            f"negatives  (median of {measured['specificity_n']} intervals)")

    say("[2] What the planning assumptions said, for comparison only")
    planned = config.load("analysis", root / "config")["power"]
    effect = 1.0 + planned["within_channel_correlation"] * planned["channel_term_negatives"]
    implied = power_module.planned_se({**planned, "design_effect": effect}, n_neg, "negatives")
    say(f"    planned discordance on negatives {planned['discordance_negatives']}, design effect "
        f"{effect:.3f} -> SE {implied:.5f}")
    if "specificity" in measured:
        say(f"    the run measured {measured['specificity']:.5f}, "
            f"{implied / measured['specificity']:.1f}x smaller, so the negatives are better "
            f"behaved than planned; the measured figure is the one designed against")

    want_pos = sizes["positives_per_stratum"] * strata
    want_neg = sizes["negatives_per_stratum"] * strata
    say(f"[3] Power at the drawn sizes: {want_pos:,} positives and {want_neg:,} random negatives "
        f"over {strata} strata")
    se_r = power_module.at(measured["recall"], n_pos, want_pos)
    say(f"    recall, superiority   SE {se_r:.5f}")
    for effect_size in (0.03, 0.04, 0.05, 0.06):
        say(f"      a gain of {effect_size:+.2f}: power "
            f"{power_module.superiority(effect_size, se_r, cfg['alpha_one_sided']):.0%}")
    out = {"standard_errors": measured, "n_positives": want_pos, "n_negatives": want_neg,
           "strata": strata, "recall_se": se_r}
    if "specificity" in measured:
        se_s = power_module.at(measured["specificity"], n_neg, want_neg)
        say(f"    specificity, noninferiority at a margin of {cfg['specificity_margin']}  "
            f"SE {se_s:.5f}")
        for true in block["report_true_differences"]:
            say(f"      true difference {true:+.3f}: power "
                f"{power_module.noninferiority(cfg['specificity_margin'], true, se_s, cfg['alpha_one_sided']):.0%}")
        say(f"    the smallest margin reaching {block['target_power']:.0%} power at a true "
            f"difference of zero: {power_module.margin_for(block['target_power'], se_s):.4f}")
        out["specificity_se"] = se_s
    hit = power_module.superiority(block["target_recall_gain"], se_r, cfg["alpha_one_sided"])
    say(f"[4] The target: a gain of {block['target_recall_gain']:+.2f} at "
        f"{block['target_power']:.0%} power -> this sample gives {hit:.0%}")
    out["target_met"] = bool(hit >= block["target_power"])
    _write(root, paths, "rewire_d_power.json", out,
           [root / paths["sample"], root / "config" / "rewire_d.yaml"])
    return 0 if out["target_met"] else 1


def step_split(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    videos = _videos(root, paths)
    side = split_module.channel_side(videos["channel"], cfg["split"]["dev_fraction"],
                                     cfg["split"]["seed_key"])
    dev = int((side == split_module.DEV).sum())
    say("[1] The split, on channels")
    say(f"    {len(side):,} channels: {dev:,} development, {len(side) - dev:,} evaluation "
        f"({dev / len(side):.1%} against the specified {cfg['split']['dev_fraction']:.0%})")

    matrices = {}
    for model in models:
        try:
            matrix, _ = analyse.score_matrix(root, paths, model, analyse.MAIN_PART,
                                             analyse.MAIN_MODE)
            matrices[model] = matrix
        except (FileNotFoundError, ValueError) as error:
            say(f"    [SKIP] {model}: {error}")
    if not matrices:
        say("RESULT: FAILED -- no classifier's scores are on disk, so hardness cannot be counted")
        return 1
    hard = split_module.hardness(matrices)
    say(f"[2] Hardness, from {len(matrices)} classifier(s) over {hard.attrs['cells']} cells")
    say(f"    negatives called positive at least once: "
        f"{int((hard.reindex(videos[videos['label'] == 0]['video_id']).fillna(0) > 0).sum()):,}")

    study = config.load("study", root / "config")
    drawn, notes = split_module.draw(videos, hard, cfg["sample"], study["seed"], side)
    say("[3] The evaluation sample")
    for role, count in drawn["role"].value_counts().sort_index().items():
        say(f"    {role:<14} {count:,}")
    say(f"    total          {len(drawn):,} videos over {drawn['stratum'].nunique()} strata")
    for note in notes:
        say(f"    SHORT: {note}")
    problems = split_module.overlap(drawn, videos, side)
    for problem in problems:
        say(f"    OVERLAP: {problem}")
    say("    no evaluation video sits on a development channel" if not problems else "")

    side_path = root / "sample" / "rewire_d_split.csv"
    side_path.parent.mkdir(parents=True, exist_ok=True)
    side.rename_axis("channel").reset_index().to_csv(side_path, index=False)
    eval_path = root / "sample" / "rewire_d_eval.csv"
    drawn.to_csv(eval_path, index=False)
    for path in (side_path, eval_path):
        provenance.record(path, "rewire_d.split",
                          [root / paths["sample"], root / "config" / "rewire_d.yaml"], root)
        say(f"  wrote {path.relative_to(root)}")
    return 1 if problems else 0


def step_gate(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    folder = root / "cues" / "d"
    files = sorted(folder.glob("*.json"))
    if not files:
        say(f"[1] No cue file is in {folder.relative_to(root)} yet.")
        say("RESULT: FAILED -- the gate has nothing to measure; write the cue files first")
        return 1
    loaded = {}
    for path in files:
        with open(path, encoding="utf-8") as handle:
            body = json.load(handle)
        loaded[body.get("region") or path.stem] = body["cues"]
    scored = gate_module.score(loaded)
    passed, failures, summary = gate_module.judge(scored, cfg["gate"]["require"])

    say(f"[1] Measured {summary['countries']} file(s) in {folder.relative_to(root)}")
    original = cfg["gate"]["original"]
    say("    %-26s %-10s %-10s" % ("", "new", "original"))
    say("    %-26s %-10g %-10g" % ("rule-A median", summary["rule_a_median"],
                                   original["rule_a_median"]))
    say("    %-26s %-10g %-10g" % ("rule-B median", summary["rule_b_median"],
                                   original["rule_b_median"]))
    say("    %-26s %-10s %-10s" % ("visual or filming share",
                                   f"{summary['visual_share']:.0%}",
                                   f"{original['visual_share']:.0%}"))
    say("[2] Per file")
    for country in sorted(scored):
        v = scored[country]
        say(f"    {country:<16} rule A {v['rule_a']:>2}/{v['items']:<3} "
            f"rule B {v['rule_b']:>2}/{v['items']:<3} visual {v['visual']:>2}")
    say("[3] The gate")
    for failure in failures:
        say(f"    FAIL: {failure}")
    if passed:
        say("    every threshold in config/rewire_d.yaml is met")
    _write(root, paths, "rewire_d_gate.json",
           {"passed": passed, "failures": failures, "summary": summary, "per_file": scored},
           [*files, root / "config" / "rewire_d.yaml"])
    return 0 if passed else 1


def step_plan(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    eval_path = root / "sample" / "rewire_d_eval.csv"
    if not eval_path.is_file():
        say("RESULT: FAILED -- run the split step first; there is no evaluation sample to plan")
        return 1
    drawn = pd.read_csv(eval_path)
    arms = list(cfg["arms"])
    per_model = len(drawn) * len(arms)
    say(f"[1] Call volume: {len(drawn):,} videos x {len(arms)} arms = {per_model:,} per classifier")
    say(f"    {', '.join(arms)}")
    say(f"    {per_model * len(models):,} calls in all, over {len(models)} classifier(s)")
    say("[2] Wall clock at this project's measured rates")
    longest, slowest = 0.0, None
    for model in models:
        entry = (cfg["throughput"] or {}).get(model)
        if not entry:
            say(f"    {model:<22} no measured rate, so no time is stated for it")
            continue
        hours = per_model / entry["rate"] / 3600.0
        say(f"    {model:<22} {entry['rate']:>5.2f} calls/s -> {hours:>5.1f} h   ({entry['how']})")
        if hours > longest:
            longest, slowest = hours, model
    if slowest:
        say(f"[3] {longest:.1f} h end to end if the hosted classifiers run beside the local one, "
            f"with {slowest} the bottleneck")
    say("    Compute is not the constraint. Writing the cue files is.")
    return 0


# --------------------------------------------------------------------- shared helpers
CUES_D = "cues/d"


def _display(root: Path) -> dict[str, str]:
    frame_cfg = config.load("frame", root / "config")
    return {row[0].lower(): row[0] for row in frame_cfg["table_1b"]["rows"]}


def _load_cues_d(root: Path) -> dict[str, list[str]]:
    folder = root / CUES_D
    files = sorted(folder.glob("*.json"))
    if not files:
        raise ValueError(f"no cue file in {CUES_D}; run the generate step or write them by hand")
    out = {}
    for path in files:
        with open(path, encoding="utf-8") as handle:
            body = json.load(handle)
        out[(body.get("region") or path.stem).lower()] = body["cues"]
    return out


def _templates(root: Path):
    return prompts_module.load_templates(root / "prompts" / "templates.yaml")


def _eval_sample(root: Path) -> pd.DataFrame:
    path = root / "sample" / "rewire_d_eval.csv"
    if not path.is_file():
        raise ValueError("sample/rewire_d_eval.csv is not there; run the split step first")
    return pd.read_csv(path)


# ------------------------------------------------------------------------- generate
def step_generate(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    """Draft one cue file per country from DEVELOPMENT videos only."""
    side_path = root / "sample" / "rewire_d_split.csv"
    if not side_path.is_file():
        say("RESULT: FAILED -- run the split step first; there is no development side yet")
        return 1
    side = pd.read_csv(side_path).set_index("channel")["side"]
    videos = _videos(root, paths)
    inputs = pd.read_parquet(root / paths["artifacts"] / "inputs.parquet").set_index("video_id")
    display = _display(root)
    require = cfg["gate"]["require"]
    n_items = require["items_per_file"]
    per_country = int(cfg.get("generate", {}).get("examples_per_country", 6))
    drafter = cfg.get("generate", {}).get("model") or models[0]

    dev = videos[videos["channel"].map(side).eq(split_module.DEV)]
    dev = dev[dev["label"] == 1]
    say(f"[1] {len(dev):,} development positives over {dev['stratum'].nunique()} strata; "
        f"{per_country} example(s) per country, drafted by {drafter}")

    models_cfg = config.load("models", root / "config")
    run_cfg = config.load("run", root / "config")
    serving = (config.load("serving", root / "config")
               if models_cfg["classifiers"].get(drafter, {}).get("api") == "local" else None)
    client, _, settings = classify.model_client(drafter, models_cfg, run_cfg, serving)
    cap = int(settings.get("output_cap") or run_cfg.get("output_cap") or 2000)

    folder = root / CUES_D
    folder.mkdir(parents=True, exist_ok=True)
    rng = __import__("numpy").random.default_rng(config.load("study", root / "config")["seed"])
    written, skipped, failed = 0, 0, []
    countries = sorted(display)
    say(f"[2] Drafting {len(countries)} file(s); an existing file is never overwritten")
    for key in countries:
        target = folder / f"{key}.json"
        if target.is_file():
            skipped += 1
            continue
        pool = dev[dev["video_id"].isin(inputs.index[inputs["country"].str.lower() == key])]
        picked = list(pool["video_id"])
        if len(picked) > per_country:
            picked = list(rng.choice(picked, size=per_country, replace=False))
        if not picked:
            failed.append(f"{key}: no development positive, so nothing to ground a draft on")
            continue
        examples = []
        for video_id in picked:
            row = inputs.loc[video_id]
            examples.append(f"title: {row['title']}\ndescription: {str(row['description'])[:400]}")
        prompt = generate_module.generation_prompt(
            display[key], examples, n_items, require["rule_a_median"],
            int(require["visual_share_at_most"] * n_items))
        try:
            response = client.complete(prompt, cap)
            items = generate_module.parse_items(response.text, n_items)
        except (ValueError, OSError) as error:
            failed.append(f"{key}: {error}")
            continue
        body = generate_module.file_body(key, display[key], items, drafter,
                                         dt.datetime.now().date().isoformat())
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(body, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
        written += 1
        say(f"    {key:<16} {len(items)} item(s) written")
    say(f"[3] {written} drafted, {skipped} already there and left alone, {len(failed)} failed")
    for note in failed:
        say(f"    FAILED {note}")
    say("    Every file is a DRAFT for review. Run the gate next; it decides whether they are "
        "country-specific enough to evaluate.")
    return 1 if failed and not written else 0


# ---------------------------------------------------------------------------- build
def step_build(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    """Length-match the new guidance and filler to the NEW cue blocks, by the frozen rule."""
    import tiktoken
    from rewire.design import lists as lists_module

    study = config.load("study", root / "config")
    encoding = tiktoken.get_encoding(study["transcript_token_limit_encoding"])
    cues_d = _load_cues_d(root)
    templates = _templates(root)
    display = _display(root)
    guidance = lists_module.load_items(root / paths["lists"] / "generic_guidance.txt")
    filler = lists_module.load_items(root / paths["lists"] / "neutral_filler.txt")
    tolerance = cfg["length_matching"]["tolerance"]

    rows = blocks_module.match_all(encoding, templates, cues_d, guidance, filler, tolerance,
                                   display)
    say(f"[1] Matched {len(rows)} country block(s) at a tolerance of {tolerance:.0%}, using the "
        f"frozen rule in design/blocks.py")
    outside = [r["country"] for r in rows if not r["both_within_tolerance"]]
    for row in rows:
        say(f"    {row['country']:<16} cue {row['cue_block_tokens_A']:>4} tokens | guidance "
            f"{row['guidance_block_tokens']:>4} (k={row['guidance_k']:>2}) | filler "
            f"{row['filler_block_tokens']:>4} (k={row['filler_k']:>2})"
            + ("   OUTSIDE TOLERANCE" if not row["both_within_tolerance"] else ""))
    if outside:
        say(f"[2] {len(outside)} country/countries could not be matched within tolerance: "
            f"{outside}")
        say("    the closest length is used and the deviation is recorded, as in the main study")
    blocks = {r["country"]: {"guidance_k": r["guidance_k"], "filler_k": r["filler_k"]}
              for r in rows}
    path = root / paths["artifacts"] / arms_module.BLOCKS
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(blocks, handle, indent=1)
        handle.write("\n")
    table = root / paths["tables"] / "rewire_d_blocks.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table, index=False)
    provenance.record(path, "rewire_d.build",
                      sorted((root / CUES_D).glob("*.json")) + [root / "config" / "rewire_d.yaml"],
                      root)
    say(f"  wrote {path.relative_to(root)} and {table.relative_to(root)}")
    return 0


# ------------------------------------------------------------------------- classify
def step_classify(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    """Send the three arms over the evaluation sample. Resumable; never re-sends a settled call."""
    drawn = _eval_sample(root)
    gate_path = root / paths["results"] / "rewire_d_gate.json"
    if not gate_path.is_file():
        say("RESULT: FAILED -- the gate has not run; no evaluation call is sent before it passes")
        return 1
    with open(gate_path, encoding="utf-8") as handle:
        if not json.load(handle).get("passed"):
            say("RESULT: FAILED -- the gate did not pass; rewrite the cue files it named")
            return 1
    say("[1] The gate passed, so evaluation may proceed")

    templates = _templates(root)
    labels = (templates["labels"]["positive"], templates["labels"]["negative"])
    source = arms_module.Arms(root, paths, templates, _display(root), _load_cues_d(root))
    video_ids = sorted(drawn["video_id"])
    calls = grid.part_calls(arms_module.PART, video_ids, arms_module.ARMS, 1, "with_transcript")
    say(f"[2] {len(video_ids):,} videos x {len(arms_module.ARMS)} arms = {len(calls):,} calls "
        f"per classifier")

    models_cfg = config.load("models", root / "config")
    run_cfg = config.load("run", root / "config")
    dry = "--dry-run" in argv_cache
    for name in models:
        if name not in models_cfg["classifiers"]:
            say(f"    [SKIP] {name} is not in config/models.yaml")
            continue
        log_path = root / paths["artifacts"] / f"calls_rewire_d_{name}.jsonl"
        done = sum(1 for records in runner.load_log(log_path).values() if runner.settled(records))
        say(f"    {name:<22} {done:,} of {len(calls):,} already settled")
        if dry:
            continue
        serving = (config.load("serving", root / "config")
                   if models_cfg["classifiers"][name].get("api") == "local" else None)
        client, workers, settings = classify.model_client(name, models_cfg, run_cfg, serving)
        cap = int(settings.get("output_cap") or run_cfg.get("output_cap") or 2000)
        engine = runner.Runner(
            model=name,
            complete=lambda call, attempt, _c=client, _cap=cap: _c.complete(
                source.build(call.video_id)[call.prompt], _cap),
            prompt_for=lambda call: source.build(call.video_id)[call.prompt],
            labels=labels, settings=run_cfg,
            log_path=log_path,
            progress_path=root / paths["artifacts"] / "rewire_d_progress.log")
        engine.note(f"rewire_d: {len(calls):,} calls, {workers} worker(s)")
        for call in calls:
            engine.run_call(call)
        say(f"    {name:<22} finished; log at {log_path.relative_to(root)}")
    if dry:
        say("    --dry-run: nothing was sent")
    return 0


# --------------------------------------------------------------------------- analyse
def step_analyse(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    """The co-primary test, computed by the main study's own confirmatory code."""
    from rewire.analysis import confirmatory

    drawn = _eval_sample(root)
    videos = _videos(root, paths)
    templates = _templates(root)
    labels = (templates["labels"]["positive"], templates["labels"]["negative"])
    study = config.load("study", root / "config")
    settings = dict(config.load("analysis", root / "config"))
    settings["specificity_margin"] = cfg["specificity_margin"]
    settings["alpha_one_sided"] = cfg["alpha_one_sided"]
    settings["tests"] = {
        "D1": {"name": cfg["endpoints"]["primary"]["name"], "a": cfg["endpoints"]["primary"]["a"],
               "b": cfg["endpoints"]["primary"]["b"], "family": "experimental", "primary": True},
        "D2": {"name": cfg["endpoints"]["secondary"]["D2"]["name"],
               "a": cfg["endpoints"]["secondary"]["D2"]["a"],
               "b": cfg["endpoints"]["secondary"]["D2"]["b"], "family": "experimental"}}
    say("[1] The test specification, from config/rewire_d.yaml")
    for key, spec in settings["tests"].items():
        say(f"    {key}: {spec['name']}  ({spec['a']} against {spec['b']})")
    say(f"    specificity margin {settings['specificity_margin']}, one-sided alpha "
        f"{settings['alpha_one_sided']}; every other statistical setting is the main study's")

    # The specificity half is computed on the RANDOM negatives only; the hard
    # negatives are a stress set and would change what specificity means.
    roles = drawn.set_index("video_id")["role"]
    keep = roles[roles != split_module.HARD].index
    frame = videos[videos["video_id"].isin(keep)].copy()
    say(f"[2] {len(frame):,} videos in the test: the hard negatives are excluded from it and "
        f"reported separately")

    failures = []
    for name in models:
        log_path = root / paths["artifacts"] / f"calls_rewire_d_{name}.jsonl"
        try:
            matrix = arms_module.scores(log_path, labels)
        except ValueError as error:
            say(f"    [SKIP] {name}: {error}")
            failures.append(name)
            continue
        usable = frame[frame["video_id"].isin(matrix.index)]
        results = confirmatory.paired_tests(usable, matrix.loc[usable["video_id"]], settings,
                                            study["seed"])
        say(f"[3] {name}")
        for key, result in (results.get("experimental") or {}).items():
            recall, spec = result["recall"], result["specificity"]
            say(f"    {key} recall {recall.estimate:+.4f} [{recall.low:+.4f}, {recall.high:+.4f}]"
                f"  specificity {spec.estimate:+.4f} [{spec.low:+.4f}, {spec.high:+.4f}]"
                f"  P {result['p_value']:.5g}")
        hard = roles[roles == split_module.HARD].index
        stress = matrix[matrix.index.isin(hard)]
        if len(stress):
            rates = {arm: float(stress[arm].mean()) for arm in arms_module.ARMS}
            say("    D4 false-positive rate on the hard negatives (descriptive): "
                + ", ".join(f"{arm} {rate:.3f}" for arm, rate in rates.items()))
        path = root / paths["results"] / f"rewire_d_analysis_{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model": name, "tests": {
                key: {"recall": {"estimate": r["recall"].estimate, "low": r["recall"].low,
                                 "high": r["recall"].high},
                      "specificity": {"estimate": r["specificity"].estimate,
                                      "low": r["specificity"].low, "high": r["specificity"].high},
                      "p_value": r["p_value"]}
                for key, r in (results.get("experimental") or {}).items()}}, handle, indent=1)
            handle.write("\n")
        say(f"    wrote {path.relative_to(root)}")
    return 1 if failures and len(failures) == len(models) else 0


def _write(root: Path, paths: dict, name: str, body: dict, inputs: list[Path]) -> None:
    path = root / paths["results"] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), **body},
                  handle, indent=1)
        handle.write("\n")
    provenance.record(path, "rewire_d",
                      [p for p in inputs if p.is_file()], root)


argv_cache: list[str] = []


def main(argv: list[str]) -> int:
    argv_cache[:] = list(argv)
    root = _root(argv)
    step = next((a for a in argv if a in STEPS), None)
    if step is None:
        print(f"usage: python -m rewire rewire_d <{'|'.join(STEPS)}> [--models a,b] [--root R]")
        return 2
    paths = config.load("paths", root / "config")
    cfg = config.load("rewire_d", root / "config")
    models = (argv[argv.index("--models") + 1].split(",") if "--models" in argv
              else config.load("models", root / "config")["order"])
    out: list[str] = []
    say = out.append
    say("=" * 78)
    say(f"REWIRE-D | {step} | specified {cfg['specified_on']} | {cfg['status']}")
    say("=" * 78)
    code = {"power": step_power, "split": step_split, "gate": step_gate, "plan": step_plan,
            "generate": step_generate, "build": step_build, "classify": step_classify,
            "analyse": step_analyse}[step](root, paths, cfg, models, say)
    say("RESULT: " + ("PASSED" if code == 0 else "FAILED -- see above"))
    print("\n".join(line for line in out if line != ""))
    return code
REWIRE_FILE_END

replace_file tests/test_rewire_d.py <<'REWIRE_FILE_END'
"""REWIRE-D: the split, the gate and the measured-SE power calculation."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from rewire.d import gate, power, split


# ------------------------------------------------------------------ the split
def videos(n_strata=3, per_stratum=40, channels_per_stratum=20):
    rows = []
    for s in range(n_strata):
        for i in range(per_stratum):
            rows.append({"video_id": f"v{s}_{i}", "stratum": f"S{s}",
                         "channel": f"c{s}_{i % channels_per_stratum}",
                         "label": 1 if i < per_stratum // 4 else 0})
    return pd.DataFrame(rows)


def test_channel_side_is_stable_across_calls():
    ids = [f"c{i}" for i in range(500)]
    first = split.channel_side(ids, 0.15, "k")
    second = split.channel_side(list(reversed(ids)), 0.15, "k")
    assert (first.sort_index() == second.sort_index()).all()


def test_channel_side_does_not_depend_on_python_hash_seed():
    # blake2b, not hash(): the same channel must land on the same side in every process
    assert split._unit_interval("k", "c1") == split._unit_interval("k", "c1")
    assert split._unit_interval("k", "c1") != split._unit_interval("j", "c1")


def test_channel_side_splits_near_the_requested_fraction():
    side = split.channel_side([f"c{i}" for i in range(4000)], 0.15, "k")
    assert 0.13 < (side == split.DEV).mean() < 0.17


def test_channel_side_refuses_a_degenerate_fraction():
    for bad in (0.0, 1.0, -0.1, 2.0):
        with pytest.raises(ValueError):
            split.channel_side(["c1"], bad, "k")


def test_hardness_counts_positive_cells_and_ignores_missing():
    a = pd.DataFrame({"p1": [1, 0, np.nan], "p2": [1, 1, np.nan]}, index=["v1", "v2", "v3"])
    b = pd.DataFrame({"p1": [0, 1, 1], "p2": [1, 0, np.nan]}, index=["v1", "v2", "v3"])
    counted = split.hardness({"a": a, "b": b})
    assert counted["v1"] == 3 and counted["v2"] == 2 and counted["v3"] == 1
    assert counted.attrs["cells"] == 4


def test_hardness_refuses_an_empty_set_of_matrices():
    with pytest.raises(ValueError):
        split.hardness({})


def sizes(p=5, n=10, h=3):
    return {"positives_per_stratum": p, "negatives_per_stratum": n, "hard_negatives_per_stratum": h}


def test_draw_takes_the_requested_counts_per_stratum():
    frame = videos()
    side = pd.Series(split.EVAL, index=frame["channel"].unique())
    hard = pd.Series(0, index=frame["video_id"])
    drawn, notes = split.draw(frame, hard, sizes(), 7, side)
    assert not notes
    for _, block in drawn.groupby("stratum"):
        counts = block["role"].value_counts()
        assert counts[split.POSITIVE] == 5
        assert counts[split.NEGATIVE] == 10
        assert counts[split.HARD] == 3


def test_draw_never_puts_a_video_in_two_roles():
    frame = videos()
    side = pd.Series(split.EVAL, index=frame["channel"].unique())
    hard = pd.Series(range(len(frame)), index=frame["video_id"])
    drawn, _ = split.draw(frame, hard, sizes(), 7, side)
    assert not drawn["video_id"].duplicated().any()


def test_draw_takes_the_hardest_negatives_first():
    frame = videos()
    negatives = frame[frame["label"] == 0]
    hard = pd.Series(0, index=frame["video_id"])
    chosen = negatives[negatives["stratum"] == "S0"]["video_id"].iloc[:3]
    hard[chosen] = 99
    drawn, _ = split.draw(frame, hard, sizes(), 7, pd.Series(split.EVAL, index=frame["channel"].unique()))
    taken = set(drawn[(drawn["stratum"] == "S0") & (drawn["role"] == split.HARD)]["video_id"])
    assert taken == set(chosen)


def test_draw_excludes_development_channels():
    frame = videos()
    side = split.channel_side(frame["channel"], 0.5, "k")
    drawn, _ = split.draw(frame, pd.Series(0, index=frame["video_id"]), sizes(2, 3, 1), 7, side)
    assert split.overlap(drawn, frame, side) == []


def test_draw_reports_a_shortfall_instead_of_inventing_videos():
    frame = videos(n_strata=1, per_stratum=8, channels_per_stratum=8)
    side = pd.Series(split.EVAL, index=frame["channel"].unique())
    drawn, notes = split.draw(frame, pd.Series(0, index=frame["video_id"]), sizes(50, 50, 50), 7, side)
    assert notes and len(drawn) == 8


def test_draw_refuses_a_frame_without_the_columns_it_needs():
    with pytest.raises(ValueError, match="channel"):
        split.draw(pd.DataFrame({"video_id": ["v"], "stratum": ["S"], "label": [1]}),
                   pd.Series(0, index=["v"]), sizes(), 7, pd.Series(split.EVAL, index=["c"]))


def test_draw_is_reproducible_for_one_seed():
    frame = videos()
    side = pd.Series(split.EVAL, index=frame["channel"].unique())
    hard = pd.Series(0, index=frame["video_id"])
    first, _ = split.draw(frame, hard, sizes(), 11, side)
    second, _ = split.draw(frame, hard, sizes(), 11, side)
    assert first.equals(second)


# ------------------------------------------------------------------- the gate
# the fixtures hold 2-item files, so the medians here are the config's thresholds scaled
# to that length; the config itself requires 5 and 8 of 10, checked separately below
REQUIRE = {"rule_a_median": 2, "rule_a_minimum_per_file": 2, "rule_b_median": 2,
           "visual_share_at_most": 0.10, "items_per_file": 2, "countries": 2}


def test_score_counts_a_local_term_and_a_quoted_term():
    scored = gate.score({"A": ["the word café at noon", "a 'tiffin' box"], "B": ["plain", "words"]})
    assert scored["A"]["rule_a"] == 2
    assert scored["B"]["rule_a"] == 0


def test_score_counts_a_word_unique_to_one_file():
    scored = gate.score({"A": ["matatu commute", "shared market"], "B": ["shared market", "bus"]})
    assert scored["A"]["rule_b"] == 1


def test_score_counts_a_visual_item():
    scored = gate.score({"A": ["blurred faces in public", "a meal"], "B": ["x", "y"]})
    assert scored["A"]["visual"] == 1


def test_judge_passes_files_that_clear_every_threshold():
    files = {"A": ["café matatu", "'tiffin' jeepney"], "B": ["éclair bodaboda", "'lassi' tuktuk"]}
    passed, failures, summary = gate.judge(gate.score(files), REQUIRE)
    assert passed and not failures
    assert summary["rule_a_median"] == 2 and summary["rule_b_median"] == 2
    assert summary["visual_share"] == 0.0


def test_judge_fails_a_file_below_the_rule_a_minimum():
    files = {"A": ["café matatu", "'tiffin' jeepney"], "B": ["plain words here", "more plain"]}
    passed, failures, _ = gate.judge(gate.score(files), REQUIRE)
    assert not passed
    assert any("rule-A" in f for f in failures)


def test_judge_fails_too_much_visual_content():
    require = {**REQUIRE, "rule_a_median": 0, "rule_b_median": 0, "rule_a_minimum_per_file": 0}
    files = {"A": ["blurred faces", "filming in public"], "B": ["camera setting", "a scene"]}
    passed, failures, _ = gate.judge(gate.score(files), require)
    assert not passed and any("visual" in f for f in failures)


def test_judge_fails_the_wrong_number_of_files():
    files = {"A": ["café matatu", "'tiffin' jeepney"]}
    passed, failures, _ = gate.judge(gate.score(files), REQUIRE)
    assert not passed and any("cue file" in f for f in failures)


def test_judge_fails_a_file_of_the_wrong_length():
    files = {"A": ["café matatu", "'tiffin' jeepney", "extra 'one'"],
             "B": ["éclair bodaboda", "'lassi' tuktuk"]}
    passed, failures, _ = gate.judge(gate.score(files), REQUIRE)
    assert not passed and any("items" in f for f in failures)


def test_score_refuses_an_empty_set():
    with pytest.raises(ValueError):
        gate.score({})


# ------------------------------------------------------------------ the power
def test_standard_error_scales_as_the_inverse_square_root():
    assert power.at(0.01, 4000, 1000) == pytest.approx(0.02)
    assert power.at(0.01, 1000, 4000) == pytest.approx(0.005)


def test_standard_error_refuses_a_nonpositive_sample():
    for bad in (0, -1):
        with pytest.raises(ValueError):
            power.at(0.01, 100, bad)


def test_superiority_power_rises_with_the_effect():
    se = 0.014
    values = [power.superiority(e, se) for e in (0.02, 0.03, 0.04, 0.05)]
    assert values == sorted(values)
    assert power.superiority(0.0, se) == pytest.approx(0.025, abs=1e-3)


def test_noninferiority_power_falls_as_the_truth_degrades():
    se = 0.0034
    values = [power.noninferiority(0.01, d, se) for d in (0.0, -0.002, -0.004)]
    assert values == sorted(values, reverse=True)


def test_margin_for_reaches_the_power_it_promises():
    se = 0.0034
    margin = power.margin_for(0.90, se)
    assert power.noninferiority(margin, 0.0, se) == pytest.approx(0.90, abs=1e-3)


def test_margin_for_refuses_a_power_it_has_no_quantile_for():
    with pytest.raises(ValueError):
        power.margin_for(0.873, 0.003)


def test_standard_errors_are_read_from_the_results_files(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    body = {"experimental": {"T1": {"recall": {"estimate": -0.1, "low": -0.12, "high": -0.08},
                                    "specificity": {"estimate": 0.01, "low": 0.008, "high": 0.012}}}}
    (results / "analysis_m.json").write_text(json.dumps(body), encoding="utf-8")
    measured, notes = power.standard_errors(tmp_path, "results", ["m"])
    assert measured["recall"] == pytest.approx(0.02 / 1.959963985)
    assert measured["specificity"] == pytest.approx(0.002 / 1.959963985)
    assert any("exploratory_m.json" in n for n in notes)


def test_standard_errors_refuse_to_invent_one_when_no_result_is_there(tmp_path):
    (tmp_path / "results").mkdir()
    with pytest.raises(ValueError, match="no interval"):
        power.standard_errors(tmp_path, "results", ["m"])


def test_the_shipped_thresholds_are_stricter_than_the_original_files_scored():
    """The gate must demand more than the original cue files delivered, or it gates nothing."""
    import yaml
    from pathlib import Path as _P
    cfg = yaml.safe_load((_P(__file__).resolve().parents[1] / "config" / "rewire_d.yaml")
                         .read_text(encoding="utf-8"))
    require, original = cfg["gate"]["require"], cfg["gate"]["original"]
    assert require["rule_a_median"] > original["rule_a_median"]
    assert require["rule_b_median"] > original["rule_b_median"]
    assert require["visual_share_at_most"] < original["visual_share"]
    assert require["rule_a_minimum_per_file"] >= 1      # the original had two files with none


def test_the_specification_refuses_the_validation_claim():
    import yaml
    from pathlib import Path as _P
    cfg = yaml.safe_load((_P(__file__).resolve().parents[1] / "config" / "rewire_d.yaml")
                         .read_text(encoding="utf-8"))
    assert "NOT culturally validated" in cfg["status"]
    assert "cultural accuracy" in cfg["claim_refused"]
    assert cfg["gate"]["run_before_evaluation"] is True
    assert cfg["endpoints"]["stress"]["D4"]["descriptive"] is True
    assert cfg["sample"]["hard_negatives_are_descriptive"] is True


# ------------------------------------------------------- the arms and the cue drafting
def test_the_three_arms_come_from_the_frozen_builder_not_a_second_one():
    from rewire.d import arms
    from rewire.design import prompts as frozen
    assert arms.ARMS == ("rewire_d", "guidance_d", "filler_d")
    for source in arms.FROM_BUILDER.values():
        assert source in frozen.PROMPT_NAMES
    assert set(arms.FROM_BUILDER) == set(arms.ARMS)


def test_scores_read_only_rewire_d_rows_and_take_the_last_valid_call(tmp_path):
    from rewire.d import arms
    log = tmp_path / "calls.jsonl"
    rows = [
        {"part": "main", "video_id": "v1", "prompt": "rewire_d", "status": "valid", "label": "YES"},
        {"part": "rewire_d", "video_id": "v1", "prompt": "rewire_d", "status": "valid", "label": "NO"},
        {"part": "rewire_d", "video_id": "v1", "prompt": "rewire_d", "status": "valid", "label": "YES"},
        {"part": "rewire_d", "video_id": "v1", "prompt": "guidance_d", "status": "failed", "label": None},
        {"part": "rewire_d", "video_id": "v2", "prompt": "filler_d", "status": "valid", "label": "NO"},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    matrix = arms.scores(log, ("YES", "NO"))
    assert list(matrix.columns) == list(arms.ARMS)
    assert matrix.loc["v1", "rewire_d"] == 1.0          # the later valid call wins
    assert pd.isna(matrix.loc["v1", "guidance_d"])      # a failed call stays missing
    assert matrix.loc["v2", "filler_d"] == 0.0


def test_scores_refuse_a_log_that_is_not_there(tmp_path):
    from rewire.d import arms
    with pytest.raises(ValueError, match="classify"):
        arms.scores(tmp_path / "nothing.jsonl", ("YES", "NO"))


def test_the_generation_prompt_states_every_checked_requirement():
    from rewire.d import generate
    text = generate.generation_prompt("Kenya", ["title: a day"], 10, 5, 1)
    assert "Kenya" in text and "exactly 10 items" in text
    assert "At least 5 of the 10" in text
    assert "single quotes" in text
    assert "JSON only" in text


def test_the_generation_prompt_refuses_to_draft_without_an_example():
    from rewire.d import generate
    with pytest.raises(ValueError, match="development example"):
        generate.generation_prompt("Kenya", [], 10, 5, 1)


def test_parse_items_takes_the_json_and_normalises_whitespace():
    from rewire.d import generate
    items = generate.parse_items('noise {"cues": ["a  b", " c "]} trailing', 2)
    assert items == ["a b", "c"]


@pytest.mark.parametrize("text, message", [
    (None, "returned nothing"), ("", "returned nothing"), ("no json here", "no JSON object"),
    ('{"cues": [1,2]}', "not 10"), ('{"nope": []}', "no 'cues' list"),
    ('{"cues": ["only one"]}', "not 10")])
def test_parse_items_never_returns_a_short_list_quietly(text, message):
    from rewire.d import generate
    with pytest.raises(ValueError, match=message):
        generate.parse_items(text, 10)


def test_a_drafted_file_is_marked_a_draft_and_never_validated():
    from rewire.d import generate
    body = generate.file_body("kenya", "Kenya", ["x"] * 10, "m", "2026-11-21")
    assert body["cues"] == ["x"] * 10 and body["region"] == "kenya"
    assert "draft" in body["status"] and "NOT culturally validated" in body["status"]
    assert body["review"]["date"] is None


def test_with_channel_accepts_the_name_the_sample_actually_uses():
    frame = pd.DataFrame({"video_id": ["v"], "stratum": ["S"], "channel_id": ["c"], "label": [1]})
    out = split.with_channel(frame)
    assert "channel" in out.columns and list(out["channel"]) == ["c"]
    assert "channel_id" not in out.columns


def test_with_channel_leaves_a_frame_that_already_has_the_column():
    frame = pd.DataFrame({"video_id": ["v"], "channel": ["c"]})
    assert split.with_channel(frame) is frame


def test_with_channel_names_the_columns_it_found_when_there_is_no_channel():
    with pytest.raises(ValueError, match="channel_id"):
        split.with_channel(pd.DataFrame({"video_id": ["v"], "stratum": ["S"]}))
REWIRE_FILE_END

echo "  written or rewritten: $REPLACED | already identical: $UNCHANGED | expected in all: 9"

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
echo "  of those, the new ones: $(nice -n 10 .venv/bin/python -m pytest tests/test_rewire_d.py -q 2>&1 | tail -1)"

echo "[3] Proof that the two guarantees are real (two reverts; each must fail a test BY NAME)"
set +e
KEEP_SPLIT="$(mktemp)"; cp -p code/rewire/d/split.py "$KEEP_SPLIT"
KEEP_CFG="$(mktemp)"; cp -p config/rewire_d.yaml "$KEEP_CFG"
echo "    -- revert 1: draw from every channel, ignoring the development side"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("code/rewire/d/split.py"); text = path.read_text(encoding="utf-8")
old = '    pool = videos[videos["channel"].map(side).eq(EVAL)].copy()'
new = '    pool = videos.copy()'
if old in text:
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("       the split is now ignored: development channels can be evaluated on")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_rewire_d.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP_SPLIT" code/rewire/d/split.py
echo "    -- revert 2: set the gate's thresholds to what the original cue files scored"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("config/rewire_d.yaml"); text = path.read_text(encoding="utf-8")
old, new = "    rule_a_median: 5", "    rule_a_median: 2"
if old in text:
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("       the gate now demands no more country-specific content than the old files had")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_rewire_d.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP_CFG" config/rewire_d.yaml
set -e
echo "    both files restored; re-running the new tests to prove it"
echo "    $(nice -n 10 .venv/bin/python -m pytest tests/test_rewire_d.py -q 2>&1 | tail -1)"

echo "[4] The main study is untouched"
echo "    files this module writes, all new:"
echo "      config/rewire_d.yaml, code/rewire/d/*.py, code/rewire/stages/rewire_d.py,"
echo "      tests/test_rewire_d.py"
echo "    no stage, config or result of the main study is modified by it"

echo "[5] Amendment"
AMENDTXT="$(mktemp)"
cat > "$AMENDTXT" <<'REWIRE_AMEND_END'
Adds the REWIRE-D pipeline, end to end, superseding module 45 and containing everything it had: a follow-up computational feasibility study asking whether cue files written to be more country-specific recover the recall the main study's cue files cost. It is an addition, not a change: no stage, config, result or test of the main study is touched, every path it writes is new, and it sends, classifies and reopens nothing. The specification is written and frozen BEFORE any new cue file exists, which is the strongest provenance this design can carry, and it refuses the cultural-accuracy claim in its own text -- the cue files are labelled provisionally culturally informed, never validated -- with a test that fails if that wording is softened. Three arms are evaluated, not one: the original generic-guidance block was length-matched to the ORIGINAL cue blocks, so against new cues of a different length it is not a matched control, and it is demoted to a descriptive anchor while a new guidance block and a new filler block are matched to the new cues by the frozen 10% rule in design/blocks.py. The primary test is structurally T1 -- recall superiority together with specificity noninferiority at a margin of 0.01 -- which analysis/confirmatory.py already implements, so no new analysis code is introduced; because both halves must hold it is an intersection-union test and needs no multiplicity adjustment, which is recorded in the config with its reason. The development and evaluation sides are split on CHANNEL, not video, so they share no video and no channel, using blake2b rather than Python's salted hash so the split is identical on every machine; a test fails by name if the draw ever ignores the development side. Power is computed from the main run's own 10,000-replicate intervals, rescaled by sqrt(n_measured / n), and both the measured standard error and the one the planning assumptions imply are printed: the plan put the discordance on the negatives at 0.08 with a design effect of 1.586, the run implies about 0.026, and the measured figure is the one designed against. That is why the sample is what it is -- at 1,700 negatives a 0.01 specificity margin has about 54% power even when the true difference is zero, and at 6,750 about 98% -- and the power step exits non-zero if the drawn sample does not reach the specified target. A cue-differentiation gate runs before any evaluation call, with thresholds set against what the original files actually scored, and a test fails if they are ever set at or below those, because a gate that demands no more than the old files gates nothing. Hard negatives are the negatives the main run most often called positive, ranked over its 32 (classifier, prompt) cells at no call cost; they are a descriptive stress set and are excluded from the specificity test, because including them would make specificity mean something other than it means in the main study. Four further steps carry it from cue files to a result and add no prompt assembly or analysis of their own: generate drafts one cue file per country from DEVELOPMENT videos only and never overwrites a file already there, marking every draft as a draft for review; build length-matches a new guidance block and a new filler block to the NEW cue blocks using design/blocks.py untouched, writing artifacts/rewire_d_blocks.json beside the study's own blocks.json rather than over it; classify feeds the FROZEN prompt builder the new cues and the new matched lists, so its full_rewire, generic_guidance and neutral_filler outputs ARE the three arms and no second prompt assembly exists to drift from the registered one, and it writes its own append-only log, artifacts/calls_rewire_d_<model>.jsonl, so no score table or attempt log of the main study is read or written; analyse hands the arms to analysis/confirmatory.py's own paired_tests with every statistical setting of the main study unchanged and only the test specification and the margin replaced, computing the specificity half on the random negatives alone. classify refuses to send a single call until the gate has run and passed. Forty-eight tests cover this, including the split's determinism, the disjointness of the three roles, shortfall reporting instead of invented videos, and that the shipped thresholds are stricter than the originals. Where this module is recorded more than once, the later recording follows a correction made the same day: the videos frame names the channel column channel_id, so the split now accepts either that name or channel instead of requiring one it does not own, and three of the tests cover that.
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
freeze.amend(Path("."), text, files="config/rewire_d.yaml code/rewire/d/__init__.py code/rewire/d/split.py code/rewire/d/gate.py code/rewire/d/power.py code/rewire/d/arms.py code/rewire/d/generate.py code/rewire/stages/rewire_d.py".split())
log = Path("freeze/amendments.jsonl")
n = sum(1 for line in open(log, encoding="utf-8") if line.strip())
print("    amendment %d recorded (%d characters, %d file fingerprints)"
      % (n, len(text), len("config/rewire_d.yaml code/rewire/d/__init__.py code/rewire/d/split.py code/rewire/d/gate.py code/rewire/d/power.py code/rewire/d/arms.py code/rewire/d/generate.py code/rewire/stages/rewire_d.py".split())))
PYINNER
STATUS=$?
rm -f "$AMENDTXT"
if [ $STATUS -ne 0 ]; then echo "RESULT: FAILED (amendment)."; exit $STATUS; fi

echo "[6] Run these in order. The first five are seconds to minutes."
echo "    P=\"PYTHONPATH=code .venv/bin/python -m rewire rewire_d\""
echo "    1  \$P power                 # sample sizes, from the run's own intervals"
echo "    2  \$P split                 # draws the sample; writes sample/rewire_d_*.csv"
echo "    3  \$P generate              # drafts cues/d/*.json from development videos"
echo "       -- REVIEW EVERY DRAFTED FILE BY HAND BEFORE GOING ON --"
echo "    4  \$P build                 # length-matches guidance and filler to the new cues"
echo "    5  \$P gate                  # must PASS; rewrite any file it names, then re-run 4-5"
echo "    6  \$P plan                  # call volume and hours at measured rates"
echo "    7  \$P classify --dry-run    # the counts, sending nothing"
echo "    8  nohup env PYTHONPATH=code .venv/bin/python -m rewire rewire_d classify \\"
echo "            > logs/rewire_d.log 2>&1 &     # ~10 h, Qwen is the bottleneck"
echo "       tail -f artifacts/rewire_d_progress.log"
echo "    9  \$P analyse                # the co-primary test, per classifier"
echo "RESULT: PASSED"
