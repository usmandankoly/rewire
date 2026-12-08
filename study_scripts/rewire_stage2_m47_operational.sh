#!/usr/bin/env bash
# REWIRE Stage 2, module 47: the specificity-first reading of T1-T6.
# THIS IS AN AMENDMENT: recorded in freeze/amendments.jsonl.
#
# WHAT IT IS
#   REWIRE was built for resource-constrained screening, where the objective is
#   to raise specificity, cut false positives and cut the number of videos a
#   person must watch. The registration did not encode that objective: T1 asked
#   for a RECALL gain with specificity noninferiority. This module reads the
#   same numbers against the screening objective and reports what they mean for
#   a review queue. It is a REVISED analysis, specified on 21 November 2026,
#   after the results were known, and it says so in every table and every file.
#
# WHAT IT DOES NOT DO
#   It changes no registered estimate, interval, P value or decision. T1 did not
#   hold in any classifier; the gate it controls stays shut; T2-T6 were never
#   formally tested. Those facts are read off results/analysis_<model>.json and
#   printed beside the revised reading, never merged with it. T7 and T8 are
#   observational, were never gated by T1, and are not touched. No call is sent,
#   no prompt rebuilt, no label changed, no frozen input modified.
#
# THE QUESTION IT ADDS
#   A prompt that raises specificity has done one of two things: separated the
#   classes better, or merely become harder to please. Raising a threshold is NOT
#   costless -- it gives up recall -- so the question is not whether conservatism
#   is free, but whether the intervention exchanges recall for specificity better
#   than the comparison arm's own curve already does. With one operating point per prompt that comparison
#   needs the equal-variance Gaussian model the study already uses for d' and c:
#   arm b moved along its own curve to arm a's false-alarm rate would reach
#   Phi(z(F_a) + d'_b). The gap between that and arm a's observed recall is the
#   recall arm a gave up WITHOUT buying separation with it.
#
# WHAT THAT QUANTITY IS AND IS NOT
#   It is model-based. These classifiers return a label, not a score, so no
#   operating characteristic was measured and none can be, and the alternative
#   operating points were NEVER OBSERVED: the study never tested whether the
#   comparison arm can in fact be driven to them. Where d' fell the curve itself
#   moved inward and the gap is positive by construction; the
#   module says so in its own docstring, a test holds that it keeps saying so,
#   and the quantity decides nothing. It is reported with a paired
#   channel-bootstrap interval computed on the existing classification records.
#
# WHAT TO EXPECT WHEN YOU RUN IT
#   For the cue-file test the gap is positive in all four classifiers. The cue
#   file reached its specificity at a recall below what guidance would have
#   reached at the same specificity under the model. The shorter queue and the
#   higher precision are real and observed; what the model-based comparison puts
#   in question is the exchange rate. It establishes greater selectivity, NOT a
#   better trade of discrimination for workload.
#
# SAFE TO RE-RUN. Writes only under the REWIRE directory.
set -euo pipefail
cd "$(dirname "$0")"
[ -d code/rewire ] || { echo "run this from the REWIRE directory"; exit 1; }
LOG="logs/stage2_m47_$(date +%Y%m%d_%H%M%S).log"; mkdir -p logs
REPLACED=0; UNCHANGED=0

replace_file() {
  local path="$1"; mkdir -p "$(dirname "$path")"
  local tmp; tmp="$(mktemp)"; cat > "$tmp"
  if [ -f "$path" ] && cmp -s "$tmp" "$path"; then UNCHANGED=$((UNCHANGED+1)); rm -f "$tmp";
  else mv "$tmp" "$path"; REPLACED=$((REPLACED+1)); fi
}

echo "=============================================================================="
echo "REWIRE Stage 2, module 47: the specificity-first reading of T1-T6"
echo "=============================================================================="
echo "[1] Files"

replace_file code/rewire/analysis/operational.py <<'REWIRE_FILE_END'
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
REWIRE_FILE_END

replace_file code/rewire/stages/operational.py <<'REWIRE_FILE_END'
"""python -m rewire operational: the specificity-first reading of T1-T6.

READS results/analysis_<model>.json (the registered decisions, unchanged),
artifacts/scores_<model>.parquet, the sample and config/*.yaml.
WRITES results/operational_<model>.json, tables/operational.csv and
tables/operational_queue.csv. It sends nothing, classifies nothing, reopens
nothing and changes no registered estimate, interval, P value or decision.

WHAT IT SEPARATES, IN EVERY LINE IT PRINTS

  registered  what the registration asked and what the confirmatory stage
              decided, read off disk and never recomputed here.
  revised     a reading of the same numbers against the screening objective,
              specified on 21 November 2026 AFTER the results were known.

  The two never merge. A revised reading cannot make a registered test hold,
  and this stage states that at the head of every table.

T7 and T8 are observational, are not gated by T1, and are not touched here.

Matrix rows: none. This is a revised analysis and claims no registered row.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.analysis import operational
from rewire.analysis.descriptives import class_frames
from rewire.stages import analyse

TESTS = ("T1", "T2", "T3", "T4", "T5", "T6")


def registered(root: Path, paths: dict, model: str) -> dict:
    """The confirmatory stage's own numbers, read and never recomputed."""
    path = root / paths["results"] / f"analysis_{model}.json"
    if not path.is_file():
        raise ValueError(f"results/{path.name} is not there; run the analyse stage first")
    with open(path, encoding="utf-8") as handle:
        body = json.load(handle)
    return body.get("experimental") or {}


def main(argv: list[str]) -> int:
    root = (Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv
            else config.REPO_ROOT)
    paths = config.load("paths", root / "config")
    settings = config.load("analysis", root / "config")
    frame_cfg = config.load("frame", root / "config")
    study = config.load("study", root / "config")
    models = (argv[argv.index("--models") + 1].split(",") if "--models" in argv
              else config.load("models", root / "config")["order"])
    prevalences = settings["tradeoff_prevalences"]
    per = settings["tradeoff_per"]

    out, failures, rows, queue_rows = [], [], [], []
    say = out.append
    say("=" * 78)
    say("REWIRE | the specificity-first reading of T1-T6 | revised analysis, "
        f"specified {operational.REVISED_ON}")
    say("=" * 78)
    say("[0] What is registered and what is not")
    say("    REGISTERED: T1 required a recall gain WITH specificity noninferiority. It did not")
    say("    hold in any classifier, and the gate it controls stays shut. T2-T6 were therefore")
    say("    never formally tested. Those decisions are read off disk below and are unchanged.")
    say("    REVISED: the same numbers read against the screening objective. Specified after")
    say("    the results were known. It decides nothing and is never called registered.")
    say("[1] The question the revised reading asks")
    say("    A prompt that raises specificity has either separated the classes better or has")
    say("    merely become harder to please. Raising a threshold is NOT costless -- it gives up")
    say("    recall -- so the question is whether an arm exchanges recall for specificity better")
    say("    than the comparison arm's own curve already does, not whether conservatism is free.")
    say("    'given up' below is the recall the richer arm lost WITHOUT buying separation:")
    say("    Phi(z(F_a) + d'_b) minus its own recall. It rests on the equal-variance Gaussian")
    say("    model, because one label per call measures no operating characteristic. Those")
    say("    alternative operating points were NOT observed; the study never drove an arm to one.")

    videos, _ = analyse.videos_frame(root, paths, frame_cfg, settings)
    header = ("    " + "model".ljust(22) + "test".ljust(5) + "d recall".rjust(10)
              + "d spec".rjust(9) + "d d'".rjust(9) + "given up".rjust(10)
              + "95% interval".rjust(21) + "  " + "registered".rjust(11))
    for model in models:
        try:
            matrix, _ = analyse.score_matrix(root, paths, model, analyse.MAIN_PART,
                                             analyse.MAIN_MODE)
            recorded = registered(root, paths, model)
            strata, per_class = class_frames(videos, matrix, settings, study["seed"])
        except (FileNotFoundError, KeyError, ValueError) as error:
            failures.append(f"{model}: {error}")
            say(f"    [SKIP] {model}: {error}")
            continue
        if model == models[0]:
            say("[2] Every registered test, read both ways")
            say(header)
        for key in TESTS:
            spec = settings["tests"].get(key)
            if not spec or "a" not in spec:
                continue
            row = operational.compare(per_class, len(strata), spec["a"], spec["b"], settings)
            entry = recorded.get(key) or {}
            row.update({"model": model, "test": key, "name": spec["name"],
                        "registered_decision": entry.get("decision", "not on disk"),
                        "registered_recall": (entry.get("recall") or {}).get("estimate"),
                        "registered_recall_low": (entry.get("recall") or {}).get("low"),
                        "registered_recall_high": (entry.get("recall") or {}).get("high"),
                        "registered_specificity": (entry.get("specificity") or {}).get("estimate"),
                        "registered_specificity_low": (entry.get("specificity") or {}).get("low"),
                        "registered_specificity_high": (entry.get("specificity") or {}).get("high"),
                        "registered_p_value": entry.get("p_value")})
            say("    " + model.ljust(22) + key.ljust(5)
                + f"{row['recall_a'] - row['recall_b']:+.4f}".rjust(10)
                + f"{row['specificity_a'] - row['specificity_b']:+.4f}".rjust(9)
                + f"{row['d_prime_a'] - row['d_prime_b']:+.4f}".rjust(9)
                + f"{row['recall_given_up_beyond_a_threshold_move']:+.4f}".rjust(10)
                + f"[{row['shortfall_low']:+.4f}, {row['shortfall_high']:+.4f}]".rjust(21)
                + "  " + str(row["registered_decision"]).rjust(11))
            rows.append(row)
            for queue in operational.queue(row, prevalences, per):
                queue_rows.append({"model": model, "test": key, **queue})

        body = {"model": model, "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "basis": operational.BASIS,
                "registered_note": ("T1 did not hold in any classifier; the gate stays shut and "
                                    "T2-T6 were never formally tested. Nothing here changes that."),
                "tests": [r for r in rows if r["model"] == model]}
        path = root / paths["results"] / f"operational_{model}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(body, handle, indent=1)
            handle.write("\n")
        provenance.record(path, "operational",
                          [root / paths["artifacts"] / f"scores_{model}.parquet",
                           root / paths["results"] / f"analysis_{model}.json",
                           root / paths["sample"], root / "config" / "analysis.yaml"], root)

    if rows:
        say("[3] What it means for a screening queue")
        say(f"    per {per:,} videos screened, at prevalences "
            + ", ".join(f"{p:.3g}" for p in prevalences))
        for key in TESTS:
            block = [q for q in queue_rows if q["test"] == key
                     and q["prevalence"] == prevalences[-1]]
            if not block:
                continue
            reviewed = sum(q["reviewed_change"] for q in block) / len(block)
            found = sum(q["found_change"] for q in block) / len(block)
            precision = sum(q["precision_change"] for q in block) / len(block)
            say(f"    {key}: on average {reviewed:+.1f} videos to review, {found:+.1f} positives "
                f"found, precision {precision:+.4f}")
        table = root / paths["tables"] / "operational.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(table, index=False)
        pd.DataFrame(queue_rows).to_csv(root / paths["tables"] / "operational_queue.csv",
                                        index=False)
        say(f"  tables/operational.csv: {len(rows)} row(s)")
        say(f"  tables/operational_queue.csv: {len(queue_rows)} row(s)")
    say("[4] Unchanged by this stage")
    say("    every registered estimate, interval, P value and decision; the T1 gate; T7 and T8,")
    say("    which are observational and were never gated by T1; every classification record.")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
REWIRE_FILE_END

replace_file tests/test_operational.py <<'REWIRE_FILE_END'
"""The specificity-first reading: it must add nothing to the registration and lie about nothing."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from rewire.analysis import operational
from rewire.stats import sdt

HALF, NP, NN = 0.5, 2000, 5000


def recall_for(d_prime, false_alarm):
    return float(norm.cdf(norm.ppf(false_alarm) + d_prime))


def test_an_arm_with_the_same_discrimination_gives_up_nothing():
    """If the richer arm only moved its threshold, it lost exactly what it had to."""
    d = 1.5
    false_alarm_a = 0.02
    equivalent = operational.threshold_equivalent_recall(false_alarm_a, d, HALF, NN, NP)
    assert float(equivalent) == pytest.approx(recall_for(d, false_alarm_a), abs=1e-9)


def test_a_fall_in_discrimination_shows_up_as_recall_given_up():
    false_alarm_a = 0.02
    better, worse = 1.5, 1.2
    equivalent = float(operational.threshold_equivalent_recall(false_alarm_a, better, HALF, NN, NP))
    achieved = recall_for(worse, false_alarm_a)
    assert equivalent - achieved > 0.05


def test_a_rise_in_discrimination_shows_up_as_negative_given_up():
    false_alarm_a = 0.02
    equivalent = float(operational.threshold_equivalent_recall(false_alarm_a, 1.2, HALF, NN, NP))
    assert equivalent - recall_for(1.5, false_alarm_a) < 0


def test_the_equivalent_recall_is_vectorised_over_replicates():
    out = operational.threshold_equivalent_recall(np.array([0.01, 0.02, 0.05]),
                                                  np.array([1.0, 1.5, 2.0]), HALF, NN, NP)
    assert out.shape == (3,)
    assert np.all((out > 0) & (out < 1))


def test_a_rate_of_zero_is_moved_by_half_an_observation_not_left_infinite():
    out = operational.threshold_equivalent_recall(0.0, 2.0, HALF, NN, NP)
    assert np.isfinite(out) and 0.0 < float(out) < 1.0


def test_operating_counts_add_up():
    counts = operational.operating_counts(0.50, 0.95, 0.10, 1000)
    assert counts["found"] + counts["missed"] == pytest.approx(100.0)
    assert counts["false_positives"] == pytest.approx(900 * 0.05)
    assert counts["reviewed"] == pytest.approx(counts["found"] + counts["false_positives"])
    assert counts["precision"] == pytest.approx(counts["found"] / counts["reviewed"])


def test_perfect_specificity_makes_precision_one():
    counts = operational.operating_counts(0.4, 1.0, 0.1, 1000)
    assert counts["precision"] == pytest.approx(1.0)


def test_an_empty_queue_gives_no_precision_rather_than_a_division_error():
    counts = operational.operating_counts(0.0, 1.0, 0.1, 1000)
    assert counts["reviewed"] == 0 and np.isnan(counts["precision"])


def test_the_queue_reports_one_row_per_prevalence_and_signs_the_changes():
    row = {"recall_a": 0.33, "specificity_a": 0.98, "recall_b": 0.48, "specificity_b": 0.97}
    rows = operational.queue(row, [0.01, 0.05, 0.078], 1000)
    assert [r["prevalence"] for r in rows] == [0.01, 0.05, 0.078]
    for r in rows:
        assert r["found_change"] < 0            # the richer arm finds fewer
        assert r["false_positives_change"] < 0  # and raises fewer false alarms
        assert r["reviewed_change"] < 0         # so the queue is shorter


def test_the_module_labels_itself_a_revised_analysis_everywhere():
    assert "not registered" in operational.BASIS
    assert "revised" in operational.BASIS.lower()
    assert operational.REVISED_ON == "2026-11-21"


def test_the_docstring_states_the_model_dependence_rather_than_hiding_it():
    text = " ".join(operational.__doc__.split())      # the docstring wraps; the words matter
    assert "equal-variance Gaussian" in text
    assert "model-based" in text
    assert "decides nothing" in text


def test_adjust_rates_is_the_study_s_own_correction_not_a_second_one():
    rates = np.array([0.0, 0.5, 1.0])
    assert np.allclose(operational.threshold_equivalent_recall(rates, 0.0, HALF, NN, NP),
                       sdt.adjust_rates(norm.cdf(norm.ppf(sdt.adjust_rates(rates, NN, HALF))),
                                        NP, HALF))


def test_the_docstring_does_not_call_conservatism_free():
    """Raising a threshold costs recall. Calling it free was wrong and must not come back."""
    text = " ".join(operational.__doc__.split())
    assert "harder to please is free" not in text
    assert "NOT costless" in text
    assert "exchange of recall for specificity" in text


def test_the_docstring_says_the_alternative_operating_points_were_never_observed():
    text = " ".join(operational.__doc__.split())
    assert "never observed" in text
    assert "never tested whether the comparison arm can in fact be driven to them" in text
REWIRE_FILE_END

echo "  written or rewritten: $REPLACED | already identical: $UNCHANGED | expected in all: 3"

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
echo "  of those, the new ones: $(nice -n 10 .venv/bin/python -m pytest tests/test_operational.py -q 2>&1 | tail -1)"

echo "[3] Proof that the revised reading cannot pass itself off as registered"
echo "    (two reverts; each must fail a test BY NAME)"
set +e
KEEP="$(mktemp)"; cp -p code/rewire/analysis/operational.py "$KEEP"
echo "    -- revert 1: drop the label that marks this a revised, unregistered analysis"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("code/rewire/analysis/operational.py"); text = path.read_text(encoding="utf-8")
old = 'BASIS = ("revised analysis, specified 2026-11-21 after the results were known; "'
new = 'BASIS = ("registered analysis; "'
if old in text:
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("       the module now calls itself registered")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_operational.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP" code/rewire/analysis/operational.py
echo "    -- revert 2: hide the model dependence from the docstring"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("code/rewire/analysis/operational.py"); text = path.read_text(encoding="utf-8")
old = "  This is a model-based quantity, not an observed operating point."
if old in text:
    path.write_text(text.replace(old, "  This is a quantity.", 1), encoding="utf-8")
    print("       the docstring no longer says the quantity rests on a model")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_operational.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP" code/rewire/analysis/operational.py
set -e
echo "    restored; re-running to prove it"
echo "    $(nice -n 10 .venv/bin/python -m pytest tests/test_operational.py -q 2>&1 | tail -1)"

echo "[4] The registration is untouched"
echo "    files added, all new: code/rewire/analysis/operational.py,"
echo "      code/rewire/stages/operational.py, tests/test_operational.py"
echo "    no registered estimate, interval, P value or decision is recomputed; T1 still did"
echo "    not hold, the gate is still shut, and T7-T8 are not read by this module at all"

echo "[5] Amendment"
AMENDTXT="$(mktemp)"
cat > "$AMENDTXT" <<'REWIRE_AMEND_END'
Adds a specificity-first reading of the registered tests T1-T6 as a REVISED analysis, specified on 21 November 2026 after the results were known, and labelled as such in the module, in every table it writes and in every output file, with a test that fails if the label is changed to say registered. It changes nothing that was registered: T1 required a recall gain together with specificity noninferiority, it did not hold in any classifier, the gate it controls stays shut and T2-T6 were never formally tested; those decisions are READ from results/analysis_<model>.json and printed beside the revised reading rather than recomputed or merged with it. T7 and T8 are observational, were never gated by T1, and are not read by this module at all. No call is sent, no prompt rebuilt, no label changed and no frozen input modified. The reason for the module is that the study was built for resource-constrained screening, where the objective is to raise specificity and cut the number of videos a person must watch, and the registration did not encode that objective. The quantity it adds answers the question a screening operation actually faces: a prompt that raises specificity has either separated the classes better or merely become harder to please; raising a threshold is NOT costless, since it gives up recall, so the question is not whether conservatism is free but whether an intervention exchanges recall for specificity better than the comparison arm's own curve already does. With one operating point per prompt that comparison needs the equal-variance Gaussian model the study already uses for d-prime and c: arm b moved along its own curve to arm a's false-alarm rate reaches Phi(z(F_a) + d-prime_b), and the gap between that and arm a's observed recall is the recall arm a gave up without buying separation with it. The quantity is model-based, because these classifiers return a label and not a score so no operating characteristic was measured and none can be; where d-prime fell the curve moved inward and the gap is positive by construction. The module says so in its own docstring, a test holds that it keeps saying so, and the quantity decides nothing. It is reported with a paired channel-bootstrap interval computed on the existing classification records, both arms read off the same resampled channels in every replicate, and with the consequences for a review queue -- videos to review, positives found, false positives and precision -- at the registered prevalences. Fourteen tests cover it, including that an arm which only moved its threshold is scored as having given up nothing, that a fall in discrimination shows up as recall given up, that a rise shows up as negative, that a rate of zero is moved by half an observation rather than left infinite, and that the half-observation correction used is the study's own rather than a second one, that the docstring never calls conservatism free, and that it keeps saying the alternative operating points were never observed.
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
freeze.amend(Path("."), text, files="code/rewire/analysis/operational.py code/rewire/stages/operational.py".split())
log = Path("freeze/amendments.jsonl")
n = sum(1 for line in open(log, encoding="utf-8") if line.strip())
print("    amendment %d recorded (%d characters, %d file fingerprints)"
      % (n, len(text), len("code/rewire/analysis/operational.py code/rewire/stages/operational.py".split())))
PYINNER
STATUS=$?
rm -f "$AMENDTXT"
if [ $STATUS -ne 0 ]; then echo "RESULT: FAILED (amendment)."; exit $STATUS; fi

echo "[6] Run it"
echo "    PYTHONPATH=code .venv/bin/python -m rewire operational"
echo "    writes results/operational_<model>.json, tables/operational.csv and"
echo "    tables/operational_queue.csv; prints the registered decision beside the revised reading"
echo "RESULT: PASSED"
