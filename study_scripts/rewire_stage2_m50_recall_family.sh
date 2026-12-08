#!/usr/bin/env bash
# REWIRE Stage 2, module 50: T2-T6 on the recall endpoint, Holm without the gate.
# THIS IS AN AMENDMENT: recorded in freeze/amendments.jsonl.
#
# WHAT IT IS
#   Module 49 decided T1-T6 on specificity, through the registered gate, and
#   that gate opened. The REGISTERED endpoint is recall, and on that endpoint
#   T2-T6 remain undecided, because the registered T1 gate did not open.
#   Presenting only the specificity side would leave the registered endpoint
#   undecided while the revised one is decided, which reads as an endpoint
#   chosen to produce decisions. This module decides T2-T6 on the ORIGINAL
#   recall endpoint as well, with Holm across the five and no gate, so the two
#   can be read side by side.
#
# WHAT IS RECOMPUTED: NOTHING
#   Every estimate, interval and P value is READ from
#   results/analysis_<model>.json exactly as the confirmatory stage wrote it.
#   The only calculation is Holm over five P values that already exist. The
#   registered numbers must be the same numbers, not a second calculation of
#   them, and a test refuses any test that carries no recall P value rather
#   than guessing one.
#
# WHAT IT IS NOT, AND THE MODULE SAYS SO IN EVERY OUTPUT
#   It is not confirmatory and it reinstates nothing. The registered procedure
#   reaches these tests only through T1, and T1 did not hold. Running them in a
#   family chosen after the gate was seen to shut carries NO study-wide type I
#   error guarantee: Holm controls the error rate within these five tests, not
#   across the decision to run them at all. Two tests fail if that sentence
#   stops being said.
#
# THREE DECISIONS IN EVERY ROW, NEVER MERGED
#   registered  the historical confirmatory decision, read off disk: T1 did not
#               hold, so T2-T6 were never formally tested.
#   additional  this module, the recall endpoint, ungated Holm over T2-T6.
#   revised     module 49, the specificity endpoint through the registered gate.
#   Each row also carries the recall and specificity differences with their
#   intervals and the change in queue length and positives found per 1,000
#   screened, so the trade is visible beside both decisions.
#
# T1, T7 AND T8
#   Untouched. T1's registered decision stands and is printed; T7 and T8 keep
#   their own independent procedures and are not read by this module.
#
# SAFE TO RE-RUN. Writes only under the REWIRE directory.
set -euo pipefail
cd "$(dirname "$0")"
[ -d code/rewire ] || { echo "run this from the REWIRE directory"; exit 1; }
LOG="logs/stage2_m50_$(date +%Y%m%d_%H%M%S).log"; mkdir -p logs
REPLACED=0; UNCHANGED=0

replace_file() {
  local path="$1"; mkdir -p "$(dirname "$path")"
  local tmp; tmp="$(mktemp)"; cat > "$tmp"
  if [ -f "$path" ] && cmp -s "$tmp" "$path"; then UNCHANGED=$((UNCHANGED+1)); rm -f "$tmp";
  else mv "$tmp" "$path"; REPLACED=$((REPLACED+1)); fi
}

echo "=============================================================================="
echo "REWIRE Stage 2, module 50: T2-T6 on the recall endpoint, Holm without the gate"
echo "=============================================================================="
echo "[1] Files"

replace_file code/rewire/analysis/recall_family.py <<'REWIRE_FILE_END'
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
REWIRE_FILE_END

replace_file code/rewire/stages/recall_family.py <<'REWIRE_FILE_END'
"""python -m rewire recall_family: T2-T6 on the recall endpoint, Holm without the gate.

READS results/analysis_<model>.json (the registered record, unchanged),
results/selective_<model>.json (module 49's specificity decisions) and
results/descriptives_<model>.json (levels, for the trade-off columns).
WRITES results/recall_family_<model>.json and tables/recall_vs_specificity.csv.

It recomputes nothing: every estimate, interval and P value is the one the
confirmatory stage wrote. The only calculation is Holm over five P values that
already exist.

Three decisions appear in every row and are never merged:
  registered   the historical confirmatory decision. T1 did not hold, so T2-T6
               were never formally tested. Unchanged, read off disk.
  additional   this module: the registered RECALL endpoint, Holm over T2-T6,
               ungated. Not confirmatory.
  revised      module 49: the SPECIFICITY endpoint through the registered gate.
               Not confirmatory.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.analysis import operational, recall_family, selective

PREVALENCE_KEY = -1          # the frame's own prevalence, the last registered one


def _read(root: Path, paths: dict, model: str, stem: str) -> dict:
    path = root / paths["results"] / f"{stem}_{model}.json"
    if not path.is_file():
        raise ValueError(f"results/{path.name} is not there")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _levels(root: Path, paths: dict, model: str) -> dict:
    body = _read(root, paths, model, "descriptives")
    out = {}
    for prompt, row in (body.get("levels") or {}).items():
        def value(key):
            entry = row.get(key)
            return float(entry["estimate"]) if isinstance(entry, dict) else float(entry)
        out[prompt] = {"recall": value("recall"), "specificity": value("specificity")}
    return out


def main(argv: list[str]) -> int:
    root = (Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv
            else config.REPO_ROOT)
    paths = config.load("paths", root / "config")
    settings = config.load("analysis", root / "config")
    models = (argv[argv.index("--models") + 1].split(",") if "--models" in argv
              else config.load("models", root / "config")["order"])
    alpha = settings["alpha_one_sided"]
    prevalence = settings["tradeoff_prevalences"][PREVALENCE_KEY]
    per = settings["tradeoff_per"]

    out, failures, rows = [], [], []
    say = out.append
    say("=" * 78)
    say("REWIRE | T2-T6 on the recall endpoint, Holm without the gate | ADDITIONAL, 2026-11-21")
    say("=" * 78)
    say("[0] Three decisions, never merged")
    say("    registered  the historical confirmatory decision. T1 did not hold, so T2-T6 were")
    say("                never formally tested. Read off disk, unchanged.")
    say("    additional  this module: the registered RECALL endpoint, Holm over T2-T6, UNGATED.")
    say(f"                Not confirmatory. {recall_family.LIMIT}")
    say("    revised     module 49: the SPECIFICITY endpoint through the registered gate.")
    say("[1] Nothing is recomputed")
    say("    every estimate, interval and P value below is the one the confirmatory stage")
    say("    wrote; the only calculation here is Holm over five P values that already exist.")

    header = ("    " + "model".ljust(22) + "test".ljust(5)
              + "recall".rjust(9) + "95% interval".rjust(20) + "P".rjust(11) + "Holm".rjust(10)
              + "added".rjust(10) + "  " + "spec".rjust(9) + "m49".rjust(10)
              + "  " + "queue".rjust(8) + "found".rjust(8))
    for model in models:
        try:
            experimental = recall_family.read_registered(root, paths["results"], model)
            entries = recall_family.recall_entries(experimental)
            decided = recall_family.ungated(entries, alpha)
            spec_body = _read(root, paths, model, "selective")
            spec = {row["test"]: row for row in spec_body.get("tests", [])}
            levels = _levels(root, paths, model)
        except (FileNotFoundError, KeyError, ValueError) as error:
            failures.append(f"{model}: {error}")
            say(f"    [SKIP] {model}: {error}")
            continue
        if model == models[0]:
            say(f"[2] Side by side, trade-off columns per {per:,} screened at "
                f"{prevalence:.3g} prevalence")
            say(header)
        for name in recall_family.GATED_TESTS:
            entry = decided[name]
            other = spec.get(name, {})
            arm_a, arm_b = other.get("arm_a"), other.get("arm_b")
            queue = found = float("nan")
            if arm_a in levels and arm_b in levels:
                a = operational.operating_counts(levels[arm_a]["recall"],
                                                 levels[arm_a]["specificity"], prevalence, per)
                b = operational.operating_counts(levels[arm_b]["recall"],
                                                 levels[arm_b]["specificity"], prevalence, per)
                queue, found = a["reviewed"] - b["reviewed"], a["found"] - b["found"]
            say("    " + model.ljust(22) + name.ljust(5)
                + f"{entry['estimate']:+.4f}".rjust(9)
                + f"[{entry['low']:+.4f}, {entry['high']:+.4f}]".rjust(20)
                + f"{entry['p_value']:.5g}".rjust(11)
                + (f"{entry['holm_threshold']:.5g}" if entry["holm_threshold"] else "-").rjust(10)
                + ("HOLDS" if entry["additional_decision"] == "holds" else "not held").rjust(10)
                + "  " + f"{other.get('specificity_difference', float('nan')):+.4f}".rjust(9)
                + str(other.get("revised_decision", "-")).rjust(10)
                + "  " + f"{queue:+.1f}".rjust(8) + f"{found:+.1f}".rjust(8))
            rows.append({
                "model": model, "test": name, "name": other.get("name"),
                "arm_a": arm_a, "arm_b": arm_b,
                "recall_difference": entry["estimate"], "recall_low": entry["low"],
                "recall_high": entry["high"], "recall_p_value": entry["p_value"],
                "recall_holm_threshold": entry["holm_threshold"],
                "recall_decision_additional": entry["additional_decision"],
                "specificity_difference": other.get("specificity_difference"),
                "specificity_low": other.get("specificity_low"),
                "specificity_high": other.get("specificity_high"),
                "specificity_p_value": other.get("p_value"),
                "specificity_holm_threshold": other.get("holm_threshold"),
                "specificity_decision_revised": other.get("revised_decision"),
                "registered_decision": other.get("registered_decision", "not tested"),
                f"reviewed_change_per_{per}": queue, f"found_change_per_{per}": found,
                "recall_basis": recall_family.BASIS, "recall_limit": recall_family.LIMIT,
                "specificity_basis": selective.BASIS})
        held_r = [r["test"] for r in rows if r["model"] == model
                  and r["recall_decision_additional"] == "holds"]
        held_s = [r["test"] for r in rows if r["model"] == model
                  and r["specificity_decision_revised"] == "holds"]
        say(f"    {model}: recall endpoint holds for {', '.join(held_r) or 'none'}"
            f"; specificity endpoint for {', '.join(held_s) or 'none'}")

        path = root / paths["results"] / f"recall_family_{model}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model": model,
                       "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                       "basis": recall_family.BASIS, "limit": recall_family.LIMIT,
                       "multiplicity": f"Holm over {len(recall_family.GATED_TESTS)} tests "
                                       f"(T2-T6), ungated, alpha {alpha}",
                       "registered_t1": "did not hold; that decision is unchanged",
                       "tests": [r for r in rows if r["model"] == model]}, handle, indent=1)
            handle.write("\n")
        provenance.record(path, "recall_family",
                          [root / paths["results"] / f"analysis_{model}.json",
                           root / paths["results"] / f"selective_{model}.json",
                           root / "config" / "analysis.yaml"], root)

    if rows:
        say("[3] Across classifiers, by the registered rule, on each endpoint")
        say(f"    {selective.ACROSS_RULE}")
        minimum = settings["across_models_minimum"]
        for name in recall_family.GATED_TESTS:
            block = [r for r in rows if r["test"] == name]
            recall_v = selective.across_models(
                {r["model"]: r["recall_decision_additional"] == "holds" for r in block}, minimum)
            spec_v = selective.across_models(
                {r["model"]: r["specificity_decision_revised"] == "holds" for r in block}, minimum)
            say(f"    {name}: recall held in {len(recall_v['held_in'])} of "
                f"{recall_v['classifiers']} ({'general' if recall_v['general'] else 'per classifier'})"
                f"  |  specificity held in {len(spec_v['held_in'])} of {spec_v['classifiers']}"
                f" ({'general' if spec_v['general'] else 'per classifier'})")
        table = root / paths["tables"] / "recall_vs_specificity.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(table, index=False)
        say(f"  tables/recall_vs_specificity.csv: {len(rows)} row(s)")
    say("[4] Unchanged")
    say("    the registered T1 decision and every historical confirmatory decision; T7 and T8;")
    say("    every registered estimate, interval and P value, which are read and not recomputed.")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
REWIRE_FILE_END

replace_file tests/test_recall_family.py <<'REWIRE_FILE_END'
"""The recall family: read the registered numbers, correct them, claim nothing more."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rewire.analysis import recall_family


def record(p_values, with_interval=True):
    out = {}
    for name, p in p_values.items():
        recall = {"estimate": -0.1, "p_value": p}
        if with_interval:
            recall.update({"low": -0.15, "high": -0.05})
        out[name] = {"recall": recall, "p_value": p,
                     "decision": {"tested": False, "holds": False}}
    return out


FIVE = {"T2": 1.0, "T3": 0.5, "T4": 1.0, "T5": 0.02, "T6": 9.999e-05}


def test_the_entries_come_from_the_registered_record_unchanged():
    entries = recall_family.recall_entries(record(FIVE))
    assert set(entries) == set(recall_family.GATED_TESTS)
    for name, p in FIVE.items():
        assert entries[name]["p_value"] == p
        assert entries[name]["estimate"] == -0.1
        assert entries[name]["low"] == -0.15 and entries[name]["high"] == -0.05


def test_the_recall_p_value_is_preferred_to_the_test_level_one_when_both_are_there():
    body = record(FIVE)
    body["T2"]["p_value"] = 0.001           # a different, test-level value
    body["T2"]["recall"]["p_value"] = 0.9   # the recall half is what the family decides on
    assert recall_family.recall_entries(body)["T2"]["p_value"] == 0.9


def test_a_test_with_no_recall_p_value_is_refused_rather_than_guessed():
    body = record(FIVE)
    body["T4"]["recall"].pop("p_value")
    body["T4"].pop("p_value")
    with pytest.raises(ValueError, match="no recall P value"):
        recall_family.recall_entries(body)


def test_a_missing_test_is_refused():
    body = record(FIVE)
    body.pop("T5")
    with pytest.raises(ValueError, match="no T5"):
        recall_family.recall_entries(body)


def test_holm_is_applied_over_the_five_with_no_gate():
    decided = recall_family.ungated(recall_family.recall_entries(record(FIVE)), 0.025)
    # every test gets a threshold: there is no primary and nothing is left untested
    for name in recall_family.GATED_TESTS:
        assert decided[name]["holm_threshold"] is not None
    # smallest P first: 0.025/5 = 0.005, which 9.999e-05 clears
    assert decided["T6"]["holm_threshold"] == pytest.approx(0.005)
    assert decided["T6"]["additional_decision"] == "holds"
    # the next smallest is 0.02 against 0.025/4 = 0.00625, which it fails, so the rest fail
    assert decided["T5"]["additional_decision"] == "not held"
    assert decided["T3"]["additional_decision"] == "not held"


def test_a_step_down_failure_stops_every_later_test():
    decided = recall_family.ungated(
        recall_family.recall_entries(record({"T2": 0.9, "T3": 0.9, "T4": 0.9, "T5": 0.9,
                                             "T6": 0.9})), 0.025)
    assert all(decided[n]["additional_decision"] == "not held"
               for n in recall_family.GATED_TESTS)


def test_an_empty_family_is_refused():
    with pytest.raises(ValueError, match="no test was given"):
        recall_family.ungated({}, 0.025)


def test_every_row_carries_the_additional_label_and_its_limit():
    decided = recall_family.ungated(recall_family.recall_entries(record(FIVE)), 0.025)
    for name in recall_family.GATED_TESTS:
        assert "not confirmatory" in decided[name]["basis"]
        assert "no study-wide type I error guarantee" in decided[name]["limit"]


def test_the_module_says_holm_does_not_restore_confirmatory_status():
    text = " ".join(recall_family.__doc__.split())
    assert "not a confirmatory result" in text
    assert "no study-wide type I error guarantee" in text
    assert "WHAT IS RECOMPUTED: NOTHING" in text


def test_the_registered_record_is_required_rather_than_invented(tmp_path):
    (tmp_path / "results").mkdir()
    with pytest.raises(ValueError, match="analyse stage"):
        recall_family.read_registered(tmp_path, "results", "m")
    (tmp_path / "results" / "analysis_m.json").write_text(json.dumps({"experimental": {}}),
                                                          encoding="utf-8")
    with pytest.raises(ValueError, match="no experimental family"):
        recall_family.read_registered(tmp_path, "results", "m")


def test_the_registered_decision_travels_with_every_entry():
    entries = recall_family.recall_entries(record(FIVE))
    for name in recall_family.GATED_TESTS:
        assert entries[name]["registered_decision"] == {"tested": False, "holds": False}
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
echo "  of those, the new ones: $(nice -n 10 .venv/bin/python -m pytest tests/test_recall_family.py -q 2>&1 | tail -1)"

echo "[3] Proof that the revised reading cannot pass itself off as registered"
echo "    (two reverts; each must fail a test BY NAME)"
set +e
KEEP="$(mktemp)"; cp -p code/rewire/analysis/recall_family.py "$KEEP"
echo "    -- revert 1: let a test with no recall P value through instead of refusing it"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("code/rewire/analysis/recall_family.py"); text = path.read_text(encoding="utf-8")
old = '            raise ValueError(f"{name} carries no recall P value, so it cannot be corrected")'
new = '            p_value = 1.0'
if old in text:
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("       a test with no P value is now silently given one")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_recall_family.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP" code/rewire/analysis/recall_family.py
echo "    -- revert 2: drop the statement that Holm does not restore confirmatory status"
.venv/bin/python - <<'PYINNER'
from pathlib import Path
path = Path("code/rewire/analysis/recall_family.py"); text = path.read_text(encoding="utf-8")
old = "  It is not a confirmatory result and it does not reinstate one."
if old in text:
    path.write_text(text.replace(old, "  It is a result.", 1), encoding="utf-8")
    print("       the docstring no longer says this is not confirmatory")
else:
    print("       COULD NOT REVERT IT; the proof below means nothing")
PYINNER
nice -n 10 .venv/bin/python -m pytest tests/test_recall_family.py -q -rf 2>&1 \
  | grep -E "^(FAILED|[0-9]+ (failed|passed))" | sed 's/^/       /'
cp -p "$KEEP" code/rewire/analysis/recall_family.py
set -e
echo "    restored; re-running to prove it"
echo "    $(nice -n 10 .venv/bin/python -m pytest tests/test_recall_family.py -q 2>&1 | tail -1)"

echo "[4] The registration is untouched"
echo "    files added, all new: code/rewire/analysis/recall_family.py,"
echo "      code/rewire/stages/recall_family.py, tests/test_recall_family.py"
echo "    no config file is changed by this module; it only reads them"
echo "    no registered estimate, interval, P value or decision is recomputed; T1 still did"
echo "    not hold, T2-T6 were never formally tested, and every estimate, interval and P"
echo "    value used here is READ from that record rather than recomputed. T7 and T8 are not"
echo "    read by this module at all."

echo "[5] Amendment"
AMENDTXT="$(mktemp)"
cat > "$AMENDTXT" <<'REWIRE_AMEND_END'
Decides T2-T6 on the ORIGINAL registered recall endpoint, with Holm across the five and no gate, as an ADDITIONAL analysis specified on 21 November 2026. Module 49 decided T1-T6 on specificity through the registered gate and that gate opened; on the registered endpoint T2-T6 remained undecided because the registered T1 gate did not open, and presenting only the specificity side would leave the registered endpoint undecided while the revised one is decided, which reads as an endpoint chosen to produce decisions. Nothing is recomputed: every estimate, interval and P value is READ from results/analysis_<model>.json exactly as the confirmatory stage wrote it, the only calculation being Holm over five P values that already exist, and a test that carries no recall P value is refused rather than given one. The module is not confirmatory and reinstates nothing: the registered procedure reaches these tests only through T1, T1 did not hold, and a family run after the gate was seen to shut carries no study-wide type I error guarantee, Holm controlling the error rate within the five tests and not across the decision to run them at all. That is stated in the docstring, in every output file and in every table row, and two tests fail if it stops being stated. Every row carries three decisions that are never merged -- the historical registered one, this module's additional recall decision and module 49's revised specificity decision -- together with both differences and their intervals and the change in queue length and positives found per 1,000 screened, so the trade is visible beside both endpoints. The across-model rule is applied to each endpoint separately. T1's registered decision stands untouched and is printed; T7 and T8 are not read by this module. No classification is rerun, no config file is changed, and no frozen input is modified. Eleven tests cover the module, including that the recall P value is preferred to the test-level one where both exist, that a missing test or a missing P value is refused, that a step-down failure stops every later test, and that the docstring keeps saying Holm does not restore confirmatory status.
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
freeze.amend(Path("."), text, files="code/rewire/analysis/recall_family.py code/rewire/stages/recall_family.py".split())
log = Path("freeze/amendments.jsonl")
n = sum(1 for line in open(log, encoding="utf-8") if line.strip())
print("    amendment %d recorded (%d characters, %d file fingerprints)"
      % (n, len(text), len("code/rewire/analysis/recall_family.py code/rewire/stages/recall_family.py".split())))
PYINNER
STATUS=$?
rm -f "$AMENDTXT"
if [ $STATUS -ne 0 ]; then echo "RESULT: FAILED (amendment)."; exit $STATUS; fi

echo "[6] Run it"
echo "    PYTHONPATH=code .venv/bin/python -m rewire recall_family"
echo "    needs module 49 to have run, because it reads results/selective_<model>.json"
echo "    writes results/recall_family_<model>.json and tables/recall_vs_specificity.csv"
echo "RESULT: PASSED"
