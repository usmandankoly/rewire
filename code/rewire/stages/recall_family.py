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
