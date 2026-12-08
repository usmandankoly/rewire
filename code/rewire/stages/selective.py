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
