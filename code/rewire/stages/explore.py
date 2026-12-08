"""python -m rewire explore: the post hoc contrasts and the ungated family.

READS sample/final_sample.csv, data/raw/master/master.parquet (video_id and
channel_id only), artifacts/scores_<model>.parquet, config/*.yaml and
results/analysis_<model>.json (for the ungated family only).
WRITES results/exploratory_<model>.json and tables/exploratory.csv. It sends
nothing, changes no attempt log, and alters no registered output.

NOT REGISTERED. Every line this stage prints and writes is post hoc. The plan
it runs is config/analysis.yaml under `exploratory`, written on 19 November
2026 after examining GPT-4o-mini's registered results and before any result
existed for the other three models. This stage refuses to run without that
recorded plan rather than taking contrasts from the command line, so what was
examined is fixed in a fingerprinted file and not in a shell history.

The registered analysis is untouched. results/analysis_<model>.json keeps its
own decisions, and T2-T6 keep tested false there whatever this stage prints.
The ungated family reads that record's P values rather than recomputing them,
so an ungated decision can never disagree with the registered estimate beside
it, and the stage refuses the family outright if the record was computed from
a different scores file than the one on disk.

Matrix rows: none.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from pathlib import Path

import pandas as pd

from rewire import config, freeze, provenance
from rewire.analysis import exploratory
from rewire.stages import analyse, describe

MAIN_PART = analyse.MAIN_PART
MAIN_MODE = analyse.MAIN_MODE


def _figure(value, spec: str = "+.4f") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "none"
    return format(value, spec)


def _as_json(value):
    return dataclasses.asdict(value) if dataclasses.is_dataclass(value) else value


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    models = config.load("models", root / "config")
    frame_cfg = config.load("frame", root / "config")
    settings = config.load("analysis", root / "config")
    out, failures = [], []
    say = out.append

    say("NOT REGISTERED. Everything below is post hoc and cannot support a confirmatory claim.")
    say("[0] The recorded plan, and the freeze")
    try:
        spec = exploratory.plan(settings)
    except ValueError as error:
        say(f"  STOP: {error}")
        say("RESULT: FAILED: there is no recorded exploratory plan")
        print("\n".join(out))
        return 1
    say(f"  written {spec['specified_on']}, after examining {spec['motivated_by']}, "
        f"alpha {spec['alpha_one_sided']} one-sided within each family")
    for name, contrast in spec["contrasts"].items():
        say(f"    {name}  {contrast['a']} - {contrast['b']}   {contrast['name']}")
    say(f"    ungated family: {', '.join(spec['ungated_family'])}")
    problems = freeze.verify(root) if (root / "freeze" / "fingerprints.json").is_file() else ["no freeze"]
    if problems:
        failures.append("the freeze does not hold")
        for line in problems[:5]:
            say(f"  {line}")
    else:
        say("  freeze holds")

    say("[1] The videos")
    try:
        videos, notes = analyse.videos_frame(root, paths, frame_cfg, settings)
    except (OSError, ValueError) as error:
        say(f"  STOP: {error}")
        say("RESULT: FAILED: the frame could not be built")
        print("\n".join(out))
        return 1
    for note in notes:
        say(f"  {note}")

    wanted = (argv[argv.index("--models") + 1].split(",")
              if "--models" in argv else models["order"])
    rows, written = [], []
    for model in wanted:
        say(f"  ---- {model}")
        try:
            matrix, counted = analyse.score_matrix(root, paths, model, MAIN_PART, MAIN_MODE)
        except (ValueError, OSError) as error:
            failures.append(f"{model}: {error}")
            say(f"    [SKIP] {error}")
            continue
        stopped = analyse.completeness(matrix, videos, settings)
        if stopped:
            failures.append(f"{model}: " + "; ".join(stopped))
            for line in stopped:
                say(f"    [SKIP] {line}")
            continue

        try:
            contrasts = exploratory.paired_contrasts(videos, matrix, settings, study["seed"])
        except ValueError as error:
            failures.append(f"{model}: {error}")
            say(f"    [SKIP] {error}")
            continue
        corrected = sorted(name for name in contrasts if "refused" not in contrasts[name])
        say(f"[2] The planned contrasts (Holm over {len(corrected)}: "
            f"{', '.join(corrected) if corrected else 'none'})")
        for name in sorted(contrasts):
            result = contrasts[name]
            if "refused" in result:
                failures.append(f"{model}: {name} not run: {result['refused']}")
                say(f"    {name} {result['a']} - {result['b']}: NOT RUN, {result['refused']}")
                continue
            decision = result["decision"]
            say(f"    {name} {result['a']} - {result['b']}")
            say(f"       recall {_figure(result['recall'].estimate)} "
                f"[{_figure(result['recall'].low)}, {_figure(result['recall'].high)}]   "
                f"specificity {_figure(result['specificity'].estimate)} "
                f"[{_figure(result['specificity'].low)}, {_figure(result['specificity'].high)}]")
            say(f"       P {result['p_value']:.4g}, Holm threshold {decision.threshold:.4g}: "
                f"{'holds in the exploratory family' if decision.holds else 'does not hold'}")

        say("[3] The registered six, with the gate removed")
        record, refusal = describe.analysis_record(root, paths, model)
        if refusal:
            failures.append(f"{model}: no ungated family: {refusal}")
            say(f"    [NO UNGATED FAMILY] {refusal}")
            ungated_results = {}
        else:
            ungated_results = exploratory.ungated(record, settings)
            say(f"    {'test':<5}{'P':>12}{'Holm':>11}  ungated   registered")
            for name in sorted(ungated_results, key=lambda n: ungated_results[n]["p_value"]):
                result = ungated_results[name]
                say(f"    {name:<5}{result['p_value']:>12.4g}"
                    f"{result['ungated'].threshold:>11.4g}  "
                    f"{'HOLDS ' if result['ungated'].holds else 'no    '}   "
                    + ("tested, " if result["registered_tested"] else "not tested, ")
                    + ("holds" if result["registered_holds"] else "does not hold"))
            held = [n for n, r in ungated_results.items() if r["ungated"].holds]
            say(f"    survives without the gate: {', '.join(sorted(held)) if held else 'nothing'}")
            say("    The registered decisions are unchanged in results/analysis_"
                f"{model}.json.")

        rows += exploratory.summary_rows(model, contrasts, ungated_results)
        payload = {"model": model, "part": MAIN_PART, "input_mode": MAIN_MODE,
                   "registered": False,
                   "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                   "seed": study["seed"], "plan": spec, "scores": counted,
                   "contrasts": {name: {key: _as_json(value) for key, value in result.items()}
                                 for name, result in contrasts.items()},
                   "ungated": {name: {key: _as_json(value) for key, value in result.items()}
                               for name, result in ungated_results.items()}}
        path = root / paths["results"] / f"exploratory_{model}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1)
            handle.write("\n")
        provenance.record(path, "explore",
                          [root / paths["artifacts"] / f"scores_{model}.parquet",
                           root / paths["sample"], root / "config" / "analysis.yaml"], root)
        written.append(path.name)

    say("[4] Written")
    if rows:
        table = root / paths["tables"] / "exploratory.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(table, index=False)
        say(f"  tables/exploratory.csv: {len(rows)} row(s)")
    for name in written:
        say(f"  results/{name}")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
