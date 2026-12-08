"""python -m rewire describe: what each prompt does on its own, per model.

READS sample/final_sample.csv, data/raw/master/master.parquet (video_id and
channel_id only), artifacts/scores_<model>.parquet, config/*.yaml and, for the
trade-off only, results/analysis_<model>.json written by the analyse stage.
WRITES results/descriptives_<model>.json, tables/levels.csv and
tables/tradeoff.csv. It sends nothing and changes no attempt log.

Why this stage exists: every registered test is a difference, and a difference
does not say where either prompt sits. A recall difference of -0.50 between
the definition prompt and the plain prompt reads one way if the plain prompt
is at 0.98 recall and another if it is at 0.55, and the Methods Measures
paragraph asks for the levels, the frame-weighted positive-call rate, the
reference classifiers, and d' and c for every prompt.

The statistics are not here; they are rewire.analysis.descriptives. This
stage's job is to put the same frame in front of them that the analyse stage
uses -- it calls that stage's own frame builder rather than keeping a second
copy of it -- and to refuse when it cannot.

The trade-off is arithmetic on the differences the analyse stage estimated,
read from its record rather than recomputed, so that a trade-off can never
disagree with the test printed beside it. The record's provenance names the
scores file it was computed from: if that is not the scores file on disk now,
the trade-off is refused and the levels are still reported.

Nothing here is a test. No P value, no threshold and no decision is produced.

Matrix rows: D01, and the Measures paragraph of the Methods.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from pathlib import Path

import pandas as pd

from rewire import config, freeze, provenance
from rewire.analysis import descriptives
from rewire.stages import analyse

MAIN_PART = analyse.MAIN_PART
MAIN_MODE = analyse.MAIN_MODE


def analysis_record(root: Path, paths: dict, model: str) -> tuple[dict | None, str | None]:
    """The analyse stage's record for this model, if it matches the scores now.

    Returns the record and None, or None and the reason it cannot be used.
    """
    path = root / paths["results"] / f"analysis_{model}.json"
    if not path.is_file():
        return None, (f"results/analysis_{model}.json is not there, so there are no estimated "
                      f"differences to form a trade-off from; run the analyse stage")
    scores = root / paths["artifacts"] / f"scores_{model}.parquet"
    sidecar = path.with_name(path.name + ".provenance.json")
    if not sidecar.is_file():
        return None, f"{sidecar.name} is not there, so the record cannot be matched to the scores"
    recorded = json.loads(sidecar.read_text(encoding="utf-8"))
    wanted = [entry for entry in recorded.get("inputs", [])
              if Path(entry["path"]).name == scores.name]
    if not wanted:
        return None, f"{sidecar.name} does not name {scores.name} among its inputs"
    now = provenance.sha256_of(scores)
    if wanted[0]["sha256"] != now:
        return None, (f"results/analysis_{model}.json was computed from a different "
                      f"{scores.name} than the one on disk now; run the analyse stage again "
                      f"before the trade-off is reported")
    return json.loads(path.read_text(encoding="utf-8")), None


def _figure(value, spec: str = ".4f") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "none"
    return format(value, spec)


def _level_line(name: str, row: dict) -> str:
    recall, specificity = row["recall"], row["specificity"]
    return (f"    {name:<20}"
            f"{_figure(recall.estimate):>8} [{_figure(recall.low):>7},{_figure(recall.high):>8}]  "
            f"{_figure(specificity.estimate):>8} [{_figure(specificity.low):>7},"
            f"{_figure(specificity.high):>8}]  "
            f"{_figure(row['positive_call_rate']):>8}  "
            f"{_figure(row['d_prime'], '+.3f'):>7}  {_figure(row['criterion'], '+.3f'):>7}")


def _reference_line(name: str, row: dict) -> str:
    return (f"    {name:<20}{_figure(row['recall']):>8} {'':>18}  "
            f"{_figure(row['specificity']):>8} {'':>18}  "
            f"{_figure(row['positive_call_rate']):>8}  "
            f"{_figure(row['d_prime'], '+.3f'):>7}  {_figure(row['criterion'], '+.3f'):>7}")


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

    say("[0] The freeze")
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
        say("RESULT: FAILED: the frame the descriptives need could not be built")
        print("\n".join(out))
        return 1
    for note in notes:
        say(f"  {note}")

    wanted = (argv[argv.index("--models") + 1].split(",")
              if "--models" in argv else models["order"])
    say(f"[2] Levels per prompt ({MAIN_PART}/{MAIN_MODE}, equal-stratum weighted, "
        f"{settings['bootstrap_replicates']:,} bootstrap replicates)")
    header = ("    " + "prompt".ljust(20) + "recall".rjust(8) + " " + "[interval]".rjust(18)
              + "  " + "specif.".rjust(8) + " " + "[interval]".rjust(18)
              + "  " + "call rate".rjust(8) + "  " + "d'".rjust(7) + "  " + "c".rjust(7))
    say(header)
    level_rows, tradeoff_rows, written = [], [], []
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
        levels = descriptives.prompt_levels(videos, matrix, frame_cfg, settings, study["seed"])
        references = descriptives.reference_rows(videos, frame_cfg, settings, study["seed"])
        for name in sorted(levels):
            say(_level_line(name, levels[name]))
            level_rows.append({
                "model": model, "prompt": name,
                "recall": levels[name]["recall"].estimate,
                "recall_low": levels[name]["recall"].low,
                "recall_high": levels[name]["recall"].high,
                "specificity": levels[name]["specificity"].estimate,
                "specificity_low": levels[name]["specificity"].low,
                "specificity_high": levels[name]["specificity"].high,
                "positive_call_rate": levels[name]["positive_call_rate"],
                "d_prime": levels[name]["d_prime"], "criterion": levels[name]["criterion"],
                "no_valid_run_positives": levels[name]["no_valid_run_positives"],
                "no_valid_run_negatives": levels[name]["no_valid_run_negatives"],
            })
        for name in ("always_positive", "always_negative", "random_half"):
            say(_reference_line(f"[{name}]", references[name]))
            level_rows.append({"model": model, "prompt": f"[{name}]",
                               "recall": references[name]["recall"],
                               "specificity": references[name]["specificity"],
                               "positive_call_rate": references[name]["positive_call_rate"],
                               "d_prime": references[name]["d_prime"],
                               "criterion": references[name]["criterion"]})
        unanswered = sum(row["no_valid_run_positives"] + row["no_valid_run_negatives"]
                         for row in levels.values())
        say(f"    {counted['missing_scores']:,} missing score(s) in the matrix; "
            f"{unanswered:,} video-prompt cell(s) with no valid run")

        record, refusal = analysis_record(root, paths, model)
        if refusal:
            failures.append(f"{model}: no trade-off: {refusal}")
            say(f"    [NO TRADE-OFF] {refusal}")
            model_tradeoff = []
        else:
            model_tradeoff = descriptives.trade_off(record, settings)
            for row in model_tradeoff:
                row["model"] = model
            tradeoff_rows.extend(model_tradeoff)

        payload = {"model": model, "part": MAIN_PART, "input_mode": MAIN_MODE,
                   "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                   "seed": study["seed"], "scores": counted,
                   "rates_weighted": "equal_stratum",
                   "levels": {name: {key: _as_json(value) for key, value in row.items()}
                              for name, row in levels.items()},
                   "references": references,
                   "trade_off": model_tradeoff}
        path = root / paths["results"] / f"descriptives_{model}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1)
            handle.write("\n")
        provenance.record(path, "describe",
                          [root / paths["artifacts"] / f"scores_{model}.parquet",
                           root / paths["sample"], root / "config" / "analysis.yaml",
                           root / "config" / "frame.yaml"], root)
        written.append(path.name)

    if tradeoff_rows:
        say(f"[3] Per {settings['tradeoff_per']:,} screened videos, at prevalences "
            + ", ".join(f"{p:.3g}" for p in settings["tradeoff_prevalences"]))
        say("    (true positives gained / false positives added; a negative number of false "
            "positives is false positives avoided)")
        for model in sorted({row["model"] for row in tradeoff_rows}):
            for test in sorted({row["test"] for row in tradeoff_rows if row["model"] == model}):
                rows = [row for row in tradeoff_rows
                        if row["model"] == model and row["test"] == test]
                figures = "  ".join(f"{row['true_positives_gained']:+.1f}/"
                                    f"{row['false_positives_added']:+.1f}" for row in rows)
                status = "" if rows[0]["tested"] else "   (not tested)"
                say(f"    {model} {test}: {figures}{status}")

    say("[4] Written")
    if level_rows:
        table = root / paths["tables"] / "levels.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(level_rows).to_csv(table, index=False)
        say(f"  tables/levels.csv: {len(level_rows)} row(s)")
    if tradeoff_rows:
        table = root / paths["tables"] / "tradeoff.csv"
        table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(tradeoff_rows).to_csv(table, index=False)
        say(f"  tables/tradeoff.csv: {len(tradeoff_rows)} row(s)")
    for name in written:
        say(f"  results/{name}")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
