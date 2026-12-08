"""python -m rewire analyse: the eight registered tests, per model (T1-T8).

READS sample/final_sample.csv, data/raw/master/master.parquet (video_id and
channel_id only), measures/cfst.csv and artifacts/scores_<model>.parquet.
WRITES results/analysis_<model>.json, tables/table2_tests.csv and
results/analysis_report.json. It sends nothing and changes no attempt log.

The statistics are not here. T1-T6 are rewire.analysis.confirmatory.paired_tests
and T7-T8 are its observational_tests; the multiplicity, the bootstrap and the
permutation are the modules those call. This stage's whole job is to put the
right frame in front of them and to refuse when it cannot:

  the videos frame  video_id, stratum, channel_id, label, for the primary tier.
                    The stratum is in the sample. The label is not: it is the
                    arm the human screening decision placed the video in, and
                    this stage checks the two agree on every row rather than
                    trusting either. The channel is not in the sample either --
                    it comes from the master file, and the bootstrap resamples
                    channels within strata, so a video without one would
                    silently leave the clustering.

  the score matrix  videos x prompts for one part and input mode, from the
                    stored scores. A video with no valid run has a missing
                    score, and the registered estimand drops it from the strata
                    it cannot inform and from any paired difference it breaks.

Everything the stage believes about the sample is checked against
config/frame.yaml rather than hard-coded: the number of strata, their names,
how many positives were sampled and how many negatives per stratum. If the
sample on disk and the registered frame disagree, the stage stops and says so.

Matrix rows: T1-T8, E01, D02.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from pathlib import Path

import pandas as pd

from rewire import config, freeze, provenance
from rewire.analysis import confirmatory
from rewire.score import scores as score_tables

PRIMARY_TIER = "primary"
POSITIVE_ARM = "positive"
POSITIVE_DECISION = "INCLUDE"
MAIN_PART = "main"
MAIN_MODE = "with_transcript"
ENGLISH_SUFFIX = ":english"
LOCAL_SUFFIX = ":local"


def registered_strata(frame_cfg: dict) -> list[str]:
    """The stratum names the registered frame implies, as the sample spells them."""
    names = []
    for row in frame_cfg["table_1b"]["rows"]:
        country, language = str(row[0]), str(row[1])
        suffix = ENGLISH_SUFFIX if language.lower() == "english" else LOCAL_SUFFIX
        names.append(f"{country.lower()}{suffix}")
    return names


def registered_counts(frame_cfg: dict, analysis_cfg: dict) -> dict:
    rows = frame_cfg["table_1b"]["rows"]
    positives = sum(int(row[4]) for row in rows)
    per_stratum = int(analysis_cfg["power"]["negatives_per_stratum"])
    return {"strata": len(rows), "positives": positives,
            "negatives": len(rows) * per_stratum,
            "videos": positives + len(rows) * per_stratum}


def videos_frame(root: Path, paths: dict, frame_cfg: dict, analysis_cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """The primary videos with their stratum, channel and label; and what was checked."""
    notes: list[str] = []
    sample = pd.read_csv(root / paths["sample"])
    for column in ("tier", "stratum", "country", "video_id", "arm", "decision"):
        if column not in sample.columns:
            raise ValueError(f"sample/final_sample.csv has no {column!r} column")

    # The label is the arm, and the arm must agree with the screening decision.
    disagree = int(((sample["arm"] == POSITIVE_ARM)
                    != (sample["decision"] == POSITIVE_DECISION)).sum())
    if disagree:
        raise ValueError(f"{disagree} row(s) where arm and decision disagree; the label is "
                         f"the human screening decision and the two must say the same thing")
    notes.append(f"arm and decision agree on all {len(sample):,} rows of the sample")

    primary = sample[sample["tier"] == PRIMARY_TIER].copy()
    wanted = registered_counts(frame_cfg, analysis_cfg)
    seen_strata = sorted(primary["stratum"].unique())
    expected_strata = sorted(registered_strata(frame_cfg))
    if seen_strata != expected_strata:
        extra = sorted(set(seen_strata) - set(expected_strata))
        absent = sorted(set(expected_strata) - set(seen_strata))
        raise ValueError(f"the primary tier's strata are not the registered frame's: "
                         f"{len(seen_strata)} on disk against {len(expected_strata)} registered"
                         + (f"; not in the frame: {extra}" if extra else "")
                         + (f"; missing: {absent}" if absent else ""))
    notes.append(f"{len(seen_strata)} strata, exactly those config/frame.yaml registers "
                 f"({sum(1 for s in seen_strata if s.endswith(ENGLISH_SUFFIX))} english, "
                 f"{sum(1 for s in seen_strata if s.endswith(LOCAL_SUFFIX))} local)")

    primary["label"] = (primary["arm"] == POSITIVE_ARM).astype(int)
    positives, negatives = int(primary["label"].sum()), int((1 - primary["label"]).sum())
    for name, seen, registered in (("videos", len(primary), wanted["videos"]),
                                   ("positives", positives, wanted["positives"]),
                                   ("negatives", negatives, wanted["negatives"])):
        if seen != registered:
            raise ValueError(f"the primary tier holds {seen:,} {name} and config/frame.yaml "
                             f"registers {registered:,}")
    notes.append(f"{len(primary):,} primary videos: {positives:,} positives and "
                 f"{negatives:,} negatives, as registered")

    # The channel is only in the master file, and the bootstrap cannot do without it.
    master = pd.read_parquet(root / paths["master"], columns=["video_id", "channel_id"])
    master = master.drop_duplicates(subset="video_id")
    merged = primary.merge(master, on="video_id", how="left", validate="one_to_one")
    unknown = int(merged["channel_id"].isna().sum())
    if unknown:
        raise ValueError(f"{unknown:,} primary video(s) have no channel_id in the master file; "
                         f"the bootstrap resamples channels within strata and cannot leave them out")
    notes.append(f"{merged['channel_id'].nunique():,} distinct channels over the primary videos")
    return merged[["video_id", "stratum", "channel_id", "label", "country"]], notes


def distances(root: Path) -> pd.Series:
    """Country to cultural distance, as T7 permutes it."""
    table = pd.read_csv(root / "measures" / "cfst.csv")
    return table.set_index("country")["cfst"]


def score_matrix(root: Path, paths: dict, model: str, part: str, mode: str) -> tuple[pd.DataFrame, dict]:
    path = root / paths["artifacts"] / f"scores_{model}.parquet"
    if not path.is_file():
        raise ValueError(f"{path.relative_to(root)} is not there; run the classify stage first")
    table = pd.read_parquet(path)
    matrix = score_tables.matrix(table, part, mode)
    counted = {"rows": int(len(table)),
               "cells": int(matrix.size),
               "videos": int(len(matrix)),
               "prompts": sorted(matrix.columns),
               "missing_scores": int(matrix.isna().to_numpy().sum())}
    return matrix, counted


def completeness(matrix: pd.DataFrame, videos: pd.DataFrame, settings: dict) -> list[str]:
    """Reasons the model's grid is not ready to be analysed."""
    problems = []
    absent = sorted(set(videos["video_id"]) - set(matrix.index))
    if absent:
        problems.append(f"{len(absent):,} primary video(s) have no row in the scores")
    wanted = {spec["a"] for spec in settings["tests"].values() if "a" in spec}
    wanted |= {spec["b"] for spec in settings["tests"].values() if "b" in spec}
    wanted |= {spec["prompt"] for spec in settings["tests"].values() if "prompt" in spec}
    missing_prompts = sorted(wanted - set(matrix.columns))
    if missing_prompts:
        problems.append(f"the tests need prompts the scores do not hold: {missing_prompts}")
    return problems


def _number(value, spec: str = "+.4f") -> str:
    """A figure the analysis could not estimate prints as "none", not a crash.

    T7's slope is NaN when the strata hold too few distinct distances, T8's
    mean gap is NaN when no country has both strata, and either P value is
    None when its test could not be run at all. Every one of those reaches
    this stage's printed lines.
    """
    if value is None:
        return "none"
    if isinstance(value, float) and math.isnan(value):
        return "none"
    return format(value, spec)


def _verdict(decision, p_value) -> str:
    """How one decision reads, including the two cases that carry no threshold.

    Holm's gatekeeping gives an untested test no threshold at all (None): the
    primary test did not hold, so the rest of its family was not performed.
    Formatting that None is what crashed this stage's first real run. A test
    that could not be estimated does carry a threshold, because the registered
    procedure keeps its place with P = 1, but calling that "not held" without
    saying why would misreport it.
    """
    if not decision.tested:
        return "not tested (the gate before it did not hold)"
    held = "held" if decision.holds else "not held"
    line = f"{held} at {decision.threshold:.4g}"
    if p_value is None:
        line += " (not estimable; it keeps its place with P = 1)"
    return line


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
        videos, notes = videos_frame(root, paths, frame_cfg, settings)
    except OSError as error:
        say(f"  STOP: {error}")
        say("RESULT: FAILED: a file the analysis needs is not there")
        print("\n".join(out))
        return 1
    except ValueError as error:
        say(f"  STOP: {error}")
        say("RESULT: FAILED: the sample and the registered frame do not agree")
        print("\n".join(out))
        return 1
    for note in notes:
        say(f"  {note}")
    distance = distances(root)
    missing_distance = sorted(set(videos["country"]) - set(distance.index))
    if missing_distance:
        failures.append("measures/cfst.csv has no distance for every country")
        say(f"  [FAIL] no cultural distance for: {missing_distance}")
    else:
        say(f"  cultural distance for all {distance.size} countries")

    wanted = [name for name in (argv[argv.index("--models") + 1].split(",")
                                if "--models" in argv else models["order"])]
    if "--describe" in argv:
        say("  --describe: the frame was built and checked; no test was run")
        say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
        print("\n".join(out))
        return 1 if failures else 0

    say(f"[2] The tests ({settings['alpha_one_sided']} one-sided, "
        f"{settings['bootstrap_replicates']:,} bootstrap replicates, "
        f"{settings['permutations']:,} permutations)")
    rows, written = [], []
    for model in wanted:
        say(f"  ---- {model}")
        try:
            matrix, counted = score_matrix(root, paths, model, MAIN_PART, MAIN_MODE)
        except (ValueError, OSError) as error:
            failures.append(f"{model}: {error}")
            say(f"    [SKIP] {error}")
            continue
        stopped = completeness(matrix, videos, settings)
        if stopped:
            failures.append(f"{model}: " + "; ".join(stopped))
            for line in stopped:
                say(f"    [SKIP] {line}")
            continue
        say(f"    {counted['videos']:,} videos x {len(counted['prompts'])} prompts "
            f"from {MAIN_PART}/{MAIN_MODE}; {counted['missing_scores']:,} score(s) missing")
        experimental = confirmatory.paired_tests(videos, matrix, settings, study["seed"])
        bounds = confirmatory.bounded_tests(videos, matrix, settings, study["seed"])
        observational = confirmatory.observational_tests(videos, matrix, distance, settings,
                                                         study["seed"])
        for row in confirmatory.summary_rows(model, experimental, observational):
            rows.append(row)
        for name in sorted(experimental):
            result = experimental[name]
            say(f"    {name} {settings['tests'][name]['name']}: "
                f"recall {_number(result['recall'].estimate)} "
                f"[{_number(result['recall'].low)}, {_number(result['recall'].high)}]  "
                f"specificity {_number(result['specificity'].estimate)}  "
                f"P {_number(result['p_value'], '.4g')}  "
                f"{_verdict(result['decision'], result['p_value'])}")
        for name in ("T7", "T8"):
            result = observational[name]
            estimate = result.get("slope", result.get("mean_gap"))
            say(f"    {name} {settings['tests'][name]['name']}: "
                f"estimate {_number(estimate)}  "
                f"P {_number(result['p_value'], '.4g')}  "
                + ("descriptive only" if result.get("descriptive_only")
                   else _verdict(result["decision"], result["p_value"])))
        observational_bounds = confirmatory.bounded_observational(
            videos, matrix, distance, settings, study["seed"])
        if bounds["n_missing"] == 0 and observational_bounds["n_missing"] == 0:
            say("    bounds: no missing score, so resolving them against and in favour of each "
                "prompt leaves every estimate and every decision exactly as above")
        else:
            say(f"    bounds: {bounds['n_missing']:,} missing cell(s) resolved against, then in "
                f"favour of, each prompt (recall difference under each)")
            for name in sorted(bounds["tests"]):
                row = bounds["tests"][name]
                verdict = ("decision unchanged" if row["same_decision"]
                           else "DECISION DEPENDS ON SUCCESSFUL OUTPUTS")
                say(f"      {name}: observed {_number(row['observed_recall'])}, "
                    f"against {_number(row['against']['recall'])}, "
                    f"in favour {_number(row['in_favour']['recall'])}  {verdict}")
            if observational_bounds["n_missing"]:
                say(f"      T7 and T8 use {observational_bounds['prompt']} alone, so an unanswered "
                    f"call is read as negative, then as positive "
                    f"({observational_bounds['n_missing']:,} of them)")
                for name in ("T7", "T8"):
                    row = observational_bounds["tests"][name]
                    verdict = ("decision unchanged" if row["same_decision"]
                               else "DECISION DEPENDS ON SUCCESSFUL OUTPUTS")
                    say(f"      {name}: observed {_number(row['observed_estimate'])}, "
                        f"as negative {_number(row['against']['estimate'])}, "
                        f"as positive {_number(row['in_favour']['estimate'])}  {verdict}")
            else:
                say("      T7 and T8 have no unanswered call in the prompt they use, so their "
                    "estimates and decisions are unchanged")
            unstable = sorted([n for n, r in bounds["tests"].items() if not r["same_decision"]]
                              + [n for n, r in observational_bounds["tests"].items()
                                 if not r["same_decision"]])
            if unstable:
                failures.append(f"{model}: {', '.join(unstable)} depend on successful outputs")

        payload = {"model": model, "part": MAIN_PART, "input_mode": MAIN_MODE,
                   "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                   "seed": study["seed"], "scores": counted, "bounds": bounds,
                   "observational_bounds": observational_bounds,
                   "videos": {"count": int(len(videos)),
                              "positives": int(videos["label"].sum()),
                              "strata": int(videos["stratum"].nunique()),
                              "channels": int(videos["channel_id"].nunique())},
                   "settings": {key: settings[key] for key in
                                ("alpha_one_sided", "interval_level", "bootstrap_replicates",
                                 "permutations", "specificity_margin",
                                 "min_nonzero_language_gap", "min_distinct_distance_values")},
                   "experimental": {name: _as_json(result) for name, result in experimental.items()},
                   "observational": {name: _as_json(result) for name, result in observational.items()}}
        path = root / paths["results"] / f"analysis_{model}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1)
            handle.write("\n")
        provenance.record(path, "analyse",
                          [root / paths["artifacts"] / f"scores_{model}.parquet",
                           root / paths["sample"], root / "measures" / "cfst.csv",
                           root / "config" / "analysis.yaml"], root)
        written.append(path.name)

    say("[3] Written")
    if rows:
        table_path = root / paths["tables"] / "table2_tests.csv"
        table_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(table_path, index=False)
        say(f"  tables/table2_tests.csv: {len(rows)} row(s) over "
            f"{len({row['model'] for row in rows})} model(s)")
    for name in written:
        say(f"  results/{name}")
    report_path = root / paths["results"] / "analysis_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump({"at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                   "models_analysed": sorted({row["model"] for row in rows}),
                   "models_wanted": wanted, "failures": failures}, handle, indent=1)
        handle.write("\n")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0


def _as_json(result: dict) -> dict:
    """A test's result as plain values, keeping every field the dataclasses carry.

    Not a chosen subset: a PairedResult also reports how many videos, channels
    and strata the comparison used and whether the bootstrap had to reduce its
    replicates, and those belong in the record as much as the estimate does.
    """
    payload = {}
    for key, value in result.items():
        payload[key] = dataclasses.asdict(value) if dataclasses.is_dataclass(value) else value
    return payload
