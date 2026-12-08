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
