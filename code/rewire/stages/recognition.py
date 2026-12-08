"""python -m rewire recognition: the registered interval on d' and c.

READS artifacts/scores_<model>.parquet (through the analysis stage's own
score_matrix, so the scores are the ones the tests were computed from), the
sample, results/analysis_<model>.json (for the recall difference only), and
config/*.yaml.
WRITES results/recognition_<model>.json and tables/recognition.csv. It sends
nothing and changes no classification.

WHY THIS IS A STAGE OF ITS OWN

  The registered rule qualifies how a recall gain is described. It decides no
  test and enters no Holm family, so it must not be able to move an estimate or
  a decision in the analyse stage. Keeping it in its own stage means the files
  the confirmatory analysis writes are not touched by it at all.

  The recall difference is READ from results/analysis_<model>.json rather than
  recomputed, so the rule is applied to the registered number and not to a
  second version of it. A model with no analysis on disk is reported with the
  differences and no verdict, because the rule's condition -- a gain -- cannot
  be established without it.

Matrix rows: E03, D01.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.analysis import discrimination
from rewire.stages import analyse


def recall_differences(root: Path, paths: dict, model: str) -> tuple[dict, str]:
    """Each contrast's recall difference, from the results already on disk.

    T1-T8 come from the analysis stage and X1-X3 from the explore stage. Both
    are READ rather than recomputed, so the rule is applied to the numbers the
    study reports and not to a second version of them. A file that is not there
    leaves those contrasts without a difference, and the rule then reports that
    it cannot be applied rather than assuming there was no gain.
    """
    out, notes = {}, []
    tests_path = root / paths["results"] / f"analysis_{model}.json"
    if tests_path.is_file():
        with open(tests_path, encoding="utf-8") as handle:
            body = json.load(handle)
        for family in ("experimental", "observational"):
            for key, entry in (body.get(family) or {}).items():
                recall = entry.get("recall") or {}
                if "estimate" in recall:
                    out[key] = recall["estimate"]
    else:
        notes.append(f"results/{tests_path.name} is not there, so no gain can be established "
                     f"for the registered steps")
    explore_path = root / paths["results"] / f"exploratory_{model}.json"
    if explore_path.is_file():
        with open(explore_path, encoding="utf-8") as handle:
            body = json.load(handle)
        for key, entry in (body.get("contrasts") or {}).items():
            recall = entry.get("recall") or {}
            if "estimate" in recall:
                out[key] = recall["estimate"]
    else:
        notes.append(f"results/{explore_path.name} is not there, so the exploratory contrasts "
                     f"have no gain to qualify")
    return out, "; ".join(notes)


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    models_cfg = config.load("models", root / "config")
    settings = config.load("analysis", root / "config")
    study = config.load("study", root / "config")
    seed = study["seed"]
    out, failures = [], []
    say = out.append

    wanted = (argv[argv.index("--models") + 1].split(",")
              if "--models" in argv else models_cfg["order"])
    block = settings["recognition"]
    say("[0] The registered rule")
    say("    \"a gain in the definition step, the framing step or the cue-file test counts as")
    say("     better recognition only if d' rises (95% interval excluding zero); if only c")
    say("     moves, it is reported as a shift towards positive calls\"")
    say(f"    registered: {', '.join(block['registered_steps'])}"
        f"  |  extension (not registered, {block['extension_specified_on']}): "
        f"{', '.join(list(block.get('extension_steps', [])) + list(block.get('extension_contrasts', [])))}")
    say("    The difference is paired: both arms are read off the same resampled channels in")
    say("    every replicate, so the interval is on the difference and not on either arm.")

    frame_cfg = config.load("frame", root / "config")
    videos, _ = analyse.videos_frame(root, paths, frame_cfg, settings)
    say("[1] Paired differences in d' and c")
    header = ("    " + "model".ljust(22) + "test".ljust(6) + "reg".ljust(5)
              + "d'(a)".rjust(8) + "d'(b)".rjust(8) + "delta d'".rjust(10)
              + "95% interval".rjust(22) + "  " + "delta c".rjust(9)
              + "95% interval".rjust(22))
    say(header)
    table, written = [], []
    for model in wanted:
        try:
            matrix, counted = analyse.score_matrix(root, paths, model,
                                                   analyse.MAIN_PART, analyse.MAIN_MODE)
            differences, note = recall_differences(root, paths, model)
            rows = discrimination.rows(videos, matrix, settings, seed, differences)
        except (FileNotFoundError, KeyError, ValueError) as error:
            failures.append(f"{model}: {error}")
            say(f"    [SKIP] {model}: {error}")
            continue
        if note:
            say(f"    {model}: {note}")
        for row in rows:
            say("    " + model.ljust(22) + row["key"].ljust(6)
                + ("yes" if row["registered"] else "no").ljust(5)
                + f"{row['d_prime_a']:+.4f}".rjust(8)
                + f"{row['d_prime_b']:+.4f}".rjust(8)
                + f"{row['delta_d_prime']:+.4f}".rjust(10)
                + f"[{row['d_prime_low']:+.4f}, {row['d_prime_high']:+.4f}]".rjust(22)
                + "  " + f"{row['delta_criterion']:+.4f}".rjust(9)
                + f"[{row['criterion_low']:+.4f}, {row['criterion_high']:+.4f}]".rjust(22))
            table.append({"model": model, **row})
        say(f"    {model}: the registered rule, step by step")
        for row in rows:
            if row["registered"]:
                difference = row["recall_difference"]
                shown = "unavailable" if difference is None else f"{difference:+.4f}"
                say(f"      {row['key']} {row['name']}: recall difference {shown} -> "
                    f"{row['recognition']}")
        unusable = sum(row["unusable_replicates"] for row in rows)
        if unusable:
            say(f"    {model}: {unusable} replicate(s) across all contrasts could not be formed "
                f"and are left out of their interval")
        if counted.get("missing_scores"):
            say(f"    {model}: {counted['missing_scores']} score(s) missing from the matrix; a "
                f"missing score is missing and is never read as a negative call")
        path = root / paths["results"] / f"recognition_{model}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model": model,
                       "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                       "rule": ("a gain counts as better recognition only if d' rises, with a "
                                "95% interval excluding zero; if only c moves, it is reported "
                                "as a shift towards positive calls"),
                       "registered_steps": list(block["registered_steps"]),
                       "extension_specified_on": block["extension_specified_on"],
                       "contrasts": rows}, handle, indent=1)
            handle.write("\n")
        provenance.record(path, "recognition",
                          [root / paths["artifacts"] / f"scores_{model}.parquet",
                           root / paths["sample"],
                           root / "config" / "analysis.yaml"], root)
        written.append(path.name)

    say("[2] Written")
    if table:
        out_path = root / paths["tables"] / "recognition.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(table).to_csv(out_path, index=False)
        say(f"  tables/recognition.csv: {len(table)} row(s)")
    for name in written:
        say(f"  results/{name}")
    say("  This stage decides no test, enters no Holm family and carries no P value: the")
    say("  registered rule asks for an interval, and an interval is what it reports.")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
