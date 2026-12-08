"""python -m rewire manipulation: did the models read the country named?

READS artifacts/calls_<model>.jsonl, artifacts/inputs.parquet (country only),
artifacts/assignments.csv (alt_country only), config/*.yaml.
WRITES results/manipulation_<model>.json and tables/manipulation.csv. It sends
nothing, appends nothing to any attempt log, and changes no classification.

Supplementary Methods 4 requires accuracy to be reported per prompt and model,
and that the check "excludes nothing from any analysis". Nothing here feeds a
test, a score or a decision.

An answer recorded before module 43 carries no country at all, because the
manipulation calls were built with the main prompt and the question was never
asked. Those are reported as `absent`, which is what they are: not a model
that failed to answer, but a question that was never put. They become real
answers only once the calls are reopened and re-sent.

Matrix rows: none.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.analysis import manipulation
from rewire.run import grid, runner


def judgements(root: Path, paths: dict, model: str, settings: dict, aliases: dict,
               display: dict) -> tuple[list[dict], dict]:
    """One row per manipulation call in its current episode."""
    log = root / paths["artifacts"] / f"calls_{model}.jsonl"
    if not log.is_file():
        raise FileNotFoundError(f"{log.name} is not there, so {model} has no attempts to read")
    inputs = pd.read_parquet(root / paths["artifacts"] / "inputs.parquet",
                             columns=["video_id", "country"]).set_index("video_id")["country"]
    alts = pd.read_csv(root / paths["artifacts"] / "assignments.csv",
                       index_col="video_id")["alt_country"]
    attempts = runner.load_log(log)
    rows, unsettled = [], 0
    for key, records in attempts.items():
        if not key.startswith(grid.MANIPULATION + "|"):
            continue
        current = runner.episode(records)
        valid = [r for r in current if r["status"] == runner.VALID]
        if not valid:
            unsettled += 1
            continue
        record = valid[-1]
        video_id, prompt = record["video_id"], record["prompt"]
        country = display[str(inputs.loc[video_id]).lower()]
        alt = display[str(alts.loc[video_id]).lower()]
        expected = manipulation.expected_country(prompt, country, alt, settings)
        verdict = manipulation.judge(record.get("country_named"), expected, aliases)
        rows.append({"model": model, "video_id": video_id, "prompt": prompt,
                     "country": country, "alt_country": alt,
                     "expected": expected, "answer": record.get("country_named"),
                     "named": ";".join(verdict.named), "outcome": verdict.outcome})
    return rows, {"calls_with_no_valid_attempt": unsettled}


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    models_cfg = config.load("models", root / "config")
    settings = config.load("analysis", root / "config")
    aliases = config.load("country_aliases", root / "config")
    frame_cfg = config.load("frame", root / "config")
    display = {row[0].lower(): row[0] for row in frame_cfg["table_1b"]["rows"]}
    out, failures = [], []
    say = out.append

    wanted = (argv[argv.index("--models") + 1].split(",")
              if "--models" in argv else models_cfg["order"])
    say("[0] The registered question")
    from rewire.design import prompts
    say(f"    {prompts.MANIPULATION_QUESTION}")
    say(f"    answered under the JSON key {prompts.MANIPULATION_KEY!r}; "
        f"{len(aliases['countries'])} countries with aliases, "
        f"{len(aliases['no_country'])} no-country answers")
    say("[1] Accuracy per prompt and model")
    header = ("    " + "model".ljust(22) + "prompt".ljust(20) + "names".ljust(12)
              + "n".rjust(5) + "correct".rjust(9) + "wrong".rjust(7)
              + "said_none".rjust(11) + "unmatched".rjust(11)
              + "absent".rjust(8) + "accuracy".rjust(10))
    say(header)
    table, calls, written = [], [], []
    for model in wanted:
        try:
            rows, notes = judgements(root, paths, model, settings, aliases, display)
        except (FileNotFoundError, KeyError, ValueError) as error:
            failures.append(f"{model}: {error}")
            say(f"    [SKIP] {model}: {error}")
            continue
        if not rows:
            say(f"    {model}: no settled manipulation call")
            continue
        frame = pd.DataFrame(rows)
        calls.extend(rows)
        framing = settings["manipulation"]["framing"]
        for prompt in sorted(frame["prompt"].unique()):
            part = frame[frame["prompt"] == prompt]
            verdicts = [manipulation.Judgement(o, e, ()) for o, e
                        in zip(part["outcome"], part["expected"])]
            counts = manipulation.accuracy(verdicts)
            # The country expected differs from video to video, so the column names
            # the registered rule -- none, the video's own country, or the
            # alternative -- rather than one video's country, which would read as
            # though every call in the row expected the same answer.
            names = framing.get(prompt, "?")
            say("    " + model.ljust(22) + prompt.ljust(20) + names.ljust(12)
                + str(counts["n"]).rjust(5) + str(counts["correct"]).rjust(9)
                + str(counts["wrong"]).rjust(7) + str(counts["said_none"]).rjust(11)
                + str(counts["unmatched"]).rjust(11)
                + str(counts["absent"]).rjust(8)
                + (f"{counts['accuracy']:.3f}".rjust(10)))
            table.append({"model": model, "prompt": prompt, "names": names,
                          "distinct_countries_expected": int(part["expected"].nunique()),
                          **counts})
        absent = int((frame["outcome"] == manipulation.ABSENT).sum())
        if absent == len(frame):
            say(f"    {model}: every one of the {absent} settled manipulation calls carries no "
                f"answer. The question was never asked: these calls were sent with the main "
                f"prompt. Reopen them and re-send to obtain the check.")
        elif absent:
            say(f"    {model}: {absent} of {len(frame)} carry no answer and are counted absent")
        said_none = int((frame["outcome"] == manipulation.SAID_NONE).sum())
        if said_none:
            worst = (frame[frame["outcome"] == manipulation.SAID_NONE]["prompt"]
                     .value_counts())
            say(f"    {model}: {said_none} of {len(frame)} answered that no country was named "
                f"while one was. That is a definite answer and a definite failure to read the "
                f"framing, counted incorrect and kept apart from 'unmatched', which is the "
                f"ambiguous case. Most under: "
                + ", ".join(f"{p} {n}" for p, n in worst.head(3).items()))
        if notes["calls_with_no_valid_attempt"]:
            say(f"    {model}: {notes['calls_with_no_valid_attempt']} manipulation call(s) have "
                f"no valid attempt in their current episode and are not judged")
        path = root / paths["results"] / f"manipulation_{model}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model": model, "question": prompts.MANIPULATION_QUESTION,
                       "key": prompts.MANIPULATION_KEY,
                       "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                       "per_prompt": [row for row in table if row["model"] == model],
                       "notes": notes}, handle, indent=1)
            handle.write("\n")
        provenance.record(path, "manipulation",
                          [root / paths["artifacts"] / f"calls_{model}.jsonl",
                           root / "config" / "country_aliases.yaml",
                           root / "config" / "analysis.yaml"], root)
        written.append(path.name)

    say("[2] Written")
    if table:
        out_path = root / paths["tables"] / "manipulation.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(table).to_csv(out_path, index=False)
        say(f"  tables/manipulation.csv: {len(table)} row(s)")
        # One row per call, so a wrong answer can be read without opening the
        # attempt log. It carries the model's own answer and no video text.
        calls_path = root / paths["tables"] / "manipulation_calls.csv"
        pd.DataFrame(calls).to_csv(calls_path, index=False)
        say(f"  tables/manipulation_calls.csv: {len(calls)} row(s)")
    for name in written:
        say(f"  results/{name}")
    say("  This check excludes nothing from any analysis and feeds no test.")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
