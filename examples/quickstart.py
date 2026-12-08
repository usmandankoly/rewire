"""The REWIRE audit on a table of videos: python -B examples/quickstart.py

For every video it builds the study's eight prompts with the study's own
builder (rewire.design.prompts.build_all), among them the culture-conditioned
prompt (full_rewire), its two length-matched controls (generic_guidance,
neutral_filler) and the wrong-country swap (wrong_country). It then reads one
model output per video and prompt with the study's parser, scores them with the
study's scorer, and reports recall and specificity by stratum together with
the study's paired tests T1-T6 (rewire.analysis.confirmatory.paired_tests).

Model outputs come from one of two places:
  --outputs FILE   your model's raw replies, a CSV with video_id, prompt, output
  (default)        the study's MOCK model (rewire.run.mock), with the planted
                   rates of config/smoke.yaml. It makes no network call; its
                   numbers demonstrate the audit and mean nothing about any model.
--write-prompts FILE writes every prompt to a CSV, for sending to your model.

Bootstrap sizes are reduced to config/smoke.yaml's for speed; pass
--full-bootstrap for the study's 10,000 replicates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from rewire import config
from rewire.analysis import confirmatory
from rewire.design import blocks, cues as cue_files, lists, prompts
from rewire.run import parse as parse_module
from rewire.run.mock import MockModel
from rewire.run.runner import MISSING, VALID
from rewire.score import scores

ROOT = config.REPO_ROOT
HERE = Path(__file__).resolve().parent
VIDEO_COLUMNS = {"video_id": "text", "country": "text", "stratum": "text", "label": "0 or 1",
                 "channel_id": "text", "input_text": "text"}
ASSIGNMENT_COLUMNS = ["video_id", "stratum", "label", "wording", "alt_country"]
OUTPUT_COLUMNS = ["video_id", "prompt", "output"]
AUDITED = ["full_rewire", "generic_guidance", "neutral_filler", "wrong_country"]


class InputError(Exception):
    pass


def read_table(path: Path, required: list[str], what: str) -> pd.DataFrame:
    if not path.is_file():
        raise InputError(f"{what}: no file at {path}")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise InputError(f"{what} ({path.name}) lacks column(s) {', '.join(missing)}; "
                         f"required: {', '.join(required)}")
    empty = [c for c in required if (table[c].str.strip() == "").any()]
    if empty:
        raise InputError(f"{what} ({path.name}) has empty values in column(s) {', '.join(empty)}")
    if table["video_id"].duplicated().any() and what != "model outputs":
        raise InputError(f"{what} ({path.name}) repeats a video_id, e.g. "
                         f"{table.loc[table['video_id'].duplicated(), 'video_id'].iloc[0]!r}")
    return table


def read_videos(path: Path) -> pd.DataFrame:
    videos = read_table(path, list(VIDEO_COLUMNS), "videos")
    bad = videos.loc[~videos["label"].isin(["0", "1"]), "label"]
    if len(bad):
        raise InputError(f"videos ({path.name}): column label must be 0 or 1, found {bad.iloc[0]!r} "
                         f"in row {bad.index[0] + 2}")
    videos["label"] = videos["label"].astype(int)
    videos["country"] = videos["country"].str.lower()
    clash = videos.groupby("stratum")["country"].nunique()
    if (clash > 1).any():
        raise InputError(f"videos ({path.name}): stratum {clash[clash > 1].index[0]!r} spans several countries")
    return videos


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--videos", type=Path, default=HERE / "videos.csv")
    ap.add_argument("--assignments", type=Path, default=HERE / "assignments_example.csv")
    ap.add_argument("--cues", type=Path, default=HERE / "cues")
    ap.add_argument("--outputs", type=Path, help="CSV of your model's replies: video_id, prompt, output")
    ap.add_argument("--write-prompts", type=Path, help="write every prompt to this CSV and stop")
    ap.add_argument("--out", type=Path, default=HERE / "output")
    ap.add_argument("--full-bootstrap", action="store_true")
    args = ap.parse_args(argv)

    study, smoke = config.load("study"), config.load("smoke")
    analysis, seed = config.load("analysis"), config.load("study")["seed"]
    templates = prompts.load_templates(ROOT / "prompts" / "templates.yaml")
    labels = (templates["labels"]["positive"], templates["labels"]["negative"])

    videos = read_videos(args.videos)
    assigned = read_table(args.assignments, ASSIGNMENT_COLUMNS, "assignments")
    unassigned = sorted(set(videos["video_id"]) - set(assigned["video_id"]))
    if unassigned:
        raise InputError(f"assignments ({args.assignments.name}) has no row for video {unassigned[0]!r}")
    videos = videos.merge(assigned[["video_id", "wording", "alt_country"]], on="video_id")
    videos["alt_country"] = videos["alt_country"].str.lower()
    countries = sorted(set(videos["country"]) | set(videos["alt_country"]))
    cue_items = cue_files.load_folder(args.cues, countries)

    # The study's display names are the country names; here the file keys, title-cased.
    display = {c: c.title() for c in countries}
    cues_by_name = {display[c]: items for c, items in cue_items.items()}

    # Length matching (Supplementary Methods 5): first k list items whose block is
    # closest in o200k tokens to the country's cue block, within the study tolerance.
    import tiktoken
    encoding = tiktoken.get_encoding(study["transcript_token_limit_encoding"])
    guidance = lists.load_items(ROOT / "lists" / "generic_guidance.txt")
    filler = lists.load_items(ROOT / "lists" / "neutral_filler.txt")
    k = {row["country"]: row for row in blocks.match_all(encoding, templates, cue_items, guidance, filler,
                                                         study["length_match_tolerance"], display)}

    def eight(row) -> dict[str, str]:
        video = prompts.VideoForPrompt(row.video_id, display[row.country], display[row.alt_country],
                                       row.wording, row.input_text)
        return prompts.build_all(video, templates, cues_by_name, guidance[:k[row.country]["guidance_k"]],
                                 filler[:k[row.country]["filler_k"]])

    built = {row.video_id: eight(row) for row in videos.itertuples()}
    if args.write_prompts:
        args.write_prompts.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"video_id": v, "prompt": p, "text": t} for v, ps in built.items() for p, t in ps.items()]
                     ).to_csv(args.write_prompts, index=False)
        print(f"wrote {sum(map(len, built.values()))} prompts to {args.write_prompts}")
        return 0

    # One reply per video and prompt: yours, or the mock model's.
    attempts: dict[str, list[dict]] = {}
    if args.outputs:
        replies = read_table(args.outputs, OUTPUT_COLUMNS, "model outputs")
        unknown = sorted(set(replies["prompt"]) - set(prompts.PROMPT_NAMES))
        if unknown:
            raise InputError(f"model outputs: unknown prompt name {unknown[0]!r}; "
                             f"names: {', '.join(prompts.PROMPT_NAMES)}")
        reply = {(r.video_id, r.prompt): r.output for r in replies.itertuples()}
        absent = len(built) * len(prompts.PROMPT_NAMES) - len(set(reply) & {(v, p) for v in built for p in prompts.PROMPT_NAMES})
        if absent:
            print(f"warning: {absent} video-prompt pairs have no row in {args.outputs.name}; they count as missing",
                  file=sys.stderr)
        source = f"your outputs ({args.outputs.name})"
    else:
        mock = MockModel("quickstart", smoke["mock"], dict(zip(videos["video_id"], videos["label"])), seed)
        source = "the MOCK model (planted rates; demonstration only)"
    for video_id in built:
        for prompt in prompts.PROMPT_NAMES:
            records = []
            for attempt in range(1 if args.outputs else smoke["attempts_cap"]):
                text = reply.get((video_id, prompt), "") if args.outputs else mock.answer(video_id, prompt, 0, attempt, labels)
                parsed = parse_module.parse(text, labels)
                records.append({"part": "main", "video_id": video_id, "prompt": prompt, "run": 0,
                                "input_mode": "with_transcript", "status": VALID if parsed.failure is None else MISSING,
                                "label": parsed.label, "justification": parsed.justification, "returned_model": None})
                if parsed.failure is None:
                    break
            attempts[f"{video_id}|{prompt}"] = records
    matrix = scores.matrix(scores.from_attempts(attempts, labels[0]), "main", "with_transcript")

    # Recall and specificity by stratum.
    frame = videos.set_index("video_id").join(matrix)
    rows = []
    for stratum, group in frame.groupby("stratum"):
        pos, neg = group[group["label"] == 1], group[group["label"] == 0]
        row = {"stratum": stratum, "positives": len(pos), "negatives": len(neg)}
        for prompt in AUDITED:
            row[f"recall_{prompt}"] = round(float(pos[prompt].mean()), 3)
            row[f"specificity_{prompt}"] = round(float(1 - neg[prompt].mean()), 3)
        rows.append(row)
    by_stratum = pd.DataFrame(rows)

    settings = analysis if args.full_bootstrap else {**analysis, "bootstrap_replicates": smoke["bootstrap_replicates"],
                                                     "bootstrap_chunk": smoke["bootstrap_chunk"]}
    tests = confirmatory.paired_tests(videos[["video_id", "stratum", "channel_id", "label", "country"]],
                                      matrix, settings, seed)
    summary = pd.DataFrame(confirmatory.summary_rows("quickstart", tests, {}))
    summary.insert(2, "comparison", [f"{analysis['tests'][t]['a']} vs {analysis['tests'][t]['b']}" for t in summary["test"]])

    args.out.mkdir(parents=True, exist_ok=True)
    by_stratum.to_csv(args.out / "audit_by_stratum.csv", index=False)
    summary.to_csv(args.out / "audit_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"REWIRE audit: {len(videos)} videos, {videos['stratum'].nunique()} strata, outputs from {source}")
    print(f"missing scores: {int(matrix[list(prompts.PROMPT_NAMES)].isna().sum().sum())} of {matrix.size}\n")
    show = by_stratum[["stratum", "positives", "negatives"] + [f"{m}_{p}" for p in AUDITED for m in ("recall", "specificity")]]
    show.columns = ["stratum", "pos", "neg"] + [f"{'rec' if m == 'recall' else 'spec'}:{p}" for p in AUDITED for m in ("recall", "specificity")]
    print("Recall and specificity by stratum")
    print(show.to_string(index=False))
    print("\nPaired tests (equal-stratum differences, a minus b; T2-T6 are tested only if T1 holds)")
    print(summary[["test", "comparison", "recall_difference", "specificity_difference", "p_value", "tested", "holds"]]
          .round(4).to_string(index=False))
    print(f"\nwrote {args.out / 'audit_by_stratum.csv'} and {args.out / 'audit_tests.csv'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except InputError as error:
        print(f"input error: {error}", file=sys.stderr)
        sys.exit(2)
    except ValueError as error:          # raised by the study's own checks (cue files, assignments, prompts)
        print(f"input error: {error}", file=sys.stderr)
        sys.exit(2)
