"""python -m rewire budget: exact token counts, cost and duration of the grid
before any call (step 5 of the execution order; gaps G8, G10, G16).

READS the stored inputs, the assignments, the reviewed cue files, the lists
and blocks, and config/prices.yaml and config/models.yaml. WRITES
tables/budget.csv and results/budget_report.json with provenance. No call is
made and no key is read.

Every prompt of every primary and secondary video is built in both input
modes and counted in o200k tokens (exact for GPT-4o-mini; an approximation
for the other models until the preflight measures their own tokenizers, after
which this stage applies the measured ratios). Output tokens are a planning
assumption (prices.yaml) with an upper bound at the cap. The context-limit
check of A05 runs here: the longest request plus the output cap against each
model's limit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.data import load
from rewire.design import prompts
from rewire.run import build
from rewire.run.grid import TRANSCRIPT_REMOVED_PROMPTS, expected_counts


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    models = config.load("models", root / "config")
    prices = config.load("prices", root / "config")
    run_cfg = config.load("run", root / "config")
    master = load.load_master(root, paths)
    sample = load.load_sample(root, paths)
    load.require(master, sample, load.expected_from_config(study))

    import tiktoken
    encoding = tiktoken.get_encoding(study["transcript_token_limit_encoding"])
    names = {row[0].lower(): row[0] for row in config.load("frame", root / "config")["table_1b"]["rows"]}
    templates = prompts.load_templates(root / "prompts" / "templates.yaml")
    source = build.PromptSource(root, paths, templates, names)

    out, failures = [], []
    say = out.append
    say("[1] Token counts of every prompt (o200k), from the stored inputs")
    primary = sample[sample["tier"] == "primary"]["video_id"].tolist()
    secondary = sample[sample["tier"] == "secondary"]["video_id"].tolist()
    runs = study["runs_per_cell"]
    counts = {}       # (video, prompt, mode) -> tokens
    longest = (0, None)
    for mode, videos in (("with_transcript", primary), ("without_transcript", primary + secondary)):
        texts, keys = [], []
        for video_id in videos:
            for prompt, text in source.build(video_id, mode).items():
                texts.append(text)
                keys.append((video_id, prompt, mode))
            if len(texts) >= 4000:
                for key, tokens in zip(keys, encoding.encode_ordinary_batch(texts)):
                    counts[key] = len(tokens)
                texts, keys = [], []
        for key, tokens in zip(keys, encoding.encode_ordinary_batch(texts)):
            counts[key] = len(tokens)
    for key, n in counts.items():
        if n > longest[0]:
            longest = (n, key)
    say(f"  prompts counted: {len(counts):,}; longest {longest[0]:,} tokens ({longest[1][1]}, {longest[1][2]})")

    main_tokens = sum(counts[(v, p, "with_transcript")] for v in primary for p in prompts.PROMPT_NAMES) * runs
    removed_tokens = sum(counts[(v, p, "without_transcript")] for v in primary for p in TRANSCRIPT_REMOVED_PROMPTS) * runs
    secondary_tokens = sum(counts[(v, p, "without_transcript")] for v in secondary for p in prompts.PROMPT_NAMES) * runs
    manipulation_n = run_cfg["manipulation_videos"]
    mean_with = main_tokens / (len(primary) * len(prompts.PROMPT_NAMES) * runs)
    manipulation_tokens = manipulation_n * len(prompts.PROMPT_NAMES) * mean_with
    preflight_tokens = run_cfg["preflight_calls"] * mean_with
    calls = expected_counts(len(primary), len(secondary), manipulation_n, run_cfg["preflight_calls"], runs)
    total_calls = sum(calls.values())
    input_tokens = main_tokens + removed_tokens + secondary_tokens + manipulation_tokens + preflight_tokens
    say(f"  calls per model: {total_calls:,} (" + ", ".join(f"{k} {v:,}" for k, v in calls.items()) + ")")
    say(f"  input tokens per model (o200k): {input_tokens:,.0f}; mean per call {input_tokens / total_calls:,.0f}")

    say("[2] Context-limit check (longest request + output cap against each model's limit)")
    ratios = {}
    preflight_report = root / paths["results"] / "preflight_report.json"
    if preflight_report.is_file():
        with open(preflight_report, encoding="utf-8") as handle:
            ratios = json.load(handle).get("tokenizer_ratio_vs_o200k", {})
    rows = []
    for name in models["order"]:
        settings = models["classifiers"][name]
        ratio = float(ratios.get(name, 1.0))
        limit = settings.get("context_limit_tokens")
        need = longest[0] * ratio + run_cfg["output_cap_tokens"]
        ok = limit is None or need <= limit
        say(f"  [{'PASS' if ok else 'FAIL'}] {name}: longest request {need:,.0f} tokens"
            f"{'' if ratio == 1.0 else f' (ratio {ratio:.3f} from the preflight)'} against limit {limit:,}")
        if not ok:
            failures.append(f"{name} exceeds its context limit")
        price = prices["classifiers"][name]
        in_tokens = input_tokens * ratio
        out_assumed = total_calls * prices["assumed_output_tokens"]
        out_bound = total_calls * run_cfg["output_cap_tokens"]
        rows.append({"model": name, "calls": total_calls, "input_tokens": round(in_tokens),
                     "tokenizer_ratio": ratio, "output_tokens_assumed": out_assumed, "output_tokens_bound": out_bound,
                     "cost_input": in_tokens / 1e6 * price["input"],
                     "cost_assumed": in_tokens / 1e6 * price["input"] + out_assumed / 1e6 * price["output"],
                     "cost_bound": in_tokens / 1e6 * price["input"] + out_bound / 1e6 * price["output"]})
    say("[3] Cost (prices of config/prices.yaml; output at the planning assumption, and at the cap)")
    for row in rows:
        say(f"  {row['model']}: input ${row['cost_input']:,.2f}; total ${row['cost_assumed']:,.2f} assumed, "
            f"${row['cost_bound']:,.2f} at the cap")
    total_assumed = sum(r["cost_assumed"] for r in rows)
    total_bound = sum(r["cost_bound"] for r in rows)
    say(f"  four classifiers: ${total_assumed:,.2f} assumed, ${total_bound:,.2f} at the cap "
        f"(the assertion coder is budgeted separately after the run)")
    say("[4] Duration per model at a given concurrency, if a call takes 3 s (planning figure)")
    for concurrency in (1, 4, 8, 16, 32):
        hours = total_calls * 3 / concurrency / 3600
        say(f"  concurrency {concurrency:>2}: {hours:,.0f} h ({hours / 24:,.1f} days)")

    tables = root / paths["tables"]
    results = root / paths["results"]
    tables.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    table_path = tables / "budget.csv"
    pd.DataFrame(rows).to_csv(table_path, index=False)
    report = {"calls_per_model": calls, "input_tokens_o200k": round(input_tokens), "longest_prompt_tokens": longest[0],
              "cost_assumed_total": round(total_assumed, 2), "cost_bound_total": round(total_bound, 2),
              "tokenizer_ratios": ratios, "failures": failures}
    report["approval_hash"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:16]
    report_path = results / "budget_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)
        handle.write("\n")
    inputs = [root / paths["artifacts"] / "inputs.parquet", root / paths["artifacts"] / "assignments.csv",
              root / "config" / "prices.yaml", root / "config" / "models.yaml"]
    for path in (table_path, report_path):
        provenance.record(path, "budget", inputs, root)
    say(f"  written: budget.csv, budget_report.json | approval hash {report['approval_hash']}")
    say("  To approve this budget: echo " + report["approval_hash"] + " > results/budget_approved.txt")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
