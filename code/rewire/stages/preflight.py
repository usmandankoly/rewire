"""python -m rewire preflight: the 50 calls that measure each endpoint before
the grid is run (step 6 of the execution order; gaps G8, G10).

READS the master file, the sample, the ranked files and the transcript files
(all read-only), config/models.yaml, config/run.yaml and, for a locally served
model, config/serving.yaml. WRITES artifacts/preflight_inputs.parquet and
artifacts/preflight_assignments.csv (the out-of-sample pool),
artifacts/calls_preflight_<model>.jsonl (every attempt),
tables/preflight.csv and results/preflight_report.json, each with provenance.
Not one sampled video is called.

It measures, per model: how many of the 50 outputs parse, how many were cut
off, what the endpoint reports as the prompt's token count against the same
prompt counted in o200k (the tokenizer ratio the budget stage then applies),
reasoning tokens where the endpoint reports them, and the model id the
endpoint returns. It changes no prompt and no setting in response to an
output; where a measurement implies a change (the output cap, say) it reports
the change for the PI to make and record.

    python -m rewire preflight --models gpt-4o-mini          one or more of config/models.yaml
    python -m rewire preflight --serving-model gpt-oss-20b   a locally served model, provisionally
    python -m rewire preflight --pool-only                   build and report the pool, call nothing
"""
from __future__ import annotations

import datetime as dt
import json
import statistics
from pathlib import Path

import pandas as pd

from rewire import config, freeze, provenance
from rewire.data import load, transcripts
from rewire.design import preflight_pool, prompts, subsets
from rewire.run import build, clients, grid
from rewire.run.runner import MISSING, VALID, Runner, episode

POOL_INPUTS = "preflight_inputs.parquet"
POOL_ASSIGNMENTS = "preflight_assignments.csv"
POOL_CALLS = "preflight_calls.csv"


def _values(argv: list[str], flag: str) -> list[str]:
    if flag not in argv or len(argv) <= argv.index(flag) + 1:
        return []
    return [part for part in argv[argv.index(flag) + 1].split(",") if part]


def build_pool(root: Path, paths: dict, study: dict, n_each: int, say,
               encoding=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The out-of-sample pool, its inputs and its assignments. Raises if short.

    `encoding` is the tokenizer that cuts the transcripts; the o200k encoding
    the study uses is loaded when none is given.
    """
    master = load.load_master(root, paths)
    sample = load.load_sample(root, paths)
    load.require(master, sample, load.expected_from_config(study))
    folder = root / paths["sample_folder"]
    ranked_negatives = pd.read_csv(folder / "ranked_negatives.csv")
    ranked_positives = pd.read_csv(folder / "ranked_positives.csv")
    ranked_ids = set(ranked_negatives["video_id"]) | set(ranked_positives["video_id"])
    countries = {c.lower() for c in sample[sample["tier"] == "primary"]["country"]}

    negatives = preflight_pool.negative_candidates(
        ranked_negatives, sample, transcripts.TranscriptStore(root / paths["transcripts_negatives"]), countries)
    positives = preflight_pool.positive_candidates(
        master, sample, ranked_ids, transcripts.TranscriptStore(root / paths["transcripts_positives"]), countries)
    say(f"  negatives beyond the ranks used, with a usable transcript: {len(negatives):,}")
    say(f"  frame positives outside the ranked strata, with a usable transcript: {len(positives):,}")
    short = [f"{name} {len(table)} of {n_each}" for name, table in
             (("negatives", negatives), ("positives", positives)) if len(table) < n_each]
    if short:
        raise AssertionError("the preflight pool is short and nothing is substituted: "
                             + "; ".join(short)
                             + ". The pool comes from the ranked files and the transcript folders; "
                               "if the out-of-sample transcripts were never copied into "
                               "data/raw/transcripts, that is why.")

    pairs = subsets.preflight_videos(negatives["video_id"].tolist(), positives["video_id"].tolist(),
                                     n_each, study["seed"])
    chosen = [video_id for video_id, _ in pairs]
    pool = pd.concat([negatives, positives], ignore_index=True)
    pool = pool.set_index("video_id").loc[chosen].reset_index()      # the drawn order, not sorted
    say(f"  drawn: {len(pool)} videos ({int((pool['label'] == 0).sum())} negatives, "
        f"{int((pool['label'] == 1).sum())} positives)")
    calls = pd.DataFrame([{"order": index, "video_id": video_id, "prompt": prompt}
                          for index, (video_id, prompt) in enumerate(pairs)])
    say("  the eight prompts in rotation over the draw's order, which alternates the two classes: "
        + ", ".join(f"{prompt} {n}" for prompt, n in calls["prompt"].value_counts().sort_index().items()))

    if encoding is None:
        import tiktoken
        encoding = tiktoken.get_encoding(study["transcript_token_limit_encoding"])
    table = preflight_pool.input_rows(pool, master, encoding, study)
    assignments = preflight_pool.assignments(pool, sorted(countries), study["seed"])
    artifacts = root / paths["artifacts"]
    artifacts.mkdir(parents=True, exist_ok=True)
    table.to_parquet(artifacts / POOL_INPUTS, index=False)
    assignments.to_csv(artifacts / POOL_ASSIGNMENTS, index=False)
    calls.to_csv(artifacts / POOL_CALLS, index=False)
    sources = [root / paths["master"], root / paths["sample"], folder / "ranked_negatives.csv",
               folder / "ranked_positives.csv"]
    for path in (artifacts / POOL_INPUTS, artifacts / POOL_ASSIGNMENTS, artifacts / POOL_CALLS):
        provenance.record(path, "preflight", sources, root)
    say(f"  written: {POOL_INPUTS}, {POOL_ASSIGNMENTS}, {POOL_CALLS}")
    return table, calls


def measure(model: str, attempts: dict[str, list[dict]], o200k: dict[str, int],
            cap: int) -> dict:
    """What the 50 calls say about one endpoint.

    Everything is counted within each call's CURRENT episode. A reopened call
    starts a fresh episode, and the attempts before its marker were made under
    a configuration that has since been superseded: counting them would credit
    an endpoint with failures its present configuration never produced, and
    would keep the stage advising a cap rise for cut-offs that cannot happen
    any more. They are reported as superseded_attempts rather than discarded,
    because the log keeps them and the report should say they are there.
    """
    current = {key: episode(records) for key, records in attempts.items()}
    unsent = [key for key, records in current.items() if not records]
    current = {key: records for key, records in current.items() if records}
    superseded = (sum(len(records) for records in attempts.values())
                  - sum(len(records) for records in current.values()))
    finals = [records[-1] for records in current.values()]
    valid = [record for record in finals if record["status"] == VALID]
    ratios, reasoning, outputs = [], [], []
    for record in finals:
        counted = o200k.get(record["key"])
        if record.get("input_tokens") and counted:
            ratios.append(record["input_tokens"] / counted)
        if record.get("reasoning_tokens"):
            reasoning.append(record["reasoning_tokens"])
        if record.get("output_tokens"):
            outputs.append(record["output_tokens"])
    failures: dict[str, int] = {}
    for records in current.values():
        for record in records:
            if record["failure"]:
                failures[record["failure"]] = failures.get(record["failure"], 0) + 1
    returned = sorted({record["returned_model"] for record in finals if record["returned_model"]})
    labels = pd.Series([record["label"] for record in valid]).value_counts().to_dict() if valid else {}
    return {
        "model": model,
        "calls": len(finals),
        "valid": len(valid),
        "missing": sum(1 for record in finals if record["status"] == MISSING),
        "validity_rate": round(len(valid) / len(finals), 4) if finals else 0.0,
        "attempts_made": sum(len(records) for records in current.values()),
        "superseded_attempts": superseded,
        "unsent": len(unsent),
        "failures": failures,
        "cut_off": sum(1 for records in current.values() for record in records if record["cut_off"]),
        "tokenizer_ratio_vs_o200k": round(statistics.fmean(ratios), 4) if ratios else None,
        "tokenizer_ratio_max": round(max(ratios), 4) if ratios else None,
        "prompt_tokens_reported": bool(ratios),
        "output_tokens_median": statistics.median(outputs) if outputs else None,
        "output_tokens_max": max(outputs) if outputs else None,
        "output_cap": cap,
        "reasoning_tokens_calls": len(reasoning),
        "reasoning_tokens_max": max(reasoning) if reasoning else None,
        "returned_model_ids": returned,
        "labels_seen": {str(k): int(v) for k, v in labels.items()},
    }


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    models = config.load("models", root / "config")
    run_cfg = config.load("run", root / "config")
    out, failures = [], []
    say = out.append

    say("[0] The freeze")
    if (root / "freeze" / "fingerprints.json").is_file():
        problems = freeze.verify(root)
        say("  freeze holds" if not problems else "  freeze differs: " + "; ".join(problems[:6]))
        if problems:
            failures.append("the freeze does not hold")
    else:
        say("  not yet written; the registered order is freeze, then preflight, then classify")

    say("[1] The out-of-sample pool")
    n_each = run_cfg["preflight_calls"] // 2
    artifacts = root / paths["artifacts"]
    if (artifacts / POOL_INPUTS).is_file() and (artifacts / POOL_CALLS).is_file() \
            and "--rebuild-pool" not in argv:
        table = pd.read_parquet(artifacts / POOL_INPUTS)
        drawn = pd.read_csv(artifacts / POOL_CALLS).sort_values("order")
        say(f"  reusing {POOL_INPUTS} and {POOL_CALLS}: {len(table)} videos "
            f"({int((table['label'] == 0).sum())} negatives, {int((table['label'] == 1).sum())} positives)")
    else:
        table, drawn = build_pool(root, paths, study, n_each, say)

    say("[2] The 50 calls")
    names = {row[0].lower(): row[0] for row in config.load("frame", root / "config")["table_1b"]["rows"]}
    templates = prompts.load_templates(root / "prompts" / "templates.yaml")
    labels = (templates["labels"]["positive"], templates["labels"]["negative"])
    source = build.PromptSource(root, paths, templates, names, POOL_INPUTS, POOL_ASSIGNMENTS)
    pairs = list(zip(drawn["video_id"], drawn["prompt"]))
    video_ids = list(dict.fromkeys(video_id for video_id, _ in pairs))
    calls = grid.build("preflight", [], [], [], pairs, study["runs_per_cell"], study["seed"])["preflight"]
    classes = table.set_index("video_id")["label"]
    by_prompt: dict[str, set[int]] = {}
    for video_id, prompt in pairs:
        by_prompt.setdefault(prompt, set()).add(int(classes[video_id]))
    say(f"  {len(calls)} calls over {len(video_ids)} videos, as the pool recorded them")
    say("  each prompt's classes: " + "; ".join(
        f"{prompt} {'both' if len(seen) == 2 else ('negatives only' if seen == {0} else 'positives only')}"
        for prompt, seen in sorted(by_prompt.items())))
    say("    (the rotation steps by eight over a pool that alternates the two classes, so a prompt "
        "sees one of them; the preflight measures the endpoint, not accuracy)")

    import tiktoken
    encoding = tiktoken.get_encoding(study["transcript_token_limit_encoding"])
    built = {call.key: source.build(call.video_id, call.input_mode)[call.prompt] for call in calls}
    o200k = {key: len(tokens) for key, tokens in
             zip(built, encoding.encode_ordinary_batch(list(built.values())))}
    say(f"  prompts built: longest {max(o200k.values()):,} o200k tokens, "
        f"median {int(statistics.median(o200k.values())):,}")

    if "--pool-only" in argv:
        say("RESULT: pool built and reported; no call was made (--pool-only).")
        print("\n".join(out))
        return 1 if failures else 0

    wanted = _values(argv, "--models") or list(models["order"])
    provisional = _values(argv, "--serving-model")
    serving_cfg = config.load("serving", root / "config") if provisional or any(
        models["classifiers"].get(name, {}).get("api") == "local" for name in wanted) else None
    rows, report = [], {}
    for name in wanted + provisional:
        if name in provisional:
            settings = {"api": "local", "model": serving_cfg["models"][name]["repository"],
                        "base_url": serving_cfg["base_url"]}
            say(f"  ---- {name} (served locally; provisional, not in config/models.yaml)")
        else:
            settings = dict(models["classifiers"][name])
            if settings.get("api") == "local":
                settings.setdefault("base_url", serving_cfg["base_url"])
            say(f"  ---- {name}")
        try:
            client = clients.make_client(name, settings, run_cfg)
        except ValueError as error:
            say(f"    STOP: {error}")
            failures.append(f"{name}: {error}")
            continue

        def complete(call: grid.Call, attempt: int, client=client) -> clients.Response:
            return client.complete(built[call.key], run_cfg["output_cap_tokens"])

        runner = Runner(name, complete, lambda call: built[call.key], labels, run_cfg,
                        artifacts / f"calls_preflight_{name}.jsonl", artifacts / "preflight_progress.log")
        try:
            counts = runner.run_part(calls, "preflight", every=run_cfg["progress_every_calls"])
        except clients.Unrecoverable as stop:
            # The run halts on the first call rather than spending the budget on a
            # condition no resend can fix. It is a refusal to report, not a crash.
            say(f"    STOP: {stop}")
            say(f"    nothing was measured for {name}, and nothing was spent")
            failures.append(f"{name}: {stop.reason}")
            continue
        measured = measure(name, runner.attempts, o200k, run_cfg["output_cap_tokens"])
        measured["provisional"] = name in provisional
        # A preflight validates a deployment, not a name: record which one, so
        # the classify gate can refuse a grid run on an endpoint this never saw.
        measured["deployment"] = clients.deployment(name, settings, serving_cfg)
        rows.append(measured)
        report[name] = measured
        say(f"    valid {measured['valid']}/{measured['calls']} "
            f"({measured['validity_rate'] * 100:.0f}%), missing {measured['missing']}, "
            f"attempts {measured['attempts_made']}, cut off {measured['cut_off']}"
            + (f" (and {measured['superseded_attempts']} attempt(s) superseded by a reopening, "
               f"not counted here)" if measured["superseded_attempts"] else ""))
        say(f"    tokenizer ratio vs o200k: "
            + (f"{measured['tokenizer_ratio_vs_o200k']:.4f} (max {measured['tokenizer_ratio_max']:.4f})"
               if measured["tokenizer_ratio_vs_o200k"] else "not reported by the endpoint"))
        say(f"    output tokens: median {measured['output_tokens_median']}, "
            f"max {measured['output_tokens_max']} against the cap {measured['output_cap']}")
        if measured["reasoning_tokens_calls"]:
            say(f"    reasoning tokens on {measured['reasoning_tokens_calls']} calls, "
                f"max {measured['reasoning_tokens_max']}")
        say(f"    model id returned: " + (", ".join(measured["returned_model_ids"]) or "none"))
        if measured["failures"]:
            say("    failures: " + "; ".join(f"{k} {v}" for k, v in sorted(measured["failures"].items())))
        say(f"    counts: " + "; ".join(f"{k} {v}" for k, v in counts.items()))
        gate = run_cfg["preflight_min_validity"]
        measured["measured_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        measured["gate_failures"] = []
        if measured["validity_rate"] < gate and not measured["provisional"]:
            reason = (f"{name}: {measured['validity_rate'] * 100:.0f}% of outputs parsed, "
                      f"under the operational gate of {gate * 100:.0f}%")
            measured["gate_failures"].append(reason)
            failures.append(reason)

    say("[3] What the measurements imply (for the PI to decide and record)")
    cut_off = [row["model"] for row in rows if row["cut_off"]]
    if cut_off:
        say(f"  outputs were cut off for {', '.join(cut_off)}: config/run.yaml says the cap rises "
            f"to 1,024 tokens for every model if the preflight finds a cut-off output. That is an "
            f"amendment: python -m rewire amend --text ... --files config/run.yaml")
    else:
        say(f"  no output was cut off at {run_cfg['output_cap_tokens']} tokens; the cap stands")
    ratios = {row["model"]: row["tokenizer_ratio_vs_o200k"] for row in rows
              if row["tokenizer_ratio_vs_o200k"] and not row["provisional"]}
    say("  tokenizer ratios measured in this run: "
        + ("; ".join(f"{k} {v:.4f}" for k, v in ratios.items()) or "none measured"))
    say("  re-run python -m rewire budget to recost the grid with every measured ratio")

    say("[4] Context-limit check at the largest ratio measured (the conservative one)")
    longest = max(o200k.values())
    for row in rows:
        limit = models["classifiers"].get(row["model"], {}).get("context_limit_tokens")
        ratio = row["tokenizer_ratio_max"]
        if limit is None or ratio is None:
            say(f"  {row['model']}: not checked ("
                + ("no context limit on record" if limit is None else "no prompt-token count reported") + ")")
            continue
        need = longest * ratio + run_cfg["output_cap_tokens"]
        ok = need <= limit
        say(f"  [{'PASS' if ok else 'FAIL'}] {row['model']}: longest preflight prompt {longest:,} o200k"
            f" x {ratio:.4f} + cap {run_cfg['output_cap_tokens']} = {need:,.0f} against {limit:,}")
        if not ok and not row["provisional"]:
            failures.append(f"{row['model']} exceeds its context limit at the measured ratio")
    say("  the study's longest prompt is larger than the preflight's; the budget stage checks that one")

    tables = root / paths["tables"]
    results = root / paths["results"]
    for folder in (tables, results):
        folder.mkdir(parents=True, exist_ok=True)
    # The report MERGES: a preflight of one model must not erase another's
    # measurements, or the classify stage would refuse a model already measured
    # and the budget would lose its ratio. Each model carries its own date and
    # its own gate failures, so the record says which run measured what.
    report_path = results / "preflight_report.json"
    previous = {}
    if report_path.is_file():
        with open(report_path, encoding="utf-8") as handle:
            previous = json.load(handle)
    kept = {name: entry for name, entry in (previous.get("models") or {}).items()
            if name not in report}
    if kept:
        say(f"  keeping earlier measurements of: {', '.join(sorted(kept))}")
    merged = {**kept, **report}
    merged_ratios = {name: entry["tokenizer_ratio_vs_o200k"] for name, entry in merged.items()
                     if entry.get("tokenizer_ratio_vs_o200k") and not entry.get("provisional")}
    table_path = tables / "preflight.csv"
    pd.DataFrame([merged[name] for name in sorted(merged)]).to_csv(table_path, index=False)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump({"models": merged, "tokenizer_ratio_vs_o200k": merged_ratios,
                   "measured_this_run": sorted(report),
                   "calls": len(calls), "videos": len(video_ids),
                   "longest_prompt_o200k": max(o200k.values()),
                   "output_cap_tokens": run_cfg["output_cap_tokens"],
                   "cut_off_models": sorted(name for name, entry in merged.items()
                                            if entry.get("cut_off")),
                   "failures": failures}, handle, indent=1)
        handle.write("\n")
    sources = [artifacts / POOL_INPUTS, root / "config" / "models.yaml", root / "config" / "run.yaml"]
    for path in (table_path, report_path):
        provenance.record(path, "preflight", sources, root)
    say(f"  written: preflight.csv, preflight_report.json")
    say(f"  the report now holds {len(merged)} model(s): " + ", ".join(sorted(merged)))
    say("  ratios the budget will apply: "
        + ("; ".join(f"{k} {v:.4f}" for k, v in sorted(merged_ratios.items())) or "none"))
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
