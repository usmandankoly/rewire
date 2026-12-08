"""python -m rewire classify: the classification grid (step 7, the experiment).

READS the stored inputs, assignments, reviewed cues and blocks, config/models.yaml,
config/run.yaml and, for a locally served model, config/serving.yaml. WRITES one
attempt log per model (artifacts/calls_<model>.jsonl, append-only), a progress log
(artifacts/classify_progress.log), one score table per model
(artifacts/scores_<model>.parquet) and results/classify_report.json. It changes
no prompt, cue file, list or setting in response to any output, and it reads no
API key: keys come from the environment.

It refuses to start unless every gate is shut:
  * config/models.yaml has approved_on set;
  * the budget is approved (results/budget_approved.txt holds the hash the
    budget stage printed for THIS configuration);
  * the freeze is written and still holds;
  * the preflight has run and passed for the models being classified.
Each gate is reported, and a refusal names which one and what to do.

It is resumable and safe to re-run: a call already recorded valid or missing is
never sent again, so an interrupted run continues where it stopped. Launch it so
it survives a disconnected terminal:

    cd ~/Documents/REWIRE
    nohup env PYTHONPATH=code .venv/bin/python -m rewire classify > logs/classify.log 2>&1 &
    tail -f artifacts/classify_progress.log

    python -m rewire classify --models gpt-4o-mini      one or more of config/models.yaml
    python -m rewire classify --parts main              one or more parts, in the order given
    python -m rewire classify --dry-run                 report the gates and the call counts only
"""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path

import pandas as pd

from rewire import config, freeze, provenance
from rewire.data import load
from rewire.design import prompts, subsets
from rewire.run import build, clients, grid
from rewire.run.runner import Runner
from rewire.score import scores

PARTS = ("main", "transcript_removed", "secondary", "manipulation")


def _values(argv: list[str], flag: str) -> list[str]:
    if flag not in argv or len(argv) <= argv.index(flag) + 1:
        return []
    return [part for part in argv[argv.index(flag) + 1].split(",") if part]


def gates(root: Path, paths: dict, models: dict, wanted: list[str], say,
          serving_cfg: dict | None = None) -> list[str]:
    """Report every gate; return the reasons the run may not start."""
    refusals = []

    if models.get("approved_on"):
        say(f"  [PASS] model configuration approved on {models['approved_on']}")
    else:
        refusals.append("config/models.yaml has no approved_on")
        say("  [FAIL] config/models.yaml has no approved_on")

    results = root / paths["results"]
    approval = results / "budget_approved.txt"
    report = results / "budget_report.json"
    if not report.is_file():
        refusals.append("the budget has not been run")
        say("  [FAIL] no budget report: run python -m rewire budget")
    elif not approval.is_file():
        with open(report, encoding="utf-8") as handle:
            wanted_hash = json.load(handle).get("approval_hash")
        refusals.append("the budget is not approved")
        say(f"  [FAIL] the budget is not approved. To approve it: "
            f"echo {wanted_hash} > {approval.relative_to(root)}")
    else:
        with open(report, encoding="utf-8") as handle:
            wanted_hash = json.load(handle).get("approval_hash")
        given = approval.read_text(encoding="utf-8").strip()
        if given == wanted_hash:
            # The hash is the report's own, so an approval can only be trusted if the
            # report was costed from the files that are on disk now. The provenance
            # record beside it lists them with their digests.
            stale = []
            record = report.with_name(report.name + ".provenance.json")
            if not record.is_file():
                stale.append("(no provenance record beside the budget report)")
            else:
                with open(record, encoding="utf-8") as handle:
                    for entry in json.load(handle).get("inputs") or []:
                        path = root / entry["path"]
                        if not path.is_file() or provenance.sha256_of(path) != entry["sha256"]:
                            stale.append(entry["path"])
            if stale:
                refusals.append("the budget was costed from files that have since changed")
                say(f"  [FAIL] budget approved ({given}), but it was costed from files that have "
                    f"since changed: {', '.join(stale)}")
                say("         Re-run python -m rewire budget and approve the new hash.")
            else:
                say(f"  [PASS] budget approved ({given}), costed from the files now on disk")
        else:
            refusals.append("the approved budget is not this configuration's")
            say(f"  [FAIL] budget_approved.txt holds {given or '(empty)'} but this configuration's "
                f"hash is {wanted_hash}. The configuration changed since it was approved: re-run "
                f"python -m rewire budget and approve the new hash.")

    if not (root / "freeze" / "fingerprints.json").is_file():
        refusals.append("the freeze has not been written")
        say("  [FAIL] no freeze: run python -m rewire freeze")
    else:
        problems = freeze.verify(root)
        if problems:
            refusals.append("the freeze does not hold")
            say("  [FAIL] the freeze does not hold: " + "; ".join(problems[:6]))
            say("         Either put the files back, or record the change: python -m rewire amend")
        else:
            say("  [PASS] the freeze holds")

    preflight = results / "preflight_report.json"
    if not preflight.is_file():
        refusals.append("the preflight has not run")
        say("  [FAIL] no preflight report: run python -m rewire preflight")
    else:
        with open(preflight, encoding="utf-8") as handle:
            measured = json.load(handle)
        entries = measured.get("models") or {}
        missing = [name for name in wanted if name not in entries]
        # Each model's own gate failures, so one model's bad preflight cannot
        # block another's grid, and a preflight of one model cannot clear the
        # record of another's failure.
        def gate_failures(name: str) -> list[str]:
            entry = entries[name]
            if "gate_failures" in entry:
                return list(entry["gate_failures"])
            # A report written before the per-model record: fall back to the shared
            # list, keeping only the reasons that name this model.
            return [reason for reason in (measured.get("failures") or [])
                    if str(reason).startswith(f"{name}:")]

        failed = {name: gate_failures(name) for name in wanted if name in entries}
        failed = {name: reasons for name, reasons in failed.items() if reasons}
        # A preflight validates a deployment, not a name. On 19 November 2026 Llama
        # moved from CoreWeave at fp16 to DeepInfra at fp8 with a passing CoreWeave
        # preflight still in the report, and this gate, which asked only whether the
        # preflight had passed for that NAME, would have let 193,208 calls run on an
        # endpoint nothing had checked.
        stale, uncompared = {}, []
        for name in wanted:
            if name in missing or name in failed:
                continue
            settings = (models.get("classifiers") or {}).get(name)
            if settings is None:
                continue
            if not entries[name].get("deployment"):
                uncompared.append(name)
                continue
            changes = clients.deployment_differences(
                clients.deployment(name, settings, serving_cfg),
                entries[name]["deployment"])
            if changes:
                stale[name] = changes
        if stale:
            refusals.append("the preflight measured a different deployment of "
                            + ", ".join(sorted(stale)))
            for name, changes in sorted(stale.items()):
                say(f"  [FAIL] {name} is not served as the preflight measured it:")
                for change in changes[:4]:
                    say(f"           {change}")
                say(f"         Run python -m rewire preflight --models {name}")
        if missing:
            refusals.append(f"the preflight has not measured {', '.join(missing)}")
            say(f"  [FAIL] the preflight has not measured: {', '.join(missing)}")
            say("         Run python -m rewire preflight --models " + ",".join(missing))
        if failed:
            refusals.append("the preflight failed for " + ", ".join(sorted(failed)))
            for name, reasons in sorted(failed.items()):
                say(f"  [FAIL] the preflight failed for {name}: " + "; ".join(reasons[:3]))
        if uncompared:
            say("         (the preflight of " + ", ".join(sorted(uncompared))
                + " predates deployment recording, so it cannot be compared)")
        if not missing and not failed and not stale:
            measured_on = ", ".join(
                f"{name} on {(entries[name].get('measured_at') or '')[:10] or 'an unrecorded date'}"
                for name in wanted)
            say(f"  [PASS] the preflight passed for {measured_on}")
    return refusals


def model_client(name: str, models: dict, run_cfg: dict, serving_cfg: dict | None):
    """The client and the concurrency for one model."""
    settings = dict(models["classifiers"][name])
    if settings.get("api") == "local":
        if serving_cfg is None:
            raise ValueError(f"{name} is served locally but config/serving.yaml could not be read")
        settings.setdefault("base_url", serving_cfg["base_url"])
    workers = int(settings.get("concurrency") or run_cfg["concurrency"])
    return clients.make_client(name, settings, run_cfg), workers, settings


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    models = config.load("models", root / "config")
    run_cfg = config.load("run", root / "config")
    frame = config.load("frame", root / "config")
    out, failures = [], []

    def say(line: str) -> None:
        """Print as it happens: this stage runs for hours and is watched in its log."""
        out.append(line)
        print(line, flush=True)

    started = dt.datetime.now()
    say(f"== python -m rewire classify == {started.isoformat(timespec='seconds')}")

    wanted = _values(argv, "--models") or list(models["order"])
    unknown = [name for name in wanted if name not in models["classifiers"]]
    if unknown:
        print(f"STOP (classify): not in config/models.yaml: {', '.join(unknown)}")
        return 1
    parts = _values(argv, "--parts") or list(PARTS)
    unknown_parts = [part for part in parts if part not in PARTS]
    if unknown_parts:
        print(f"STOP (classify): unknown parts: {', '.join(unknown_parts)}"
              f" (choose from {', '.join(PARTS)})")
        return 1

    # Loaded before the gates, not after: the deployment gate compares a locally
    # served model's repository and revision against what its preflight measured,
    # and module 33 called it here while it was still assigned further down.
    serving_cfg = None
    if any(models["classifiers"][name].get("api") == "local" for name in wanted):
        serving_cfg = config.load("serving", root / "config")

    say(f"[1] Gates ({len(wanted)} model(s): {', '.join(wanted)})")
    refusals = gates(root, paths, models, wanted, say, serving_cfg)

    say("[2] The grid")
    artifacts = root / paths["artifacts"]
    inputs = pd.read_parquet(artifacts / "inputs.parquet")
    if "tier" not in inputs.columns:
        raise AssertionError("artifacts/inputs.parquet has no tier column, so the primary and "
                             "secondary videos cannot be told apart; re-run python -m rewire inputs")
    primary = sorted(inputs[inputs["tier"] == "primary"]["video_id"])
    secondary = sorted(inputs[inputs["tier"] == "secondary"]["video_id"])
    manipulation = subsets.manipulation_videos(load.load_sample(root, paths),
                                               run_cfg["manipulation_videos"], study["seed"])
    say(f"  {len(primary):,} primary videos, {len(secondary):,} secondary, "
        f"{len(manipulation):,} in the manipulation check")

    templates = prompts.load_templates(root / "prompts" / "templates.yaml")
    labels = (templates["labels"]["positive"], templates["labels"]["negative"])
    display = {row[0].lower(): row[0] for row in frame["table_1b"]["rows"]}
    source = build.PromptSource(root, paths, templates, display)
    building = threading.Lock()                # the prompt tables are read by every worker

    def prompt_for(call: grid.Call) -> str:
        with building:
            # call.part matters: the manipulation part asks the registered extra
            # question. Until module 43 this ignored it, so 800 calls a model
            # sent the main prompt and the check was never asked.
            return source.build(call.video_id, call.input_mode, call.part)[call.prompt]

    report: dict[str, dict] = {}
    rows = []
    built_by_model = {}
    for name in wanted:
        built_by_model[name] = grid.build(name, primary, secondary, manipulation, [],
                                          study["runs_per_cell"], study["seed"])
        built = built_by_model[name]
        total = sum(len(built[part]) for part in parts)
        say(f"  {name}: " + ", ".join(f"{part} {len(built[part]):,}" for part in parts)
            + f" = {total:,} calls")
        report[name] = {"calls": {part: len(built[part]) for part in parts},
                        # Per model, because models are classified in different runs,
                        # days apart, and the run's own clock says nothing about a
                        # model it did not touch.
                        "started_at": dt.datetime.now().isoformat(timespec="seconds"),
                        "parts": list(parts)}

    if refusals:
        say("RESULT: FAILED (not started): " + "; ".join(refusals))
        return 1
    if "--dry-run" in argv:
        say("RESULT: every gate passed; nothing was sent (--dry-run).")
        return 0

    say("[3] Running")
    say("  progress goes to " + str((artifacts / 'classify_progress.log').relative_to(root)))
    for name in wanted:
        try:
            client, workers, settings = model_client(name, models, run_cfg, serving_cfg)
        except ValueError as error:
            say(f"  ---- {name}: STOP {error}")
            failures.append(f"{name}: {error}")
            continue
        say(f"  ---- {name} ({settings.get('api')}, {workers} call(s) at a time)")
        built = built_by_model[name]

        def complete(call: grid.Call, attempt: int, client=client) -> clients.Response:
            return client.complete(prompt_for(call), run_cfg["output_cap_tokens"])

        runner = Runner(name, complete, prompt_for, labels, run_cfg,
                        artifacts / f"calls_{name}.jsonl",
                        artifacts / "classify_progress.log")
        for part in parts:
            try:
                counts = runner.run_part(built[part], part, run_cfg["progress_every_calls"], workers)
            except clients.Unrecoverable as stop:
                # No credit, a refused key, no such model. Waiting cannot fix it, so the
                # run stops here instead of spending the resend budget on every remaining
                # call and recording each one missing.
                runner.note(f"{name} {part}: STOPPED -- {stop}")
                say(f"       STOPPED in {part}: {stop.reason}")
                say(f"       the provider said: {stop.detail}")
                say("       The calls in flight were not recorded, so they stay unsettled and "
                    "a resume will send them. Nothing was lost.")
                failures.append(f"{name}: {stop.reason}")
                report[name]["stopped"] = {"part": part, "reason": stop.reason,
                                           "detail": stop.detail}
                break
            say(f"       {part}: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
            report[name].setdefault("counts", {})[part] = counts
            if counts.get("missing"):
                say(f"       {counts['missing']:,} call(s) recorded missing in {part}; they stay "
                    f"missing and the scores carry them as such")

        table = scores.from_attempts(runner.attempts, labels[0])
        table.to_parquet(artifacts / f"scores_{name}.parquet", index=False)
        provenance.record(artifacts / f"scores_{name}.parquet", "classify",
                          [artifacts / f"calls_{name}.jsonl"], root)
        scored = table[table["part"].isin(parts)]
        missing_scores = int(scored["score"].isna().sum())
        say(f"       scores: {len(scored):,} cells, {missing_scores:,} with no valid run")
        report[name]["scores"] = {"cells": len(scored), "missing": missing_scores}
        report[name]["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
        rows.append({"model": name, "cells": len(scored), "missing_cells": missing_scores,
                     **{f"{part}_valid": report[name]["counts"].get(part, {}).get("valid", 0)
                        for part in parts}})
        if missing_scores:
            say(f"       {missing_scores:,} cell(s) have no valid run: the analysis treats a missing "
                f"score as missing and never as a negative")

    say("[4] Written")
    tables = root / paths["tables"]
    results = root / paths["results"]
    for folder in (tables, results):
        folder.mkdir(parents=True, exist_ok=True)
    # A model is classified in its own run, days apart from the others, so both
    # outputs MERGE: what this run measured replaces that model's entry and every
    # other model's is kept. Written whole, they would erase a finished model's
    # record the next time any model ran.
    counts_path = tables / "classify_counts.csv"
    if rows:
        fresh = pd.DataFrame(rows)
        if counts_path.is_file():
            held = pd.read_csv(counts_path)
            held = held[~held["model"].isin(fresh["model"])] if "model" in held.columns else held
            fresh = pd.concat([held, fresh], ignore_index=True)
        fresh.sort_values("model").to_csv(counts_path, index=False)
    report_path = results / "classify_report.json"
    previous = {}
    if report_path.is_file():
        with open(report_path, encoding="utf-8") as handle:
            previous = json.load(handle)
    kept = {name: entry for name, entry in (previous.get("models") or {}).items()
            if name not in report}
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump({"this_run": {"started_at": started.isoformat(timespec="seconds"),
                                "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
                                "models": sorted(report), "parts": parts},
                   "runs_per_cell": study["runs_per_cell"],
                   "models": {**kept, **report},
                   "kept_from_earlier_runs": sorted(kept),
                   "failures": failures}, handle, indent=1)
        handle.write("\n")
    if kept:
        say(f"  kept the record of {len(kept)} model(s) classified in earlier runs: "
            + ", ".join(sorted(kept)))
    provenance.record(report_path, "classify", [root / "config" / "models.yaml"], root)
    say(f"  classify_counts.csv, classify_report.json | elapsed "
        f"{(dt.datetime.now() - started).total_seconds() / 3600:.1f} h")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    return 1 if failures else 0
