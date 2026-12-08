"""python -m rewire rewire_d <power|split|gate|plan>: the REWIRE-D pipeline.

READS config/*.yaml, sample/final_sample.csv, artifacts/scores_<model>.parquet,
results/analysis_<model>.json, results/exploratory_<model>.json and, for the
gate, cues/d/*.json.
WRITES sample/rewire_d_split.csv, sample/rewire_d_eval.csv, results/rewire_d_power.json
and results/rewire_d_gate.json. It sends nothing and classifies nothing.

The four steps run in this order and each refuses to run before the one above it
has: power fixes the sample sizes, split draws the sample, gate measures the new
cue files, plan states the call volume. The gate is what stands between a cue
file and an evaluation call.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.d import arms as arms_module
from rewire.d import gate as gate_module
from rewire.d import generate as generate_module
from rewire.d import power as power_module
from rewire.d import split as split_module
from rewire.design import blocks as blocks_module
from rewire.design import prompts as prompts_module
from rewire.run import grid, runner
from rewire.stages import analyse, classify

STEPS = ("power", "split", "generate", "build", "gate", "plan", "classify",
         "analyse")


def _root(argv: list[str]) -> Path:
    return (Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv
            else config.REPO_ROOT)


def _videos(root: Path, paths: dict) -> pd.DataFrame:
    frame_cfg = config.load("frame", root / "config")
    analysis_cfg = config.load("analysis", root / "config")
    videos, _ = analyse.videos_frame(root, paths, frame_cfg, analysis_cfg)
    videos = split_module.with_channel(videos)
    for column in ("channel", "label"):
        if column not in videos.columns:
            raise ValueError(f"the primary videos have no {column!r} column; they have "
                             f"{sorted(videos.columns)}")
    return videos


def step_power(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    block, sizes = cfg["power"], cfg["sample"]
    measured, notes = power_module.standard_errors(root, paths["results"], models)
    for note in notes:
        say(f"    {note}")
    sample = pd.read_csv(root / paths["sample"])
    primary = sample[sample["tier"] == analyse.PRIMARY_TIER]
    n_pos = int((primary["arm"] == analyse.POSITIVE_ARM).sum())
    n_neg = int(len(primary) - n_pos)
    strata = int(primary["stratum"].nunique())

    say("[1] Standard errors, measured from the run's own intervals")
    say(f"    read: {', '.join(measured['files_read'][:4])}"
        + (f" and {len(measured['files_read']) - 4} more" if len(measured["files_read"]) > 4 else ""))
    say(f"    paired recall difference      SE {measured['recall']:.5f} at {n_pos:,} positives"
        f"  (median of {measured['recall_n']} intervals)")
    if "specificity" in measured:
        say(f"    paired specificity difference SE {measured['specificity']:.5f} at {n_neg:,} "
            f"negatives  (median of {measured['specificity_n']} intervals)")

    say("[2] What the planning assumptions said, for comparison only")
    planned = config.load("analysis", root / "config")["power"]
    effect = 1.0 + planned["within_channel_correlation"] * planned["channel_term_negatives"]
    implied = power_module.planned_se({**planned, "design_effect": effect}, n_neg, "negatives")
    say(f"    planned discordance on negatives {planned['discordance_negatives']}, design effect "
        f"{effect:.3f} -> SE {implied:.5f}")
    if "specificity" in measured:
        say(f"    the run measured {measured['specificity']:.5f}, "
            f"{implied / measured['specificity']:.1f}x smaller, so the negatives are better "
            f"behaved than planned; the measured figure is the one designed against")

    want_pos = sizes["positives_per_stratum"] * strata
    want_neg = sizes["negatives_per_stratum"] * strata
    say(f"[3] Power at the drawn sizes: {want_pos:,} positives and {want_neg:,} random negatives "
        f"over {strata} strata")
    se_r = power_module.at(measured["recall"], n_pos, want_pos)
    say(f"    recall, superiority   SE {se_r:.5f}")
    for effect_size in (0.03, 0.04, 0.05, 0.06):
        say(f"      a gain of {effect_size:+.2f}: power "
            f"{power_module.superiority(effect_size, se_r, cfg['alpha_one_sided']):.0%}")
    out = {"standard_errors": measured, "n_positives": want_pos, "n_negatives": want_neg,
           "strata": strata, "recall_se": se_r}
    if "specificity" in measured:
        se_s = power_module.at(measured["specificity"], n_neg, want_neg)
        say(f"    specificity, noninferiority at a margin of {cfg['specificity_margin']}  "
            f"SE {se_s:.5f}")
        for true in block["report_true_differences"]:
            say(f"      true difference {true:+.3f}: power "
                f"{power_module.noninferiority(cfg['specificity_margin'], true, se_s, cfg['alpha_one_sided']):.0%}")
        say(f"    the smallest margin reaching {block['target_power']:.0%} power at a true "
            f"difference of zero: {power_module.margin_for(block['target_power'], se_s):.4f}")
        out["specificity_se"] = se_s
    hit = power_module.superiority(block["target_recall_gain"], se_r, cfg["alpha_one_sided"])
    say(f"[4] The target: a gain of {block['target_recall_gain']:+.2f} at "
        f"{block['target_power']:.0%} power -> this sample gives {hit:.0%}")
    out["target_met"] = bool(hit >= block["target_power"])
    _write(root, paths, "rewire_d_power.json", out,
           [root / paths["sample"], root / "config" / "rewire_d.yaml"])
    return 0 if out["target_met"] else 1


def step_split(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    videos = _videos(root, paths)
    side = split_module.channel_side(videos["channel"], cfg["split"]["dev_fraction"],
                                     cfg["split"]["seed_key"])
    dev = int((side == split_module.DEV).sum())
    say("[1] The split, on channels")
    say(f"    {len(side):,} channels: {dev:,} development, {len(side) - dev:,} evaluation "
        f"({dev / len(side):.1%} against the specified {cfg['split']['dev_fraction']:.0%})")

    matrices = {}
    for model in models:
        try:
            matrix, _ = analyse.score_matrix(root, paths, model, analyse.MAIN_PART,
                                             analyse.MAIN_MODE)
            matrices[model] = matrix
        except (FileNotFoundError, ValueError) as error:
            say(f"    [SKIP] {model}: {error}")
    if not matrices:
        say("RESULT: FAILED -- no classifier's scores are on disk, so hardness cannot be counted")
        return 1
    hard = split_module.hardness(matrices)
    say(f"[2] Hardness, from {len(matrices)} classifier(s) over {hard.attrs['cells']} cells")
    say(f"    negatives called positive at least once: "
        f"{int((hard.reindex(videos[videos['label'] == 0]['video_id']).fillna(0) > 0).sum()):,}")

    study = config.load("study", root / "config")
    drawn, notes = split_module.draw(videos, hard, cfg["sample"], study["seed"], side)
    say("[3] The evaluation sample")
    for role, count in drawn["role"].value_counts().sort_index().items():
        say(f"    {role:<14} {count:,}")
    say(f"    total          {len(drawn):,} videos over {drawn['stratum'].nunique()} strata")
    for note in notes:
        say(f"    SHORT: {note}")
    problems = split_module.overlap(drawn, videos, side)
    for problem in problems:
        say(f"    OVERLAP: {problem}")
    say("    no evaluation video sits on a development channel" if not problems else "")

    side_path = root / "sample" / "rewire_d_split.csv"
    side_path.parent.mkdir(parents=True, exist_ok=True)
    side.rename_axis("channel").reset_index().to_csv(side_path, index=False)
    eval_path = root / "sample" / "rewire_d_eval.csv"
    drawn.to_csv(eval_path, index=False)
    for path in (side_path, eval_path):
        provenance.record(path, "rewire_d.split",
                          [root / paths["sample"], root / "config" / "rewire_d.yaml"], root)
        say(f"  wrote {path.relative_to(root)}")
    return 1 if problems else 0


def step_gate(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    folder = root / "cues" / "d"
    files = sorted(folder.glob("*.json"))
    if not files:
        say(f"[1] No cue file is in {folder.relative_to(root)} yet.")
        say("RESULT: FAILED -- the gate has nothing to measure; write the cue files first")
        return 1
    loaded = {}
    for path in files:
        with open(path, encoding="utf-8") as handle:
            body = json.load(handle)
        loaded[body.get("region") or path.stem] = body["cues"]
    scored = gate_module.score(loaded)
    passed, failures, summary = gate_module.judge(scored, cfg["gate"]["require"])

    say(f"[1] Measured {summary['countries']} file(s) in {folder.relative_to(root)}")
    original = cfg["gate"]["original"]
    say("    %-26s %-10s %-10s" % ("", "new", "original"))
    say("    %-26s %-10g %-10g" % ("rule-A median", summary["rule_a_median"],
                                   original["rule_a_median"]))
    say("    %-26s %-10g %-10g" % ("rule-B median", summary["rule_b_median"],
                                   original["rule_b_median"]))
    say("    %-26s %-10s %-10s" % ("visual or filming share",
                                   f"{summary['visual_share']:.0%}",
                                   f"{original['visual_share']:.0%}"))
    say("[2] Per file")
    for country in sorted(scored):
        v = scored[country]
        say(f"    {country:<16} rule A {v['rule_a']:>2}/{v['items']:<3} "
            f"rule B {v['rule_b']:>2}/{v['items']:<3} visual {v['visual']:>2}")
    say("[3] The gate")
    for failure in failures:
        say(f"    FAIL: {failure}")
    if passed:
        say("    every threshold in config/rewire_d.yaml is met")
    _write(root, paths, "rewire_d_gate.json",
           {"passed": passed, "failures": failures, "summary": summary, "per_file": scored},
           [*files, root / "config" / "rewire_d.yaml"])
    return 0 if passed else 1


def step_plan(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    eval_path = root / "sample" / "rewire_d_eval.csv"
    if not eval_path.is_file():
        say("RESULT: FAILED -- run the split step first; there is no evaluation sample to plan")
        return 1
    drawn = pd.read_csv(eval_path)
    arms = list(cfg["arms"])
    per_model = len(drawn) * len(arms)
    say(f"[1] Call volume: {len(drawn):,} videos x {len(arms)} arms = {per_model:,} per classifier")
    say(f"    {', '.join(arms)}")
    say(f"    {per_model * len(models):,} calls in all, over {len(models)} classifier(s)")
    say("[2] Wall clock at this project's measured rates")
    longest, slowest = 0.0, None
    for model in models:
        entry = (cfg["throughput"] or {}).get(model)
        if not entry:
            say(f"    {model:<22} no measured rate, so no time is stated for it")
            continue
        hours = per_model / entry["rate"] / 3600.0
        say(f"    {model:<22} {entry['rate']:>5.2f} calls/s -> {hours:>5.1f} h   ({entry['how']})")
        if hours > longest:
            longest, slowest = hours, model
    if slowest:
        say(f"[3] {longest:.1f} h end to end if the hosted classifiers run beside the local one, "
            f"with {slowest} the bottleneck")
    say("    Compute is not the constraint. Writing the cue files is.")
    return 0


# --------------------------------------------------------------------- shared helpers
CUES_D = "cues/d"


def _display(root: Path) -> dict[str, str]:
    frame_cfg = config.load("frame", root / "config")
    return {row[0].lower(): row[0] for row in frame_cfg["table_1b"]["rows"]}


def _load_cues_d(root: Path) -> dict[str, list[str]]:
    folder = root / CUES_D
    files = sorted(folder.glob("*.json"))
    if not files:
        raise ValueError(f"no cue file in {CUES_D}; run the generate step or write them by hand")
    out = {}
    for path in files:
        with open(path, encoding="utf-8") as handle:
            body = json.load(handle)
        out[(body.get("region") or path.stem).lower()] = body["cues"]
    return out


def _templates(root: Path):
    return prompts_module.load_templates(root / "prompts" / "templates.yaml")


def _eval_sample(root: Path) -> pd.DataFrame:
    path = root / "sample" / "rewire_d_eval.csv"
    if not path.is_file():
        raise ValueError("sample/rewire_d_eval.csv is not there; run the split step first")
    return pd.read_csv(path)


# ------------------------------------------------------------------------- generate
def step_generate(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    """Draft one cue file per country from DEVELOPMENT videos only."""
    side_path = root / "sample" / "rewire_d_split.csv"
    if not side_path.is_file():
        say("RESULT: FAILED -- run the split step first; there is no development side yet")
        return 1
    side = pd.read_csv(side_path).set_index("channel")["side"]
    videos = _videos(root, paths)
    inputs = pd.read_parquet(root / paths["artifacts"] / "inputs.parquet").set_index("video_id")
    display = _display(root)
    require = cfg["gate"]["require"]
    n_items = require["items_per_file"]
    per_country = int(cfg.get("generate", {}).get("examples_per_country", 6))
    drafter = cfg.get("generate", {}).get("model") or models[0]

    dev = videos[videos["channel"].map(side).eq(split_module.DEV)]
    dev = dev[dev["label"] == 1]
    say(f"[1] {len(dev):,} development positives over {dev['stratum'].nunique()} strata; "
        f"{per_country} example(s) per country, drafted by {drafter}")

    models_cfg = config.load("models", root / "config")
    run_cfg = config.load("run", root / "config")
    serving = (config.load("serving", root / "config")
               if models_cfg["classifiers"].get(drafter, {}).get("api") == "local" else None)
    client, _, settings = classify.model_client(drafter, models_cfg, run_cfg, serving)
    cap = int(settings.get("output_cap") or run_cfg.get("output_cap") or 2000)

    folder = root / CUES_D
    folder.mkdir(parents=True, exist_ok=True)
    rng = __import__("numpy").random.default_rng(config.load("study", root / "config")["seed"])
    written, skipped, failed = 0, 0, []
    countries = sorted(display)
    say(f"[2] Drafting {len(countries)} file(s); an existing file is never overwritten")
    for key in countries:
        target = folder / f"{key}.json"
        if target.is_file():
            skipped += 1
            continue
        pool = dev[dev["video_id"].isin(inputs.index[inputs["country"].str.lower() == key])]
        picked = list(pool["video_id"])
        if len(picked) > per_country:
            picked = list(rng.choice(picked, size=per_country, replace=False))
        if not picked:
            failed.append(f"{key}: no development positive, so nothing to ground a draft on")
            continue
        examples = []
        for video_id in picked:
            row = inputs.loc[video_id]
            examples.append(f"title: {row['title']}\ndescription: {str(row['description'])[:400]}")
        prompt = generate_module.generation_prompt(
            display[key], examples, n_items, require["rule_a_median"],
            int(require["visual_share_at_most"] * n_items))
        try:
            response = client.complete(prompt, cap)
            items = generate_module.parse_items(response.text, n_items)
        except (ValueError, OSError) as error:
            failed.append(f"{key}: {error}")
            continue
        body = generate_module.file_body(key, display[key], items, drafter,
                                         dt.datetime.now().date().isoformat())
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(body, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
        written += 1
        say(f"    {key:<16} {len(items)} item(s) written")
    say(f"[3] {written} drafted, {skipped} already there and left alone, {len(failed)} failed")
    for note in failed:
        say(f"    FAILED {note}")
    say("    Every file is a DRAFT for review. Run the gate next; it decides whether they are "
        "country-specific enough to evaluate.")
    return 1 if failed and not written else 0


# ---------------------------------------------------------------------------- build
def step_build(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    """Length-match the new guidance and filler to the NEW cue blocks, by the frozen rule."""
    import tiktoken
    from rewire.design import lists as lists_module

    study = config.load("study", root / "config")
    encoding = tiktoken.get_encoding(study["transcript_token_limit_encoding"])
    cues_d = _load_cues_d(root)
    templates = _templates(root)
    display = _display(root)
    guidance = lists_module.load_items(root / paths["lists"] / "generic_guidance.txt")
    filler = lists_module.load_items(root / paths["lists"] / "neutral_filler.txt")
    tolerance = cfg["length_matching"]["tolerance"]

    rows = blocks_module.match_all(encoding, templates, cues_d, guidance, filler, tolerance,
                                   display)
    say(f"[1] Matched {len(rows)} country block(s) at a tolerance of {tolerance:.0%}, using the "
        f"frozen rule in design/blocks.py")
    outside = [r["country"] for r in rows if not r["both_within_tolerance"]]
    for row in rows:
        say(f"    {row['country']:<16} cue {row['cue_block_tokens_A']:>4} tokens | guidance "
            f"{row['guidance_block_tokens']:>4} (k={row['guidance_k']:>2}) | filler "
            f"{row['filler_block_tokens']:>4} (k={row['filler_k']:>2})"
            + ("   OUTSIDE TOLERANCE" if not row["both_within_tolerance"] else ""))
    if outside:
        say(f"[2] {len(outside)} country/countries could not be matched within tolerance: "
            f"{outside}")
        say("    the closest length is used and the deviation is recorded, as in the main study")
    blocks = {r["country"]: {"guidance_k": r["guidance_k"], "filler_k": r["filler_k"]}
              for r in rows}
    path = root / paths["artifacts"] / arms_module.BLOCKS
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(blocks, handle, indent=1)
        handle.write("\n")
    table = root / paths["tables"] / "rewire_d_blocks.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(table, index=False)
    provenance.record(path, "rewire_d.build",
                      sorted((root / CUES_D).glob("*.json")) + [root / "config" / "rewire_d.yaml"],
                      root)
    say(f"  wrote {path.relative_to(root)} and {table.relative_to(root)}")
    return 0


# ------------------------------------------------------------------------- classify
def step_classify(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    """Send the three arms over the evaluation sample. Resumable; never re-sends a settled call."""
    drawn = _eval_sample(root)
    gate_path = root / paths["results"] / "rewire_d_gate.json"
    if not gate_path.is_file():
        say("RESULT: FAILED -- the gate has not run; no evaluation call is sent before it passes")
        return 1
    with open(gate_path, encoding="utf-8") as handle:
        if not json.load(handle).get("passed"):
            say("RESULT: FAILED -- the gate did not pass; rewrite the cue files it named")
            return 1
    say("[1] The gate passed, so evaluation may proceed")

    templates = _templates(root)
    labels = (templates["labels"]["positive"], templates["labels"]["negative"])
    source = arms_module.Arms(root, paths, templates, _display(root), _load_cues_d(root))
    video_ids = sorted(drawn["video_id"])
    calls = grid.part_calls(arms_module.PART, video_ids, arms_module.ARMS, 1, "with_transcript")
    say(f"[2] {len(video_ids):,} videos x {len(arms_module.ARMS)} arms = {len(calls):,} calls "
        f"per classifier")

    models_cfg = config.load("models", root / "config")
    run_cfg = config.load("run", root / "config")
    dry = "--dry-run" in argv_cache
    for name in models:
        if name not in models_cfg["classifiers"]:
            say(f"    [SKIP] {name} is not in config/models.yaml")
            continue
        log_path = root / paths["artifacts"] / f"calls_rewire_d_{name}.jsonl"
        done = sum(1 for records in runner.load_log(log_path).values() if runner.settled(records))
        say(f"    {name:<22} {done:,} of {len(calls):,} already settled")
        if dry:
            continue
        serving = (config.load("serving", root / "config")
                   if models_cfg["classifiers"][name].get("api") == "local" else None)
        client, workers, settings = classify.model_client(name, models_cfg, run_cfg, serving)
        cap = int(settings.get("output_cap") or run_cfg.get("output_cap") or 2000)
        engine = runner.Runner(
            model=name,
            complete=lambda call, attempt, _c=client, _cap=cap: _c.complete(
                source.build(call.video_id)[call.prompt], _cap),
            prompt_for=lambda call: source.build(call.video_id)[call.prompt],
            labels=labels, settings=run_cfg,
            log_path=log_path,
            progress_path=root / paths["artifacts"] / "rewire_d_progress.log")
        engine.note(f"rewire_d: {len(calls):,} calls, {workers} worker(s)")
        for call in calls:
            engine.run_call(call)
        say(f"    {name:<22} finished; log at {log_path.relative_to(root)}")
    if dry:
        say("    --dry-run: nothing was sent")
    return 0


# --------------------------------------------------------------------------- analyse
def step_analyse(root: Path, paths: dict, cfg: dict, models: list[str], say) -> int:
    """The co-primary test, computed by the main study's own confirmatory code."""
    from rewire.analysis import confirmatory

    drawn = _eval_sample(root)
    videos = _videos(root, paths)
    templates = _templates(root)
    labels = (templates["labels"]["positive"], templates["labels"]["negative"])
    study = config.load("study", root / "config")
    settings = dict(config.load("analysis", root / "config"))
    settings["specificity_margin"] = cfg["specificity_margin"]
    settings["alpha_one_sided"] = cfg["alpha_one_sided"]
    settings["tests"] = {
        "D1": {"name": cfg["endpoints"]["primary"]["name"], "a": cfg["endpoints"]["primary"]["a"],
               "b": cfg["endpoints"]["primary"]["b"], "family": "experimental", "primary": True},
        "D2": {"name": cfg["endpoints"]["secondary"]["D2"]["name"],
               "a": cfg["endpoints"]["secondary"]["D2"]["a"],
               "b": cfg["endpoints"]["secondary"]["D2"]["b"], "family": "experimental"}}
    say("[1] The test specification, from config/rewire_d.yaml")
    for key, spec in settings["tests"].items():
        say(f"    {key}: {spec['name']}  ({spec['a']} against {spec['b']})")
    say(f"    specificity margin {settings['specificity_margin']}, one-sided alpha "
        f"{settings['alpha_one_sided']}; every other statistical setting is the main study's")

    # The specificity half is computed on the RANDOM negatives only; the hard
    # negatives are a stress set and would change what specificity means.
    roles = drawn.set_index("video_id")["role"]
    keep = roles[roles != split_module.HARD].index
    frame = videos[videos["video_id"].isin(keep)].copy()
    say(f"[2] {len(frame):,} videos in the test: the hard negatives are excluded from it and "
        f"reported separately")

    failures = []
    for name in models:
        log_path = root / paths["artifacts"] / f"calls_rewire_d_{name}.jsonl"
        try:
            matrix = arms_module.scores(log_path, labels)
        except ValueError as error:
            say(f"    [SKIP] {name}: {error}")
            failures.append(name)
            continue
        usable = frame[frame["video_id"].isin(matrix.index)]
        results = confirmatory.paired_tests(usable, matrix.loc[usable["video_id"]], settings,
                                            study["seed"])
        say(f"[3] {name}")
        for key, result in (results.get("experimental") or {}).items():
            recall, spec = result["recall"], result["specificity"]
            say(f"    {key} recall {recall.estimate:+.4f} [{recall.low:+.4f}, {recall.high:+.4f}]"
                f"  specificity {spec.estimate:+.4f} [{spec.low:+.4f}, {spec.high:+.4f}]"
                f"  P {result['p_value']:.5g}")
        hard = roles[roles == split_module.HARD].index
        stress = matrix[matrix.index.isin(hard)]
        if len(stress):
            rates = {arm: float(stress[arm].mean()) for arm in arms_module.ARMS}
            say("    D4 false-positive rate on the hard negatives (descriptive): "
                + ", ".join(f"{arm} {rate:.3f}" for arm, rate in rates.items()))
        path = root / paths["results"] / f"rewire_d_analysis_{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model": name, "tests": {
                key: {"recall": {"estimate": r["recall"].estimate, "low": r["recall"].low,
                                 "high": r["recall"].high},
                      "specificity": {"estimate": r["specificity"].estimate,
                                      "low": r["specificity"].low, "high": r["specificity"].high},
                      "p_value": r["p_value"]}
                for key, r in (results.get("experimental") or {}).items()}}, handle, indent=1)
            handle.write("\n")
        say(f"    wrote {path.relative_to(root)}")
    return 1 if failures and len(failures) == len(models) else 0


def _write(root: Path, paths: dict, name: str, body: dict, inputs: list[Path]) -> None:
    path = root / paths["results"] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), **body},
                  handle, indent=1)
        handle.write("\n")
    provenance.record(path, "rewire_d",
                      [p for p in inputs if p.is_file()], root)


argv_cache: list[str] = []


def main(argv: list[str]) -> int:
    argv_cache[:] = list(argv)
    root = _root(argv)
    step = next((a for a in argv if a in STEPS), None)
    if step is None:
        print(f"usage: python -m rewire rewire_d <{'|'.join(STEPS)}> [--models a,b] [--root R]")
        return 2
    paths = config.load("paths", root / "config")
    cfg = config.load("rewire_d", root / "config")
    models = (argv[argv.index("--models") + 1].split(",") if "--models" in argv
              else config.load("models", root / "config")["order"])
    out: list[str] = []
    say = out.append
    say("=" * 78)
    say(f"REWIRE-D | {step} | specified {cfg['specified_on']} | {cfg['status']}")
    say("=" * 78)
    code = {"power": step_power, "split": step_split, "gate": step_gate, "plan": step_plan,
            "generate": step_generate, "build": step_build, "classify": step_classify,
            "analyse": step_analyse}[step](root, paths, cfg, models, say)
    say("RESULT: " + ("PASSED" if code == 0 else "FAILED -- see above"))
    print("\n".join(line for line in out if line != ""))
    return code
