"""python -m rewire smoke: the whole pipeline on synthetic data with the mock
model, in minutes (Plan, Smoke test).

READS config/smoke.yaml, config/analysis.yaml, prompts/ and lists/. WRITES
only under artifacts/smoke/ (a scratch tree it creates) and
results/smoke_report.json. It never reads the sample, the master file or a
transcript.

It passes only if: the planted recall gain of the cue-file test is recovered
within tolerance and T1 holds; a planted specificity loss beyond the margin
makes T1 fail and T2-T6 are then not tested; failed outputs are retried,
recorded and scored as missing; a second run of the same grid repeats no
settled call; and every output file it names exists with its provenance.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from rewire import config, provenance
from rewire.analysis import confirmatory
from rewire.design import lists, prompts
from rewire.run import clients, grid
from rewire.run.mock import MockModel
from rewire.run.runner import MISSING, VALID, Runner
from rewire.score import scores


def _study(root: Path, smoke: dict, seed: int):
    tests_dir = root / "tests"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    import synthetic  # the generator lives with the tests
    return synthetic.make_study(smoke, seed), synthetic


def run_model(name: str, settings: dict, study, synthetic, templates: dict, guidance: list[str],
              filler: list[str], labels: tuple[str, str], run_cfg: dict, smoke: dict, seed: int,
              scratch: Path) -> tuple[pd.DataFrame, dict, int]:
    """Classify the synthetic study with one mock configuration; return scores, counts, calls repeated."""
    model = MockModel(name, settings, study.truth, seed)
    client = clients.MockClient(model, labels)
    primary_ids = [v["video_id"] for v in study.videos]
    by_id = {v["video_id"]: v for v in study.videos}
    parts = grid.build(name, primary_ids, [], primary_ids[:smoke["manipulation_videos"]], [], smoke["runs"], seed)
    needed = {part: calls for part, calls in parts.items() if part in ("main", "transcript_removed")}

    def prompt_for(call: grid.Call) -> str:
        video = dict(by_id[call.video_id])
        if call.input_mode == "without_transcript":
            video["input_text"] = video["input_text"].rsplit("\nTranscript:", 1)[0] + "\nTranscript: "
        return prompts.build_all(synthetic.for_prompt(video), templates, study.cues, guidance, filler)[call.prompt]

    def complete(call: grid.Call, attempt: int) -> clients.Response:
        prompt_for(call)                                     # the prompt is built for every call, as in a real run
        return client.complete_call(call.video_id, call.prompt, call.run, attempt)

    runner = Runner(name, complete, prompt_for, labels, run_cfg, scratch / f"calls_{name}.jsonl",
                    scratch / "progress.log", sleep=lambda s: None)
    counts = {}
    for part, calls in needed.items():
        counts[part] = runner.run_part(calls, part, every=10 ** 6)
    repeated = sum(runner.run_part(calls, part, every=10 ** 6)[VALID] for part, calls in needed.items())
    table = scores.from_attempts(runner.attempts, labels[0])
    return table, counts, repeated


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    smoke = config.load("smoke", root / "config")
    analysis = config.load("analysis", root / "config")
    run_cfg = config.load("run", root / "config")
    seed = config.load("study", root / "config")["seed"]
    smoke_analysis = {**analysis, "bootstrap_replicates": smoke["bootstrap_replicates"],
                      "bootstrap_chunk": smoke["bootstrap_chunk"], "permutations": smoke["permutations"]}
    run_cfg = {**run_cfg, "attempts_cap": smoke["attempts_cap"]}
    templates = prompts.load_templates(root / "prompts" / "templates.yaml")
    labels = (templates["labels"]["positive"], templates["labels"]["negative"])
    guidance = lists.load_items(root / "lists" / "generic_guidance.txt")[:smoke["k_items"]]
    filler = lists.load_items(root / "lists" / "neutral_filler.txt")[:smoke["k_items"]]
    study, synthetic = _study(root, smoke, seed)
    scratch = root / "artifacts" / "smoke"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)

    videos = pd.DataFrame([{"video_id": v["video_id"], "stratum": v["stratum"].lower(), "channel_id": v["channel"],
                            "label": v["label"], "country": v["country"].lower()} for v in study.videos])
    distance = pd.Series({c.lower(): i / len(study.countries) for i, c in enumerate(study.countries)})
    out, failures = [], []
    say = out.append

    def check(name, ok, detail=""):
        say(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    scenarios = {"A": smoke["mock"], "B": {**smoke["mock"], "false_positive_loss": smoke["planted_specificity_loss"]}}
    report = {}
    for scenario, settings in scenarios.items():
        say(f"[{scenario}] scenario {scenario}: " + ("planted recall gain" if scenario == "A"
                                                    else "planted specificity loss beyond the margin"))
        table, counts, repeated = run_model(f"mock{scenario}", settings, study, synthetic, templates,
                                            guidance, filler, labels, run_cfg, smoke, seed, scratch)
        matrix = scores.matrix(table, "main", "with_transcript")
        experimental = confirmatory.paired_tests(videos, matrix, smoke_analysis, seed)
        observational = confirmatory.observational_tests(videos, matrix, distance, smoke_analysis, seed)
        t1 = experimental["T1"]
        planted = settings["recall"]["full_rewire"] - settings["recall"]["generic_guidance"]
        say(f"  calls: " + "; ".join(f"{p} valid {c[VALID]} missing {c[MISSING]}" for p, c in counts.items()))
        say(f"  T1 recall difference {t1['recall'].estimate:.3f} (planted {planted:.3f}), "
            f"specificity difference {t1['specificity'].estimate:.3f}, P {t1['p_value']:.4f}")
        if scenario == "A":
            check("planted recall gain recovered within tolerance",
                  abs(t1["recall"].estimate - planted) < smoke["tolerance"]["recall_gain"])
            check("T1 holds", t1["decision"].holds)
            check("T2-T6 tested after T1 holds", all(experimental[n]["decision"].tested for n in ("T2", "T3", "T4", "T5", "T6")))
            always_invalid = {v["video_id"] for v in study.videos
                              if MockModel("x", settings, study.truth, seed)._always_invalid(v["video_id"])}
            missing_scores = set(matrix.index[matrix["plain"].isna()])
            check("videos whose output is never valid are scored missing, no others",
                  missing_scores == always_invalid, f"{len(missing_scores)} missing, {len(always_invalid)} planted")
            check("a second pass repeats no settled call", repeated == 0, f"{repeated} repeated")
            check("observational tests computed", observational["T7"]["p_value"] is not None
                  and observational["T8"]["p_value"] is not None)
        else:
            check("T1 fails under the planted specificity loss", not t1["decision"].holds)
            check("T2-T6 not tested when T1 fails",
                  not any(experimental[n]["decision"].tested for n in ("T2", "T3", "T4", "T5", "T6")))
        rows = confirmatory.summary_rows(f"mock{scenario}", experimental, observational)
        pd.DataFrame(rows).to_csv(scratch / f"tests_{scenario}.csv", index=False)
        table.to_parquet(scratch / f"scores_{scenario}.parquet", index=False)
        report[scenario] = {"counts": counts, "repeated": repeated,
                            "T1": {"recall": t1["recall"].estimate, "specificity": t1["specificity"].estimate,
                                   "p": t1["p_value"], "holds": t1["decision"].holds}}
    say("[C] Output files")
    for name in ("tests_A.csv", "tests_B.csv", "scores_A.parquet", "scores_B.parquet", "calls_mockA.jsonl"):
        path = scratch / name
        ok = path.is_file() and path.stat().st_size > 0
        if ok and name.endswith(".csv"):
            provenance.record(path, "smoke", [root / "config" / "smoke.yaml"], root)
            ok = path.with_name(name + ".provenance.json").is_file()
        check(f"{name} exists" + (" with provenance" if name.endswith(".csv") else ""), ok)
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "smoke_report.json", "w", encoding="utf-8") as handle:
        json.dump({"failures": failures, "scenarios": report}, handle, indent=1, default=str)
        handle.write("\n")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0
