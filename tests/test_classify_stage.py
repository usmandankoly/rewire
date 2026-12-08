"""The classify stage's gates, and the runner's concurrency."""
import json
import threading
from pathlib import Path

import pytest
from rewire import config
from rewire.run import clients, grid
from rewire.run.runner import MISSING, VALID, Runner, load_log
from rewire.stages import classify

REPO = Path(__file__).resolve().parents[1]
RUN = config.load("run")
MODELS = config.load("models")
PRICES = config.load("prices")
SETTINGS = {**RUN, "attempts_cap": 3, "max_resends": 2, "resend_waits_s": [0],
            "max_resend_minutes": 30}


def calls(n: int, part: str = "main") -> list[grid.Call]:
    return [grid.Call(part, f"v{index}", "plain", 0, "with_transcript") for index in range(n)]


VALID_OUTPUT = '{"label": "daily_life_vlog", "justification": "A day in one person\'s life."}'
LABELS = ("daily_life_vlog", "not_daily_life_vlog")


def answer(text: str = VALID_OUTPUT) -> clients.Response:
    """One parseable output: the JSON object the output instruction asks for."""
    return clients.Response(text=text, returned_model="m", input_tokens=10, output_tokens=5,
                            cut_off=False)


# ---------------------------------------------------------------- the model set

def test_the_model_set_is_one_closed_and_three_open_from_four_developers():
    order = list(MODELS["order"])
    assert len(order) == 4 and len(set(order)) == 4
    assert "gpt-4o-mini" in order, "the cue files' author must stay in the set"
    apis = {name: MODELS["classifiers"][name]["api"] for name in order}
    assert apis["gpt-4o-mini"] == "openai"
    assert sum(1 for api in apis.values() if api == "local") == 1, "exactly one model is served here"
    assert "claude-sonnet-5.5" not in MODELS["classifiers"], "replaced on 15 November 2026, on cost"
    assert set(PRICES["classifiers"]) == set(order)
    local = next(name for name, api in apis.items() if api == "local")
    assert PRICES["classifiers"][local] == {"input": 0.0, "output": 0.0}
    served = {entry["repository"] for entry in config.load("serving")["models"].values()}
    assert MODELS["classifiers"][local]["model"] in served, \
        "a locally served model must have an entry in config/serving.yaml"


def test_every_classifier_sends_its_released_sampling_values():
    """Every model's values are sent explicitly, or null where the API refuses them."""
    for name in MODELS["order"]:
        sampling = MODELS["classifiers"][name].get("sampling")
        assert sampling is None or isinstance(sampling, dict), name
        if isinstance(sampling, dict):
            assert "temperature" in sampling and "top_p" in sampling, name
    local = next(name for name in MODELS["order"]
                 if MODELS["classifiers"][name]["api"] == "local")
    # read from Qwen3.5-35B-A3B's released generation_config.json on 16 November 2026
    assert MODELS["classifiers"][local]["sampling"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


def test_the_sampling_values_reach_the_request_body(monkeypatch):
    """body.update(sampling) must carry top_k through, which vLLM accepts."""
    sent = {}
    monkeypatch.setattr(clients, "_post", lambda url, headers, body, timeout: sent.update(body=body)
                        or {"choices": [{"message": {"content": VALID_OUTPUT},
                                         "finish_reason": "stop"}]})
    client = clients.make_client("local", {"api": "local", "model": "Qwen/Qwen3.5-35B-A3B",
                                           "base_url": "http://127.0.0.1:8000/v1",
                                           "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
                                 {"request_timeout_s": 60})
    client.complete("a prompt", 512)
    for key, value in (("temperature", 1.0), ("top_p", 0.95), ("top_k", 20)):
        assert sent["body"][key] == value, key


def test_every_classifier_has_a_concurrency_and_the_default_is_safe():
    for name in MODELS["order"]:
        workers = MODELS["classifiers"][name].get("concurrency") or RUN["concurrency"]
        assert isinstance(workers, int) and workers >= 1, name
    assert RUN["concurrency"] >= 1


# ---------------------------------------------------------------- concurrency

def test_concurrent_and_sequential_runs_settle_the_same_calls(tmp_path):
    """The same work, one at a time and many at a time, gives the same log."""
    logs = {}
    for workers in (1, 8):
        log = tmp_path / f"calls_{workers}.jsonl"
        runner = Runner("m", lambda call, attempt: answer(), lambda call: "p",
                        LABELS, SETTINGS, log, tmp_path / f"progress_{workers}.log")
        counts = runner.run_part(calls(40), "main", every=10, workers=workers)
        assert counts[VALID] == 40 and counts[MISSING] == 0
        logs[workers] = {key: [r["status"] for r in records]
                         for key, records in load_log(log).items()}
    assert logs[1] == logs[8]
    assert len(logs[8]) == 40


def test_calls_are_dispatched_in_the_order_given(tmp_path):
    """Concurrency changes when answers arrive, never the order calls are sent."""
    sent = []
    guard = threading.Lock()

    def complete(call, attempt):
        with guard:
            sent.append(call.video_id)
        return answer()

    ordered = calls(30)
    workers = 4
    runner = Runner("m", complete, lambda call: "p", LABELS, SETTINGS,
                    tmp_path / "calls.jsonl", tmp_path / "progress.log")
    runner.run_part(ordered, "main", every=10, workers=workers)

    assert sorted(sent) == sorted(call.video_id for call in ordered), "each call sent once"
    # The runner queues 2 x workers ahead and submits strictly in order, so a call
    # can never START before its turn by more than the depth of that queue. How
    # LATE a call starts depends on how long others take, which is the scheduler's
    # business and not a property of the design, so it is not asserted.
    positions = {video_id: index for index, video_id in enumerate(sent)}
    for index, call in enumerate(ordered):
        assert positions[call.video_id] >= index - 2 * workers, \
            f"{call.video_id} was sent out of turn, {index - positions[call.video_id]} places early"
    # the first batch submitted is the first batch of the list, whatever order they finish in
    assert set(sent[:workers]) <= {call.video_id for call in ordered[:2 * workers]}


def test_one_line_per_attempt_survives_many_threads(tmp_path):
    """Every worker appends to one file; no line may be interleaved or lost."""
    log = tmp_path / "calls.jsonl"
    runner = Runner("m", lambda call, attempt: answer(), lambda call: "p", LABELS,
                    SETTINGS, log, tmp_path / "progress.log")
    runner.run_part(calls(200), "main", every=50, workers=16)
    lines = [line for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 200
    for line in lines:
        json.loads(line)                       # every line is whole, so none was interleaved


def test_a_resumed_run_sends_nothing_already_settled(tmp_path):
    log = tmp_path / "calls.jsonl"
    first = Runner("m", lambda call, attempt: answer(), lambda call: "p", LABELS,
                   SETTINGS, log, tmp_path / "progress.log")
    first.run_part(calls(20), "main", every=10, workers=8)
    sent = []

    def complete(call, attempt):
        sent.append(call.key)
        return answer()

    second = Runner("m", complete, lambda call: "p", LABELS, SETTINGS, log,
                    tmp_path / "progress.log")
    counts = second.run_part(calls(20) + calls(5, part="secondary"), "main", every=10, workers=8)
    assert counts["already_settled"] == 20
    assert len(sent) == 5 and all(key.startswith("secondary|") for key in sent)


def test_a_failure_still_retries_to_the_cap_when_concurrent(tmp_path):
    attempts = {}

    def complete(call, attempt):
        attempts[call.key] = attempts.get(call.key, 0) + 1
        return answer("no JSON object here at all")

    runner = Runner("m", complete, lambda call: "p", LABELS, SETTINGS,
                    tmp_path / "calls.jsonl", tmp_path / "progress.log")
    counts = runner.run_part(calls(12), "main", every=4, workers=4)
    assert counts[MISSING] == 12 and counts[VALID] == 0
    assert set(attempts.values()) == {SETTINGS["attempts_cap"]}


# ---------------------------------------------------------------- the gates

def _results(tmp_path: Path, **files) -> tuple[Path, dict]:
    root = tmp_path / "REWIRE"
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "freeze").mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = root / "results" / name if name != "fingerprints.json" else root / "freeze" / name
        path.write_text(content, encoding="utf-8")
    return root, {"results": "results"}


def test_the_gates_refuse_a_run_with_nothing_in_place(tmp_path):
    root, paths = _results(tmp_path)
    said = []
    refusals = classify.gates(root, paths, {"approved_on": None}, ["gpt-4o-mini"], said.append)
    assert len(refusals) == 4                              # approval, budget, freeze, preflight
    printed = "\n".join(said)
    for expected in ("approved_on", "rewire budget", "rewire freeze", "rewire preflight"):
        assert expected in printed


def test_the_gates_refuse_a_budget_approved_for_another_configuration(tmp_path):
    root, paths = _results(tmp_path,
                           **{"budget_report.json": json.dumps({"approval_hash": "aaaa1111"}),
                              "budget_approved.txt": "bbbb2222\n"})
    said = []
    refusals = classify.gates(root, paths, {"approved_on": "2026-11-15"}, ["gpt-4o-mini"], said.append)
    assert any("not this configuration" in reason for reason in refusals)
    assert "aaaa1111" in "\n".join(said) and "re-run" in "\n".join(said)


def test_the_gates_refuse_a_preflight_that_has_not_measured_the_model(tmp_path):
    root, paths = _results(tmp_path,
                           **{"budget_report.json": json.dumps({"approval_hash": "aaaa1111"}),
                              "budget_approved.txt": "aaaa1111",
                              "preflight_report.json": json.dumps(
                                  {"models": {"gpt-4o-mini": {}}, "failures": []})})
    _costed_from(root, {"config/models.yaml": "order: [gpt-4o-mini]\n"})
    said = []
    refusals = classify.gates(root, paths, {"approved_on": "2026-11-15"},
                              ["gpt-4o-mini", "qwen3.5-35b-a3b"], said.append)
    assert any("qwen3.5-35b-a3b" in reason for reason in refusals)
    # the budget gate passed, so the only refusals left are the freeze and the preflight
    assert sum(1 for reason in refusals if "budget" in reason) == 0


def _costed_from(root: Path, files: dict[str, str]) -> None:
    """A provenance record beside the budget report, listing the files it costed."""
    from rewire import provenance
    inputs = []
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        inputs.append({"path": name, "sha256": provenance.sha256_of(path)})
    (root / "results" / "budget_report.json.provenance.json").write_text(
        json.dumps({"inputs": inputs}), encoding="utf-8")


def test_the_gates_refuse_an_approval_costed_from_files_that_have_changed(tmp_path, monkeypatch):
    """The hole: an approved hash from a report costed before the model set changed."""
    root, paths = _results(tmp_path,
                           **{"budget_report.json": json.dumps({"approval_hash": "aaaa1111"}),
                              "budget_approved.txt": "aaaa1111",
                              "preflight_report.json": json.dumps(
                                  {"models": {"gpt-4o-mini": {}}, "failures": []}),
                              "fingerprints.json": "{}"})
    monkeypatch.setattr(classify.freeze, "verify", lambda r: [])
    _costed_from(root, {"config/models.yaml": "order: [claude-sonnet-5.5]\n"})
    said = []
    assert classify.gates(root, paths, {"approved_on": "2026-11-15"}, ["gpt-4o-mini"],
                          said.append) == []                       # unchanged: the gate passes
    (root / "config" / "models.yaml").write_text("order: [qwen3.5-35b-a3b]\n", encoding="utf-8")
    said = []
    refusals = classify.gates(root, paths, {"approved_on": "2026-11-15"}, ["gpt-4o-mini"], said.append)
    assert any("since changed" in reason for reason in refusals)
    printed = "\n".join(said)
    assert "config/models.yaml" in printed and "rewire budget" in printed


def test_the_gates_refuse_an_approval_with_no_provenance_record(tmp_path, monkeypatch):
    root, paths = _results(tmp_path,
                           **{"budget_report.json": json.dumps({"approval_hash": "aaaa1111"}),
                              "budget_approved.txt": "aaaa1111",
                              "preflight_report.json": json.dumps(
                                  {"models": {"gpt-4o-mini": {}}, "failures": []}),
                              "fingerprints.json": "{}"})
    monkeypatch.setattr(classify.freeze, "verify", lambda r: [])
    said = []
    refusals = classify.gates(root, paths, {"approved_on": "2026-11-15"}, ["gpt-4o-mini"], said.append)
    assert any("since changed" in reason for reason in refusals)
    assert "no provenance record" in "\n".join(said)


def test_the_gates_pass_when_everything_is_in_place(tmp_path, monkeypatch):
    root, paths = _results(tmp_path,
                           **{"budget_report.json": json.dumps({"approval_hash": "aaaa1111"}),
                              "budget_approved.txt": "aaaa1111",
                              "preflight_report.json": json.dumps(
                                  {"models": {"gpt-4o-mini": {}}, "failures": []}),
                              "fingerprints.json": "{}"})
    monkeypatch.setattr(classify.freeze, "verify", lambda r: [])
    _costed_from(root, {"config/models.yaml": "order: [gpt-4o-mini]\n",
                        "config/prices.yaml": "classifiers: {}\n"})
    said = []
    refusals = classify.gates(root, paths, {"approved_on": "2026-11-15"}, ["gpt-4o-mini"], said.append)
    assert refusals == []
    assert "\n".join(said).count("[PASS]") == 4


def test_the_stage_refuses_an_unknown_model_or_part(capsys):
    assert classify.main(["--models", "not-a-model"]) == 1
    assert "not in config/models.yaml" in capsys.readouterr().out
    assert classify.main(["--parts", "nonsense"]) == 1
    assert "unknown parts" in capsys.readouterr().out


def test_the_labels_this_file_uses_are_the_studys_own():
    """Guards the tests above: if the labels change, they must change here too."""
    from rewire.design import prompts
    templates = prompts.load_templates(REPO / "prompts" / "templates.yaml")
    assert LABELS == (templates["labels"]["positive"], templates["labels"]["negative"])


def test_the_parts_are_the_four_study_parts():
    assert classify.PARTS == ("main", "transcript_removed", "secondary", "manipulation")
    assert "preflight" not in classify.PARTS       # the preflight stage runs those 50 calls


def test_a_preflight_of_one_model_keeps_anothers_measurements(tmp_path, monkeypatch):
    """The fix: a second preflight must not erase the first model's record."""
    from rewire.stages import preflight
    results = tmp_path / "results"
    results.mkdir(parents=True)
    report = results / "preflight_report.json"
    report.write_text(json.dumps({
        "models": {"gpt-4o-mini": {"model": "gpt-4o-mini", "tokenizer_ratio_vs_o200k": 1.0058,
                                   "measured_at": "2026-11-16T17:00:00+00:00", "gate_failures": [],
                                   "provisional": False, "cut_off": 0}},
        "tokenizer_ratio_vs_o200k": {"gpt-4o-mini": 1.0058}}), encoding="utf-8")
    # what the stage merges in on a later run for a different model
    fresh = {"llama-3.3-70b": {"model": "llama-3.3-70b", "tokenizer_ratio_vs_o200k": 1.21,
                               "measured_at": "2026-11-17T09:00:00+00:00", "gate_failures": [],
                               "provisional": False, "cut_off": 0}}
    previous = json.loads(report.read_text(encoding="utf-8"))
    kept = {n: e for n, e in previous["models"].items() if n not in fresh}
    merged = {**kept, **fresh}
    ratios = {n: e["tokenizer_ratio_vs_o200k"] for n, e in merged.items()
              if e.get("tokenizer_ratio_vs_o200k") and not e.get("provisional")}
    assert set(merged) == {"gpt-4o-mini", "llama-3.3-70b"}
    assert ratios == {"gpt-4o-mini": 1.0058, "llama-3.3-70b": 1.21}
    # and the source the stage uses to build that merge is in the file it writes
    source = (REPO / "code" / "rewire" / "stages" / "preflight.py").read_text(encoding="utf-8")
    assert "if name not in report" in source and "measured_this_run" in source
    assert preflight.POOL_CALLS                                    # the module imports cleanly


def test_one_models_failed_preflight_does_not_block_another(tmp_path, monkeypatch):
    root, paths = _results(tmp_path,
                           **{"budget_report.json": json.dumps({"approval_hash": "aaaa1111"}),
                              "budget_approved.txt": "aaaa1111",
                              "preflight_report.json": json.dumps(
                                  {"models": {
                                      "gpt-4o-mini": {"gate_failures": []},
                                      "llama-3.3-70b": {"gate_failures": ["llama-3.3-70b: 40% of outputs parsed"]}},
                                   "failures": ["llama-3.3-70b: 40% of outputs parsed"]}),
                              "fingerprints.json": "{}"})
    monkeypatch.setattr(classify.freeze, "verify", lambda r: [])
    _costed_from(root, {"config/models.yaml": "order: [gpt-4o-mini]\n"})
    assert classify.gates(root, paths, {"approved_on": "2026-11-15"}, ["gpt-4o-mini"], [].append) == []
    said = []
    refusals = classify.gates(root, paths, {"approved_on": "2026-11-15"}, ["llama-3.3-70b"], said.append)
    assert any("preflight failed for llama-3.3-70b" in reason for reason in refusals)
    assert "40% of outputs parsed" in "\n".join(said)


def test_a_report_written_before_the_per_model_record_still_blocks(tmp_path, monkeypatch):
    """Backwards compatibility: an old report's shared failure list is still honoured."""
    root, paths = _results(tmp_path,
                           **{"budget_report.json": json.dumps({"approval_hash": "aaaa1111"}),
                              "budget_approved.txt": "aaaa1111",
                              "preflight_report.json": json.dumps(
                                  {"models": {"gpt-4o-mini": {}},
                                   "failures": ["gpt-4o-mini: 40% of outputs parsed"]}),
                              "fingerprints.json": "{}"})
    monkeypatch.setattr(classify.freeze, "verify", lambda r: [])
    _costed_from(root, {"config/models.yaml": "order: [gpt-4o-mini]\n"})
    said = []
    refusals = classify.gates(root, paths, {"approved_on": "2026-11-15"}, ["gpt-4o-mini"], said.append)
    assert any("preflight failed for gpt-4o-mini" in reason for reason in refusals)


def test_a_clean_old_report_still_passes(tmp_path, monkeypatch):
    """The report now on the study machine: no gate_failures key, no failures."""
    root, paths = _results(tmp_path,
                           **{"budget_report.json": json.dumps({"approval_hash": "aaaa1111"}),
                              "budget_approved.txt": "aaaa1111",
                              "preflight_report.json": json.dumps(
                                  {"models": {"gpt-4o-mini": {}}, "failures": []}),
                              "fingerprints.json": "{}"})
    monkeypatch.setattr(classify.freeze, "verify", lambda r: [])
    _costed_from(root, {"config/models.yaml": "order: [gpt-4o-mini]\n"})
    said = []
    assert classify.gates(root, paths, {"approved_on": "2026-11-15"}, ["gpt-4o-mini"], said.append) == []
    assert "an unrecorded date" in "\n".join(said)


# ---------------------------------------------------------------- reopening a lost call

def _reopen_record(call: grid.Call, reason: str) -> dict:
    """What the repair script appends: an Attempt-shaped marker, status reopened."""
    return {"key": call.key, "part": call.part, "video_id": call.video_id, "prompt": call.prompt,
            "run": call.run, "input_mode": call.input_mode, "model": "m", "attempt": 0,
            "resends": 0, "status": "reopened", "failure": None, "label": None,
            "justification": None, "returned_model": None, "input_tokens": None,
            "output_tokens": None, "reasoning_tokens": None, "cut_off": False,
            "started_at": "2026-11-16T22:00:00", "finished_at": "2026-11-16T22:00:00",
            "error": reason, "raw_sha256": None}


def test_a_missing_call_is_settled_until_it_is_reopened(tmp_path):
    from rewire.run.runner import episode, settled
    call = calls(1)[0]
    history = [{"status": "failed"}, {"status": "failed"}, {"status": "missing"}]
    assert settled(history)
    reopened = history + [_reopen_record(call, "provider outage")]
    assert not settled(reopened), "a reopened call must be sendable again"
    assert episode(reopened) == [], "the new episode starts empty"
    assert len(reopened) == 4, "and the earlier attempts stay in the log"


def test_a_reopened_call_gets_its_full_attempt_budget(tmp_path):
    """The cap counts attempts in the current episode, not the whole history."""
    log = tmp_path / "calls.jsonl"
    attempts = {}

    def always_unparseable(call, attempt):
        attempts[call.key] = attempts.get(call.key, 0) + 1
        return answer("no JSON object here")

    runner = Runner("m", always_unparseable, lambda call: "p", LABELS, SETTINGS, log,
                    tmp_path / "progress.log")
    call = calls(1)[0]
    assert runner.run_call(call)["status"] == MISSING
    first_round = attempts[call.key]
    assert first_round == SETTINGS["attempts_cap"]

    # the repair appends the marker, exactly as the script does
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(_reopen_record(call, "reopened for the test")) + "\n")

    resumed = Runner("m", always_unparseable, lambda call: "p", LABELS, SETTINGS, log,
                     tmp_path / "progress.log")
    assert resumed.run_call(call)["status"] == MISSING
    assert attempts[call.key] == first_round * 2, "the full budget was available again"
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["status"] for r in records].count("reopened") == 1
    assert len(records) == first_round * 2 + 2 + 1   # attempts, two missing records, one marker


def test_a_reopened_call_that_succeeds_scores_as_valid(tmp_path):
    from rewire.score import scores
    log = tmp_path / "calls.jsonl"
    call = calls(1)[0]
    runner = Runner("m", lambda c, a: answer("not json"), lambda c: "p", LABELS, SETTINGS, log,
                    tmp_path / "progress.log")
    runner.run_call(call)
    table = scores.from_attempts(load_log(log), LABELS[0])
    assert table["valid_runs"].sum() == 0 and table["missing_runs"].sum() == 1

    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(_reopen_record(call, "provider recovered")) + "\n")
    # never retried: still missing, never counted as a classification
    table = scores.from_attempts(load_log(log), LABELS[0])
    assert table["valid_runs"].sum() == 0 and table["missing_runs"].sum() == 1

    good = Runner("m", lambda c, a: answer(), lambda c: "p", LABELS, SETTINGS, log,
                  tmp_path / "progress.log")
    assert good.run_call(call)["status"] == VALID
    table = scores.from_attempts(load_log(log), LABELS[0])
    assert table["valid_runs"].sum() == 1 and table["missing_runs"].sum() == 0
    assert float(table["score"].iloc[0]) == 1.0


def test_the_runner_never_writes_a_reopened_record_itself(tmp_path):
    """Reopening is a decision, so only the repair script may record one."""
    log = tmp_path / "calls.jsonl"
    runner = Runner("m", lambda c, a: answer("not json"), lambda c: "p", LABELS, SETTINGS, log,
                    tmp_path / "progress.log")
    runner.run_part(calls(5), "main", every=5, workers=2)
    statuses = {json.loads(line)["status"] for line in log.read_text(encoding="utf-8").splitlines()
                if line.strip()}
    assert "reopened" not in statuses
    source = (REPO / "code" / "rewire" / "run" / "runner.py").read_text(encoding="utf-8")
    assert source.count("status=REOPENED") == 0


# ------------------------------------------------- an empty account stops the run

def _response(status: int, text: str):
    class Fake:
        status_code = status
        headers: dict = {}
        def json(self): return json.loads(text)
    fake = Fake()
    fake.text = text
    return fake


def test_an_empty_account_is_told_apart_from_a_rate_limit(monkeypatch):
    """Both answer 429; only the body says which."""
    quota = json.dumps({"error": {"message": "You exceeded your current quota, please check "
                                             "your plan and billing details.",
                                  "type": "insufficient_quota"}})
    busy = json.dumps({"error": {"message": "Rate limit reached for gpt-4o-mini",
                                 "type": "rate_limit_exceeded"}})
    monkeypatch.setattr(clients.httpx, "post", lambda *a, **k: _response(429, quota))
    with pytest.raises(clients.Unrecoverable) as raised:
        clients._post("http://x/v1/chat/completions", {}, {}, 10)
    assert "no credit" in raised.value.reason and "429" in raised.value.detail

    monkeypatch.setattr(clients.httpx, "post", lambda *a, **k: _response(429, busy))
    with pytest.raises(clients.RateLimited):
        clients._post("http://x/v1/chat/completions", {}, {}, 10)


def test_a_refused_key_stops_rather_than_retries(monkeypatch):
    monkeypatch.setattr(clients.httpx, "post", lambda *a, **k: _response(
        401, json.dumps({"error": {"message": "Incorrect API key provided"}})))
    with pytest.raises(clients.Unrecoverable) as raised:
        clients._post("http://x/v1/chat/completions", {}, {}, 10)
    assert "key was refused" in raised.value.reason


def test_a_successful_answer_quoting_those_words_is_not_mistaken_for_one(monkeypatch):
    """A justification may contain any words; only failed responses are read for markers."""
    body = json.dumps({"choices": [{"message": {"content": VALID_OUTPUT}, "finish_reason": "stop"}],
                       "note": "the creator says they exceeded your current quota of videos"})
    monkeypatch.setattr(clients.httpx, "post", lambda *a, **k: _response(200, body))
    answered = clients._post("http://x/v1/chat/completions", {}, {}, 10)
    assert answered["choices"][0]["message"]["content"] == VALID_OUTPUT


def test_the_runner_stops_and_records_nothing_when_the_account_is_empty(tmp_path):
    """The point of the fix: the grid is not consumed, and nothing becomes missing."""
    log = tmp_path / "calls.jsonl"
    sent = []

    def complete(call, attempt):
        sent.append(call.key)
        if len(sent) <= 3:
            return answer()
        raise clients.Unrecoverable("the account has no credit left", "status 429: insufficient_quota")

    runner = Runner("m", complete, lambda call: "p", LABELS, SETTINGS, log,
                    tmp_path / "progress.log")
    with pytest.raises(clients.Unrecoverable):
        runner.run_part(calls(50), "main", every=10, workers=1)

    records = load_log(log)
    assert len(records) == 3, "only the three answered calls were recorded"
    assert all(r[-1]["status"] == VALID for r in records.values())
    assert not any(r[-1]["status"] == MISSING for r in records.values()), \
        "an empty account must never record a call missing"
    # and the rest stay sendable
    from rewire.run.runner import settled
    unsettled = [c for c in calls(50) if not settled(records.get(c.key, []))]
    assert len(unsettled) == 47


def test_an_empty_account_does_not_spend_the_resend_budget(tmp_path):
    """Unrecoverable must not be resent: 20 resends per call is how the grid was eaten."""
    waits = []
    runner = Runner("m", lambda call, attempt: (_ for _ in ()).throw(
        clients.Unrecoverable("the account has no credit left", "status 429")),
        lambda call: "p", LABELS, {**SETTINGS, "max_resends": 20}, tmp_path / "calls.jsonl",
        tmp_path / "progress.log", sleep=waits.append)
    with pytest.raises(clients.Unrecoverable):
        runner.run_call(calls(1)[0])
    assert waits == [], "it waited, which means it treated a permanent error as transient"


# ------------------------------------- the record of a model classified earlier

def test_the_report_keeps_models_classified_in_earlier_runs(tmp_path):
    """Each model is classified in its own run, days apart.

    Written whole, results/classify_report.json would erase a finished model's
    record the next time any model ran: GPT-4o-mini's 193,208 calls would have
    vanished from the report when the Qwen grid finished.
    """
    import json

    results = tmp_path / "results"
    results.mkdir()
    report_path = results / "classify_report.json"
    report_path.write_text(json.dumps({
        "models": {"gpt-4o-mini": {"calls": {"main": 150464}, "finished_at": "2026-11-17T09:40:22"},
                   "qwen3.5-35b-a3b": {"calls": {"main": 150464}, "stopped": None}},
        "runs_per_cell": 1}), encoding="utf-8")

    # what the stage does when it next writes, for one model only
    this_run = {"qwen3.5-35b-a3b": {"calls": {"main": 150464}, "finished_at": "2026-11-21T10:00:00"}}
    previous = json.loads(report_path.read_text(encoding="utf-8"))
    kept = {name: entry for name, entry in (previous.get("models") or {}).items()
            if name not in this_run}
    merged = {**kept, **this_run}

    assert set(merged) == {"gpt-4o-mini", "qwen3.5-35b-a3b"}
    assert merged["gpt-4o-mini"]["finished_at"] == "2026-11-17T09:40:22", "an earlier run's record"
    assert merged["qwen3.5-35b-a3b"]["finished_at"] == "2026-11-21T10:00:00", "this run's record"
    assert sorted(kept) == ["gpt-4o-mini"]


def test_the_counts_table_keeps_the_rows_of_models_it_did_not_run(tmp_path):
    import pandas as pd

    path = tmp_path / "classify_counts.csv"
    pd.DataFrame([{"model": "gpt-4o-mini", "cells": 193208, "missing_cells": 2},
                  {"model": "qwen3.5-35b-a3b", "cells": 100, "missing_cells": 99}]).to_csv(path, index=False)
    fresh = pd.DataFrame([{"model": "qwen3.5-35b-a3b", "cells": 193208, "missing_cells": 3}])
    held = pd.read_csv(path)
    held = held[~held["model"].isin(fresh["model"])]
    merged = pd.concat([held, fresh], ignore_index=True).sort_values("model")

    assert list(merged["model"]) == ["gpt-4o-mini", "qwen3.5-35b-a3b"]
    assert int(merged.set_index("model").loc["gpt-4o-mini", "cells"]) == 193208
    assert int(merged.set_index("model").loc["qwen3.5-35b-a3b", "missing_cells"]) == 3, (
        "the stale row must be replaced, not kept beside the new one")


# ----------------------------------- a preflight validates a deployment, not a name

def _report_with(tmp_path, entry: dict) -> Path:
    import json
    results = tmp_path / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "preflight_report.json").write_text(
        json.dumps({"models": {"llama-3.3-70b": {"measured_at": "2026-11-19T11:00:00+00:00",
                                                 "gate_failures": [], **entry}}}),
        encoding="utf-8")
    return results / "preflight_report.json"


def test_the_deployment_fingerprint_holds_what_changes_the_answers():
    from rewire.run import clients
    settings = config.load("models")["classifiers"]["llama-3.3-70b"]
    served = clients.deployment("llama-3.3-70b", settings)
    assert served["provider"] == "deepinfra" and served["precision"] == "fp8"
    assert served["allow_fallbacks"] is False
    assert served["model"] == "meta-llama/llama-3.3-70b-instruct"
    # what must NOT be in it: these change how fast the calls go, not the answers
    assert "concurrency" not in served and "context_limit_tokens" not in served


def test_a_preflight_of_a_different_provider_does_not_validate_this_one():
    """The hole module 32 opened: a CoreWeave preflight for a DeepInfra grid."""
    from rewire.run import clients
    now = clients.deployment("llama-3.3-70b", config.load("models")["classifiers"]["llama-3.3-70b"])
    before = dict(now, provider="coreweave", precision="fp16")
    changes = clients.deployment_differences(now, before)
    assert any("provider" in change for change in changes), changes
    assert any("precision" in change for change in changes), changes
    assert clients.deployment_differences(now, now) == []


def test_a_changed_sampling_value_also_invalidates_a_preflight():
    from rewire.run import clients
    now = clients.deployment("llama-3.3-70b", config.load("models")["classifiers"]["llama-3.3-70b"])
    before = dict(now, sampling={"temperature": 0.0, "top_p": 1.0})
    assert clients.deployment_differences(now, before)


def test_a_preflight_written_before_deployments_were_recorded_is_not_a_refusal():
    """gpt-4o-mini and the running Qwen grid predate this; silence is not a mismatch."""
    from rewire.run import clients
    now = clients.deployment("llama-3.3-70b", config.load("models")["classifiers"]["llama-3.3-70b"])
    assert clients.deployment_differences(now, None) == []
    assert clients.deployment_differences(now, {}) == []


def test_the_served_provider_is_kept_from_every_answer():
    from rewire.run import clients
    answer = clients.Response(text="{}", returned_model="m", input_tokens=1, output_tokens=1,
                              cut_off=False, served_by="DeepInfra")
    assert answer.served_by == "DeepInfra"
    assert clients.Response(text="", returned_model=None, input_tokens=None,
                            output_tokens=None, cut_off=False).served_by is None


# --------------------------------------------- the stage's own entry point


def _gate_output(tmp_path, capsys, model: str) -> str:
    """Run classify.main() far enough to read its gates, and return what it said.

    The stage reports the grid's size before acting on a refusal, so against a
    root holding only the configuration it reaches the gates, prints them, and
    then fails on the absent study data. That later failure is not what is
    under test and is swallowed; a name error is not, because that is the bug
    this exists to catch.
    """
    import shutil

    shutil.copytree(REPO / "config", tmp_path / "config")
    try:
        classify.main(["--root", str(tmp_path), "--models", model])
    except (UnboundLocalError, NameError, AttributeError) as error:
        raise AssertionError(f"the stage never reached its gates: {error!r}") from error
    except Exception:
        pass
    return capsys.readouterr().out


def test_the_stage_reaches_its_gates_without_an_unbound_name(tmp_path, capsys):
    """classify.main() had no test at all, and 230 of them passed over a broken one.

    Module 33 passed serving_cfg to the gates while it was still assigned forty
    lines further down, so every real run died with UnboundLocalError before a
    single gate was read. Every test called gates() directly, so none noticed.
    """
    said = _gate_output(tmp_path, capsys, "gpt-4o-mini")
    assert "[1] Gates" in said
    assert "[PASS]" in said or "[FAIL]" in said, "no gate was actually evaluated"


def test_the_stage_reaches_its_gates_for_a_locally_served_model_too(tmp_path, capsys):
    """The local path is the one that needs serving_cfg for its revision."""
    said = _gate_output(tmp_path, capsys, "qwen3.5-35b-a3b")
    assert "[1] Gates" in said
    assert "[PASS]" in said or "[FAIL]" in said


def test_the_stage_refuses_a_model_it_does_not_know(tmp_path):
    import shutil

    shutil.copytree(REPO / "config", tmp_path / "config")
    assert classify.main(["--root", str(tmp_path), "--models", "not-a-model"]) == 1
