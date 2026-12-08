"""Local serving, the local client adapter, and the preflight's pool and measures."""
import json
import os
from pathlib import Path

import pandas as pd
import pytest
from rewire import config
from rewire.design import preflight_pool, prompts, subsets
from rewire.run import clients, serving
from rewire.stages import preflight, serve

REPO = Path(__file__).resolve().parents[1]
SERVING = config.load("serving")
STUDY = config.load("study")


# ---------------------------------------------------------------- serving

def test_serving_config_names_an_engine_and_a_repository_for_every_model():
    assert SERVING["engine"] == "vllm"
    assert SERVING["base_url"].startswith("http://127.0.0.1")
    assert SERVING["models"], "at least one model entry is needed to launch anything"
    for name, entry in SERVING["models"].items():
        assert entry["repository"], name
        assert "confirmed" in entry, f"{name} does not say whether it has been confirmed"


def test_no_model_claims_confirmation_without_a_record_from_this_machine():
    """`confirmed: true` is a claim about the machine, so a record must back it."""
    for name, entry in SERVING["models"].items():
        if not entry.get("confirmed"):
            continue
        record = REPO / "results" / f"serving_record_{name}.json"
        assert record.exists(), f"{name} claims confirmation but there is no serving record"
        held = json.loads(record.read_text(encoding="utf-8"))
        assert held["ready"], f"{name}: the record says the server never became ready"
        assert held["repository"] == entry["repository"], f"{name}: a different repository"
        assert held["revision_requested"] == entry.get("revision"), f"{name}: a different revision"
        assert held["engine_version"], f"{name}: the record carries no engine version"


def test_the_local_classifier_pins_the_weights_it_was_given():
    """The launch names a commit, so the record can say which weights answered."""
    revision = SERVING["models"]["qwen3.5-35b-a3b"].get("revision")
    assert isinstance(revision, str) and len(revision) == 40, revision
    assert all(character in "0123456789abcdef" for character in revision), revision
    argv = serving.launch_argv("qwen3.5-35b-a3b", SERVING)
    assert argv[argv.index("--revision") + 1] == revision


def test_launch_command_carries_every_setting_that_changes_the_outputs():
    argv = serving.launch_argv("gpt-oss-20b", SERVING)
    assert argv[0].endswith("vllm") and argv[1:3] == ["serve", "openai/gpt-oss-20b"]
    for flag in ("--host", "--port", "--max-model-len", "--gpu-memory-utilization",
                 "--max-num-seqs", "--served-model-name"):
        assert flag in argv
    assert "--quantization" not in argv          # pass_quantization is false: the checkpoint decides
    assert "--revision" not in argv              # no revision pinned yet


def test_the_server_is_started_from_the_environment_it_is_installed_in():
    """vLLM is in ~/vllm-venv, not in REWIRE's .venv, so a bare `vllm` would not run."""
    binary = serving.serving_binary(SERVING)
    assert binary.endswith("/vllm") and "~" not in binary, binary
    assert Path(binary).is_absolute(), "a relative path depends on where the stage was run from"
    assert serving.launch_argv("gpt-oss-20b", SERVING)[0] == binary
    python = serving.serving_python(SERVING)
    assert python.endswith("/python") and "~" not in python and Path(python).is_absolute(), python
    # Both must come from the same environment, or the version recorded is not the server's.
    assert str(Path(binary).parent) == str(Path(python).parent)
    # A configuration that names neither still works, so an older record stays readable.
    assert serving.serving_binary({}) == "vllm" and serving.serving_python({}) == "python3"


def test_the_engine_version_is_asked_of_the_serving_interpreter(monkeypatch):
    """The version in the record is the server's, not a null from REWIRE's own venv."""
    asked = []
    def fake_version(python="python3", run=None):
        asked.append(python)
        return "0.33.0" if python == serving.serving_python(SERVING) else None
    monkeypatch.setattr(serving, "engine_version", fake_version)
    lines = []
    serve.check(SERVING, lines.append)
    assert asked[0] == serving.serving_python(SERVING), asked
    assert any("0.33.0" in line for line in lines), lines


def test_the_memory_share_leaves_the_machine_room_to_live_in():
    """The GB10 shares one 128 GB pool between the GPU, the desktop and the compilers."""
    share = SERVING["defaults"]["gpu_memory_utilization"]
    visible_gib = 121.69                      # what vLLM measured on 17 November 2026
    weights_gib = 36.0e9 * 2 / 2**30          # 36.0B parameters at BF16
    claimed = share * visible_gib
    assert claimed > weights_gib + 8, (
        f"{claimed:.1f} GiB would not hold {weights_gib:.1f} GiB of weights and a usable cache")
    # The engine's own kernel build draws on what is left, and so does the desktop.
    # Two CUDA compilers at 5.2 GB were measured on 18 November 2026.
    assert visible_gib - claimed >= 30, (
        f"{visible_gib - claimed:.1f} GiB outside the engine is not enough for the machine "
        f"and a kernel build")


def test_the_launch_limits_how_many_compilers_the_engine_may_start():
    """Twenty-two CUDA compilers at once killed this machine three times."""
    environment = SERVING["environment"]
    jobs = int(environment["MAX_JOBS"])
    assert 1 <= jobs <= 4, f"MAX_JOBS={jobs} is not a limit worth having"
    # flashinfer passes ninja no -j at all unless MAX_JOBS is set, and ninja's
    # own default is one compiler per processor plus two.
    assert int(environment["FLASHINFER_NVCC_THREADS"]) == 1, (
        "each compiler must be single-threaded or the limit does not mean what it says")
    assert float(SERVING["min_available_gib"]) >= 20


def test_the_build_limit_reaches_the_server_and_not_this_process(monkeypatch, tmp_path):
    """The limit travels with the launch, so no launch can be made without it."""
    seen = {}

    class FakePopen:
        def __init__(self, argv, **keywords):
            seen["argv"], seen["env"] = argv, keywords.get("env")
            self.pid = 4242

    monkeypatch.setattr(serving.subprocess, "Popen", FakePopen)
    monkeypatch.delenv("MAX_JOBS", raising=False)
    log = tmp_path / "serving.log"
    pid = serving.launch(["vllm", "serve", "org/model"], log, tmp_path,
                         {"MAX_JOBS": 2, "FLASHINFER_NVCC_THREADS": 1})
    assert pid == 4242
    assert seen["env"]["MAX_JOBS"] == "2", "the server was started without the limit"
    assert seen["env"]["FLASHINFER_NVCC_THREADS"] == "1"
    assert seen["env"]["PATH"], "the rest of the environment must be carried over"
    assert "MAX_JOBS" not in os.environ, "this process's own environment must not be changed"
    assert "MAX_JOBS=2" in log.read_text(encoding="utf-8"), "the log must say what was applied"


def test_the_record_says_what_the_server_was_launched_with():
    record = serving.build_record("qwen3.5-35b-a3b", SERVING,
                                  serving.launch_argv("qwen3.5-35b-a3b", SERVING),
                                  {"ready": True, "served_ids": ["x"], "detail": None}, "0.33.0")
    assert record["environment"]["MAX_JOBS"] == SERVING["environment"]["MAX_JOBS"]


def test_a_launch_is_refused_when_the_machine_has_no_room(monkeypatch, tmp_path):
    """Starting a build the machine cannot finish is what cost three reboots."""
    started = []
    monkeypatch.setattr(serving, "launch", lambda *a, **k: started.append(a) or 1)
    monkeypatch.setattr(serving, "available_memory_gib", lambda: 9.0)
    code = serve.main(["--launch", "qwen3.5-35b-a3b", "--root", str(REPO)])
    assert code == 1 and not started, "the launch went ahead with 9 GiB available"


def test_available_memory_is_read_from_the_kernel():
    available = serving.available_memory_gib()
    assert available is None or 0.0 < available < 100_000.0


def test_the_weights_cache_follows_hf_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-cache"))
    where, from_env = serve._weights_cache()
    assert from_env and where == tmp_path / "hf-cache"
    monkeypatch.delenv("HF_HOME", raising=False)
    where, from_env = serve._weights_cache()
    assert not from_env and where == Path.home() / ".cache" / "huggingface"


def test_launch_command_pins_a_revision_and_passes_quantisation_when_asked():
    settings = {**SERVING, "models": {"m": {"repository": "org/model", "revision": "abc123",
                                            "quantisation": "fp8", "pass_quantization": True,
                                            "confirmed": True}}}
    argv = serving.launch_argv("m", settings)
    assert argv[argv.index("--revision") + 1] == "abc123"
    assert argv[argv.index("--quantization") + 1] == "fp8"


def test_an_unknown_model_or_a_missing_repository_stops():
    with pytest.raises(ValueError, match="not in config/serving.yaml"):
        serving.launch_argv("not-a-model", SERVING)
    with pytest.raises(ValueError, match="no repository"):
        serving.launch_argv("m", {**SERVING, "models": {"m": {"quantisation": "fp8"}}})


def test_readiness_waits_through_a_refused_connection_then_reports_the_ids():
    answers = [ConnectionError("connection refused"), {"data": []},
               {"data": [{"id": "openai/gpt-oss-20b"}]}]
    def get(url):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    slept = []
    state = serving.wait_until_ready("http://127.0.0.1:8000/v1", 100, 5, get,
                                     sleep=slept.append, clock=lambda: 0.0)
    assert state["ready"] and state["served_ids"] == ["openai/gpt-oss-20b"]
    assert state["polls"] == 3 and slept == [5, 5]


def test_readiness_gives_up_at_the_timeout_and_says_why():
    times = iter([0.0, 0.0, 10.0, 10.0])
    state = serving.wait_until_ready("http://127.0.0.1:8000/v1", 5, 1,
                                     lambda url: (_ for _ in ()).throw(ConnectionError("refused")),
                                     sleep=lambda s: None, clock=lambda: next(times))
    assert not state["ready"] and "refused" in state["detail"]


def test_the_engine_version_is_a_version_or_nothing():
    assert serving.engine_version(run=lambda argv: "0.11.0") == "0.11.0"
    assert serving.engine_version(run=lambda argv: "") is None
    # an import error must never be recorded as a version
    assert serving.engine_version(run=lambda argv: "ModuleNotFoundError: No module named 'vllm'") is None
    assert serving.engine_version(run=lambda argv: (_ for _ in ()).throw(OSError("no python"))) is None


def test_the_record_holds_what_the_paper_cites(tmp_path):
    argv = serving.launch_argv("gpt-oss-20b", SERVING)
    record = serving.build_record("gpt-oss-20b", SERVING, argv,
                                  {"ready": True, "served_ids": ["openai/gpt-oss-20b"], "detail": None},
                                  "0.11.0")
    for key in ("engine", "engine_version", "repository", "quantisation", "max_model_len",
                "max_num_seqs", "gpu_memory_utilization", "command", "served_ids"):
        assert key in record, key
    path = serving.write_record(tmp_path, record)
    assert json.loads(path.read_text())["engine_version"] == "0.11.0"


# ---------------------------------------------------------------- the local client

def test_the_local_adapter_sends_no_key_and_needs_a_base_url(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = clients.make_client("local-model", {"api": "local", "model": "org/model",
                                                 "base_url": "http://127.0.0.1:8000/v1"},
                                 {"request_timeout_s": 60})
    sent = {}

    def fake_post(url, headers, body, timeout):
        sent.update(url=url, headers=headers, body=body)
        return {"choices": [{"message": {"content": "LABEL: yes"}, "finish_reason": "stop"}],
                "model": "org/model", "usage": {"prompt_tokens": 120, "completion_tokens": 8}}

    monkeypatch.setattr(clients, "_post", fake_post)
    answer = client.complete("a prompt", 512)
    assert "Authorization" not in sent["headers"]
    assert sent["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert sent["body"]["max_tokens"] == 512 and sent["body"]["model"] == "org/model"
    assert answer.input_tokens == 120 and not answer.cut_off
    with pytest.raises(ValueError, match="needs base_url"):
        clients.make_client("x", {"api": "local", "model": "m"}, {"request_timeout_s": 60})


def _sent_body(monkeypatch, settings: dict) -> dict:
    sent = {}

    def fake_post(url, headers, body, timeout):
        sent.update(body)
        return {"choices": [{"message": {"content": '{"label": "a", "justification": "b"}'},
                             "finish_reason": "stop"}],
                "model": settings["model"], "usage": {"prompt_tokens": 9, "completion_tokens": 9}}

    monkeypatch.setattr(clients, "_post", fake_post)
    clients.make_client("m", settings, {"request_timeout_s": 60}).complete("a prompt", 512)
    return sent


def test_the_served_model_is_asked_not_to_reason_in_the_open(monkeypatch):
    """Its template emits a chain of thought as content, which the output format forbids."""
    settings = dict(config.load("models")["classifiers"]["qwen3.5-35b-a3b"])
    assert settings["chat_template_kwargs"] == {"enable_thinking": False}, (
        "left to itself this model spent the whole output cap on reasoning and never answered")
    settings.setdefault("base_url", SERVING["base_url"])
    body = _sent_body(monkeypatch, settings)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}, (
        "the setting never reached the request, so the model would reason anyway")
    # and the sampling values still travel with it
    assert body["temperature"] == 1.0 and body["top_p"] == 0.95 and body["top_k"] == 20


def test_no_model_is_asked_to_reason_in_the_open(monkeypatch):
    """Whatever the provider calls it, reasoning is off for every model in the set."""
    classifiers = config.load("models")["classifiers"]
    for name, entry in classifiers.items():
        if entry.get("reasoning"):
            assert entry["reasoning"].get("effort") == "none", f"{name} may reason"
        if entry.get("chat_template_kwargs"):
            assert entry["chat_template_kwargs"].get("enable_thinking") is False, name


def test_a_model_without_the_setting_sends_no_template_arguments(monkeypatch):
    """A hosted endpoint must not be sent a served model's template arguments."""
    body = _sent_body(monkeypatch, {"api": "local", "model": "org/model",
                                    "base_url": "http://127.0.0.1:8000/v1"})
    assert "chat_template_kwargs" not in body


def test_the_served_model_is_given_the_concurrency_this_machine_was_measured_at():
    """Measured 19 November 2026: 0.35 calls/s at 4 in flight, 1.35 at 64."""
    entry = config.load("models")["classifiers"]["qwen3.5-35b-a3b"]
    concurrency = int(entry["concurrency"])
    assert concurrency == 64, (
        "4 was a retreat from transport timeouts and costs nearly four times the wall clock; "
        "256 was never measured on this machine")
    # The engine will not run more sequences at once than it was launched to hold.
    assert concurrency <= int(SERVING["defaults"]["max_num_seqs"]), (
        "more calls in flight than the engine's own limit only fills a queue")
    # The slowest single request at this level was 67.9 s; the timeout must not be the gate.
    assert float(config.load("run")["request_timeout_s"]) >= 300.0


def test_the_output_cap_stayed_where_it_was_registered():
    """The reasoning was the fault, not the cap: raising it would not have helped."""
    assert config.load("run")["output_cap_tokens"] == 512, (
        "the cut-offs came from a chain of thought the output format forbids, and the measured "
        "answer is 90 to 117 tokens once it is off; 1,024 would not have held the reasoning either")


def test_a_hosted_adapter_still_sends_its_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = clients.make_client("gpt-4o-mini", {"api": "openai", "model": "m"}, {"request_timeout_s": 60})
    sent = {}
    monkeypatch.setattr(clients, "_post", lambda url, headers, body, timeout: sent.update(headers=headers)
                        or {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]})
    client.complete("p", 10)
    assert sent["headers"]["Authorization"] == "Bearer test-key"


# ---------------------------------------------------------------- the preflight pool

class FakeStore:
    """Transcript files for the ids given; everything else unrecorded."""

    def __init__(self, with_text: set[str]):
        self.with_text = with_text

    def find(self, video_id, country):
        from rewire.data.transcripts import Transcript
        if video_id in self.with_text:
            return Transcript(video_id, "ok", f"words of {video_id}", "en", None, None)
        return Transcript(video_id, "unrecorded", "", None, None, None)


def _sample() -> pd.DataFrame:
    rows = []
    for stratum in ("japan:english", "japan:local"):
        for rank in range(1, 4):
            rows.append({"video_id": f"n_{stratum}_{rank}", "country": "japan", "stratum": stratum,
                         "tier": "primary", "decision": "EXCLUDE", "rank": rank})
        rows.append({"video_id": f"p_{stratum}", "country": "japan", "stratum": stratum,
                     "tier": "primary", "decision": "INCLUDE", "rank": 1})
    return pd.DataFrame(rows)


def test_negative_candidates_are_beyond_the_ranks_used_and_transcribed():
    sample = _sample()
    ranked = pd.DataFrame([{"video_id": f"n_japan:english_{rank}", "stratum": "japan:english",
                            "tier": "primary", "rank": rank} for rank in range(1, 7)])
    store = FakeStore({"n_japan:english_4", "n_japan:english_6"})     # 5 has no transcript
    pool = preflight_pool.negative_candidates(ranked, sample, store, {"japan"})
    assert list(pool["video_id"]) == ["n_japan:english_4", "n_japan:english_6"]
    assert set(pool["label"]) == {0}
    # Nothing at or below the ranks the sample used is ever a candidate.
    assert not any(pool["video_id"].isin(set(sample["video_id"])))


def test_positive_candidates_are_outside_every_ranked_stratum_and_in_a_study_country():
    sample = _sample()
    master = pd.DataFrame([
        {"video_id": "p_japan:english", "country": "japan", "decision": "INCLUDE", "dup_across_countries": False},
        {"video_id": "out_1", "country": "japan", "decision": "INCLUDE", "dup_across_countries": False},
        {"video_id": "out_2", "country": "japan", "decision": "INCLUDE", "dup_across_countries": True},
        {"video_id": "out_3", "country": "japan", "decision": "EXCLUDE", "dup_across_countries": False},
        {"video_id": "out_4", "country": "peru", "decision": "INCLUDE", "dup_across_countries": False},
        {"video_id": "out_5", "country": "japan", "decision": "INCLUDE", "dup_across_countries": False},
    ])
    ranked_ids = {"p_japan:english", "p_japan:local"}
    store = FakeStore({"out_1", "out_2", "out_4", "out_5"})
    pool = preflight_pool.positive_candidates(master, sample, ranked_ids, store, {"japan"})
    # out_2 is a multi-country record, out_3 is a negative, out_4 is not a study country,
    # p_japan:english is in a ranked stratum and in the sample.
    assert list(pool["video_id"]) == ["out_1", "out_5"]
    assert set(pool["label"]) == {1}


def test_pool_assignments_are_seeded_and_never_the_videos_own_country():
    pool = pd.DataFrame([{"video_id": f"v{i}", "country": "Japan" if i % 2 else "Kenya", "label": i % 2}
                         for i in range(10)])
    countries = ["japan", "kenya", "peru"]
    table = preflight_pool.assignments(pool, countries, STUDY["seed"])
    assert len(table) == 10 and not table["video_id"].duplicated().any()
    own = pool.set_index("video_id")["country"].str.lower()
    assert not (table.set_index("video_id")["alt_country"] == own).any()
    assert set(table["wording"]) == {"A", "B"}
    assert abs((table["wording"] == "A").sum() - (table["wording"] == "B").sum()) <= 1
    assert table.equals(preflight_pool.assignments(pool, countries, STUDY["seed"]))


def test_input_rows_use_the_studys_own_layout_and_cut(tmp_path):
    from test_inputs_stage import encoding_or_none
    encoding = encoding_or_none()
    if encoding is None:
        pytest.skip("the o200k encoding is not available in this environment")
    pool = pd.DataFrame([{"video_id": "v1", "country": "japan", "label": 1,
                          "transcript_status": "ok", "transcript_text": "spoken " * 50}])
    master = pd.DataFrame([{"video_id": "v1", "country": "japan", "title": "T", "description": "D",
                            "tags": "['a', 'b']"}])
    study = {**STUDY, "transcript_token_cut": 10}
    table = preflight_pool.input_rows(pool, master, encoding, study)
    row = table.iloc[0]
    assert row["tags"] == "a, b" and row["tags_parse"] == "list_text"
    # the recorded length is the whole transcript's, in the tokenizer's own tokens
    # (50 repetitions of "spoken " is 51 o200k tokens, not 50), never the cut length
    assert row["transcript_cut"] and row["transcript_tokens"] >= 50
    assert len(encoding.encode(row["transcript"], disallowed_special=())) == 10
    assert len(row["input_sha256"]) == 64


# ---------------------------------------------------------------- the measures

def _attempt(key, **changes):
    record = {"key": key, "status": "valid", "failure": None, "label": "yes", "cut_off": False,
              "input_tokens": 100, "output_tokens": 20, "reasoning_tokens": None,
              "returned_model": "org/model"}
    record.update(changes)
    return record


def test_measure_reports_validity_ratios_cutoffs_and_failures():
    attempts = {
        "a": [_attempt("a")],
        "b": [_attempt("b", status="failed", failure="no_label", label=None), _attempt("b")],
        "c": [_attempt("c", status="failed", failure="cut_off", cut_off=True, label=None),
              _attempt("c", status="missing", failure="attempts_exhausted", label=None)],
        "d": [_attempt("d", input_tokens=None, reasoning_tokens=64)],
    }
    measured = preflight.measure("m", attempts, {"a": 80, "b": 50, "c": 100, "d": 90}, 512)
    assert measured["calls"] == 4 and measured["valid"] == 3 and measured["missing"] == 1
    assert measured["validity_rate"] == 0.75 and measured["attempts_made"] == 6
    assert measured["cut_off"] == 1
    assert measured["failures"] == {"no_label": 1, "cut_off": 1, "attempts_exhausted": 1}
    # a 100/80, b 100/50, c 100/100: the mean of the three ratios the endpoint reported
    assert measured["tokenizer_ratio_vs_o200k"] == round((1.25 + 2.0 + 1.0) / 3, 4)
    assert measured["tokenizer_ratio_max"] == 2.0
    assert measured["reasoning_tokens_calls"] == 1 and measured["reasoning_tokens_max"] == 64
    assert measured["returned_model_ids"] == ["org/model"]


def test_measure_counts_only_the_current_episode_of_each_call():
    """Qwen's report said 150 cut off under a configuration that produced none.

    The thinking-mode attempts of 18 November 2026 were superseded by a
    reopening; counting them credits the endpoint with failures its present
    configuration never made, and keeps the stage advising a cap rise for
    cut-offs that cannot happen any more.
    """
    attempts = {
        "a": [_attempt("a", status="failed", failure="cut_off", cut_off=True, label=None),
              _attempt("a", status="missing", failure="attempts_exhausted", label=None),
              _attempt("a", status="reopened", failure=None, label=None),
              _attempt("a")],
        "b": [_attempt("b")],
    }
    measured = preflight.measure("m", attempts, {"a": 100, "b": 100}, 512)
    assert measured["calls"] == 2 and measured["valid"] == 2 and measured["missing"] == 0
    assert measured["validity_rate"] == 1.0
    assert measured["cut_off"] == 0, "a superseded cut-off is not this configuration's"
    assert measured["failures"] == {}, "superseded failures must not be reported as current"
    assert measured["attempts_made"] == 2
    assert measured["superseded_attempts"] == 3, "they are reported, not hidden"
    assert measured["unsent"] == 0


def test_measure_does_not_count_a_reopened_call_that_was_never_sent_again():
    attempts = {"a": [_attempt("a", status="missing", failure="attempts_exhausted", label=None),
                      _attempt("a", status="reopened", failure=None, label=None)],
                "b": [_attempt("b")]}
    measured = preflight.measure("m", attempts, {"a": 100, "b": 100}, 512)
    assert measured["calls"] == 1 and measured["unsent"] == 1, (
        "a call awaiting its resend is neither valid nor missing")
    assert measured["validity_rate"] == 1.0 and measured["superseded_attempts"] == 2


def test_measure_says_so_when_the_endpoint_reports_no_prompt_tokens():
    attempts = {"a": [_attempt("a", input_tokens=None)]}
    measured = preflight.measure("m", attempts, {"a": 80}, 512)
    assert measured["tokenizer_ratio_vs_o200k"] is None and not measured["prompt_tokens_reported"]


def test_the_budget_stage_reads_the_key_the_preflight_writes():
    """The report's key must be the one budget.py looks for."""
    source = (REPO / "code" / "rewire" / "stages" / "budget.py").read_text(encoding="utf-8")
    assert 'get("tokenizer_ratio_vs_o200k", {})' in source
    assert "tokenizer_ratio_vs_o200k" in (REPO / "code" / "rewire" / "stages" / "preflight.py").read_text(
        encoding="utf-8")


def test_the_operational_validity_gate_is_configured():
    run_cfg = config.load("run")
    assert 0.5 <= run_cfg["preflight_min_validity"] <= 1.0


def test_the_drawn_order_alternates_the_classes_and_the_rotation_steps_by_eight():
    """A recorded property of the registered rotation, not a defect to correct.

    The draw alternates a negative and a positive, and the rotation advances by
    eight prompts, so a given prompt always lands on the same class. The
    preflight measures what an endpoint does with a prompt, not how accurate it
    is, so the stage reports this rather than changing the draw.
    """
    pairs = subsets.preflight_videos([f"n{i}" for i in range(40)], [f"p{i}" for i in range(30)],
                                     25, STUDY["seed"])
    assert [video_id.startswith("n") for video_id, _ in pairs][:6] == [True, False] * 3
    seen: dict[str, set[str]] = {}
    for video_id, prompt in pairs:
        seen.setdefault(prompt, set()).add(video_id[0])
    assert len(seen) == 8 and all(len(classes) == 1 for classes in seen.values())


def _fillable_root(tmp_path: Path, extra_per_stratum: int = 3, extra_positives: int = 6):
    """A synthetic root that also holds videos outside the sample, with transcripts.

    The study machine's data/raw/transcripts may hold only sampled videos; this
    builds the case where it does not, so the whole pool path is exercised.
    """
    import synthetic_frame
    smoke = config.load("smoke")
    master, sample, study_config = synthetic_frame.build_frames(smoke, STUDY["seed"])
    primary = sample[sample["tier"] == "primary"]
    strata = sorted(primary["stratum"].unique())
    used = primary[primary["decision"] == "EXCLUDE"].groupby("stratum")["rank"].max()

    beyond, new_master = [], []
    for stratum in strata:
        country = stratum.split(":")[0]
        for step in range(1, extra_per_stratum + 1):
            video_id = f"beyond_{stratum.replace(':', '_')}_{step}"
            beyond.append({"video_id": video_id, "country": country, "stratum": stratum,
                           "tier": "primary", "decision": "EXCLUDE",
                           "rank": int(used[stratum]) + step})
            new_master.append({"video_id": video_id, "country": country, "decision": "EXCLUDE"})
    outside = []
    for index in range(extra_positives):
        country = strata[index % len(strata)].split(":")[0]
        video_id = f"outside_{index}"
        outside.append({"video_id": video_id, "country": country})
        new_master.append({"video_id": video_id, "country": country, "decision": "INCLUDE"})
    extra = pd.DataFrame(new_master)
    extra["channel_id"] = "chan_outside"
    extra["dup_across_countries"] = False
    extra["title"] = "Synthetic title " + extra["video_id"]
    extra["description"] = "Synthetic description of " + extra["video_id"] + "."
    extra["tags"] = '["synthetic", "syntag"]'
    master = pd.concat([master, extra], ignore_index=True)
    study_config["master_shape"]["records"] = len(master)

    root = synthetic_frame.write_root(tmp_path / "REWIRE", master, sample, study_config,
                                      REPO, with_frame=True)
    ranked = pd.read_csv(root / "sample" / "ranked_negatives.csv")
    pd.concat([ranked, pd.DataFrame(beyond)], ignore_index=True).to_csv(
        root / "sample" / "ranked_negatives.csv", index=False)
    for rows, class_name in ((beyond, "negatives"), (outside, "positives")):
        for row in rows:
            folder = root / "data" / "raw" / "transcripts" / class_name / row["country"].upper()
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{row['video_id']}.json").write_text(json.dumps(
                {"video_id": row["video_id"], "text": " ".join(["outsideword"] * 40),
                 "language_code": "en", "source": "synthetic"}), encoding="utf-8")
            manifest = folder / "_asr_manifest.csv"
            line = f"{row['video_id']},ok\n"
            if manifest.is_file():
                with open(manifest, "a", encoding="utf-8") as handle:
                    handle.write(line)
            else:
                manifest.write_text("video_id,status\n" + line, encoding="utf-8")
    return root, sample


class WordEncoding:
    """A tokenizer that counts words, so the pool path is testable anywhere."""

    def encode(self, text, disallowed_special=()):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


def test_the_pool_path_end_to_end_on_a_root_that_can_fill_it(tmp_path):
    root, sample = _fillable_root(tmp_path)
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    said = []
    table, drawn = preflight.build_pool(root, paths, study, 3, said.append, WordEncoding())

    assert len(table) == 6 and sorted(table["label"].value_counts().to_dict().items()) == [(0, 3), (1, 3)]
    assert not set(table["video_id"]) & set(sample["video_id"])       # never a sampled video
    assert all(video_id.startswith(("beyond_", "outside_")) for video_id in table["video_id"])
    assert (table["transcript_status"] == "ok").all() and (table["transcript_tokens"] > 0).all()

    # the drawn order and its prompts are recorded, so a reuse keeps them
    assert list(drawn.columns) == ["order", "video_id", "prompt"] and len(drawn) == 6
    assert list(drawn["prompt"]) == list(prompts.PROMPT_NAMES[:6])
    assert list(drawn["order"]) == list(range(6))

    for name in (preflight.POOL_INPUTS, preflight.POOL_ASSIGNMENTS, preflight.POOL_CALLS):
        path = root / "artifacts" / name
        assert path.is_file(), name
        assert path.with_name(name + ".provenance.json").is_file(), name
    recorded = pd.read_csv(root / "artifacts" / preflight.POOL_CALLS)
    assert recorded.equals(drawn.reset_index(drop=True))

    assignments = pd.read_csv(root / "artifacts" / preflight.POOL_ASSIGNMENTS)
    own = table.set_index("video_id")["country"].str.lower()
    assert not (assignments.set_index("video_id")["alt_country"] == own.loc[assignments["video_id"]].values).any()

    # the draw is the seed's, not the order the candidates happened to be in
    again, _ = preflight.build_pool(root, paths, study, 3, said.append, WordEncoding())
    assert list(again["video_id"]) == list(table["video_id"])


def test_a_short_pool_stops_and_names_the_reason(tmp_path):
    """Nothing is substituted: a pool that cannot be filled stops the stage.

    On the synthetic root the transcript folders hold only sampled videos, so
    neither pool can be filled -- the same condition the study machine is in
    until out-of-sample transcripts are placed in data/raw/transcripts.
    """
    import synthetic_frame
    smoke = config.load("smoke")
    master, sample, study_config = synthetic_frame.build_frames(smoke, STUDY["seed"])
    root = synthetic_frame.write_root(tmp_path / "REWIRE", master, sample, study_config, REPO,
                                      with_frame=True)
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    said = []
    with pytest.raises(AssertionError) as raised:
        preflight.build_pool(root, paths, study, 25, said.append)
    message = str(raised.value)
    assert "the preflight pool is short and nothing is substituted" in message
    assert "data/raw/transcripts" in message
    assert any("beyond the ranks used" in line for line in said)
    assert not (root / "artifacts" / preflight.POOL_INPUTS).exists()


def test_the_prompt_source_can_read_the_preflight_tables(tmp_path):
    from rewire.design import prompts as prompts_module
    from rewire.run import build
    root = tmp_path / "REWIRE"
    (root / "artifacts").mkdir(parents=True)
    (root / "cues" / "reviewed").mkdir(parents=True)
    (root / "lists").mkdir()
    for name in ("generic_guidance.txt", "neutral_filler.txt"):
        (root / "lists" / name).write_text((REPO / "lists" / name).read_text(encoding="utf-8"),
                                           encoding="utf-8")
    for country in ("japan", "kenya"):
        (root / "cues" / "reviewed" / f"{country}.json").write_text(
            json.dumps({"cues": [f"cue {i} {country}" for i in range(10)]}), encoding="utf-8")
    pd.DataFrame([{"video_id": "v1", "country": "japan", "title": "T", "description": "D",
                   "tags": "a, b", "transcript": "spoken words"}]).to_parquet(
        root / "artifacts" / preflight.POOL_INPUTS, index=False)
    pd.DataFrame([{"video_id": "v1", "wording": "A", "alt_country": "kenya"}]).to_csv(
        root / "artifacts" / preflight.POOL_ASSIGNMENTS, index=False)
    (root / "artifacts" / "blocks.json").write_text(json.dumps({"japan": {"guidance_k": 4, "filler_k": 9}}))
    paths = {"artifacts": "artifacts", "cues_reviewed": "cues/reviewed", "lists": "lists"}
    templates = prompts_module.load_templates(REPO / "prompts" / "templates.yaml")
    source = build.PromptSource(root, paths, templates, {"japan": "Japan", "kenya": "Kenya"},
                                preflight.POOL_INPUTS, preflight.POOL_ASSIGNMENTS)
    built = source.build("v1", "with_transcript")
    assert set(built) == set(prompts_module.PROMPT_NAMES)
    assert "cue 0 japan" in built["full_rewire"] and "from Kenya" in built["wrong_country"]
    # The study's own inputs.parquet was never needed.
    assert not (root / "artifacts" / "inputs.parquet").exists()


# ------------------------------------------- the deployment each model is served by

def test_every_hosted_model_pins_one_provider_and_a_stated_precision():
    """A provider that will not name its quantisation cannot be written into Methods."""
    classifiers = config.load("models")["classifiers"]
    for name, entry in classifiers.items():
        if entry.get("api") not in ("openrouter",):
            continue
        provider = entry.get("provider") or {}
        assert provider.get("allow_fallbacks") is False, (
            f"{name}: without this a provider that stops serving the pinned quantisation "
            f"would route the study somewhere unrecorded instead of failing the call")
        assert len(provider.get("only") or []) == 1, f"{name}: exactly one provider"
        assert provider.get("precision") in ("fp16", "fp8"), (
            f"{name}: {provider.get('precision')!r} -- an unstated or 4-bit quantisation is "
            f"neither reproducible nor a small departure from the registered condition")


def test_the_llama_deployment_is_the_one_the_catalogue_was_read_for():
    """Changed on cost on 19 November 2026, before any result for it was computed."""
    entry = config.load("models")["classifiers"]["llama-3.3-70b"]
    assert entry["model"] == "meta-llama/llama-3.3-70b-instruct", (
        "the catalogue lists exactly one slug for this model; a 'turbo' endpoint would be "
        "a different model, not a cheaper deployment of this one")
    assert entry["provider"]["only"] == ["deepinfra"]
    assert entry["provider"]["precision"] == "fp8"
    assert entry["context_limit_tokens"] <= 131072, "DeepInfra serves 131,072"


def test_the_price_on_record_is_the_one_that_deployment_charges():
    prices = config.load("prices")["classifiers"]
    assert prices["llama-3.3-70b"] == {"input": 0.10, "output": 0.32}
    assert prices["deepseek-v4.1-flash"] == {"input": 0.13, "output": 0.65}, (
        "DeepSeek stays on CoreWeave: already preflighted, single-tier, already fp8")
    assert prices["qwen3.5-35b-a3b"] == {"input": 0.00, "output": 0.00}


def test_two_of_the_four_models_are_served_at_fp8_and_that_is_declared():
    """Methods must be able to state the precision of every model in the set."""
    classifiers = config.load("models")["classifiers"]
    hosted = {name: (entry.get("provider") or {}).get("precision")
              for name, entry in classifiers.items() if entry.get("api") == "openrouter"}
    assert sorted(hosted.values()) == ["fp8", "fp8"], hosted
