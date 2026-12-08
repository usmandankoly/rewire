"""The call grid, the resumable runner and the scoring (A08-A10, E01)."""
from pathlib import Path

import pytest
from rewire import config
from rewire.run import clients, grid
from rewire.run.runner import MISSING, VALID, Runner, load_log
from rewire.score import scores

LABELS = ("daily_life_vlog", "not_daily_life_vlog")
SEED = config.load("study")["seed"]
RUN = {**config.load("run"), "attempts_cap": 3, "max_resends": 3, "max_resend_minutes": 30,
       "resend_waits_s": [1, 2, 4]}
VALID_TEXT = '{"label": "daily_life_vlog", "justification": "fine"}'


def test_grid_counts_and_order_are_seeded():
    parts = grid.build("m", ["v1", "v2", "v3"], ["s1"], ["v1"], [("v9", "plain")], 3, SEED)
    expected = grid.expected_counts(3, 1, 1, 1, 3)
    assert {p: len(c) for p, c in parts.items()} == expected
    again = grid.build("m", ["v1", "v2", "v3"], ["s1"], ["v1"], [("v9", "plain")], 3, SEED)
    assert [c.key for c in parts["main"]] == [c.key for c in again["main"]]
    other = grid.build("other", ["v1", "v2", "v3"], ["s1"], ["v1"], [("v9", "plain")], 3, SEED)
    assert [c.key for c in parts["main"]] != [c.key for c in other["main"]]
    videos_in_order = [c.video_id for c in parts["main"]]
    runs_of_first = videos_in_order[:24]                 # a video's 8 prompts x 3 runs are consecutive
    assert len(set(runs_of_first)) == 1
    assert all(c.input_mode == "without_transcript" for c in parts["transcript_removed"])


class Scripted:
    """Answers from a script: one list of outcomes per attempt index."""

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def __call__(self, call, attempt):
        self.calls += 1
        outcome = self.script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return clients.Response(text=outcome, returned_model="scripted", input_tokens=1, output_tokens=1,
                                cut_off=outcome.endswith("mid-"))


def make_runner(tmp_path, script):
    complete = Scripted(script)
    runner = Runner("m", complete, lambda call: "prompt", LABELS, RUN, tmp_path / "calls.jsonl",
                    tmp_path / "progress.log", sleep=lambda s: None)
    return runner, complete


def test_valid_call_is_recorded_once_and_never_repeated(tmp_path):
    call = grid.Call("main", "v1", "plain", 0, "with_transcript")
    runner, complete = make_runner(tmp_path, [VALID_TEXT])
    assert runner.run_call(call)["status"] == VALID
    assert runner.run_call(call)["status"] == VALID and complete.calls == 1
    again = Runner("m", Scripted([]), lambda c: "p", LABELS, RUN, tmp_path / "calls.jsonl",
                   tmp_path / "progress.log")
    assert again.run_call(call)["status"] == VALID            # resumed from the log, no request made
    assert len(load_log(tmp_path / "calls.jsonl")["main|v1|plain|0|with_transcript"]) == 1


def test_failed_outputs_are_retried_then_missing(tmp_path):
    call = grid.Call("main", "v1", "plain", 0, "with_transcript")
    runner, complete = make_runner(tmp_path, ["not json", '{"label": "x", "justification": "y"}', "cut mid-"])
    record = runner.run_call(call)
    assert record["status"] == MISSING and record["failure"] == "attempts_exhausted"
    log = load_log(tmp_path / "calls.jsonl")[call.key]
    assert [r["failure"] for r in log] == ["no_json", "unknown_label", "cut_off", "attempts_exhausted"]
    assert complete.calls == 3
    assert runner.run_call(call)["status"] == MISSING and complete.calls == 3   # settled; not repeated


def test_retry_after_failure_can_succeed(tmp_path):
    call = grid.Call("main", "v1", "plain", 0, "with_transcript")
    runner, _ = make_runner(tmp_path, [clients.ServiceError("boom"), VALID_TEXT])
    record = runner.run_call(call)
    assert record["status"] == VALID and record["attempt"] == 1
    log = load_log(tmp_path / "calls.jsonl")[call.key]
    assert log[0]["failure"] == "service_error" and log[0]["error"] == "boom"


def test_rate_limits_are_resent_not_counted(tmp_path):
    call = grid.Call("main", "v1", "plain", 0, "with_transcript")
    waits = []
    runner, complete = make_runner(tmp_path, [clients.RateLimited(7.5, "429"), clients.RateLimited(None, "529"),
                                              VALID_TEXT])
    runner.sleep = waits.append
    record = runner.run_call(call)
    assert record["status"] == VALID and record["attempt"] == 0 and record["resends"] == 2
    assert waits == [7.5, 2.0]                                 # provider's delay, then the increasing wait


def test_rate_limit_exhaustion_is_missing(tmp_path):
    call = grid.Call("main", "v1", "plain", 0, "with_transcript")
    runner, complete = make_runner(tmp_path, [clients.RateLimited(None, "429")] * 10)
    record = runner.run_call(call)
    assert record["status"] == MISSING and record["failure"] == "rate_limit_exhausted"
    assert complete.calls == RUN["max_resends"] + 1


def test_scores_share_of_valid_runs_and_missing(tmp_path):
    runner, _ = make_runner(tmp_path, [
        VALID_TEXT, '{"label": "not_daily_life_vlog", "justification": "no"}', "bad", "bad", "bad"])
    for run in range(3):
        runner.run_call(grid.Call("main", "v1", "plain", run, "with_transcript"))
    table = scores.from_attempts(runner.attempts, LABELS[0])
    row = table.iloc[0]
    assert row["valid_runs"] == 2 and row["missing_runs"] == 1 and row["score"] == 0.5
    assert row["first_justification"] == "fine"
    runner2, _ = make_runner(tmp_path / "b", ["bad"] * 3)
    runner2.run_call(grid.Call("main", "v2", "plain", 0, "with_transcript"))
    table2 = scores.from_attempts(runner2.attempts, LABELS[0])
    assert table2.iloc[0]["valid_runs"] == 0 and table2["score"].isna().all()


def test_mock_client_matches_the_runner_interface():
    from rewire.run.mock import MockModel
    model = MockModel("t", config.load("smoke")["mock"], {"v": 1}, SEED)
    response = clients.MockClient(model, LABELS).complete_call("v", "plain", 0, 1)
    assert isinstance(response, clients.Response) and response.text


def test_no_api_key_stops_the_run_rather_than_being_retried(monkeypatch):
    """A key that is not set will not appear by being asked twenty more times."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = clients.make_client("gpt-4o-mini", config.load("models")["classifiers"]["gpt-4o-mini"], RUN)
    with pytest.raises(clients.Unrecoverable, match="not set"):
        client.complete("prompt", 16)


def test_a_key_with_whitespace_stops_the_run_and_is_never_quoted(monkeypatch):
    """On 19 November 2026 a key pasted inside a block swallowed the lines after it.

    The value then carried a carriage return, the header could not be built,
    and the library's error quoted the header -- so the secret was written into
    the attempt log 300 times. The refusal must come first and must say nothing
    of the value.
    """
    secret = "sk-or-v1-" + "a" * 40
    monkeypatch.setenv("OPENAI_API_KEY", f'export THING="x"\r{secret}')
    client = clients.make_client("gpt-4o-mini", config.load("models")["classifiers"]["gpt-4o-mini"], RUN)
    with pytest.raises(clients.Unrecoverable) as raised:
        client.complete("prompt", 16)
    message = str(raised.value)
    assert "whitespace" in message
    assert secret not in message and "export THING" not in message, "the value must not be quoted"


def test_an_error_never_carries_a_header_into_the_record():
    secret = "sk-or-v1-" + "b" * 40
    headers = {"Authorization": f"Bearer {secret}", "Content-Type": "application/json"}
    message = clients._redacted(
        f"transport: Illegal header value b'Bearer {secret}'", headers)
    assert secret not in message and "<redacted>" in message
    # a short header value is left alone rather than redacting half the message
    assert clients._redacted("status 400: bad", {"X": "json"}) == "status 400: bad"


# --------------------------------- what OpenRouter actually said, 19 Nov 2026
#
# Copied verbatim from artifacts/calls_llama-3.3-70b.jsonl after 22,185 calls
# were recorded missing. A provider's wording is not something to infer, so
# these are the strings received, not strings composed for a test.

OPENROUTER_NO_CREDIT = (
    '{"error":{"message":"Insufficient credits. Add more using '
    'https://openrouter.ai/settings/credits","code":402,'
    '"metadata":{"limit_source":"openrouter_credits"}}}')
OPENROUTER_IN_FLIGHT = (
    '{"error":{"message":"This request would exceed your available credits given your current '
    'in-flight requests. Retry after in-flight requests settle, or add credits.","code":402,'
    '"metadata":{"reason":"in_flight"}}}')
OPENROUTER_PROMPT_LIMIT = (
    '{"error":{"message":"Prompt tokens limit exceeded: 2616 > 1317. To increase, visit '
    'https://openrouter.ai/workspaces/default/keys/REDACTED and add credits","code":402}}')
OPENROUTER_UNSEEN_402 = '{"error":{"message":"Some wording nobody has seen","code":402}}'


class _Answer:
    """Just enough of a response for _post to judge it."""
    def __init__(self, status, text):
        self.status_code, self.text, self.headers = status, text, {}

    def json(self):
        import json
        return json.loads(self.text)


def _judge(monkeypatch, status, body):
    monkeypatch.setattr(clients.httpx, "post", lambda *a, **k: _Answer(status, body))
    return clients._post("https://example.invalid/v1/chat/completions",
                         {"Authorization": "Bearer sk-or-v1-" + "z" * 40}, {}, 10.0)


def test_an_empty_openrouter_account_stops_the_run(monkeypatch):
    with pytest.raises(clients.Unrecoverable, match="no credit left"):
        _judge(monkeypatch, 402, OPENROUTER_NO_CREDIT)


def test_a_prompt_the_credit_cannot_pay_for_stops_the_run(monkeypatch):
    with pytest.raises(clients.Unrecoverable, match="will not pay for a prompt"):
        _judge(monkeypatch, 402, OPENROUTER_PROMPT_LIMIT)


def test_credit_held_by_requests_in_flight_is_waited_out_not_stopped(monkeypatch):
    """The one 402 that asking again does fix: it says to retry, so it is a wait."""
    with pytest.raises(clients.RateLimited):
        _judge(monkeypatch, 402, OPENROUTER_IN_FLIGHT)


def test_an_unrecognised_payment_required_stops_rather_than_burning_the_grid(monkeypatch):
    """Stopping on wording we have not seen costs a halted run; retrying cost 22,185 calls."""
    with pytest.raises(clients.Unrecoverable, match="cannot pay"):
        _judge(monkeypatch, 402, OPENROUTER_UNSEEN_402)


def test_a_refusal_never_carries_the_key_into_the_record(monkeypatch):
    with pytest.raises(clients.Unrecoverable) as raised:
        _judge(monkeypatch, 402, OPENROUTER_NO_CREDIT)
    assert "sk-or-v1-" + "z" * 40 not in str(raised.value)


def test_a_justification_quoting_these_words_is_never_read_as_a_refusal(monkeypatch):
    """Only a FAILED response's body is searched: a 200 is an answer, whatever it says."""
    answer = ('{"choices":[{"message":{"content":"{\\"label\\": \\"not_daily_life_vlog\\", '
              '\\"justification\\": \\"The video mentions insufficient credits and in-flight '
              'requests.\\"}"},"finish_reason":"stop"}],"model":"m","usage":{}}')
    assert _judge(monkeypatch, 200, answer)["model"] == "m"
