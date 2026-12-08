"""One adapter per API, and the mock model's adapter (Supplementary Methods 4).

Every adapter takes the same request (one user message holding the whole
prompt, no system message, an output cap) and returns the same Response. API
keys come from environment variables only: OPENAI_API_KEY, ANTHROPIC_API_KEY,
OPENROUTER_API_KEY. They are never read from a file in the repository and
never written anywhere. A model served locally (api: local) speaks the same
chat-completions shape on the loopback address and takes no key.

A rate-limit or overload answer raises RateLimited with the wait the provider
states (None when it states none); the runner resends and does not count it
as an attempt. Any other failure raises ServiceError and counts as an attempt.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import httpx

RATE_LIMIT_STATUSES = (429, 529)
SERVER_ERROR_FLOOR = 500


@dataclass(frozen=True)
class Response:
    text: str
    returned_model: str | None
    input_tokens: int | None
    output_tokens: int | None
    cut_off: bool              # the output hit the cap
    reasoning_tokens: int | None = None
    served_by: str | None = None   # which provider actually answered, where one says


class RateLimited(Exception):
    def __init__(self, retry_after: float | None, detail: str):
        super().__init__(detail)
        self.retry_after = retry_after


class Unrecoverable(Exception):
    """A condition waiting cannot fix: no credit, a refused key, no such model.

    It is deliberately NOT a ServiceError and NOT a RateLimited, so the runner
    neither resends nor records the call missing: it stops, and the call stays
    unsettled for a later resume. An exhausted account answers 429, the same
    status as a rate limit, so the body has to be read to tell them apart.
    """

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason} ({detail})")
        self.reason = reason
        self.detail = detail


# Markers in a FAILED response's body that mean the condition is permanent.
#
# Every marker below the first four was added on 19 November 2026, after the
# Llama grid recorded 22,185 calls missing in ninety minutes. The first four
# were written when OpenAI's balance ran out on 16 November and are OpenAI's
# wording; OpenRouter says the same thing in words of its own, matched none of
# them, and so was treated as an ordinary service error: twenty resends, then
# missing, call after call. A provider's phrasing is not something to infer, so
# each of these was copied from a response actually received.
UNRECOVERABLE_BODY = (
    ("insufficient_quota", "the account has no credit left"),
    ("exceeded your current quota", "the account has no credit left"),
    ("billing_not_active", "billing is not active on the account"),
    ("billing_hard_limit_reached", "the account's spending limit has been reached"),
    ("insufficient credits", "the account has no credit left"),
    ("prompt tokens limit exceeded", "the credit left will not pay for a prompt this long"),
)

# Markers in a FAILED response's body that mean: wait, then ask again.
#
# OpenRouter holds credit against requests already in flight and refuses the
# next one until they settle -- and says so, and says to retry. That is a
# queue, not an empty account, and it arrives with the same 402 as a genuine
# exhaustion, so it is matched before the status is.
RETRYABLE_BODY = (
    "in-flight requests",
)

PAYMENT_REQUIRED = 402
UNRECOVERABLE_STATUS = {401: "the API key was refused",
                        403: "the account may not use this model"}


class ServiceError(Exception):
    pass


def _key(name: str) -> str:
    """The key, or a refusal that never repeats the value.

    A key that carries a space, a newline or a carriage return cannot go into
    an HTTP header: the client library refuses to build the request, every call
    fails as a transport error, and the message it raises quotes the header --
    so the key is written into the attempt log, once per attempt. On
    19 November 2026 a key read with `read -rs` from a pasted block swallowed
    the following lines of that block, and 300 attempts were recorded carrying
    the secret. This stops on the first call instead, and says only how long
    the value is.
    """
    value = os.environ.get(name, "").strip()
    if not value:
        raise Unrecoverable("the API key is not set",
                            f"{name} is empty or missing from the environment")
    if any(character.isspace() for character in value):
        raise Unrecoverable(
            "the API key contains whitespace",
            f"{name} holds {len(value)} characters with whitespace inside, so it cannot go "
            f"into a header. A key pasted as part of a block, or carrying a carriage return, "
            f"does this. Set it on its own: run `read -rs {name}` by itself, paste only the "
            f"key, then `export {name}`.")
    return value


def _redacted(message: str, headers: dict) -> str:
    """A message with every header value taken out of it.

    Error messages become attempt-log records, and a library that cannot build
    a header quotes the header it was given. Nothing that was sent as a header
    may survive into the record.
    """
    for value in headers.values():
        text = str(value)
        if len(text) < 8:
            continue
        message = message.replace(text, "<redacted>")
        token = text.split(" ", 1)[-1]
        if len(token) >= 8:
            message = message.replace(token, "<redacted>")
    return message


def _retry_after(response: httpx.Response) -> float | None:
    header = response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            return None
    return None


def _post(url: str, headers: dict, body: dict, timeout: float) -> dict:
    # Every message raised here can become a record in the attempt log, so each
    # one is passed through _redacted first: a library that cannot build a
    # header quotes the header it was handed.
    try:
        response = httpx.post(url, headers=headers, json=body, timeout=timeout)
    except httpx.HTTPError as error:
        raise ServiceError(_redacted(f"transport: {error}", headers)) from error
    if response.status_code != 200:
        # Only a failed response's body is read for these markers: a successful
        # answer could quote the same words in a justification.
        detail = _redacted(f"status {response.status_code}: {response.text[:200]}", headers)
        if response.status_code in UNRECOVERABLE_STATUS:
            raise Unrecoverable(UNRECOVERABLE_STATUS[response.status_code], detail)
        lowered = response.text[:2000].lower()
        # Checked before the markers and before the status, because this one
        # arrives as a 402 and is the one 402 that waiting does fix.
        if any(marker in lowered for marker in RETRYABLE_BODY):
            raise RateLimited(_retry_after(response), detail)
        for marker, reason in UNRECOVERABLE_BODY:
            if marker in lowered:
                raise Unrecoverable(reason, detail)
        if response.status_code == PAYMENT_REQUIRED:
            # Whatever else a provider calls "payment required", asking again
            # will not pay for it. Stopping on an unrecognised wording costs a
            # halted run; retrying it cost 22,185 calls on 19 November 2026.
            raise Unrecoverable("the account cannot pay for this request", detail)
    if response.status_code in RATE_LIMIT_STATUSES:
        raise RateLimited(_retry_after(response),
                          _redacted(f"status {response.status_code}: {response.text[:200]}",
                                    headers))
    if response.status_code >= SERVER_ERROR_FLOOR:
        if "overload" in response.text.lower():
            raise RateLimited(_retry_after(response), f"status {response.status_code}: overloaded")
        raise ServiceError(_redacted(f"status {response.status_code}: {response.text[:200]}",
                                     headers))
    if response.status_code != 200:
        raise ServiceError(_redacted(f"status {response.status_code}: {response.text[:200]}",
                                     headers))
    try:
        return response.json()
    except ValueError as error:
        raise ServiceError("response is not JSON") from error


class OpenAICompatible:
    """OpenAI's chat completions API, OpenRouter's, and a local server's.

    `key_name` is the environment variable holding the key, or None for a
    locally served model, which is not authenticated and sends no header.
    """

    def __init__(self, settings: dict, base_url: str, key_name: str | None, timeout: float):
        self.settings = settings
        self.base_url = base_url.rstrip("/")
        self.key_name = key_name
        self.timeout = timeout

    def complete(self, prompt: str, output_cap: int) -> Response:
        body = {"model": self.settings["model"],
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": output_cap}
        sampling = self.settings.get("sampling")
        if isinstance(sampling, dict):
            body.update(sampling)
        if self.settings.get("provider"):
            provider = self.settings["provider"]
            body["provider"] = {"only": provider["only"], "allow_fallbacks": provider["allow_fallbacks"]}
            if provider.get("precision"):
                body["provider"]["quantizations"] = [provider["precision"]]
        if self.settings.get("reasoning"):
            body["reasoning"] = dict(self.settings["reasoning"])
        if isinstance(self.settings.get("chat_template_kwargs"), dict):
            # A locally served model applies its own chat template, and some of
            # them emit a chain of thought unless told not to. The registered
            # output instruction asks for a JSON object and nothing else, so a
            # model that reasons in the open cannot satisfy it; this is the same
            # decision as reasoning: {effort: none} for a hosted model, made at
            # the only place a served template can be reached.
            body["chat_template_kwargs"] = dict(self.settings["chat_template_kwargs"])
        headers = {"Content-Type": "application/json"}
        if self.key_name is not None:
            headers["Authorization"] = f"Bearer {_key(self.key_name)}"
        data = _post(f"{self.base_url}/chat/completions", headers, body, self.timeout)
        try:
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
            finish = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as error:
            raise ServiceError(f"unexpected response shape: {json.dumps(data)[:200]}") from error
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        # A gateway names the provider that served the request. The pin plus
        # allow_fallbacks: false is the guarantee; this is the evidence, and it
        # is worth having from the responses themselves rather than only from a
        # line in a configuration file.
        return Response(text=text, returned_model=data.get("model"),
                        input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                        cut_off=(finish == "length"), reasoning_tokens=details.get("reasoning_tokens"),
                        served_by=data.get("provider"))


class Anthropic:
    def __init__(self, settings: dict, timeout: float, version: str = "2023-06-01"):
        self.settings = settings
        self.timeout = timeout
        self.version = version

    def complete(self, prompt: str, output_cap: int) -> Response:
        body = {"model": self.settings["model"], "max_tokens": output_cap,
                "messages": [{"role": "user", "content": prompt}]}
        for key in ("thinking", "output_config"):
            if isinstance(self.settings.get(key), dict):
                body[key] = dict(self.settings[key])
        headers = {"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": self.version,
                   "Content-Type": "application/json"}
        data = _post("https://api.anthropic.com/v1/messages", headers, body, self.timeout)
        blocks = data.get("content") or []
        text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
        reasoning = sum(1 for block in blocks if block.get("type") in ("thinking", "redacted_thinking"))
        usage = data.get("usage") or {}
        return Response(text=text, returned_model=data.get("model"),
                        input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                        cut_off=(data.get("stop_reason") == "max_tokens"),
                        reasoning_tokens=reasoning or None)


class MockClient:
    """Wraps rewire.run.mock.MockModel so the runner sees one interface."""

    def __init__(self, model, labels: tuple[str, str]):
        self.model = model
        self.labels = labels

    def complete_call(self, video_id: str, prompt_name: str, run: int, attempt: int) -> Response:
        text = self.model.answer(video_id, prompt_name, run, attempt, self.labels)
        return Response(text=text, returned_model=f"mock:{self.model.name}", input_tokens=None,
                        output_tokens=None, cut_off=text.endswith("mid-"))


def make_client(name: str, settings: dict, run_settings: dict):
    api = settings["api"]
    timeout = run_settings["request_timeout_s"]
    if api == "openai":
        return OpenAICompatible(settings, "https://api.openai.com/v1", "OPENAI_API_KEY", timeout)
    if api == "openrouter":
        return OpenAICompatible(settings, "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", timeout)
    if api == "anthropic":
        return Anthropic(settings, timeout)
    if api == "local":
        base_url = settings.get("base_url")
        if not base_url:
            raise ValueError(f"{name}: a locally served model needs base_url "
                             "(the serving stage takes it from config/serving.yaml)")
        return OpenAICompatible(settings, base_url, None, timeout)
    raise ValueError(f"{name}: unknown api {api!r}")


def deployment(name: str, settings: dict, serving: dict | None = None) -> dict:
    """What a model is being served by, in the terms that change its answers.

    A preflight validates a deployment, not a name. On 19 November 2026 Llama
    moved from CoreWeave at fp16 to DeepInfra at fp8 while a passing CoreWeave
    preflight sat in the report, and the classify gate -- which asks only
    whether "the preflight passed for llama-3.3-70b" -- would have let 193,208
    calls run on an endpoint nothing had ever checked. The gate now compares
    this against the deployment the preflight recorded.

    Deliberately excluded: concurrency, the request timeout and the context
    limit. They change how fast and how reliably the calls are made, not what
    the model is asked or how it answers.
    """
    provider = settings.get("provider") or {}
    served = {
        "api": settings.get("api"),
        "model": settings.get("model"),
        "provider": (provider.get("only") or [None])[0],
        "precision": provider.get("precision"),
        "allow_fallbacks": provider.get("allow_fallbacks"),
        "sampling": settings.get("sampling"),
        "reasoning": settings.get("reasoning"),
        "chat_template_kwargs": settings.get("chat_template_kwargs"),
    }
    if settings.get("api") == "local" and serving:
        entry = (serving.get("models") or {}).get(name) or {}
        served["repository"] = entry.get("repository")
        served["revision"] = entry.get("revision")
        served["quantisation"] = entry.get("quantisation")
    return served


def deployment_differences(wanted: dict, measured: dict | None) -> list[str]:
    """What changed since the preflight measured this model, in plain words."""
    if not measured:
        # A report written before deployments were recorded cannot be compared,
        # and silence is not evidence of a mismatch. The gate says so and lets
        # the run proceed; a preflight run since then is always comparable.
        return []
    changes = []
    for field in sorted(set(wanted) | set(measured)):
        before, after = measured.get(field), wanted.get(field)
        if before != after:
            changes.append(f"{field}: {before!r} at the preflight, {after!r} now")
    return changes
