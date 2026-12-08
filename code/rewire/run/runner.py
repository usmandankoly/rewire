"""The resumable runner (A08-A10; Supplementary Methods 4, Order and Failed calls).

Every attempt is appended to one JSON-lines file per model. A call recorded as
valid is never repeated. A failed call (invalid output, cut off, refused,
service error) is retried up to the cap. A rate-limit or overload answer is
not an attempt: the request is resent after the provider's stated delay, or
after an increasing wait when it states none; a call still unanswered after
the resend cap or the time cap is recorded as missing. Progress is logged to a
file so a run survives a disconnected terminal.

The runner never changes a prompt, cue file, list or setting in response to
an output.

Calls can be sent several at a time (config/run.yaml's concurrency, or a
model's own). They are DISPATCHED in the registered order whatever the
concurrency, so the order of the design is kept; only the order in which
answers come back varies, and nothing depends on that. The attempt log is
appended under a lock, so it stays one line per attempt.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path

from rewire.design import prompts
from rewire.run import clients, parse
from rewire.run.grid import Call, MANIPULATION

VALID = "valid"
MISSING = "missing"
REOPENED = "reopened"       # written only by hand, to retry a call a provider failure lost


@dataclass(frozen=True)
class Attempt:
    key: str
    part: str
    video_id: str
    prompt: str
    run: int
    input_mode: str
    model: str
    attempt: int
    resends: int
    status: str               # valid / failed / missing
    failure: str | None       # parser failure type, cut_off, service_error, rate_limit_exhausted
    label: str | None
    justification: str | None
    country_named: str | None   # the manipulation check's answer, None outside that part
    returned_model: str | None
    served_by: str | None     # the provider that answered, where the gateway names one
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    cut_off: bool
    started_at: str
    finished_at: str
    error: str | None
    raw_sha256: str | None


def load_log(path: Path) -> dict[str, list[dict]]:
    """Attempts by call key, in file order."""
    attempts: dict[str, list[dict]] = {}
    if not path.is_file():
        return attempts
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                record = json.loads(line)
                attempts.setdefault(record["key"], []).append(record)
    return attempts


def episode(records: list[dict]) -> list[dict]:
    """The attempts since the call was last reopened, or all of them.

    A provider failure that outlasts the resend budget records a call missing,
    and missing is terminal: the call is never sent again. When the cause was
    the provider rather than the call, that loses the call for good. A REOPENED
    record, appended by hand and never by the runner, starts a fresh episode:
    the attempts before it stay in the log and are not counted again.
    """
    for index in range(len(records) - 1, -1, -1):
        if records[index]["status"] == REOPENED:
            return records[index + 1:]
    return records


def settled(records: list[dict]) -> bool:
    """A call is settled once its current episode is valid or recorded missing."""
    return any(r["status"] in (VALID, MISSING) for r in episode(records))


class Runner:
    def __init__(self, model: str, complete: Callable[[Call, int], clients.Response],
                 prompt_for: Callable[[Call], str], labels: tuple[str, str], settings: dict,
                 log_path: Path, progress_path: Path, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        """`complete(call, attempt)` performs one request; `prompt_for(call)` builds the text."""
        self.model = model
        self.complete = complete
        self.prompt_for = prompt_for
        self.labels = labels
        self.settings = settings
        self.log_path = log_path
        self.progress_path = progress_path
        self.sleep = sleep
        self.clock = clock
        self.attempts = load_log(log_path)
        self._lock = threading.Lock()          # guards the log file and the attempts it holds

    def _record(self, attempt: Attempt) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(attempt), ensure_ascii=False) + "\n")
            self.attempts.setdefault(attempt.key, []).append(asdict(attempt))

    def note(self, text: str) -> None:
        """Put a line in the progress log for something the stage must record."""
        self._progress(text)

    def _settled_already(self, call: Call) -> bool:
        with self._lock:
            return settled(self.attempts.get(call.key, []))

    def _progress(self, text: str) -> None:
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.progress_path, "a", encoding="utf-8") as handle:
            handle.write(f"{dt.datetime.now().isoformat(timespec='seconds')} {text}\n")

    def _one_request(self, call: Call, attempt_number: int) -> tuple[clients.Response | None, int, str | None]:
        """Send with resends on rate limits. Returns (response, resends, exhaustion reason)."""
        waits = self.settings["resend_waits_s"]
        resends = 0
        start = self.clock()
        while True:
            try:
                return self.complete(call, attempt_number), resends, None
            except clients.RateLimited as limited:
                if resends >= self.settings["max_resends"]:
                    return None, resends, f"rate_limit_exhausted: {self.settings['max_resends']} resends"
                if self.clock() - start > self.settings["max_resend_minutes"] * 60:
                    return None, resends, f"rate_limit_exhausted: {self.settings['max_resend_minutes']} minutes"
                wait = limited.retry_after if limited.retry_after is not None else waits[min(resends, len(waits) - 1)]
                resends += 1
                self.sleep(float(wait))

    def run_call(self, call: Call) -> dict:
        """Perform one call to settlement; returns its final attempt record."""
        with self._lock:
            existing = list(self.attempts.get(call.key, []))
        if settled(existing):
            return existing[-1]
        # Attempts are counted within the current episode, so a reopened call
        # gets its full budget again rather than starting over the cap.
        attempt_number = len(episode(existing))
        while attempt_number < self.settings["attempts_cap"]:
            started = dt.datetime.now().isoformat(timespec="seconds")
            response, resends, exhausted = None, 0, None
            error = None
            try:
                response, resends, exhausted = self._one_request(call, attempt_number)
            except clients.ServiceError as failure:
                error = str(failure)
            finished = dt.datetime.now().isoformat(timespec="seconds")
            common = dict(key=call.key, part=call.part, video_id=call.video_id, prompt=call.prompt,
                          run=call.run, input_mode=call.input_mode, model=self.model,
                          attempt=attempt_number, resends=resends, started_at=started, finished_at=finished)
            if exhausted:
                self._record(Attempt(**common, status=MISSING, failure="rate_limit_exhausted", label=None,
                                     justification=None, country_named=None, returned_model=None, served_by=None, input_tokens=None,
                                     output_tokens=None, reasoning_tokens=None, cut_off=False,
                                     error=exhausted, raw_sha256=None))
                return self.attempts[call.key][-1]
            if response is None:
                self._record(Attempt(**common, status="failed", failure="service_error", label=None,
                                     justification=None, country_named=None, returned_model=None, served_by=None, input_tokens=None,
                                     output_tokens=None, reasoning_tokens=None, cut_off=False,
                                     error=error, raw_sha256=None))
                attempt_number += 1
                continue
            # The manipulation part asks one extra question and the answer is read
            # from the same object. No other part asks for it, so no other part can
            # record one, and the key is never required for a call to be valid.
            country_key = (prompts.MANIPULATION_KEY
                           if call.part == MANIPULATION else None)
            parsed = parse.parse(response.text, self.labels, country_key)
            failure = "cut_off" if response.cut_off else parsed.failure
            status = VALID if failure is None else "failed"
            self._record(Attempt(**common, status=status, failure=failure,
                                 label=parsed.label if status == VALID else None,
                                 justification=parsed.justification if status == VALID else None,
                                 country_named=parsed.country_named,
                                 returned_model=response.returned_model,
                                 served_by=response.served_by, input_tokens=response.input_tokens,
                                 output_tokens=response.output_tokens, reasoning_tokens=response.reasoning_tokens,
                                 cut_off=response.cut_off, error=None,
                                 raw_sha256=hashlib.sha256(response.text.encode("utf-8")).hexdigest()))
            if status == VALID:
                return self.attempts[call.key][-1]
            attempt_number += 1
        last = dict(self.attempts[call.key][-1])
        if last["status"] != MISSING:
            self._record(Attempt(**{k: last[k] for k in ("key", "part", "video_id", "prompt", "run", "input_mode",
                                                        "model")},
                                 attempt=attempt_number, resends=0, status=MISSING,
                                 failure="attempts_exhausted", label=None, justification=None,
                                 country_named=None, returned_model=None, served_by=None, input_tokens=None, output_tokens=None,
                                 reasoning_tokens=None, cut_off=False,
                                 started_at=last["finished_at"], finished_at=last["finished_at"],
                                 error=None, raw_sha256=None))
        return self.attempts[call.key][-1]

    def run_part(self, calls: list[Call], part: str, every: int = 200, workers: int = 1) -> dict:
        """Run a part to completion; returns counts by status.

        `workers` calls are in flight at once. Whatever the number, calls are
        dispatched in the order given, which is the registered classification
        order; only the order of the answers varies.

        clients.Unrecoverable is not caught here: an exhausted account or a
        refused key stops the part at once, and the calls in flight are left
        unrecorded, so they stay unsettled and a later resume sends them.
        """
        counts = {VALID: 0, MISSING: 0, "already_settled": 0}
        self._progress(f"{self.model} {part}: start, {len(calls)} calls, {workers} at a time")

        def tally(record: dict, was_settled: bool) -> None:
            if was_settled:
                counts["already_settled"] += 1
            else:
                counts[record["status"]] = counts.get(record["status"], 0) + 1

        def report(done: int) -> None:
            if done % every == 0 or done == len(calls):
                self._progress(f"{self.model} {part}: {done}/{len(calls)} settled | "
                               + ", ".join(f"{k} {v}" for k, v in counts.items()))

        if workers <= 1:
            for index, call in enumerate(calls, start=1):
                was_settled = self._settled_already(call)
                tally(self.run_call(call), was_settled)
                report(index)
            return counts

        def work(call: Call) -> tuple[dict, bool]:
            was_settled = self._settled_already(call)
            return self.run_call(call), was_settled

        remaining = iter(calls)
        in_flight: set = set()
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def fill() -> None:
                """Keep twice the workers queued, so no worker ever waits for the main thread."""
                while len(in_flight) < workers * 2:
                    call = next(remaining, None)
                    if call is None:
                        return
                    in_flight.add(pool.submit(work, call))

            fill()
            while in_flight:
                finished, still_going = wait(in_flight, return_when=FIRST_COMPLETED)
                in_flight.clear()
                in_flight.update(still_going)
                for future in finished:
                    record, was_settled = future.result()     # a bug here stops the part; the log resumes it
                    tally(record, was_settled)
                    done += 1
                    report(done)
                fill()
        return counts
