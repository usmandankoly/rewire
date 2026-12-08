#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
asr_acquire.py — Verbatim ASR acquirer for screened INCLUDE videos.

Reads a screened INCLUDE Excel (e.g. afghanistan_INCLUDE.xlsx), selects the
videos that still need a transcript (transcript_available == "No"), and runs
each through the Apify actor `hgservices/speech-to-text` (Deepgram Nova-3,
auto language detection, verbatim). Writes one JSON per video into
transcripts/<country>/<video_id>.json with a `text` field — exactly the
format app.py's load_country_transcripts() reads.

Design (first-principles, matches the engine we specced):
  * ASYNC-RUN-AND-POLL, not run-sync: start the actor async (returns runId
    immediately, no 300s connection ceiling), poll GET /v2/actor-runs/{runId}
    until terminal, then fetch the run's dataset. Avoids the 408/502 storm.
  * CONCURRENCY via asyncio.Semaphore: many videos in flight at once, capped.
  * THREE-STATE labeling in a manifest:
      ok     -> transcript text obtained  (settled, written to disk)
      none   -> actor ran but produced no speech/empty  (settled, never retried)
      failed -> transport/timeout/5xx error  (transient, retried on re-run)
  * RESUMABLE: skips video_ids already ok/none in the manifest.

Usage:
  source ~/.apify_token         # exports APIFY_TOKEN
  python3 asr_acquire.py --include afghanistan_INCLUDE.xlsx --country afghanistan
  # options:
  #   --concurrency 8      how many videos in flight (default 6)
  #   --max-poll-secs 900  give up on a single run after this long (default 900)
  #   --dry-run            list what WOULD be ASR'd + cost estimate, spend nothing
  #   --limit N            only process first N (for a small paid smoke test)
"""

import os
import sys
import json
import time
import argparse
import asyncio
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

APIFY_TOKEN = os.environ.get("APIFY_TOKEN", "")
ACTOR = "hgservices~speech-to-text"          # slug form for the REST path
API = "https://api.apify.com/v2"
PRICE_PER_MIN = 0.015                          # $/audio-minute (for cost estimate only)


def log(msg: str):
    print(f"{datetime.now().strftime('%H:%M:%S')}  {msg}", flush=True)


# ----------------------------------------------------------------- manifest
def manifest_path(country_dir: Path) -> Path:
    return country_dir / "_asr_manifest.csv"


def load_manifest(country_dir: Path) -> dict:
    """Return {video_id: status} from prior runs (ok/none/failed)."""
    mp = manifest_path(country_dir)
    out = {}
    if mp.exists():
        try:
            df = pd.read_csv(mp)
            for _, r in df.iterrows():
                out[str(r["video_id"])] = str(r["status"])
        except Exception as e:
            log(f"warn: could not read manifest: {e}")
    return out


def append_manifest(country_dir: Path, rows: list):
    """Append rows [{video_id,status,language,duration_seconds,char_count,ts}]."""
    mp = manifest_path(country_dir)
    df_new = pd.DataFrame(rows)
    if mp.exists():
        try:
            df_old = pd.read_csv(mp)
            df = pd.concat([df_old, df_new], ignore_index=True)
            df = df.drop_duplicates(subset=["video_id"], keep="last")
        except Exception:
            df = df_new
    else:
        df = df_new
    df.to_csv(mp, index=False)


# ----------------------------------------------------------------- HTTP helpers
def _post_json(url: str, body: dict, timeout: int):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _get_json(url: str, timeout: int):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


# ----------------------------------------------------------------- one video
async def asr_one(sem: asyncio.Semaphore, loop, video_id: str, video_url: str,
                  max_poll_secs: int) -> dict:
    """
    Start the actor async, poll until terminal, fetch dataset, parse.
    Returns {video_id, status, text|None, language, duration_seconds, char_count}.
    Never raises for content problems — only transport errors bubble to 'failed'.
    """
    async with sem:
        try:
            # 1) start async run (no wait) -> get runId
            start_url = f"{API}/acts/{ACTOR}/runs?token={APIFY_TOKEN}"
            run_input = {"videoUrl": video_url, "smartFormat": False, "diarize": False}
            started = await loop.run_in_executor(
                None, lambda: _post_json(start_url, run_input, 60))
            run = started.get("data", started)
            run_id = run.get("id")
            ds_id = run.get("defaultDatasetId")
            if not run_id:
                return {"video_id": video_id, "status": "failed", "text": None,
                        "language": "", "duration_seconds": 0, "char_count": 0}

            # 2) poll run status until terminal (no 300s ceiling)
            status_url = f"{API}/actor-runs/{run_id}?token={APIFY_TOKEN}"
            t0 = time.time()
            terminal = {"SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"}
            st = "RUNNING"
            while time.time() - t0 < max_poll_secs:
                await asyncio.sleep(4)
                info = await loop.run_in_executor(
                    None, lambda: _get_json(status_url, 60))
                d = info.get("data", info)
                st = d.get("status", "RUNNING")
                ds_id = d.get("defaultDatasetId", ds_id)
                if st in terminal:
                    break
            if st != "SUCCEEDED":
                # timed out or actor failed -> transient, retry next run
                return {"video_id": video_id, "status": "failed", "text": None,
                        "language": "", "duration_seconds": 0, "char_count": 0}

            # 3) fetch dataset items (token required — run datasets are private)
            items_url = (f"{API}/datasets/{ds_id}/items"
                         f"?format=json&clean=true&token={APIFY_TOKEN}")
            items = await loop.run_in_executor(
                None, lambda: _get_json(items_url, 120))
            if not items:
                return {"video_id": video_id, "status": "none", "text": None,
                        "language": "", "duration_seconds": 0, "char_count": 0}

            it = items[0]
            # NOTE: field names confirmed against the probe; transcript is the
            # verbatim text, language is auto-detected, durationSeconds numeric.
            import html as _html
            raw = it.get("transcript") or ""
            # decode HTML entities (&#39; -> ', &amp; -> &) for true verbatim text
            text = _html.unescape(raw).strip()
            lang = it.get("language") or ""
            dur = it.get("durationSeconds") or 0
            if text:
                return {"video_id": video_id, "status": "ok", "text": text,
                        "language": lang, "duration_seconds": dur,
                        "char_count": len(text)}
            else:
                # ran fine but no speech -> terminal none, never retry
                return {"video_id": video_id, "status": "none", "text": None,
                        "language": lang, "duration_seconds": dur, "char_count": 0}

        except (urllib.error.HTTPError, urllib.error.URLError,
                TimeoutError, OSError) as e:
            log(f"[{video_id}] transport error: {e} -> failed (will retry)")
            return {"video_id": video_id, "status": "failed", "text": None,
                    "language": "", "duration_seconds": 0, "char_count": 0}


# ----------------------------------------------------------------- main
async def run(include_xlsx: str, country: str, concurrency: int,
              max_poll_secs: int, dry_run: bool, limit: int):
    if not APIFY_TOKEN:
        log("FATAL: APIFY_TOKEN not set. Run: source ~/.apify_token")
        sys.exit(1)

    transcripts_root = Path(os.environ.get("TRANSCRIPTS_DIR", "transcripts")).expanduser()
    country_dir = transcripts_root / country
    country_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(include_xlsx).fillna("")
    # only INCLUDE rows that still need a transcript
    if "decision" in df.columns:
        df = df[df["decision"] == "INCLUDE"]
    if "transcript_available" in df.columns:
        need = df[df["transcript_available"] == "No"].copy()
    else:
        need = df.copy()

    # resume: drop ones already settled (ok/none) in the manifest
    done = load_manifest(country_dir)
    settled = {vid for vid, stt in done.items() if stt in ("ok", "none")}
    before = len(need)
    need = need[~need["id"].astype(str).isin(settled)]
    log(f"{country}: {before} need ASR; {len(settled)} already settled; "
        f"{len(need)} to do this run")

    if limit and limit > 0:
        need = need.head(limit)
        log(f"--limit {limit}: processing only first {len(need)}")

    if dry_run:
        # cost estimate from duration column if present
        mins = 0.0
        if "duration" in need.columns:
            secs = pd.to_numeric(need["duration"], errors="coerce").fillna(0)
            known = secs[secs > 0]
            if len(known):
                mean_min = known.mean() / 60
                mins = mean_min * len(need)   # extrapolate mean across all
        est = mins * PRICE_PER_MIN
        log(f"DRY-RUN: would ASR {len(need)} videos")
        log(f"  est audio-minutes ≈ {mins:,.0f}  ->  est cost ≈ ${est:,.2f} "
            f"(@ ${PRICE_PER_MIN}/min)")
        log("  (no runs started, nothing charged)")
        return

    if need.empty:
        log("nothing to do — all INCLUDE videos already have transcripts.")
        return

    sem = asyncio.Semaphore(concurrency)
    loop = asyncio.get_running_loop()
    tasks = [asr_one(sem, loop, str(r["id"]), str(r["url"]), max_poll_secs)
             for _, r in need.iterrows()]

    ok = none = failed = 0
    batch_rows = []
    done_count = 0
    total = len(tasks)
    for coro in asyncio.as_completed(tasks):
        res = await coro
        done_count += 1
        vid = res["video_id"]
        status = res["status"]
        if status == "ok":
            # write the transcript JSON where app.py expects it
            payload = {
                "video_id": vid,
                "text": res["text"],
                "language_code": res["language"],
                "duration_seconds": res["duration_seconds"],
                "char_count": res["char_count"],
                "source": "asr:hgservices/speech-to-text",
                "acquired_at": datetime.now(timezone.utc).isoformat(),
            }
            (country_dir / f"{vid}.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            ok += 1
        elif status == "none":
            none += 1
        else:
            failed += 1

        batch_rows.append({
            "video_id": vid, "status": status,
            "language": res["language"], "duration_seconds": res["duration_seconds"],
            "char_count": res["char_count"],
            "ts": datetime.now(timezone.utc).isoformat(),
        })

        # flush manifest every 10 for crash-safety / resumability
        if len(batch_rows) >= 10:
            append_manifest(country_dir, batch_rows)
            batch_rows = []

        if done_count % 10 == 0 or done_count == total:
            log(f"[{country}] {done_count}/{total}  "
                f"(ok={ok} none={none} failed={failed})")

    if batch_rows:
        append_manifest(country_dir, batch_rows)

    log(f"DONE {country}: ok={ok}  none={none}  failed={failed}  "
        f"(transcripts in {country_dir})")
    if failed:
        log(f"  {failed} transient failures — re-run the same command to retry them.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include", required=True, help="screened INCLUDE xlsx")
    ap.add_argument("--country", required=True, help="country slug (folder name)")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-poll-secs", type=int, default=900)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    asyncio.run(run(a.include, a.country, a.concurrency,
                    a.max_poll_secs, a.dry_run, a.limit))


if __name__ == "__main__":
    main()
