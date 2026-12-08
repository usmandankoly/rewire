#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
asr_local.py  (v3) - local GPU ASR for INCLUDE videos (no Apify, no per-minute cost).

Per video:  yt-dlp audio  ->  speech detector  ->  language from several points
            ->  Whisper transcription  ->  transcripts/<country>/<id>.json

What v3 adds (lessons from the 17-country run and the validation run):
  * SPEECH CHECK FIRST: a voice-activity detector (faster-whisper's bundled
    Silero VAD, CPU, run in the download threads) measures how much of the
    audio is speech. Near-silent videos are settled as 'none' without
    transcribing: saves GPU time and avoids hallucinated text.
  * LANGUAGE FROM SEVERAL POINTS: Whisper's language detection on 30-second
    windows at the start, 25%, 50%, 75% and the densest speech stretch; the
    transcript language is the speech-weighted majority, not the first 30 s.
  * CONFIDENCE KEPT: every segment's no-speech probability, log-probability
    and compression ratio are saved, plus 'text_clean' (low-confidence and
    repetitive segments removed) next to the raw 'text'.
  * ALL COUNTRIES: --every discovers every <country>_INCLUDE.xlsx in --dir
    (by default leaving out the 17 already done).
  * BREADTH FIRST: countries are interleaved (round-robin), so a stop or a
    YouTube block still leaves balanced coverage; --per-country-cap N limits
    each country to N transcripts for a first pass.

Unchanged: producer/consumer threads, deep on-disk buffer, self-healing
YouTube backoff, resumable manifests (ok / none / failed), existing JSONs are
never touched or redone.

Usage (project folder, .venv active):
  # count first, nothing downloaded
  python3 asr_local.py --dir . --every --backend openai --model turbo --dry-run
  # full run on the remaining countries, detached
  nohup python3 asr_local.py --dir . --every --backend openai --model turbo \\
        --force-ipv4 --download-workers 5 --prefetch 48 --sleep 0.5 > asr_all.log 2>&1 &
  # breadth-first first pass: at most 150 transcripts per country
  ... --every --per-country-cap 150 ...
  # the original 17-country commands still work (--all / --only)
"""

import os
import sys
import json
import time
import queue
import random
import shutil
import argparse
import threading
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

TARGETS = ["australia", "canada", "france", "denmark", "estonia", "latvia",
           "china", "japan", "egypt", "iran", "indonesia", "georgia",
           "azerbaijan", "kazakhstan", "india", "bangladesh", "kenya"]

SR, WIN = 16000, 30
# yt-dlp (and the deno helper it uses for YouTube's JS checks) must see the same
# cache location as when run by hand; main() later points XDG_CACHE_HOME at the
# project folder for the Whisper model, so remember the original value here.
_ORIG_XDG = os.environ.get("XDG_CACHE_HOME")


def ytdlp_env():
    env = dict(os.environ)
    if _ORIG_XDG is None:
        env.pop("XDG_CACHE_HOME", None)
    else:
        env["XDG_CACHE_HOME"] = _ORIG_XDG
    return env
OBSERVED_PER_DAY = 2300  # videos/day achieved on the 17-country run


def log(msg):
    print(f"{datetime.now().strftime('%H:%M:%S')}  {msg}", flush=True)


# --------------------------------------------------------------- manifest
def manifest_path(country_dir):
    return country_dir / "_asr_manifest.csv"


def load_settled(country_dir):
    mp = manifest_path(country_dir)
    out = {}
    if mp.exists():
        try:
            for _, r in pd.read_csv(mp).iterrows():
                out[str(r["video_id"])] = str(r["status"])
        except Exception as e:
            log(f"warn: manifest read failed for {country_dir.name}: {e}")
    return out


_mlock = threading.Lock()


def append_manifest(country_dir, rows):
    if not rows:
        return
    mp = manifest_path(country_dir)
    with _mlock:
        new = pd.DataFrame(rows)
        if mp.exists():
            try:
                old = pd.read_csv(mp)
                df = pd.concat([old, new], ignore_index=True).drop_duplicates(
                    subset=["video_id"], keep="last")
            except Exception:
                df = new
        else:
            df = new
        df.to_csv(mp, index=False)


# --------------------------------------------------------------- targets
def discover_countries(d, include_17):
    found = sorted(p.name[:-len("_INCLUDE.xlsx")] for p in Path(d).glob("*_INCLUDE.xlsx"))
    if not include_17:
        found = [c for c in found if c not in TARGETS]
    return found


def read_include(base, c):
    p = base / f"{c}_INCLUDE.xlsx"
    if not p.exists():
        log(f"note: no {p.name}")
        return []
    d = pd.read_excel(p).fillna("")
    cid = next((x for x in d.columns if x.lower() in ("id", "video_id")), None)
    cu = next((x for x in d.columns if x.lower() in ("url", "video_url")), None)
    if cid is None:
        log(f"note: {p.name} has no id column, skipped")
        return []
    rows = []
    for _, r in d.iterrows():
        vid = str(r[cid]).strip()
        if not vid:
            continue
        url = str(r[cu]) if cu and str(r[cu]).strip() else f"https://www.youtube.com/watch?v={vid}"
        rows.append((c, vid, url))
    return rows


def load_targets(a):
    """Return (countries, [(country, video_id, url), ...])."""
    if a.every:
        countries = discover_countries(a.dir, a.with_17)
    elif a.only:
        countries = [s.strip().lower() for s in a.only.split(",") if s.strip()]
    elif a.all:
        countries = TARGETS
    else:
        log("FATAL: pass --every, --only <countries> or --all")
        sys.exit(1)
    if not countries:
        log("FATAL: no countries found")
        sys.exit(1)
    want = a.decision.upper()

    if not a.master:
        if want != "INCLUDE":
            log("FATAL: --decision EXCLUDE/BOTH needs --master")
            sys.exit(1)
        base = Path(a.dir)
        rows = []
        for c in countries:
            rows += read_include(base, c)
        return countries, rows

    df = (pd.read_parquet(a.master) if a.master.endswith(".parquet")
          else pd.read_csv(a.master))
    df = df[df["country"].isin(countries)].copy()

    def to_rows(sub):
        return [(str(r["country"]), str(r["video_id"]),
                 str(r.get("url", "") or f"https://www.youtube.com/watch?v={r['video_id']}"))
                for _, r in sub.iterrows()]

    rows = []
    if want in ("INCLUDE", "BOTH"):
        rows += to_rows(df[df["decision"] == "INCLUDE"])
    if want in ("EXCLUDE", "BOTH"):
        exc = df[df["decision"] == "EXCLUDE"]
        if a.exclude_sample and a.exclude_sample > 0:
            parts = [g.sample(n=min(len(g), a.exclude_sample), random_state=a.seed)
                     for _, g in exc.groupby("country")]
            exc = pd.concat(parts) if parts else exc.iloc[0:0]
        rows += to_rows(exc)
    return countries, rows


def order_work(todo, done_ok, cap, seed):
    """Shuffle within country (seeded), apply the per-country cap counting
    transcripts already done, then interleave countries round-robin."""
    rng = random.Random(seed)
    by_c = {}
    for item in todo:
        by_c.setdefault(item[0], []).append(item)
    for c in sorted(by_c):
        rng.shuffle(by_c[c])
        if cap:
            by_c[c] = by_c[c][:max(0, cap - done_ok.get(c, 0))]
    out, i = [], 0
    lists = [by_c[c] for c in sorted(by_c)]
    while any(i < len(x) for x in lists):
        for x in lists:
            if i < len(x):
                out.append(x[i])
        i += 1
    return out


# --------------------------------------------------------------- download
_BOT = ["sign in to confirm you're not a bot", "confirm you’re not a bot",
        "not a bot", "http error 429", "too many requests", "429",
        "rate-limited", "rate limited", "temporarily blocked"]
_UNAVAIL = ["video unavailable", "video is unavailable", "private video", "members-only", "member-only",
            "this video is not available", "has been removed", "video has been removed",
            "account associated with this video has been terminated",
            "sign in to confirm your age", "who has blocked it", "not available in your country",
            "this live event has ended", "requested format is not available"]


def classify_err(stderr: str) -> str:
    s = (stderr or "").lower()
    if any(k in s for k in _BOT):
        return "throttled"
    if any(k in s for k in _UNAVAIL):
        return "unavailable"
    return "error"


def download_audio(url, vid, tmpdir, opt):
    """yt-dlp -> 16 kHz mono wav. Returns (status, path).
    Each download gets its own copy of the cookies file, because yt-dlp writes
    cookies back after every run and parallel runs would corrupt a shared file.
    On a non-throttle failure, yt-dlp's last error line is logged."""
    out = os.path.join(tmpdir, f"{vid}.wav")
    cookie_copy = None
    cmd = ["yt-dlp", "-f", "bestaudio/best", "--no-playlist", "--quiet",
           "--no-warnings", "--no-progress", "-x", "--audio-format", "wav",
           "--postprocessor-args", "ffmpeg:-ac 1 -ar 16000",
           "-o", os.path.join(tmpdir, f"{vid}.%(ext)s")]
    if opt.get("force_ipv4"):
        cmd.append("--force-ipv4")
    if opt.get("cookies"):
        cookie_copy = os.path.join(tmpdir, f"{vid}.cookies.txt")
        try:
            shutil.copyfile(opt["cookies"], cookie_copy)
            os.chmod(cookie_copy, 0o600)
        except OSError as e:
            log(f"[{vid}] could not copy cookies file ({e}); using it directly")
            cookie_copy = opt["cookies"]
        cmd += ["--cookies", cookie_copy]
    elif opt.get("cookies_from_browser"):
        cmd += ["--cookies-from-browser", opt["cookies_from_browser"]]
    if opt.get("proxy"):
        cmd += ["--proxy", opt["proxy"]]
    if opt.get("player_client"):
        cmd += ["--extractor-args", f"youtube:player_client={opt['player_client']}"]
    if opt.get("sleep_requests"):
        cmd += ["--sleep-requests", str(opt["sleep_requests"])]
    if opt.get("sleep_interval"):
        cmd += ["--sleep-interval", str(opt["sleep_interval"]),
                "--max-sleep-interval", str(opt.get("max_sleep_interval") or opt["sleep_interval"])]
    if opt.get("limit_rate"):
        cmd += ["--limit-rate", str(opt["limit_rate"])]
    cmd.append(url)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=ytdlp_env())
    except subprocess.TimeoutExpired:
        log(f"[{vid}] yt-dlp timed out")
        return "error", None
    finally:
        if cookie_copy and cookie_copy != opt.get("cookies"):
            try:
                os.remove(cookie_copy)
            except OSError:
                pass
    if r.returncode == 0 and os.path.exists(out):
        return "ok", out
    status = classify_err(r.stderr)
    if status == "error":
        lines = [x.strip() for x in (r.stderr or "").splitlines() if x.strip()]
        tail = lines[-1][:220] if lines else f"exit code {r.returncode}, no output file"
        log(f"[{vid}] yt-dlp failed: {tail}")
    return status, None


class Throttle:
    """Shared, self-healing backoff for YouTube bot-walls."""

    def __init__(self, base, cap, recover_after):
        self.lock = threading.Lock()
        self.pause_until = 0.0
        self.backoff = base
        self.base = base
        self.cap = cap
        self.recover_after = recover_after
        self.consec_ok = 0
        self.throttle_events = 0

    def wait_if_paused(self):
        while True:
            with self.lock:
                remaining = self.pause_until - time.time()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 5))

    def on_throttle(self):
        with self.lock:
            self.consec_ok = 0
            self.throttle_events += 1
            wait = self.backoff
            self.pause_until = max(self.pause_until, time.time() + wait)
            self.backoff = min(self.backoff * 2, self.cap)
            return wait, self.throttle_events

    def on_ok(self):
        with self.lock:
            self.consec_ok += 1
            if self.consec_ok >= self.recover_after and self.backoff > self.base:
                self.backoff = self.base
                return True
            return False


# ------------------------------------------------------- speech + language
def load_vad():
    try:
        import numpy as np
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        def run(audio):
            return get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500))
        run(np.zeros(SR, dtype=np.float32))
        return run
    except Exception as e:
        log(f"note: speech detector unavailable ({e}); every video will be transcribed")
        return None


def overlap_frac(ts, st, en):
    if ts is None:
        return None
    tot = 0.0
    for t in ts:
        a, b = t["start"] / SR, t["end"] / SR
        tot += max(0.0, min(b, en) - max(a, st))
    return round(tot / max(1e-6, en - st), 3)


def window_starts(dur, ts, n=4):
    if dur <= WIN:
        return [("start", 0.0)]
    cands = [("start", 0.0)]
    for k in range(1, n):
        center = dur * k / n
        cands.append((f"p{int(100 * k / n)}", min(max(center - WIN / 2, 0.0), dur - WIN)))
    if ts:
        import numpy as np
        mask = np.zeros(int(dur) + 2)
        for t in ts:
            mask[int(t["start"] / SR):int(t["end"] / SR) + 1] = 1
        best, bs = -1.0, 0
        for st in range(0, max(1, int(dur - WIN) + 1), 5):
            v = float(mask[st:st + WIN].sum())
            if v > best:
                best, bs = v, st
        cands.append(("densest", float(bs)))
    out = []
    for name, st in cands:
        if all(abs(st - o[1]) >= 10 for o in out):
            out.append((name, st))
    return out


class Transcriber:
    def __init__(self, backend, model, device, compute):
        self.backend = backend
        if backend == "faster":
            from faster_whisper import WhisperModel
            self.m = WhisperModel(model, device=device, compute_type=compute)
            self.whisper = None
        else:
            import whisper
            self.whisper = whisper
            self.m = whisper.load_model(model, device=device)

    def detect_windows(self, audio, dur, ts):
        """Language at several 30-s windows; returns (chosen, windows)."""
        w = self.whisper
        dets = []
        for name, st in window_starts(dur, ts):
            seg = w.pad_or_trim(audio[int(st * SR):int((st + WIN) * SR)])
            mel = w.log_mel_spectrogram(seg, n_mels=self.m.dims.n_mels).to(self.m.device)
            _, probs = self.m.detect_language(mel)
            top = max(probs, key=probs.get)
            dets.append({"window": name, "start_s": round(st, 1), "lang": top,
                         "prob": round(float(probs[top]), 3),
                         "vad_frac": overlap_frac(ts, st, min(dur, st + WIN))})
        usable = [d for d in dets if d["vad_frac"] is None or d["vad_frac"] >= 0.3] or dets
        score = {}
        for d in usable:
            wt = d["prob"] * (1.0 if d["vad_frac"] is None else max(d["vad_frac"], 0.05))
            score[d["lang"]] = score.get(d["lang"], 0.0) + wt
        return max(score, key=score.get), dets

    def run_v3(self, path, ts, a):
        """Full v3 pipeline for one file. Returns a result dict."""
        if self.backend == "faster":  # legacy path (no CUDA build on ARM)
            segs, info = self.m.transcribe(path, language=None, vad_filter=True, beam_size=1)
            text = " ".join(s.text.strip() for s in segs).strip()
            return {"status": "ok" if text else "none", "text": text, "text_clean": text,
                    "language_code": info.language or "", "duration_seconds": float(info.duration or 0)}
        w = self.whisper
        audio = w.load_audio(path)
        truncated = False
        if a.max_dur and len(audio) > a.max_dur * SR:
            audio, truncated = audio[:int(a.max_dur * SR)], True
        dur = len(audio) / SR
        vad_frac = overlap_frac(ts, 0.0, dur)
        if vad_frac is not None and vad_frac < a.min_speech_frac:
            return {"status": "none", "reason": "no_speech", "duration_seconds": round(dur, 1),
                    "vad_speech_frac": vad_frac, "language_code": ""}
        chosen, dets = self.detect_windows(audio, dur, ts)
        r = self.m.transcribe(audio, language=chosen,
                              condition_on_previous_text=False, no_speech_threshold=0.6,
                              compression_ratio_threshold=2.4, logprob_threshold=-1.0)
        segs = []
        for s in r.get("segments") or []:
            segs.append({"start": round(float(s["start"]), 2), "end": round(float(s["end"]), 2),
                         "text": s["text"].strip(),
                         "avg_logprob": round(float(s["avg_logprob"]), 3),
                         "no_speech_prob": round(float(s["no_speech_prob"]), 3),
                         "compression_ratio": round(float(s["compression_ratio"]), 2)})
        conf = [s for s in segs if s["no_speech_prob"] < 0.6 and s["avg_logprob"] > -1.0
                and s["compression_ratio"] < 2.4 and s["text"]]
        text = r.get("text", "").strip()
        text_clean = " ".join(s["text"] for s in conf).strip()
        sdur = [max(0.0, s["end"] - s["start"]) for s in segs]
        tot = sum(sdur) or 1.0
        return {
            "status": "ok" if text else "none", "reason": "" if text else "empty",
            "text": text, "text_clean": text_clean,
            "language_code": chosen, "language_first30": dets[0]["lang"],
            "language_windows": dets, "duration_seconds": round(dur, 1),
            "truncated": truncated, "vad_speech_frac": vad_frac,
            "speech_confident_s": round(sum(s["end"] - s["start"] for s in conf), 1),
            "mean_logprob": round(sum(s["avg_logprob"] * d for s, d in zip(segs, sdur)) / tot, 3) if segs else None,
            "mean_no_speech": round(sum(s["no_speech_prob"] * d for s, d in zip(segs, sdur)) / tot, 3) if segs else None,
            "n_segments": len(segs), "n_confident_segments": len(conf), "segments": segs,
        }


# --------------------------------------------------------------- main
def run(a):
    troot = Path(a.out_root)
    countries, targets = load_targets(a)

    todo, done_ok = [], {}
    settled_cache = {}
    for c, vid, url in targets:
        cdir = troot / c
        if c not in settled_cache:
            settled_cache[c] = load_settled(cdir) if cdir.exists() else {}
        if (cdir / f"{vid}.json").exists():
            done_ok[c] = done_ok.get(c, 0) + 1
            continue
        if settled_cache[c].get(vid) in ("ok", "none"):
            continue
        todo.append((c, vid, url))
    todo = order_work(todo, done_ok, a.per_country_cap, a.seed)
    if a.limit:
        todo = todo[:a.limit]

    n_c = len({c for c, _, _ in targets})
    log(f"{len(countries)} countries, {len(targets)} INCLUDE videos; "
        f"{sum(done_ok.values())} already transcribed; {len(todo)} to process this run")
    if a.dry_run:
        per = pd.Series([c for c, _, _ in todo]).value_counts() if todo else pd.Series(dtype=int)
        tot = pd.Series([c for c, _, _ in targets]).value_counts()
        tab = pd.DataFrame({"include": tot, "already_done": pd.Series(done_ok),
                            "to_process": per}).fillna(0).astype(int).sort_values("to_process", ascending=False)
        pd.set_option("display.max_rows", 400)
        print(tab.to_string())
        print(f"\nTOTAL to process: {len(todo)} across {n_c} countries")
        days = len(todo) / OBSERVED_PER_DAY
        print(f"rough time at the 17-country pace (~{OBSERVED_PER_DAY}/day): "
              f"{days:.1f} days  (skipping silent videos will shave some off)")
        log("DRY-RUN: nothing downloaded or transcribed.")
        return
    if not todo:
        log("nothing to do.")
        return

    log(f"loading {a.backend}/{a.model} on {a.device} ...")
    tx = Transcriber(a.backend, a.model, a.device, a.compute)
    vad = load_vad() if a.backend == "openai" else None
    load_audio = tx.whisper.load_audio if tx.whisper else None

    ydl_opt = {
        "force_ipv4": a.force_ipv4, "cookies": a.cookies or None,
        "cookies_from_browser": a.cookies_from_browser or None,
        "proxy": a.proxy or None, "player_client": a.player_client or None,
        "sleep_requests": a.sleep or None, "sleep_interval": a.sleep_interval or None,
        "max_sleep_interval": a.max_sleep_interval or None,
        "limit_rate": a.limit_rate or None,
    }
    throttle = Throttle(a.backoff_base, a.backoff_cap, a.recover_after)
    tmpdir = tempfile.mkdtemp(prefix="asr_audio_")
    reservoir = max(a.prefetch, a.download_workers + 2)
    ready = queue.Queue(maxsize=reservoir)
    work = queue.Queue()
    for c, vid, url in todo:
        work.put((c, vid, url, 0))

    def downloader():
        while True:
            throttle.wait_if_paused()
            try:
                c, vid, url, tries = work.get_nowait()
            except queue.Empty:
                return
            try:
                status, path = download_audio(url, f"{c}__{vid}", tmpdir, ydl_opt)
            except Exception as e:
                log(f"[{vid}] downloader error: {e}")
                status, path = "error", None
            if status == "ok":
                throttle.on_ok()
                ts = None
                if vad and load_audio:
                    try:
                        ts = vad(load_audio(path))
                    except Exception as e:
                        log(f"[{vid}] speech detector failed ({e}); transcribing anyway")
                ready.put((c, vid, path, ts))
            elif status == "unavailable":
                ready.put((c, vid, None, None))
            elif status == "throttled":
                wait, n = throttle.on_throttle()
                log(f"⚠  YouTube bot-wall/429 hit ({n} so far) - pausing downloads "
                    f"~{int(wait)}s, then resuming. No data lost.")
                if tries + 1 <= a.max_throttle_retries:
                    work.put((c, vid, url, tries + 1))
                else:
                    ready.put((c, vid, "__FAILED__", None))
            else:
                ready.put((c, vid, "__FAILED__", None))

    for _ in range(a.download_workers):
        threading.Thread(target=downloader, daemon=True).start()

    ok = none = silent = failed = 0
    batch = {}
    total = len(todo)
    now = lambda: datetime.now(timezone.utc).isoformat()
    for i in range(total):
        c, vid, path, ts = ready.get()
        cdir = troot / c
        cdir.mkdir(parents=True, exist_ok=True)
        row = {"video_id": vid, "status": "failed", "language": "", "duration_seconds": 0,
               "char_count": 0, "vad_speech_frac": "", "reason": "", "ts": now()}
        if path == "__FAILED__":
            failed += 1
        elif path is None:
            none += 1
            row.update(status="none", reason="unavailable")
        else:
            try:
                res = tx.run_v3(path, ts, a)
                row.update(status=res["status"], language=res.get("language_code", ""),
                           duration_seconds=res.get("duration_seconds", 0),
                           vad_speech_frac=res.get("vad_speech_frac", ""),
                           reason=res.get("reason", ""))
                if res["status"] == "ok":
                    payload = {"video_id": vid, **{k: v for k, v in res.items()
                                                    if k not in ("status", "reason")},
                               "char_count": len(res["text"]),
                               "char_count_clean": len(res.get("text_clean", "")),
                               "source": f"whisper:{a.model}", "pipeline": "v3",
                               "acquired_at": now()}
                    (cdir / f"{vid}.json").write_text(
                        json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    row["char_count"] = payload["char_count"]
                    ok += 1
                else:
                    none += 1
                    silent += res.get("reason") == "no_speech"
            except Exception as e:
                failed += 1
                row.update(status="failed", reason=f"transcribe: {str(e)[:120]}")
                log(f"[{vid}] transcribe error: {e} -> failed")
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        batch.setdefault(c, []).append(row)
        if sum(len(v) for v in batch.values()) >= 10:
            for cc, rows in batch.items():
                append_manifest(troot / cc, rows)
            batch = {}
        if (i + 1) % 10 == 0 or (i + 1) == total:
            log(f"{i + 1}/{total}  ok={ok} none={none} (silent={silent}) failed={failed}  "
                f"buffered={ready.qsize()}/{reservoir}")

    for cc, rows in batch.items():
        append_manifest(troot / cc, rows)
    shutil.rmtree(tmpdir, ignore_errors=True)
    log(f"DONE: ok={ok} none={none} (silent={silent}) failed={failed}  (transcripts in {troot})")
    if failed:
        log(f"  {failed} transient failures - re-run the same command to retry.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="", help="master.parquet / master.csv")
    ap.add_argument("--dir", default=".", help="folder with *_INCLUDE.xlsx")
    ap.add_argument("--every", action="store_true",
                    help="every country with a <country>_INCLUDE.xlsx in --dir (minus the 17 already done)")
    ap.add_argument("--with-17", action="store_true", help="with --every, keep the 17 original countries")
    ap.add_argument("--only", default="", help="comma-separated countries")
    ap.add_argument("--all", action="store_true", help="the 17 original target countries")
    ap.add_argument("--per-country-cap", type=int, default=0,
                    help="at most N transcripts per country this pass (0 = no cap)")
    ap.add_argument("--decision", default="INCLUDE",
                    choices=["INCLUDE", "EXCLUDE", "BOTH", "include", "exclude", "both"])
    ap.add_argument("--exclude-sample", type=int, default=0, metavar="N")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default="transcripts")
    ap.add_argument("--backend", default="openai", choices=["faster", "openai"])
    ap.add_argument("--model", default="turbo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute", default="int8_float16")
    ap.add_argument("--download-workers", type=int, default=5)
    ap.add_argument("--prefetch", type=int, default=48,
                    help="on-disk audio buffer depth ahead of the GPU")
    ap.add_argument("--min-speech-frac", type=float, default=0.02,
                    help="skip transcription if the speech detector finds less speech than this share")
    ap.add_argument("--max-dur", type=int, default=0,
                    help="transcribe at most this many seconds per video (0 = whole video)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")

    g = ap.add_argument_group("yt-dlp hardening")
    g.add_argument("--cookies", default="")
    g.add_argument("--cookies-from-browser", default="")
    g.add_argument("--proxy", default="")
    g.add_argument("--force-ipv4", action="store_true")
    g.add_argument("--player-client", default="")
    g.add_argument("--sleep", type=float, default=1.0)
    g.add_argument("--sleep-interval", type=float, default=0.0)
    g.add_argument("--max-sleep-interval", type=float, default=0.0)
    g.add_argument("--limit-rate", default="")
    g.add_argument("--backoff-base", type=float, default=60.0)
    g.add_argument("--backoff-cap", type=float, default=1800.0)
    g.add_argument("--recover-after", type=int, default=25)
    g.add_argument("--max-throttle-retries", type=int, default=8)
    a = ap.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(a.out_root).resolve().parent / ".hf_cache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(a.out_root).resolve().parent / ".cache"))
    run(a)


if __name__ == "__main__":
    main()
