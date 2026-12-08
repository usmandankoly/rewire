#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
asr_whisper.py — LOCAL Whisper ASR acquirer (free, runs on the GB10).

For low-resource languages (Dari, Pashto, and most non-high-resource langs)
Deepgram fails but Whisper large-v3 works when the language is FORCED. This
reads a screened INCLUDE/NEED_ASR xlsx, downloads each video's audio with
yt-dlp, transcribes with Whisper (language forced per country), cleans the
output, and writes transcripts/<country>/<video_id>.json — the exact format
app.py / the pipeline reads.

WHY FORCED LANGUAGE: auto-detect misfires on low-resource audio (that's what
produced the Korean/Turkish garbage from Deepgram). Forcing e.g. fa makes
Whisper transcribe Dari faithfully (validated: 11,600 chars on a 25-min vlog).

USAGE
  python3 asr_whisper.py --include afghanistan_NEED_ASR.xlsx --country afghanistan --lang fa
  # options:
  #   --model large-v3   (default; 'medium' is ~2x faster, still good on Dari)
  #   --lang fa          force language (fa=Dari/Persian, ps=Pashto, es, zh, ...)
  #   --alt-lang ps      if primary yields < --min-chars, retry with this lang
  #   --min-chars 200    threshold below which we retry with --alt-lang
  #   --limit N          only first N (smoke test)
  #   --keep-audio       don't delete downloaded audio after transcription

Requires: ffmpeg, yt-dlp, openai-whisper (all already installed on the Spark).
"""

import os
import re
import sys
import json
import glob
import argparse
import subprocess
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


def log(msg):
    print(f"{datetime.now():%H:%M:%S}  {msg}", flush=True)


def collapse_repeats(text: str) -> str:
    """Whisper loops on music/silence (e.g. 'موسیقی موسیقی ...' x19). Collapse
    3+ consecutive identical tokens down to one, and identical repeated lines."""
    if not text:
        return text
    # collapse repeated whitespace-delimited tokens
    toks = text.split()
    out = []
    for t in toks:
        if len(out) >= 2 and out[-1] == t and out[-2] == t:
            continue  # already have two of these in a row, skip further repeats
        out.append(t)
    cleaned = " ".join(out)
    # collapse identical repeated bracketed markers like [Music][Music]
    cleaned = re.sub(r'(\[[^\]]+\])(\s*\1){2,}', r'\1', cleaned)
    return cleaned.strip()


def download_audio(video_id: str, url: str, workdir: Path) -> Path | None:
    """yt-dlp the audio track to workdir/<id>.<ext>. Returns path or None."""
    out_tmpl = str(workdir / f"{video_id}.%(ext)s")
    # bestaudio; Whisper reads webm/m4a/opus fine via ffmpeg
    cmd = ["yt-dlp", "-f", "bestaudio", "--no-playlist", "-o", out_tmpl,
           "--cookies-from-browser", "firefox",
           "--remote-components", "ejs:github",
           "--sleep-interval", "2", "--max-sleep-interval", "6",
           "--quiet", "--no-warnings", url]
    try:
        subprocess.run(cmd, check=True, timeout=300,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        log(f"  [{video_id}] download failed: {type(e).__name__}")
        return None
    cands = glob.glob(str(workdir / f"{video_id}.*"))
    return Path(cands[0]) if cands else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include", required=True)
    ap.add_argument("--country", required=True)
    ap.add_argument("--lang", required=True, help="forced language (fa, ps, es, zh, ...)")
    ap.add_argument("--alt-lang", default=None, help="retry lang if primary too short")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep-audio", action="store_true")
    a = ap.parse_args()

    import whisper  # imported here so --help works without the heavy import

    store = Path(os.environ.get("TRANSCRIPTS_DIR", "transcripts")).expanduser() / a.country
    store.mkdir(parents=True, exist_ok=True)
    workdir = Path("asr_audio_tmp"); workdir.mkdir(exist_ok=True)

    df = pd.read_excel(a.include).fillna("")
    # resume: skip ids that already have a transcript file on disk
    existing = {Path(f).stem for f in glob.glob(str(store / "*.json")) if "_manifest" not in f}
    todo = df[~df["id"].astype(str).isin(existing)].copy()
    if a.limit:
        todo = todo.head(a.limit)
    log(f"{a.country}: {len(df)} in list, {len(existing)} already done, {len(todo)} to ASR "
        f"(model={a.model}, lang={a.lang}{'/'+a.alt_lang if a.alt_lang else ''})")
    if todo.empty:
        log("nothing to do."); return

    log(f"loading whisper {a.model} (one-time)...")
    model = whisper.load_model(a.model)

    ok = empty = failed = 0
    for i, (_, r) in enumerate(todo.iterrows(), 1):
        vid = str(r["id"]); url = str(r["url"])
        title = str(r.get("title", ""))[:45]
        audio = download_audio(vid, url, workdir)
        if not audio:
            failed += 1
            log(f"[{i}/{len(todo)}] {vid} FAILED download  ({title})")
            continue
        try:
            # AUTO-DETECT language (large-v3 IDs Dari/Arabic/English correctly;
            # forcing one language garbles all others). Record detected language.
            res = model.transcribe(str(audio), task="transcribe")
            text = collapse_repeats(res.get("text", ""))
            used_lang = res.get("language", "unknown")
            # bias retry: if an expected lang given AND auto-detect under-read,
            # retry forcing it once (helps genuine low-resource speech)
            if a.lang and len(text) < a.min_chars:
                res2 = model.transcribe(str(audio), language=a.lang, task="transcribe")
                text2 = collapse_repeats(res2.get("text", ""))
                if len(text2) > len(text):
                    text, used_lang = text2, a.lang
        except Exception as e:
            failed += 1
            log(f"[{i}/{len(todo)}] {vid} transcribe error: {type(e).__name__}")
            if not a.keep_audio and audio.exists(): audio.unlink()
            continue

        if not a.keep_audio and audio.exists():
            audio.unlink()

        # no-speech / junk guard: implausible detected language on short output
        # (e.g. 'nn' with music loops) => flag empty, don't write garbage
        IMPLAUSIBLE = {"nn","cy","la","jw","haw","mi","war","yo","su"}
        junk = (len(text) < 100) or (used_lang in IMPLAUSIBLE and len(text) < 400)

        if text and len(text) >= 20 and not junk:
            (store / f"{vid}.json").write_text(json.dumps({
                "video_id": vid,
                "text": text,
                "language_code": used_lang,
                "char_count": len(text),
                "source": f"whisper-local:{a.model}:{used_lang}",
                "acquired_at": datetime.now(timezone.utc).isoformat(),
            }, ensure_ascii=False), encoding="utf-8")
            ok += 1
            log(f"[{i}/{len(todo)}] {vid} OK  {len(text)} chars ({used_lang})  {title}")
        else:
            empty += 1
            log(f"[{i}/{len(todo)}] {vid} empty (no speech)  {title}")

    log(f"DONE {a.country}: ok={ok} empty={empty} failed={failed}  ->  {store}")
    if failed:
        log(f"  {failed} failed (download/transcribe) — re-run to retry them.")


if __name__ == "__main__":
    main()
