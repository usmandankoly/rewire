#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, re, sys, json, glob, argparse, subprocess
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

def log(m): print(f"{datetime.now():%H:%M:%S}  {m}", flush=True)

def collapse_repeats(text):
    if not text: return text
    toks = text.split(); out = []
    for t in toks:
        if len(out) >= 2 and out[-1] == t and out[-2] == t: continue
        out.append(t)
    cleaned = " ".join(out)
    return re.sub(r'(\[[^\]]+\])(\s*\1){2,}', r'\1', cleaned).strip()

def download_audio(vid, url, wd):
    tmpl = str(wd / f"{vid}.%(ext)s")
    try:
        subprocess.run(["yt-dlp","-f","bestaudio","--no-playlist","-o",tmpl,
                        "--quiet","--no-warnings",url], check=True, timeout=300,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    c = glob.glob(str(wd / f"{vid}.*"))
    return c[0] if c else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include", required=True)
    ap.add_argument("--country", required=True)
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--force-lang", default=None)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--compute", default="int8_float16")
    a = ap.parse_args()
    from faster_whisper import WhisperModel
    store = Path(os.environ.get("TRANSCRIPTS_DIR","transcripts")).expanduser() / a.country
    store.mkdir(parents=True, exist_ok=True)
    wd = Path("asr_audio_tmp"); wd.mkdir(exist_ok=True)
    df = pd.read_excel(a.include).fillna("")
    existing = {Path(f).stem for f in glob.glob(str(store/"*.json")) if "_manifest" not in f}
    todo = df[~df["id"].astype(str).isin(existing)].copy()
    if a.limit: todo = todo.head(a.limit)
    log(f"{a.country}: {len(df)} listed, {len(existing)} done, {len(todo)} to ASR "
        f"(faster-whisper {a.model}, compute={a.compute}, "
        f"{'forced '+a.force_lang if a.force_lang else 'auto-detect'})")
    if todo.empty: log("nothing to do."); return
    log(f"loading faster-whisper {a.model} on GPU...")
    model = WhisperModel(a.model, device="cuda", compute_type=a.compute)
    IMPLAUSIBLE = {"nn","cy","la","jw","haw","mi","war","yo","su"}
    ok = empty = failed = 0
    for i, (_, r) in enumerate(todo.iterrows(), 1):
        vid = str(r["id"]); url = str(r["url"]); title = str(r.get("title",""))[:42]
        audio = download_audio(vid, url, wd)
        if not audio:
            failed += 1; log(f"[{i}/{len(todo)}] {vid} FAILED download  {title}"); continue
        try:
            def run(lang):
                segs, info = model.transcribe(audio, language=lang, task="transcribe", vad_filter=True)
                txt = collapse_repeats(" ".join(s.text for s in segs).strip())
                return txt, (lang or info.language)
            if a.force_lang:
                text, used = run(a.force_lang)
            else:
                text, used = run(None)
                if a.lang and len(text) < a.min_chars:
                    t2, u2 = run(a.lang)
                    if len(t2) > len(text): text, used = t2, a.lang
        except Exception as e:
            failed += 1; log(f"[{i}/{len(todo)}] {vid} transcribe err {type(e).__name__}: {e}")
            if os.path.exists(audio): os.remove(audio)
            continue
        if os.path.exists(audio): os.remove(audio)
        junk = (len(text) < 100) or (used in IMPLAUSIBLE and len(text) < 400)
        if text and len(text) >= 20 and not junk:
            (store/f"{vid}.json").write_text(json.dumps({
                "video_id": vid, "text": text, "language_code": used,
                "char_count": len(text), "source": f"faster-whisper:{a.model}:{used}",
                "acquired_at": datetime.now(timezone.utc).isoformat(),
            }, ensure_ascii=False), encoding="utf-8")
            ok += 1
            log(f"[{i}/{len(todo)}] {vid} OK {len(text)}ch ({used})  {title}")
        else:
            empty += 1
            log(f"[{i}/{len(todo)}] {vid} empty (detected={used if text else '-'})  {title}")
    log(f"DONE {a.country}: ok={ok} empty={empty} failed={failed}  ->  {store}")
    if failed: log(f"  {failed} failed — re-run to retry.")

if __name__ == "__main__":
    main()
