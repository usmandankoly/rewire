#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validate_speech.py
  Validation run for the speech data: does each video really contain speech,
  and is Whisper's language label right?

  For a stratified sample of transcribed INCLUDE videos (default 40 per
  country) it re-downloads the audio and measures:
    * speech fraction  - share of the audio a voice-activity detector marks as
                         speech (faster-whisper's bundled Silero VAD, CPU)
    * language at several points - Whisper language detection on 30-second
                         windows at the start, 25%, 50%, 75% and the densest
                         speech stretch, each with Whisper's own no-speech
                         probability and confidence (avg log-probability)
    * forced-language fit - confidence when decoding the same window as the
                         country's main local language, English and (for
                         Latvia, Kazakhstan, Estonia, Georgia) Russian. If the
                         local language fits better than Whisper's pick, the
                         label is probably wrong (e.g. Georgian called Armenian).

  Then it reports, per country, weighted back to all transcribed videos:
    speech_pct          videos with real speech
    label_ok_pct        Whisper's original label matches the language most
                        spoken across the video (videos with speech)
    orig_en_pct         share labelled English in the original run
    real_en_pct         share that is really English speech
    start_mismatch_pct  first 30 s language differs from the main language
    multi_lang_pct      more than one language across the windows
    local_beats_pct     windows where the forced local language fits better

  Also writes a manual-check sheet (6 videos per country) for a person to
  watch and record the true answer, which calibrates the automatic checks.

  READ-ONLY on the corpus and master. Writes only into validation/.
  Resumable: re-run the same command and finished videos are skipped.

Usage (from the project folder, in .venv):
  python3 validate_speech.py --dry-run          # draw + show the sample only
  python3 validate_speech.py                    # full run (a few hours)
  python3 validate_speech.py --summarize        # re-print results, no GPU
"""
import os
import sys
import csv
import queue
import argparse
import tempfile
import threading
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_speech_vs_metadata import canon, LOCAL  # noqa: E402

OUT = Path("validation")
SR, WIN = 16000, 30

# Main local language forced per country (Whisper codes). India: the video's
# own metadata language if it is an Indian language, else Hindi.
MAIN_LOCAL = {
    "australia": None, "canada": "fr", "france": "fr", "denmark": "da",
    "estonia": "et", "latvia": "lv", "china": "zh", "japan": "ja",
    "egypt": "ar", "iran": "fa", "indonesia": "id", "georgia": "ka",
    "azerbaijan": "az", "kazakhstan": "kk", "india": "hi",
    "bangladesh": "bn", "kenya": "sw",
}
RUSSIAN_CHECK = {"latvia", "kazakhstan", "estonia", "georgia"}

# Strata and default allocation per country (sums to 40); spare places are
# redistributed in this order when a stratum is too small.
STRATA = [("en_speech_local_meta", 12), ("en_speech_other_meta", 10),
          ("local_speech", 8), ("other_speech", 4), ("flagged", 6)]

VIDEO_COLS = ["country", "video_id", "status", "duration_s", "vad_speech_frac",
              "n_windows", "error", "ts"]
WIN_COLS = ["country", "video_id", "window", "start_s", "vad_frac", "lang",
            "lang_prob", "no_speech", "logprob", "compression", "local_code",
            "lp_local", "lp_en", "lp_ru", "text"]


def log(m):
    print(f"{datetime.now():%H:%M:%S}  {m}", flush=True)


def append_csv(path, cols, rows):
    if not rows:
        return
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ sampling
def stratum(r):
    if bool(r["qc_suspect"]):
        return "flagged"
    sb, mb = r["speech_bucket"], r["meta_bucket"]
    if sb == "EN":
        return "en_speech_local_meta" if mb == "LOCAL" else "en_speech_other_meta"
    if sb in ("LOCAL", "REGIONAL"):
        return "local_speech"
    return "other_speech"


def draw_sample(corpus, per_country, seed):
    d = pd.read_parquet(corpus)
    d = d[d["f_has_transcript"].astype(bool)].copy()
    d["qc_suspect"] = d["qc_suspect"].fillna(False).astype(bool)
    d["stratum"] = d.apply(stratum, axis=1)
    scale = per_country / 40.0
    parts = []
    for c, g in d.groupby("country"):
        avail = g["stratum"].value_counts().to_dict()
        take = {s: min(int(round(n * scale)), avail.get(s, 0)) for s, n in STRATA}
        left = per_country - sum(take.values())
        while left > 0:
            moved = False
            for s, _ in STRATA:
                if left > 0 and take[s] < avail.get(s, 0):
                    take[s] += 1
                    left -= 1
                    moved = True
            if not moved:
                break
        for s, n in take.items():
            if n == 0:
                continue
            pool = g[g["stratum"] == s]
            pick = pool.sample(n=n, random_state=seed)
            parts.append(pick.assign(stratum_pop=len(pool), weight=len(pool) / n))
    s = pd.concat(parts, ignore_index=True)
    s["url"] = "https://www.youtube.com/watch?v=" + s["video_id"].astype(str)
    cols = ["country", "video_id", "url", "title", "stratum", "stratum_pop", "weight",
            "meta_lang", "meta_bucket", "asr_language", "speech_lang",
            "speech_bucket", "clean", "qc_suspect"]
    return s[cols]


# ------------------------------------------------------------ audio analysis
def load_vad():
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        def run(audio):
            return get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500))
        run(np.zeros(SR, dtype=np.float32))
        return run
    except Exception as e:
        log(f"note: voice-activity detector unavailable ({e}); speech fraction left blank")
        return None


def overlap_frac(ts, st, en):
    if ts is None:
        return float("nan")
    tot = 0.0
    for t in ts:
        a, b = t["start"] / SR, t["end"] / SR
        tot += max(0.0, min(b, en) - max(a, st))
    return round(tot / max(1e-6, en - st), 3)


def window_starts(dur, ts, n):
    if dur <= WIN:
        return [("start", 0.0)]
    cands = [("start", 0.0)]
    for k in range(1, n):
        center = dur * k / n
        cands.append((f"p{int(100 * k / n)}", min(max(center - WIN / 2, 0.0), dur - WIN)))
    if ts:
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


def forced_codes(row):
    c = row["country"]
    local = MAIN_LOCAL.get(c)
    if c == "india" and str(row.get("meta_lang", "")) in LOCAL["india"]:
        local = str(row["meta_lang"])
    return local, ("ru" if c in RUSSIAN_CHECK else None)


def analyse_window(model, whisper, audio, st, local, ru):
    seg = whisper.pad_or_trim(audio[int(st * SR):int((st + WIN) * SR)])
    mel = whisper.log_mel_spectrogram(seg, n_mels=model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    top = max(probs, key=probs.get)

    def dec(lang):
        return whisper.decode(model, mel, whisper.DecodingOptions(
            language=lang, without_timestamps=True, fp16=True, temperature=0.0))

    res = dec(top)
    out = {"lang": top, "lang_prob": round(float(probs[top]), 3),
           "no_speech": round(float(res.no_speech_prob), 3),
           "logprob": round(float(res.avg_logprob), 3),
           "compression": round(float(res.compression_ratio), 2),
           "local_code": local or "",
           "text": res.text.strip().replace("\n", " ")[:200]}
    for key, code in (("lp_local", local), ("lp_en", "en"), ("lp_ru", ru)):
        if not code:
            out[key] = ""
        elif code == top:
            out[key] = out["logprob"]
        else:
            out[key] = round(float(dec(code).avg_logprob), 3)
    return out


# ----------------------------------------------------------------------- run
def run(a):
    OUT.mkdir(exist_ok=True)
    sp = OUT / "validation_sample.csv"
    if sp.exists() and not a.resample:
        sample = pd.read_csv(sp, dtype={"video_id": str})
        log(f"using existing sample {sp} ({len(sample)} videos)")
    else:
        sample = draw_sample(a.corpus, a.per_country, a.seed)
        sample.to_csv(sp, index=False)
        log(f"drew sample of {len(sample)} videos -> {sp}")
    print(pd.crosstab(sample["country"], sample["stratum"], margins=True).to_string())
    if a.dry_run:
        log("dry run: nothing downloaded.")
        return

    vp, wp = OUT / "validation_videos.csv", OUT / "validation_windows.csv"
    done = set()
    if vp.exists():
        v = pd.read_csv(vp, dtype={"video_id": str})
        v = v[v["status"].isin(["ok", "unavailable"])]
        done = set(v["country"] + "|" + v["video_id"])
    todo = [r for r in sample.to_dict("records")
            if f"{r['country']}|{r['video_id']}" not in done]
    if a.limit:
        todo = todo[:a.limit]
    log(f"{len(todo)} videos to process ({len(done)} already done)")
    if not todo:
        summarize(a)
        return

    from asr_local import download_audio, Throttle
    import whisper
    log(f"loading whisper {a.model} on cuda ...")
    model = whisper.load_model(a.model, device="cuda")
    vad = load_vad()

    throttle = Throttle(60.0, 1800.0, 15)
    opt = {"force_ipv4": True, "sleep_requests": a.sleep}
    tmpdir = tempfile.mkdtemp(prefix="val_audio_")
    work, ready = queue.Queue(), queue.Queue(maxsize=a.prefetch)
    for r in todo:
        work.put((r, 0))

    def downloader():
        while True:
            throttle.wait_if_paused()
            try:
                r, tries = work.get_nowait()
            except queue.Empty:
                return
            try:
                st, path = download_audio(r["url"], f"{r['country']}_{r['video_id']}",
                                          tmpdir, opt)
            except Exception:
                st, path = "error", None
            if st == "ok":
                throttle.on_ok()
                ready.put((r, "ok", path))
            elif st == "throttled":
                wait, n = throttle.on_throttle()
                log(f"YouTube bot-wall ({n} so far): pausing downloads ~{int(wait)}s")
                if tries < 5:
                    work.put((r, tries + 1))
                else:
                    ready.put((r, "throttled", None))
            else:
                ready.put((r, st, None))

    for _ in range(a.download_workers):
        threading.Thread(target=downloader, daemon=True).start()

    counts = {"ok": 0, "unavailable": 0, "error": 0, "throttled": 0}
    for i in range(len(todo)):
        r, st, path = ready.get()
        vrow = {"country": r["country"], "video_id": r["video_id"], "status": st,
                "duration_s": "", "vad_speech_frac": "", "n_windows": 0, "error": "",
                "ts": datetime.now(timezone.utc).isoformat()}
        wrows = []
        if st == "ok":
            try:
                audio = whisper.load_audio(path)
                dur = len(audio) / SR
                ts = vad(audio) if vad else None
                local, ru = forced_codes(r)
                for name, stt in window_starts(dur, ts, a.windows):
                    res = analyse_window(model, whisper, audio, stt, local, ru)
                    res.update({"country": r["country"], "video_id": r["video_id"],
                                "window": name, "start_s": round(stt, 1),
                                "vad_frac": overlap_frac(ts, stt, min(dur, stt + WIN))})
                    wrows.append(res)
                vrow.update({"duration_s": round(dur, 1),
                             "vad_speech_frac": overlap_frac(ts, 0.0, dur),
                             "n_windows": len(wrows)})
            except Exception as e:
                vrow["status"], vrow["error"] = "error", str(e)[:200]
                wrows = []
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        counts[vrow["status"]] = counts.get(vrow["status"], 0) + 1
        append_csv(vp, VIDEO_COLS, [vrow])
        append_csv(wp, WIN_COLS, wrows)
        if (i + 1) % 5 == 0 or i + 1 == len(todo):
            log(f"{i + 1}/{len(todo)}  " + "  ".join(f"{k}={v}" for k, v in counts.items())
                + f"  buffered={ready.qsize()}")
    log("run finished.")
    summarize(a)


# ------------------------------------------------------------------ summary
def wmean(x, w):
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    return round(100 * float((x * w).sum() / w.sum()), 1) if w.sum() > 0 else float("nan")


def summarize(a):
    sp, vp, wp = (OUT / "validation_sample.csv", OUT / "validation_videos.csv",
                  OUT / "validation_windows.csv")
    if not (sp.exists() and vp.exists() and wp.exists()):
        log("nothing to summarize yet.")
        return
    s = pd.read_csv(sp, dtype={"video_id": str})
    v = pd.read_csv(vp, dtype={"video_id": str})
    w = pd.read_csv(wp, dtype={"video_id": str})
    v = v[v["status"] == "ok"].drop_duplicates(["country", "video_id"], keep="last")
    w = w.drop_duplicates(["country", "video_id", "window"], keep="last")

    w["vad_frac"] = pd.to_numeric(w["vad_frac"], errors="coerce")
    w["speech_win"] = ((w["vad_frac"].isna() | (w["vad_frac"] >= a.min_vad))
                       & (w["no_speech"] < a.max_nospeech)
                       & (w["logprob"] > a.min_logprob))
    w["lang_c"] = w["lang"].map(canon)
    for col in ("lp_local", "lp_en", "lp_ru"):
        w[col] = pd.to_numeric(w[col], errors="coerce")
    w["local_beats"] = (w["speech_win"] & w["lp_local"].notna()
                        & (w["lang_c"] != w["local_code"].map(canon))
                        & (w["lp_local"] > w["logprob"]))

    recs = []
    for (c, vid), g in w.groupby(["country", "video_id"], sort=False):
        sw = g[g["speech_win"]]
        first = canon(g.iloc[0]["lang"])
        if len(sw):
            score = {}
            for lang, f in zip(sw["lang_c"], sw["vad_frac"].fillna(1.0).clip(lower=0.05)):
                score[lang] = score.get(lang, 0.0) + float(f)
            maj = max(score, key=score.get)
        else:
            score, maj = {}, ""
        recs.append({"country": c, "video_id": vid, "first_lang": first,
                     "majority_lang": maj, "n_langs": len(score),
                     "langs": ",".join(sorted(score)), "n_speech_win": len(sw),
                     "local_beats": bool(g["local_beats"].any())})
    pv = pd.DataFrame(recs)
    if pv.empty:
        log("no analysed windows yet.")
        return

    m = s.merge(v[["country", "video_id", "duration_s", "vad_speech_frac"]],
                on=["country", "video_id"]).merge(pv, on=["country", "video_id"])
    m["vad_speech_frac"] = pd.to_numeric(m["vad_speech_frac"], errors="coerce")
    m["has_speech"] = (m["n_speech_win"] > 0) & (
        m["vad_speech_frac"].isna() | (m["vad_speech_frac"] >= a.min_video_vad))
    m["majority_lang"] = m["majority_lang"].where(m["has_speech"], "")
    m["orig"] = m["speech_lang"].fillna("").astype(str)
    m["label_ok"] = m["has_speech"] & (m["orig"] == m["majority_lang"])
    m["start_mismatch"] = m["has_speech"] & (m["first_lang"] != m["majority_lang"])
    m["multi_lang"] = m["has_speech"] & (m["n_langs"] > 1)
    m["real_en"] = m["has_speech"] & (m["majority_lang"] == "en")
    m["clean"] = m["clean"].astype(str).str.lower().isin(["true", "1"])

    rows = []
    for c, g in list(m.groupby("country")) + [("ALL", m)]:
        sp_ = g[g["has_speech"]]
        cl = sp_[sp_["clean"]]
        rows.append({
            "country": c, "n": len(g),
            "speech_pct": wmean(g["has_speech"], g["weight"]),
            "label_ok_pct": wmean(sp_["label_ok"], sp_["weight"]) if len(sp_) else float("nan"),
            "label_ok_clean_pct": wmean(cl["label_ok"], cl["weight"]) if len(cl) else float("nan"),
            "orig_en_pct": wmean(g["orig"] == "en", g["weight"]),
            "real_en_pct": wmean(g["real_en"], g["weight"]),
            "start_mismatch_pct": wmean(sp_["start_mismatch"], sp_["weight"]) if len(sp_) else float("nan"),
            "multi_lang_pct": wmean(sp_["multi_lang"], sp_["weight"]) if len(sp_) else float("nan"),
            "local_beats_pct": wmean(g["local_beats"], g["weight"]),
        })
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "validation_summary_by_country.csv", index=False)
    m.to_csv(OUT / "validation_per_video.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== VALIDATION SUMMARY (weighted to all transcribed INCLUDE videos) ===")
    print(f"speech window: VAD >= {a.min_vad}, no-speech < {a.max_nospeech}, "
          f"log-prob > {a.min_logprob}; video has speech if VAD >= {a.min_video_vad}")
    print(t.to_string(index=False))

    print("\n=== Main spoken language, weighted share of videos with speech ===")
    share_rows = []
    for c, g in m[m["has_speech"]].groupby("country"):
        sh = g.groupby("majority_lang")["weight"].sum()
        sh = (100 * sh / sh.sum()).sort_values(ascending=False)
        share_rows += [{"country": c, "language": k, "weighted_pct": round(v, 1),
                        "n_sampled": int((g["majority_lang"] == k).sum())} for k, v in sh.items()]
        print(f"  {c:12s} " + ", ".join(f"{k}:{v:.0f}%" for k, v in sh.head(6).items()))
    pd.DataFrame(share_rows).to_csv(OUT / "validation_language_shares.csv", index=False)

    print("\n=== Whisper's original label vs main language found (videos with speech) ===")
    ct = pd.crosstab(m.loc[m["has_speech"], "orig"], m.loc[m["has_speech"], "majority_lang"])
    keep_r = ct.sum(axis=1).sort_values(ascending=False).index[:12]
    keep_c = ct.sum(axis=0).sort_values(ascending=False).index[:12]
    print(ct.loc[keep_r, keep_c].to_string())

    # manual check sheet: 6 per country, wrong labels first
    picks = []
    for c, g in m.groupby("country"):
        g = g.assign(_o=(~g["label_ok"]).astype(int)).sort_values("_o", ascending=False)
        picks.append(g.head(6))
    sheet = pd.concat(picks)
    texts = (w.sort_values("start_s").groupby(["country", "video_id"])["text"]
              .apply(lambda x: " | ".join(str(t)[:90] for t in x.head(3))).reset_index())
    sheet = sheet.merge(texts, on=["country", "video_id"], how="left")
    sheet = sheet[["country", "video_id", "url", "title", "orig", "majority_lang", "langs",
                   "has_speech", "vad_speech_frac", "text"]]
    sheet = sheet.assign(human_has_speech="", human_main_language="", human_notes="")
    sheet.to_csv(OUT / "validation_manual_check.csv", index=False)
    print(f"\nwrote validation/validation_summary_by_country.csv, validation_per_video.csv, "
          f"validation_manual_check.csv ({len(sheet)} videos for a person to check)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="speech_clean_corpus.parquet")
    ap.add_argument("--per-country", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default="turbo")
    ap.add_argument("--windows", type=int, default=4,
                    help="evenly placed 30-s windows (start, 25%%, 50%%, 75%%) + densest speech")
    ap.add_argument("--download-workers", type=int, default=3)
    ap.add_argument("--prefetch", type=int, default=12)
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resample", action="store_true", help="draw a new sample")
    ap.add_argument("--summarize", action="store_true", help="only re-print results")
    ap.add_argument("--min-vad", type=float, default=0.3)
    ap.add_argument("--max-nospeech", type=float, default=0.6)
    ap.add_argument("--min-logprob", type=float, default=-1.2)
    ap.add_argument("--min-video-vad", type=float, default=0.1)
    a = ap.parse_args()
    os.environ.setdefault("XDG_CACHE_HOME", str(Path.cwd() / ".cache"))
    os.environ.setdefault("HF_HOME", str(Path.cwd() / ".hf_cache"))
    if a.summarize:
        summarize(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
