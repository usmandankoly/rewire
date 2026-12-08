#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
positives_transcript_quality.py  -  READ-ONLY check of the speech-to-text transcripts of
the REWIRE positives (frame of 8,311). Which are full, real transcripts, and which are
empty, broken, or only a few seconds of speech (e.g. Shorts or music-only vlogs)?

Writes only into --out. Never edits a transcript.

Sources
  frame + strata   scripts/master.parquet via rewire_draw.load_frame (same rules as the draw)
  video length     master duration_s (0 is treated as missing), else the JSON duration_seconds
  transcripts      transcripts/<country>/<video_id>.json and _asr_manifest.csv
  sample flag      rewire_sample/ranked_positives.csv (rank <= 100) if present

Text volume is counted in "words": whitespace words, except for Chinese/Japanese/Korean/Thai
text (no spaces), where 2 characters count as 1 word. Speech seconds exist only in v3
transcripts (speech_confident_s); older transcripts are judged on text volume.

Categories (first rule that applies; thresholds are options and are printed):
  no_transcript   no JSON: manifest 'none' (no speech found), 'failed', or never run
  empty           fewer than --empty-words words
  broken          repetition loop (gzip ratio >= 4.5) or <= 25% unique words (>= 50 words)
  low_confidence  v3 only: mean_no_speech > 0.6 or mean_logprob < -1.0
  sparse          fewer than --sparse-words words, or v3 confident speech < --sparse-speech-s
  full            everything else
Also reported: video length class (<=60 s, 61-180 s, 181-600 s, >600 s) and words per
video-minute (speech density).

Usage (Spark, project folder):
  python3 positives_transcript_quality.py
Outputs in positives_quality/: per_video.csv, summary.txt, by_country.csv, by_stratum.csv,
  length_by_category.csv
"""
import argparse
import gzip
import json
import re
from pathlib import Path

import pandas as pd

from rewire_draw import REGISTERED, SECONDARY, load_frame

CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯฀-๿]")


def words(text):
    if not text:
        return 0
    n_cjk = len(CJK.findall(text))
    if n_cjk > 0.3 * max(1, len(text.replace(" ", ""))):
        return n_cjk // 2 + len(CJK.sub(" ", text).split())
    return len(text.split())


def manifest_status(tdir):
    st = {}
    for mf in Path(tdir).glob("*/_asr_manifest.csv"):
        try:
            d = pd.read_csv(mf, dtype=str)
            for v, s in zip(d["video_id"], d["status"]):
                st[v] = s          # later rows win (re-tries)
        except Exception:  # noqa: BLE001
            pass
    return st


def length_class(sec):
    if sec is None or pd.isna(sec) or sec <= 0:
        return "unknown"
    return "<=60s" if sec <= 60 else "61-180s" if sec <= 180 else "181-600s" if sec <= 600 else ">600s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="scripts/master.parquet")
    ap.add_argument("--transcripts", default="transcripts")
    ap.add_argument("--sample", default="rewire_sample/ranked_positives.csv")
    ap.add_argument("--out", default="positives_quality")
    ap.add_argument("--empty-words", type=int, default=10)
    ap.add_argument("--sparse-words", type=int, default=50)
    ap.add_argument("--sparse-speech-s", type=float, default=30.0)
    a = ap.parse_args()

    fr = load_frame(a.master)
    pos = fr[fr["decision"] == "INCLUDE"].copy()
    reg = {f"{c}:{b}" for c, b in REGISTERED}
    sec = {f"{c}:{b}" for c, b in SECONDARY}
    pos["tier"] = pos["stratum"].map(lambda s: "primary" if s in reg else "secondary" if s in sec else "outside")
    if Path(a.sample).exists():
        smp = pd.read_csv(a.sample, dtype={"video_id": str})
        pos["in_sample"] = pos["video_id"].isin(set(smp.loc[smp["rank"] <= 100, "video_id"]))
    else:
        pos["in_sample"] = False
    status = manifest_status(a.transcripts)
    troot = Path(a.transcripts)

    rows = []
    for r in pos.itertuples(index=False):
        p = troot / r.country / f"{r.video_id}.json"
        dur_m = pd.to_numeric(getattr(r, "duration_s", None), errors="coerce")
        row = {"country": r.country, "video_id": r.video_id, "stratum": r.stratum, "tier": r.tier,
               "in_sample": r.in_sample, "lid_lang": getattr(r, "lid_lang", ""),
               "duration_s": dur_m if dur_m and dur_m > 0 else None}
        if not p.exists():
            s = status.get(r.video_id, "not_run")
            row.update(category="no_transcript", reason=f"manifest:{s}", words=0)
            rows.append(row)
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            row.update(category="broken", reason="unreadable_json", words=0)
            rows.append(row)
            continue
        text = (d.get("text_clean") or d.get("text") or "").strip()
        w = words(text)
        if row["duration_s"] is None:
            jd = pd.to_numeric(d.get("duration_seconds"), errors="coerce")
            row["duration_s"] = jd if jd and jd > 0 else None
        sp = d.get("speech_confident_s")
        mlp, mns = d.get("mean_logprob"), d.get("mean_no_speech")
        raw = text.encode("utf-8")
        ratio = len(raw) / max(1, len(gzip.compress(raw))) if len(raw) >= 200 else 0
        toks = text.split()
        uniq = len(set(toks)) / len(toks) if len(toks) >= 50 else 1.0
        row.update(pipeline=d.get("pipeline", "older"), language_code=d.get("language_code", ""),
                   chars=len(text), words=w, speech_confident_s=sp,
                   mean_logprob=mlp, mean_no_speech=mns, gzip_ratio=round(ratio, 2), unique_ratio=round(uniq, 3))
        if w < a.empty_words:
            cat, why = "empty", f"<{a.empty_words} words"
        elif ratio >= 4.5 or uniq <= 0.25:
            cat, why = "broken", "repetition" if ratio >= 4.5 else "low unique"
        elif (mns is not None and mns > 0.6) or (mlp is not None and mlp < -1.0):
            cat, why = "low_confidence", "no_speech>0.6" if (mns is not None and mns > 0.6) else "logprob<-1"
        elif w < a.sparse_words or (sp is not None and sp < a.sparse_speech_s):
            cat, why = "sparse", f"<{a.sparse_words} words" if w < a.sparse_words else f"speech<{a.sparse_speech_s:.0f}s"
        else:
            cat, why = "full", ""
        row.update(category=cat, reason=why)
        rows.append(row)

    df = pd.DataFrame(rows)
    df["length_class"] = df["duration_s"].map(length_class)
    df["words_per_min"] = (df["words"] / (df["duration_s"] / 60)).where(df["duration_s"].fillna(0) > 0).round(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_video.csv", index=False)

    order = ["full", "sparse", "low_confidence", "broken", "empty", "no_transcript"]

    def tab(by):
        t = df.groupby(by)["category"].value_counts().unstack(fill_value=0)
        t = t.reindex(columns=[c for c in order if c in t.columns])
        t["total"] = t.sum(axis=1)
        t["full_pct"] = (100 * t.get("full", 0) / t["total"]).round(1)
        return t

    tab("country").sort_values("full_pct").to_csv(out / "by_country.csv")
    st = tab(["tier", "stratum"])
    st.to_csv(out / "by_stratum.csv")
    lc = pd.crosstab(df["length_class"], df["category"]).reindex(columns=[c for c in order if c in df["category"].unique()])
    lc.to_csv(out / "length_by_category.csv")

    def block(name, x):
        n = len(x)
        c = x["category"].value_counts()
        ws = x.loc[x["category"] != "no_transcript", "words"]
        lines = [f"{name}: {n:,} positives"]
        lines += [f"  {k:15s} {int(c.get(k, 0)):>6,}  ({100 * c.get(k, 0) / n:5.1f}%)" for k in order]
        if len(ws):
            lines.append(f"  words per transcript: median {ws.median():.0f}, IQR {ws.quantile(.25):.0f}-{ws.quantile(.75):.0f}")
        reasons = x.loc[x["category"] == "no_transcript", "reason"].value_counts()
        if len(reasons):
            lines.append("  no_transcript reasons: " + ", ".join(f"{k} {v:,}" for k, v in reasons.items()))
        return lines

    L = ["POSITIVES: TRANSCRIPT QUALITY (read-only)",
         f"thresholds: empty <{a.empty_words} words; sparse <{a.sparse_words} words or v3 speech <{a.sparse_speech_s:.0f}s; "
         "broken = gzip ratio >=4.5 or <=25% unique words; low_confidence (v3) = no_speech >0.6 or logprob < -1",
         ""]
    L += block("ALL FRAME POSITIVES", df) + [""]
    L += block("PRIMARY 27 STRATA", df[df["tier"] == "primary"]) + [""]
    if df["in_sample"].any():
        L += block("DRAWN SAMPLE (rank <= 100)", df[df["in_sample"]]) + [""]
    v3 = df[df.get("pipeline", pd.Series(dtype=str)).eq("v3")] if "pipeline" in df else df.iloc[0:0]
    L += [f"pipeline: v3 {len(v3):,} (speech seconds available); older {int((df.get('pipeline') == 'older').sum()):,} (text volume only)"]
    if len(v3):
        s = pd.to_numeric(v3["speech_confident_s"], errors="coerce")
        L.append(f"  v3 confident speech: median {s.median():.0f} s; under 10 s {int((s < 10).sum()):,}; under 30 s {int((s < 30).sum()):,}")
    L += ["", "video length x category:", lc.to_string(), "",
          "strata with the lowest share of full transcripts (primary):",
          st.loc["primary"].sort_values("full_pct").head(8)[["total", "full_pct"]].to_string() if "primary" in st.index.get_level_values(0) else ""]
    (out / "summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {out}/ per_video.csv, summary.txt, by_country.csv, by_stratum.csv, length_by_category.csv")


if __name__ == "__main__":
    main()
