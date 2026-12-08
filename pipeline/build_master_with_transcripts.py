#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_master_with_transcripts.py  (v2)
  Joins ASR transcripts (transcripts/<country>/<id>.json) onto the master
  dataset by (country, video_id), adds speech fields + provenance (asr_source)
  + language-agnostic hallucination-QC flags, and writes
  master_with_transcripts.{parquet,csv} + asr_qc_report.csv.

  Scopes to the master's own countries (the 17) via a left join, so unrelated
  transcript folders in transcripts/ are ignored automatically.
  READ-ONLY on all inputs. Writes only NEW files.

Usage:
  python3 build_master_with_transcripts.py \
      --master "scripts/master.parquet" --transcripts transcripts
"""
import os, json, zlib, re, argparse
from pathlib import Path
import pandas as pd

WORD = re.compile(r"\w+", re.UNICODE)


def qc_metrics(text):
    """Language-agnostic hallucination proxies.
      gzip_ratio   : len(raw)/len(deflate(raw)); normal prose ~2.5-3.5,
                     looping/repetitive text climbs to 5-15+. Script-independent.
      uniq_ratio   : unique/total tokens (words if the script uses spaces,
                     else characters) — low => looping.
      max_repeat   : longest run of one identical consecutive token.
      nonascii     : fraction of non-ASCII chars (context only; NOT used to
                     flag, since CJK/Arabic/etc. are legitimately non-ASCII).
    """
    t = text or ""
    n = len(t)
    if n == 0:
        return 0.0, 0.0, 0, 0.0
    raw = t.encode("utf-8", "ignore")
    gz = len(raw) / max(1, len(zlib.compress(raw, 6)))
    nonascii = sum(1 for c in t if ord(c) > 127) / n
    words = WORD.findall(t.lower())
    spaced = (t.count(" ") / n) > 0.02 and len(words) >= 5
    tokens = words if spaced else [c for c in t if not c.isspace()]
    uniq = len(set(tokens)) / max(1, len(tokens))
    maxrun = run = 1
    for a, b in zip(tokens, tokens[1:]):
        run = run + 1 if a == b else 1
        maxrun = max(maxrun, run)
    return round(gz, 2), round(uniq, 3), maxrun, round(nonascii, 3)


def load_transcripts(troot):
    rows = []
    for jf in Path(troot).glob("*/*.json"):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        text = d.get("text", "") or ""
        gz, uniq, maxrun, nonascii = qc_metrics(text)
        rows.append({
            "country": jf.parent.name,
            "video_id": d.get("video_id", jf.stem),
            "transcript_text": text,
            "asr_language": d.get("language_code", ""),
            "asr_source": d.get("source", "(unknown)"),
            "asr_duration_s": d.get("duration_seconds", 0),
            "asr_char_count": d.get("char_count", len(text)),
            "qc_gzip_ratio": gz,
            "qc_uniq_ratio": uniq,
            "qc_max_repeat": maxrun,
            "qc_nonascii": nonascii,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        # language-agnostic suspicion: strong repetition signal only
        df["qc_suspect"] = (
            (df["qc_gzip_ratio"] >= 4.5) |
            (df["qc_max_repeat"] >= 15) |
            ((df["qc_uniq_ratio"] <= 0.25) & (df["asr_char_count"] >= 200))
        )
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="scripts/master.parquet")
    ap.add_argument("--transcripts", default="transcripts")
    ap.add_argument("--out", default="master_with_transcripts")
    a = ap.parse_args()

    tr = load_transcripts(a.transcripts)
    print(f"scanned {len(tr)} transcript files in {a.transcripts}/ "
          f"(all countries, incl. non-target folders)")
    if tr.empty:
        print("no transcripts found."); return

    if not os.path.exists(a.master):
        print(f"FATAL: master not found at {a.master!r}"); return
    m = (pd.read_parquet(a.master) if a.master.endswith(".parquet")
         else pd.read_csv(a.master))
    for k in ("country", "video_id"):
        m[k] = m[k].astype(str)
        tr[k] = tr[k].astype(str)

    merged = m.merge(tr, on=["country", "video_id"], how="left")
    merged["has_transcript"] = merged["transcript_text"].fillna("").ne("")
    # tidy dtypes for parquet
    for c in ("transcript_text", "asr_language", "asr_source"):
        merged[c] = merged[c].fillna("")
    merged["qc_suspect"] = merged["qc_suspect"].fillna(False)
    merged.to_parquet(f"{a.out}.parquet", index=False)
    merged.to_csv(f"{a.out}.csv", index=False)

    has = merged[merged["has_transcript"]]
    n_master, n_has = len(merged), len(has)
    print(f"\nmaster rows (your cohort): {n_master}")
    print(f"matched a transcript:      {n_has}  ({100*n_has/max(1,n_master):.1f}%)")

    print("\nprovenance of matched transcripts (asr_source):")
    for s, k in has["asr_source"].value_counts().items():
        print(f"  {k:6d}  {s}")

    susp = has[has["qc_suspect"]]
    print(f"\nQC (your cohort only): {len(susp)}/{n_has} flagged suspect "
          f"({100*len(susp)/max(1,n_has):.1f}%)")
    print("  suspect rate by country:")
    byc = (has.groupby("country")["qc_suspect"]
              .agg(["sum", "count"]).sort_values("sum", ascending=False))
    for c, r in byc.iterrows():
        if r["sum"] > 0:
            print(f"    {c:14s} {int(r['sum']):4d}/{int(r['count']):<4d}"
                  f" ({100*r['sum']/r['count']:.0f}%)")

    cols = ["country", "video_id", "asr_language", "asr_char_count",
            "qc_gzip_ratio", "qc_uniq_ratio", "qc_max_repeat", "transcript_text"]
    susp.sort_values("qc_gzip_ratio", ascending=False)[cols].to_csv(
        "asr_qc_report.csv", index=False)
    print(f"\nwrote {a.out}.parquet / {a.out}.csv  and  asr_qc_report.csv "
          f"({len(susp)} rows to eyeball)")


if __name__ == "__main__":
    main()
