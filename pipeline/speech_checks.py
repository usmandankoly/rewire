#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
speech_checks.py
  Tests whether the "speech is more English than metadata" result is real,
  using speech_clean_corpus.parquet (written by compare_speech_vs_metadata.py).

  1. Fair comparison: only videos whose metadata is a single language
     (English or local), so both sides have the same categories.
  2. Where code-mixed metadata lands on the speech side.
  3. What Whisper calls videos whose metadata is in the local language.
  4. Each country's spoken-language mix (to see e.g. where Georgian went).
  5. English share by ASR source (turbo vs the older large-v3 run).
  6. Samples of local-language metadata with English speech, to eyeball.

  READ-ONLY. Writes speech_check_localmeta_enspeech.csv.
Usage:
  python3 speech_checks.py --corpus speech_clean_corpus.parquet
"""
import argparse
import pandas as pd


def p(mask):
    return round(100 * float(mask.mean()), 1) if len(mask) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="speech_clean_corpus.parquet")
    a = ap.parse_args()
    pd.set_option("display.width", 200)

    d = pd.read_parquet(a.corpus)
    c = d[d["clean"]].copy()
    print(f"clean videos: {len(c)}")

    # 1 ---------------------------------------------------------------------
    print("\n=== 1. FAIR COMPARISON: single-language metadata only (EN or LOCAL) ===")
    s = c[c["meta_bucket"].isin(["EN", "LOCAL"])]
    rows = []
    for k, g in list(s.groupby("country")) + [("ALL", s)]:
        base = len(c) if k == "ALL" else int((c["country"] == k).sum())
        rows.append({
            "country": k, "n": len(g),
            "pct_of_clean": round(100 * len(g) / max(1, base), 1),
            "meta_en": p(g["meta_bucket"] == "EN"),
            "speech_en": p(g["speech_bucket"] == "EN"),
            "d_en": round(p(g["speech_bucket"] == "EN") - p(g["meta_bucket"] == "EN"), 1),
            "agree": p(g["agree"] == 1),
        })
    t = pd.DataFrame(rows)
    t = pd.concat([t[t["country"] != "ALL"].sort_values("d_en"), t[t["country"] == "ALL"]])
    print(t.to_string(index=False))

    # 2 ---------------------------------------------------------------------
    print("\n=== 2. CODE-MIXED METADATA: what language is spoken? (% of row) ===")
    mx = c[c["meta_bucket"] == "MIXED"]
    if len(mx):
        ct = pd.crosstab(mx["country"], mx["speech_bucket"], normalize="index").mul(100).round(1)
        ct.insert(0, "n", mx.groupby("country").size())
        print(ct.to_string())

    # 3 ---------------------------------------------------------------------
    print("\n=== 3. LOCAL-LANGUAGE METADATA: what does Whisper call the speech? ===")
    loc = c[c["meta_bucket"] == "LOCAL"]
    for k, g in loc.groupby("country"):
        vc = g["speech_lang"].value_counts(normalize=True).mul(100).round(0).head(5)
        print(f"  {k:12s} n={len(g):4d}  " + ", ".join(f"{i}:{int(v)}%" for i, v in vc.items()))

    # 4 ---------------------------------------------------------------------
    print("\n=== 4. SPOKEN-LANGUAGE MIX PER COUNTRY (clean, top 6) ===")
    for k, g in c.groupby("country"):
        vc = g["speech_lang"].value_counts(normalize=True).mul(100).round(0).head(6)
        print(f"  {k:12s} n={len(g):4d}  " + ", ".join(f"{i}:{int(v)}%" for i, v in vc.items()))

    # 5 ---------------------------------------------------------------------
    print("\n=== 5. ENGLISH SPEECH SHARE BY ASR SOURCE ===")
    c["src"] = c["asr_source"].map(lambda x: "turbo (this run)" if x == "whisper:turbo"
                                   else "large-v3 (older run)")
    g = c.groupby("src").agg(n=("video_id", "size"),
                             speech_en=("speech_bucket", lambda x: p(x == "EN")),
                             meta_en=("meta_bucket", lambda x: p(x == "EN")))
    print(g.to_string())

    # 6 ---------------------------------------------------------------------
    print("\n=== 6. SAMPLES: local-language metadata but English speech (3 per country) ===")
    x = c[(c["meta_bucket"] == "LOCAL") & (c["speech_bucket"] == "EN")]
    x[["country", "video_id", "title", "meta_lang", "speech_lang", "asr_source",
       "transcript_text"]].assign(
        transcript_text=lambda z: z["transcript_text"].astype(str).str.slice(0, 400)
    ).to_csv("speech_check_localmeta_enspeech.csv", index=False)
    for k, g in x.groupby("country"):
        for _, r in g.head(3).iterrows():
            print(f"\n  [{k}/{r['video_id']}] meta={r['meta_lang']} speech={r['speech_lang']}")
            print(f"    title: {str(r['title'])[:80]}")
            print(f"    text : {str(r['transcript_text'])[:160]}")
    print(f"\nwrote speech_check_localmeta_enspeech.csv ({len(x)} rows)")


if __name__ == "__main__":
    main()
