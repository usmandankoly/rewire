#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
score_manual_check.py
  Scores the automatic speech checks against the human manual check.

  Inputs (project folder):
    manual_check_coded.csv              the human answers, coded (one row per sheet row)
    validation/validation_per_video.csv the automatic results from validate_speech.py

  Human coding: human_speech = yes / no / music (singing only counts as no speech);
  human_lang = language code(s) joined by '+', '?' when too vague to score.

  Reports:
    1. Speech detection: automatic 'has speech' vs the human answer, and how
       well the speech-detector share alone separates speech from no speech.
    2. Language: is Whisper's original label right? Is the main language from
       the five-window check right? (videos with speech and a scorable language)
    3. What Whisper's "English" labels really were.
    4. From the notes: filmed outside the country, not daily life, captions.
  READ-ONLY. Writes manual_check_scored.csv.

Usage:
  python3 score_manual_check.py
"""
import re
import argparse
import pandas as pd

# Standalone (runs on Windows or Linux): language-code normaliser, same rules
# as compare_speech_vs_metadata.py.
_ISO3 = {"eng": "en", "zho": "zh", "cmn": "zh", "yue": "zh", "jpn": "ja", "ara": "ar",
         "arb": "ar", "arz": "ar", "pes": "fa", "fas": "fa", "ind": "id", "kaz": "kk",
         "aze": "az", "kat": "ka", "est": "et", "lav": "lv", "fra": "fr", "dan": "da",
         "hin": "hi", "ben": "bn", "swa": "sw", "rus": "ru", "urd": "ur", "tam": "ta",
         "kor": "ko", "vie": "vi", "ukr": "uk", "hye": "hy", "tur": "tr", "jav": "jv"}
_FIX = {"jw": "jv", "yue": "zh", "iw": "he", "in": "id"}


def canon(code):
    s = str(code or "").strip().lower()
    if not s or s in ("nan", "none"):
        return ""
    base = re.split(r"[-_]", s)[0]
    base = _FIX.get(base, base)
    return _ISO3.get(base, base)


def pct(x):
    return f"{100 * float(x):.0f}%" if x == x else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coded", default="manual_check_coded.csv")
    ap.add_argument("--auto", default="validation/validation_per_video.csv")
    a = ap.parse_args()
    pd.set_option("display.width", 200)

    h = pd.read_csv(a.coded, dtype=str).fillna("")
    au = pd.read_csv(a.auto, dtype={"video_id": str})
    keep = ["country", "video_id", "speech_lang", "has_speech", "vad_speech_frac",
            "majority_lang", "first_lang", "langs", "local_beats", "clean", "stratum"]
    m = h.merge(au[keep], on=["country", "video_id"], how="left")
    miss = m["has_speech"].isna()
    print(f"human rows: {len(h)} | matched to automatic results: {(~miss).sum()}")
    if miss.any():
        print("  not matched:", ", ".join(m.loc[miss, "country"] + "/" + m.loc[miss, "video_id"]))
    m = m[~miss].copy()

    m["hum_speech"] = m["human_speech"].eq("yes")
    m["auto_speech"] = m["has_speech"].astype(str).str.lower().isin(["true", "1"])
    m["vad"] = pd.to_numeric(m["vad_speech_frac"], errors="coerce")
    m["orig"] = m["speech_lang"].fillna("").map(canon)
    m["maj"] = m["majority_lang"].fillna("").map(canon)

    # 1 -----------------------------------------------------------------
    print("\n=== 1. SPEECH DETECTION: automatic vs human ===")
    ct = pd.crosstab(m["auto_speech"].map({True: "auto: speech", False: "auto: none"}),
                     m["human_speech"].map({"yes": "human: speech", "no": "human: none",
                                            "music": "human: music only"}))
    print(ct.to_string())
    acc = (m["auto_speech"] == m["hum_speech"]).mean()
    prec = m.loc[m["auto_speech"], "hum_speech"].mean()
    rec = m.loc[m["hum_speech"], "auto_speech"].mean()
    print(f"accuracy {pct(acc)} | when auto says speech, human agrees {pct(prec)} "
          f"| of real speech videos, auto finds {pct(rec)}")
    print("\nspeech-detector share by human answer (median, quartiles):")
    print(m.groupby("human_speech")["vad"].describe()[["count", "25%", "50%", "75%"]].round(2).to_string())
    best = max(((t / 100, ((m["vad"] >= t / 100) == m["hum_speech"]).mean())
                for t in range(0, 95, 5)), key=lambda x: x[1])
    print(f"best single speech-share cut-off: {best[0]:.2f} -> accuracy {pct(best[1])}")

    # 2 -----------------------------------------------------------------
    print("\n=== 2. LANGUAGE: videos with speech and a scorable human language ===")
    L = m[m["hum_speech"] & ~m["human_lang"].isin(["", "?"])].copy()
    L["hset"] = L["human_lang"].map(lambda s: {canon(x) for x in s.split("+")})
    L["orig_ok"] = [o in s for o, s in zip(L["orig"], L["hset"])]
    L["maj_ok"] = [mj in s for mj, s in zip(L["maj"], L["hset"])]
    print(f"n = {len(L)} | Whisper original label right: {pct(L['orig_ok'].mean())} "
          f"| five-window main language right: {pct(L['maj_ok'].mean())}")
    g = L.groupby("country").agg(n=("orig_ok", "size"), orig_ok=("orig_ok", "sum"),
                                 maj_ok=("maj_ok", "sum"))
    print(g.to_string())
    wrong = L[~L["orig_ok"]][["country", "video_id", "human_lang", "orig", "maj", "langs"]]
    print("\nwrong original labels (human language vs Whisper):")
    print(wrong.to_string(index=False) if len(wrong) else "  none")

    # 3 -----------------------------------------------------------------
    print("\n=== 3. WHAT WHISPER'S 'ENGLISH' LABELS REALLY WERE ===")
    E = m[m["orig"] == "en"]

    def kind(r):
        if r["human_speech"] != "yes":
            return "no speech (music or silence)" if r["human_speech"] == "no" else "music only"
        if r["human_lang"] in ("", "?"):
            return "speech, language unclear"
        return "real English" if "en" in r["human_lang"].split("+") else "speech in another language"
    print(E.apply(kind, axis=1).value_counts().to_string())

    # 4 -----------------------------------------------------------------
    print("\n=== 4. FROM THE NOTES ===")
    u = h.drop_duplicates("video_id")
    print(f"filmed outside the country: {(h['in_country'] == 'no').sum()} rows "
          f"({(u['in_country'] == 'no').sum()} unique videos), unsure {(h['in_country'] == 'unsure').sum()}")
    print(f"not daily life: {(h['daily_life'] == 'no').sum()}, unsure {(h['daily_life'] == 'unsure').sum()}")
    cap = h[h["captions"] != ""]
    print(f"on-screen captions noted: {len(cap)} rows, with English: "
          f"{cap['captions'].str.contains('en').sum()}, on videos without speech: "
          f"{(cap['human_speech'] != 'yes').sum()}")

    out = m.merge(L[["country", "video_id", "orig_ok", "maj_ok"]], on=["country", "video_id"], how="left")
    out.to_csv("manual_check_scored.csv", index=False)
    print("\nwrote manual_check_scored.csv")


if __name__ == "__main__":
    main()
