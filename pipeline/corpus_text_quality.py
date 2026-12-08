#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
corpus_text_quality.py  -  READ-ONLY, country-by-country quality of the speech-to-text
corpus (transcripts/<country>/<video_id>.json), judged for the downstream task:
named-entity / event extraction of everyday activities.

Writes only into --out (default text_quality/). Never edits a transcript.
CPU only; safe to run while the GPU speech-to-text run continues.

Per transcript it measures
  volume        words (Chinese/Japanese/Korean/Thai: 2 characters = 1 word), characters,
                words per minute of video
  speech        video duration, confident speech seconds and their share (v3 only)
  confidence    mean log-probability, mean no-speech probability, share of confident
                segments, share of text kept in text_clean (v3 only)
  degeneracy    share of repeated word 4-grams (character 8-grams for CJK/Thai), which is
                script-neutral; gzip ratio and unique-word share are kept as columns only
  language      Whisper language, agreement across the five language windows
                (code-switching), dominant writing script and whether it fits the language
Categories (first rule that applies; thresholds are options)
  no_transcript (manifest none / failed), empty, broken (repeated n-grams >= --loop),
  low_confidence, sparse, full
NER-ready document = full, and (v3) confident speech >= --ready-speech-s, and no script
  mismatch. Country tier (provisional): A >= 300 ready, B 100-299, C 30-99, D < 30.
Run phase: within each country the first 150 transcripts by file time = "first pass (150)",
  the rest = "uncapped"; the 17 REWIRE folders are reported as their own group.

Outputs in --out
  summary.txt                 corpus totals, tiers, languages, phases
  by_country.csv              one row per country (the main table)
  by_language.csv             ready documents and words per transcript language
  by_country_language.csv     country x language
  per_file.csv                one row per transcript
  cards/<country>.txt         one card per country, with 3 ready and 2 flagged excerpts,
                              for the one-by-one review
Usage (Spark, project folder):
  python3 corpus_text_quality.py
"""
import argparse
import gzip
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

REWIRE_17 = {"australia", "canada", "france", "denmark", "estonia", "latvia", "china", "japan",
             "egypt", "iran", "indonesia", "georgia", "azerbaijan", "kazakhstan", "india",
             "bangladesh", "kenya"}
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯฀-๿]")
SCRIPTS = [("Latin", "LATIN"), ("Cyrillic", "CYRILLIC"), ("Arabic", "ARABIC"), ("Han", "CJK"),
           ("Kana", "HIRAGANA"), ("Kana", "KATAKANA"), ("Hangul", "HANGUL"), ("Devanagari", "DEVANAGARI"),
           ("Bengali", "BENGALI"), ("Georgian", "GEORGIAN"), ("Armenian", "ARMENIAN"), ("Thai", "THAI"),
           ("Hebrew", "HEBREW"), ("Greek", "GREEK"), ("Ethiopic", "ETHIOPIC"), ("Tamil", "TAMIL"),
           ("Telugu", "TELUGU"), ("Gujarati", "GUJARATI"), ("Gurmukhi", "GURMUKHI"), ("Kannada", "KANNADA"),
           ("Malayalam", "MALAYALAM"), ("Sinhala", "SINHALA"), ("Khmer", "KHMER"), ("Lao", "LAO"),
           ("Myanmar", "MYANMAR"), ("Tibetan", "TIBETAN"), ("Mongolian", "MONGOLIAN"), ("Thaana", "THAANA")]
EXPECTED = {  # Whisper code -> acceptable dominant scripts
    "ru": {"Cyrillic"}, "uk": {"Cyrillic"}, "bg": {"Cyrillic"}, "sr": {"Cyrillic", "Latin"}, "mk": {"Cyrillic"},
    "be": {"Cyrillic"}, "kk": {"Cyrillic", "Latin"}, "mn": {"Cyrillic", "Mongolian"}, "tg": {"Cyrillic"},
    "ar": {"Arabic"}, "fa": {"Arabic"}, "ur": {"Arabic"}, "ps": {"Arabic"}, "sd": {"Arabic"},
    "zh": {"Han"}, "yue": {"Han"}, "ja": {"Han", "Kana"}, "ko": {"Hangul"},
    "hi": {"Devanagari"}, "mr": {"Devanagari"}, "ne": {"Devanagari"}, "bn": {"Bengali"}, "as": {"Bengali"},
    "ka": {"Georgian"}, "hy": {"Armenian"}, "th": {"Thai"}, "he": {"Hebrew"}, "yi": {"Hebrew"}, "el": {"Greek"},
    "am": {"Ethiopic"}, "ta": {"Tamil"}, "te": {"Telugu"}, "gu": {"Gujarati"}, "pa": {"Gurmukhi"},
    "kn": {"Kannada"}, "ml": {"Malayalam"}, "si": {"Sinhala"}, "km": {"Khmer"}, "lo": {"Lao"},
    "my": {"Myanmar"}, "bo": {"Tibetan"},
}
ORDER = ["full", "sparse", "low_confidence", "broken", "empty", "no_transcript"]


def words(text):
    if not text:
        return 0
    n_cjk = len(CJK.findall(text))
    if n_cjk > 0.3 * max(1, len(text.replace(" ", ""))):
        return n_cjk // 2 + len(CJK.sub(" ", text).split())
    return len(text.split())


def repetition(text):
    """Share of repeated n-grams: word 4-grams, or character 8-grams for CJK/Thai text.
    Script-neutral, unlike gzip on UTF-8 bytes (which inflates Cyrillic, Greek, Arabic)."""
    if not text:
        return 0.0
    n_cjk = len(CJK.findall(text))
    if n_cjk > 0.3 * max(1, len(text.replace(" ", ""))):
        s = re.sub(r"\s+", "", text)
        grams = [s[i:i + 8] for i in range(0, max(0, len(s) - 7))]
    else:
        t = text.split()
        grams = [" ".join(t[i:i + 4]) for i in range(0, max(0, len(t) - 3))]
    if len(grams) < 20:
        return 0.0
    return round(1 - len(set(grams)) / len(grams), 3)


def script_of(text):
    c = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        try:
            name = unicodedata.name(ch)
        except ValueError:
            continue
        for label, key in SCRIPTS:
            if name.startswith(key) or (key == "CJK" and "CJK" in name):
                c[label] += 1
                break
        else:
            c["Other"] += 1
    if not c:
        return "", 0.0
    lab, n = c.most_common(1)[0]
    return lab, round(n / sum(c.values()), 3)


def manifest(cdir):
    st = {}
    mf = cdir / "_asr_manifest.csv"
    if mf.exists():
        try:
            d = pd.read_csv(mf, dtype=str)
            st = dict(zip(d["video_id"], d["status"]))
        except Exception:  # noqa: BLE001
            pass
    return st


def include_counts(root):
    out = {}
    for p in root.glob("*_INCLUDE.xlsx"):
        c = re.sub(r"[\s_]+", " ", p.name[: -len("_INCLUDE.xlsx")]).strip().lower()
        try:
            import openpyxl
            wb = openpyxl.load_workbook(p, read_only=True)
            out[c] = max(0, (wb.worksheets[0].max_row or 1) - 1)
            wb.close()
        except Exception:  # noqa: BLE001
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--transcripts", default="transcripts")
    ap.add_argument("--out", default="text_quality")
    ap.add_argument("--empty-words", type=int, default=10)
    ap.add_argument("--sparse-words", type=int, default=50)
    ap.add_argument("--sparse-speech-s", type=float, default=30.0)
    ap.add_argument("--ready-speech-s", type=float, default=30.0)
    ap.add_argument("--first-pass", type=int, default=150)
    ap.add_argument("--loop", type=float, default=0.5, help="share of repeated n-grams that marks a repetition loop")
    ap.add_argument("--no-include-counts", action="store_true", help="skip reading *_INCLUDE.xlsx")
    a = ap.parse_args()
    root = Path(a.dir).resolve()
    troot = root / a.transcripts
    out = Path(a.out)
    (out / "cards").mkdir(parents=True, exist_ok=True)
    inc = {} if a.no_include_counts else include_counts(root)

    rows, texts = [], {}
    cdirs = sorted(d for d in troot.iterdir() if d.is_dir())
    for k, cdir in enumerate(cdirs, 1):
        country = cdir.name
        st = manifest(cdir)
        files = sorted(cdir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        have = set()
        for rank, p in enumerate(files, 1):
            vid = p.stem
            have.add(vid)
            r = {"country": country, "video_id": vid,
                 "group": "REWIRE 17 (earlier runner)" if country in REWIRE_17 else
                          ("first pass (150)" if rank <= a.first_pass else "uncapped"),
                 "file_date": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d")}
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                r.update(category="broken", reason="unreadable_json", words=0)
                rows.append(r)
                continue
            text = (d.get("text") or "").strip()
            clean = (d.get("text_clean") or "").strip()
            w = words(text)
            dur = d.get("duration_seconds")
            sp = d.get("speech_confident_s")
            mlp, mns = d.get("mean_logprob"), d.get("mean_no_speech")
            nseg, nconf = d.get("n_segments"), d.get("n_confident_segments")
            lang = (d.get("language_code") or "").lower()
            wins = [x for x in (d.get("language_windows") or []) if x.get("vad_frac") is None or x.get("vad_frac", 0) >= 0.3]
            win_langs = [x.get("lang") for x in wins if x.get("lang")]
            agree = round(sum(1 for x in win_langs if x == lang) / len(win_langs), 2) if win_langs else None
            raw = text.encode("utf-8")
            gz = round(len(raw) / max(1, len(gzip.compress(raw))), 2) if len(raw) >= 200 else 0.0
            rep = repetition(text)
            toks = text.split()
            uniq = round(len(set(toks)) / len(toks), 3) if len(toks) >= 50 else 1.0
            scr, scr_share = script_of(text[:4000])
            mism = bool(lang in EXPECTED and scr and scr not in EXPECTED[lang])
            if w < a.empty_words:
                cat, why = "empty", f"<{a.empty_words} words"
            elif rep >= a.loop:
                cat, why = "broken", "repetition"
            elif (mns is not None and mns > 0.6) or (mlp is not None and mlp < -1.0):
                cat, why = "low_confidence", "no_speech>0.6" if (mns is not None and mns > 0.6) else "logprob<-1"
            elif w < a.sparse_words or (sp is not None and sp < a.sparse_speech_s):
                cat, why = "sparse", f"<{a.sparse_words} words" if w < a.sparse_words else f"speech<{a.sparse_speech_s:.0f}s"
            else:
                cat, why = "full", ""
            ready = cat == "full" and not mism and (sp is None or sp >= a.ready_speech_s)
            r.update(category=cat, reason=why, ner_ready=ready, pipeline=d.get("pipeline", "earlier"),
                     language=lang or "unknown", windows_agree=agree,
                     code_switch=bool(len(set(win_langs)) >= 2), script=scr, script_share=scr_share,
                     script_mismatch=mism, words=w, chars=len(text),
                     clean_kept=round(len(clean) / len(text), 3) if text and d.get("pipeline") == "v3" else None,
                     duration_s=dur, speech_confident_s=sp,
                     speech_share=round(sp / dur, 3) if sp is not None and dur else None,
                     words_per_min=round(w / (dur / 60), 1) if dur else None,
                     mean_logprob=mlp, mean_no_speech=mns,
                     conf_seg_share=round(nconf / nseg, 3) if nseg else None,
                     repeated_ngrams=rep, gzip_ratio=gz, unique_ratio=uniq)
            rows.append(r)
            texts[(country, vid)] = text
        for vid, s in st.items():
            if vid not in have and s in ("none", "failed"):
                rows.append({"country": country, "video_id": vid, "category": "no_transcript",
                             "reason": f"manifest:{s}", "words": 0, "ner_ready": False,
                             "group": "REWIRE 17 (earlier runner)" if country in REWIRE_17 else "settled",
                             "language": "unknown"})
        if k % 20 == 0:
            print(f"  {k}/{len(cdirs)} countries read", flush=True)

    df = pd.DataFrame(rows)
    df["ner_ready"] = df["ner_ready"].fillna(False).astype(bool)
    df.to_csv(out / "per_file.csv", index=False)
    tx = df[df["category"] != "no_transcript"]

    # ---- by country ----
    recs = []
    for c, g in df.groupby("country"):
        t = g[g["category"] != "no_transcript"]
        rd = g[g["ner_ready"]]
        cats = g["category"].value_counts()
        langs = t["language"].value_counts()
        top = langs.index[0] if len(langs) else ""
        rlang = rd["language"].value_counts()
        n_ready = len(rd)
        recs.append({
            "country": c, "rewire17": c in REWIRE_17, "include_videos": inc.get(c.replace("_", " "), inc.get(c)),
            "transcripts": len(t), "no_speech": int((g["reason"] == "manifest:none").sum()),
            "failed": int((g["reason"] == "manifest:failed").sum()),
            **{f"n_{k}": int(cats.get(k, 0)) for k in ORDER[:-1]},
            "ner_ready": n_ready, "ready_pct_of_transcripts": round(100 * n_ready / len(t), 1) if len(t) else 0.0,
            "tier": "A" if n_ready >= 300 else "B" if n_ready >= 100 else "C" if n_ready >= 30 else "D",
            "median_words_ready": rd["words"].median() if n_ready else None,
            "total_words_ready": int(rd["words"].sum()),
            "median_speech_s_ready": pd.to_numeric(rd.get("speech_confident_s"), errors="coerce").median() if n_ready else None,
            "median_logprob": pd.to_numeric(t.get("mean_logprob"), errors="coerce").median() if len(t) else None,
            "top_language": top, "top_language_pct": round(100 * langs.iloc[0] / len(t), 1) if len(t) else None,
            "languages_with_50_ready": int((rlang >= 50).sum()),
            "ready_languages": "; ".join(f"{k} {v}" for k, v in rlang.head(4).items()),
            "code_switch_pct": round(100 * t["code_switch"].fillna(False).astype(bool).mean(), 1) if len(t) else None,
            "script_mismatch_pct": round(100 * t["script_mismatch"].fillna(False).astype(bool).mean(), 1) if len(t) else None,
            "first_pass": int((g["group"] == "first pass (150)").sum()), "uncapped": int((g["group"] == "uncapped").sum()),
        })
    bc = pd.DataFrame(recs).sort_values(["ner_ready"], ascending=False)
    bc.to_csv(out / "by_country.csv", index=False)

    # ---- by language ----
    def lang_tab(keys):
        g = tx.groupby(keys)
        t = pd.DataFrame({"transcripts": g.size(), "ner_ready": g["ner_ready"].sum(),
                          "median_words": g["words"].median(),
                          "median_logprob": g["mean_logprob"].apply(lambda x: pd.to_numeric(x, errors="coerce").median()),
                          "script_mismatch": g["script_mismatch"].apply(lambda x: int(x.fillna(False).astype(bool).sum()))})
        t["ready_pct"] = (100 * t["ner_ready"] / t["transcripts"]).round(1)
        return t.sort_values("ner_ready", ascending=False)
    bl = lang_tab(["language"])
    bl.to_csv(out / "by_language.csv")
    lang_tab(["country", "language"]).to_csv(out / "by_country_language.csv")

    # ---- cards ----
    for _, r in bc.sort_values("country").iterrows():
        c = r["country"]
        g = df[df["country"] == c]
        t = g[g["category"] != "no_transcript"]
        L = [f"COUNTRY CARD: {c.upper()}" + ("   [REWIRE 17: earlier runner, locked]" if r["rewire17"] else ""),
             f"INCLUDE videos {r['include_videos'] if pd.notna(r['include_videos']) else '?'} | transcripts {r['transcripts']:,} | "
             f"no speech {r['no_speech']:,} | failed {r['failed']:,}",
             f"NER-ready {r['ner_ready']:,} ({r['ready_pct_of_transcripts']}% of transcripts)  ->  tier {r['tier']}",
             f"words in ready documents: total {r['total_words_ready']:,}, median {r['median_words_ready'] if pd.notna(r['median_words_ready']) else '-'}",
             "categories: " + ", ".join(f"{k} {int((g['category'] == k).sum()):,}" for k in ORDER),
             f"languages: " + ", ".join(f"{k} {v}" for k, v in t["language"].value_counts().head(6).items()),
             f"ready by language: {r['ready_languages'] or '-'}",
             f"code-switching (windows disagree): {r['code_switch_pct']}%   script mismatch: {r['script_mismatch_pct']}%",
             f"median log-probability: {r['median_logprob']}   median confident speech (ready): {r['median_speech_s_ready']}",
             f"phase: first pass {r['first_pass']:,}, uncapped {r['uncapped']:,}",
             "", "EXCERPTS (first 300 characters)"]
        for label, sub in (("ready", t[t["ner_ready"]]), ("flagged", t[~t["ner_ready"] & (t["category"] != "full")])):
            n = 3 if label == "ready" else 2
            pick = sub.sample(min(n, len(sub)), random_state=7) if len(sub) else sub
            for _, x in pick.iterrows():
                s = texts.get((c, x["video_id"]), "").replace("\n", " ")[:300]
                L.append(f"  [{label}: {x['category']}{' / ' + x['reason'] if x.get('reason') else ''}; {x.get('language', '')}; "
                         f"{int(x['words']) if pd.notna(x['words']) else 0} words] {x['video_id']}")
                L.append(f"    {s}")
        (out / "cards" / f"{c}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- summary ----
    tiers = bc["tier"].value_counts()
    main_ = bc[~bc["rewire17"]]
    S = ["CORPUS TEXT QUALITY FOR EVENT / ENTITY EXTRACTION (read-only)",
         f"countries {len(bc)} (REWIRE 17 separate) | transcripts {len(tx):,} | no speech {int((df['reason'] == 'manifest:none').sum()):,} | "
         f"failed {int((df['reason'] == 'manifest:failed').sum()):,}",
         "categories: " + ", ".join(f"{k} {int((df['category'] == k).sum()):,}" for k in ORDER),
         f"NER-ready documents: {int(df['ner_ready'].sum()):,} ({100 * df['ner_ready'].sum() / max(1, len(tx)):.1f}% of transcripts); "
         f"words in them {int(df.loc[df['ner_ready'], 'words'].sum()):,}",
         f"main corpus (excl. REWIRE 17): {int(main_['ner_ready'].sum()):,} ready in {len(main_)} countries",
         "tiers (ready docs: A >=300, B 100-299, C 30-99, D <30): " + ", ".join(f"{k} {int(tiers.get(k, 0))}" for k in "ABCD"),
         f"groups: " + ", ".join(f"{k} {v:,}" for k, v in tx["group"].value_counts().items()),
         f"pipelines: " + ", ".join(f"{k} {v:,}" for k, v in tx["pipeline"].value_counts().items()),
         f"code-switching {100 * tx['code_switch'].fillna(False).astype(bool).mean():.1f}%   "
         f"script mismatch {100 * tx['script_mismatch'].fillna(False).astype(bool).mean():.1f}%",
         "", "top 20 languages by NER-ready documents:",
         *[f"  {k:8s} ready {int(v['ner_ready']):>7,} of {int(v['transcripts']):>7,} ({v['ready_pct']}%)" for k, v in bl.head(20).iterrows()],
         f"languages with >=50 ready documents: {int((bl['ner_ready'] >= 50).sum())}; with <50: {int((bl['ner_ready'] < 50).sum())}",
         "", "lowest ready share among countries with >=50 transcripts:",
         *[f"  {x.country:22s} {x.ready_pct_of_transcripts:5.1f}%  ({x.ner_ready} of {x.transcripts})"
           for x in bc[bc.transcripts >= 50].sort_values("ready_pct_of_transcripts").head(12).itertuples()],
         "", f"thresholds: empty <{a.empty_words} words; sparse <{a.sparse_words} words or speech <{a.sparse_speech_s:.0f}s; "
         f"broken = repeated n-grams >= {a.loop}; low_confidence logprob < -1 or no_speech > 0.6; "
         f"ready = full, speech >= {a.ready_speech_s:.0f}s (v3), script fits language"]
    (out / "summary.txt").write_text("\n".join(S) + "\n", encoding="utf-8")
    print("\n".join(S))
    print(f"\nwrote {out}/ summary.txt, by_country.csv, by_language.csv, by_country_language.csv, per_file.csv, cards/ ({len(bc)} cards)")


if __name__ == "__main__":
    main()
