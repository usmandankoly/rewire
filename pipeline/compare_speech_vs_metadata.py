#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_speech_vs_metadata.py
  Compares the language people SPEAK in a video (Whisper's detected language)
  with the language of its METADATA (GlotLID on title + description + tags),
  for INCLUDE videos of the 17-country cohort, after building a clean speech
  corpus.

  Filters (applied in order, reported as a funnel):
    1. has a transcript
    2. not flagged as a repetition hallucination (qc_suspect)
    3. transcript has at least --min-chars characters
    4. spoken language is explainable: English, a local or regional language of
       the country, or a language found in the video's own metadata.
       Anything else is set aside for review, NOT deleted (it mixes garble with
       genuine diaspora speech, e.g. Punjabi vlogs in Canada).

  READ-ONLY on the master. Writes new files only:
    speech_clean_corpus.parquet        INCLUDE rows + codes, buckets, filter flags
    speech_filter_funnel.csv           per country: survivors after each filter
    speech_vs_metadata_by_country.csv  headline table
    speech_vs_metadata_crosstab.csv    metadata bucket x speech bucket, per country
    speech_unexplained_languages.csv   review set (filter 4 failures)

Usage:
  python3 compare_speech_vs_metadata.py --master master_with_transcripts.parquet
  options: --min-chars 50   --turbo-only (use only whisper:turbo transcripts)
"""
import re
import argparse
import pandas as pd

# ------------------------------------------------------------------ languages
# National/official non-English languages ("local") per country.
LOCAL = {
    "australia": set(), "canada": {"fr"}, "france": {"fr"}, "denmark": {"da"},
    "estonia": {"et"}, "latvia": {"lv"}, "china": {"zh"}, "japan": {"ja"},
    "egypt": {"ar"}, "iran": {"fa"}, "indonesia": {"id"}, "georgia": {"ka"},
    "azerbaijan": {"az"}, "kazakhstan": {"kk"},
    "india": {"hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "ur", "or", "as", "sa"},
    "bangladesh": {"bn"}, "kenya": {"sw"},
}
# Widely spoken minority / neighbouring languages ("regional"): plausible speech.
REGIONAL = {
    "estonia": {"ru"}, "latvia": {"ru"}, "iran": {"az", "ku", "ar"},
    "indonesia": {"jv", "su", "ms"}, "georgia": {"ru", "hy", "az"},
    "azerbaijan": {"ru", "tr"}, "kazakhstan": {"ru"}, "india": {"ne"},
    "bangladesh": {"hi", "ur"},
}

ISO3 = {
    "eng": "en", "zho": "zh", "cmn": "zh", "yue": "zh", "jpn": "ja", "ara": "ar",
    "arb": "ar", "arz": "ar", "pes": "fa", "fas": "fa", "prs": "fa", "ind": "id",
    "kaz": "kk", "aze": "az", "azj": "az", "azb": "az", "kat": "ka", "est": "et",
    "ekk": "et", "lav": "lv", "lvs": "lv", "fra": "fr", "dan": "da", "hin": "hi",
    "ben": "bn", "swa": "sw", "swh": "sw", "rus": "ru", "urd": "ur", "tam": "ta",
    "tel": "te", "mar": "mr", "guj": "gu", "kan": "kn", "mal": "ml", "pan": "pa",
    "npi": "ne", "nep": "ne", "tur": "tr", "jav": "jv", "sun": "su", "msa": "ms",
    "zsm": "ms", "spa": "es", "deu": "de", "kor": "ko", "vie": "vi", "tha": "th",
    "khm": "km", "amh": "am", "hye": "hy", "kur": "ku", "ory": "or", "asm": "as",
    "san": "sa", "por": "pt", "ita": "it", "nld": "nl", "tgl": "tl", "fil": "tl",
}
# Whisper-specific codes -> canonical
WHISPER_FIX = {"jw": "jv", "yue": "zh", "iw": "he", "in": "id"}


def canon(code):
    """Normalise a language code from either side to ISO 639-1 where possible."""
    if code is None:
        return ""
    s = str(code).strip().lower()
    if not s or s in ("nan", "none"):
        return ""
    if s in ("code-mixed", "mixed"):
        return "mixed"
    base = re.split(r"[-_]", s)[0]
    if base == "und":
        return "und"
    base = WHISPER_FIX.get(base, base)
    return ISO3.get(base, base)


TOK = re.compile(r"[a-z]{2,3}(?:[-_][a-z]{4})?")


def components(s):
    """Languages named in mix_components, whatever its text format."""
    if s is None:
        return set()
    out = set()
    for t in TOK.findall(str(s).lower()):
        c = canon(t)
        if c and c not in ("und", "mixed"):
            out.add(c)
    return out


def bucket(lang, country):
    if lang == "en":
        return "EN"
    if lang in LOCAL.get(country, set()):
        return "LOCAL"
    if lang in REGIONAL.get(country, set()):
        return "REGIONAL"
    if lang == "mixed":
        return "MIXED"
    if lang in ("und", ""):
        return "UND"
    return "OTHER"


def pct(mask):
    return round(100 * float(mask.mean()), 1) if len(mask) else 0.0


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="master_with_transcripts.parquet")
    ap.add_argument("--min-chars", type=int, default=50)
    ap.add_argument("--turbo-only", action="store_true")
    a = ap.parse_args()

    m = pd.read_parquet(a.master)
    inc = m[m["decision"] == "INCLUDE"].copy()
    print(f"INCLUDE videos: {len(inc)}")

    inc["meta_lang"] = inc["lid_lang"].map(canon)
    inc["speech_lang"] = inc["asr_language"].map(canon)
    comps = inc["mix_components"].map(components)
    inc["meta_components"] = comps.map(lambda s: ",".join(sorted(s)))

    def meta_set(r, cs):
        s = {canon(r["lid_lang"]), canon(r["ft_lang"]), canon(r["screener_lang"])} | cs
        return {x for x in s if x and x not in ("und", "mixed")}

    msets = [meta_set(r, cs) for (_, r), cs in zip(inc.iterrows(), comps)]
    inc["meta_bucket"] = [bucket(l, c) for l, c in zip(inc["meta_lang"], inc["country"])]
    inc["speech_bucket"] = [bucket(l, c) for l, c in zip(inc["speech_lang"], inc["country"])]

    plaus = []
    for sp, c, ms in zip(inc["speech_lang"], inc["country"], msets):
        plaus.append(bool(sp) and (sp == "en" or sp in LOCAL.get(c, set())
                                   or sp in REGIONAL.get(c, set()) or sp in ms))
    inc["f_plausible_lang"] = plaus

    agree = []
    for ml, sp, cs in zip(inc["meta_lang"], inc["speech_lang"], comps):
        if not sp:
            agree.append(float("nan"))
        elif ml == "mixed":
            agree.append(float(sp in cs) if cs else float("nan"))
        elif ml in ("und", ""):
            agree.append(float("nan"))
        else:
            agree.append(float(sp == ml))
    inc["agree"] = agree

    inc["f_has_transcript"] = inc["has_transcript"].fillna(False).astype(bool)
    inc["f_not_repetitive"] = ~inc["qc_suspect"].fillna(False).astype(bool)
    inc["f_long_enough"] = pd.to_numeric(inc["asr_char_count"], errors="coerce").fillna(0) >= a.min_chars
    inc["f_source"] = inc["asr_source"].eq("whisper:turbo") if a.turbo_only else True

    s1 = inc["f_has_transcript"] & inc["f_source"]
    s2 = s1 & inc["f_not_repetitive"]
    s3 = s2 & inc["f_long_enough"]
    s4 = s3 & inc["f_plausible_lang"]
    inc["clean"] = s4

    # ---------------------------------------------------------------- funnel
    fun = pd.DataFrame({
        "include": inc.groupby("country").size(),
        "has_transcript": s1.groupby(inc["country"]).sum(),
        "not_repetitive": s2.groupby(inc["country"]).sum(),
        "long_enough": s3.groupby(inc["country"]).sum(),
        "plausible_lang": s4.groupby(inc["country"]).sum(),
    }).astype(int)
    fun["clean_pct_of_include"] = (100 * fun["plausible_lang"] / fun["include"]).round(1)
    fun["unexplained_pct"] = (100 * (fun["long_enough"] - fun["plausible_lang"])
                              / fun["long_enough"].clip(lower=1)).round(1)
    fun.loc["ALL"] = fun.sum(numeric_only=True)
    fun.loc["ALL", "clean_pct_of_include"] = round(100 * fun.loc["ALL", "plausible_lang"] / fun.loc["ALL", "include"], 1)
    fun.loc["ALL", "unexplained_pct"] = round(100 * (fun.loc["ALL", "long_enough"] - fun.loc["ALL", "plausible_lang"]) / max(1, fun.loc["ALL", "long_enough"]), 1)
    for col in ("include", "has_transcript", "not_repetitive", "long_enough", "plausible_lang"):
        fun[col] = fun[col].astype(int)
    fun.to_csv("speech_filter_funnel.csv")

    # -------------------------------------------------------------- headline
    clean = inc[inc["clean"]]
    rows = []
    for c, d in list(clean.groupby("country")) + [("ALL", clean)]:
        mb, sb = d["meta_bucket"], d["speech_bucket"]
        rows.append({
            "country": c,
            "n_clean": len(d),
            "meta_en_pct": pct(mb == "EN"),
            "speech_en_pct": pct(sb == "EN"),
            "d_en_pts": round(pct(sb == "EN") - pct(mb == "EN"), 1),
            "meta_local_pct": pct(mb == "LOCAL"),
            "speech_local_pct": pct(sb == "LOCAL"),
            "meta_mixed_pct": pct(mb == "MIXED"),
            "en_meta_local_speech_pct": pct((mb == "EN") & (sb == "LOCAL")),
            "local_meta_en_speech_pct": pct((mb == "LOCAL") & (sb == "EN")),
            "agree_pct": round(100 * d["agree"].dropna().mean(), 1) if d["agree"].notna().any() else None,
        })
    head = pd.DataFrame(rows)
    body = head[head["country"] != "ALL"].sort_values("d_en_pts")
    head = pd.concat([body, head[head["country"] == "ALL"]])
    head.to_csv("speech_vs_metadata_by_country.csv", index=False)

    ct = pd.crosstab([clean["country"], clean["meta_bucket"]], clean["speech_bucket"])
    ct.to_csv("speech_vs_metadata_crosstab.csv")

    rev = inc[s3 & ~inc["f_plausible_lang"]]
    rev[["country", "video_id", "title", "meta_lang", "meta_components", "speech_lang",
         "asr_source", "asr_char_count", "transcript_text"]].assign(
        transcript_text=lambda x: x["transcript_text"].astype(str).str.slice(0, 300)
    ).to_csv("speech_unexplained_languages.csv", index=False)

    keep = ["country", "video_id", "title", "decision", "lid_lang", "meta_lang",
            "meta_bucket", "meta_components", "asr_language", "speech_lang",
            "speech_bucket", "asr_source", "asr_char_count", "qc_suspect",
            "f_has_transcript", "f_not_repetitive", "f_long_enough",
            "f_plausible_lang", "clean", "agree", "transcript_text"]
    out = inc[keep].copy()
    for col in ("title", "lid_lang", "meta_lang", "meta_bucket", "meta_components",
                "asr_language", "speech_lang", "speech_bucket", "asr_source", "transcript_text"):
        out[col] = out[col].fillna("").astype(str)
    out.to_parquet("speech_clean_corpus.parquet", index=False)

    # ----------------------------------------------------------------- print
    pd.set_option("display.width", 200)
    print("\n=== FILTER FUNNEL (videos surviving each step) ===")
    print(fun.to_string())
    print("\n=== SPEECH vs METADATA, clean corpus (sorted by d_en_pts) ===")
    print("d_en_pts = speech English % minus metadata English %  "
          "(negative = people speak less English than their titles suggest)")
    print(head[["country", "n_clean", "meta_en_pct", "speech_en_pct", "d_en_pts",
                "meta_local_pct", "speech_local_pct", "en_meta_local_speech_pct",
                "local_meta_en_speech_pct", "agree_pct"]].to_string(index=False))
    print("\n=== Top unexplained spoken languages per country (review set) ===")
    for c, d in rev.groupby("country"):
        top = d["speech_lang"].value_counts().head(5)
        print(f"  {c:12s} n={len(d):4d}  " + ", ".join(f"{k}:{v}" for k, v in top.items()))
    print("\nwrote speech_filter_funnel.csv, speech_vs_metadata_by_country.csv, "
          "speech_vs_metadata_crosstab.csv, speech_unexplained_languages.csv, "
          "speech_clean_corpus.parquet")


if __name__ == "__main__":
    main()
