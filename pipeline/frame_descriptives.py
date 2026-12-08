#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frame_descriptives.py  -  READ-ONLY descriptive analytics on the REWIRE master
(scripts/master.parquet, cohort analysis17), to inform the sampling design.
Writes only into --out. Never modifies the master.

Uses the master's own columns (scripts/master_data_dictionary.csv):
  country, video_id, decision, decision_source (screened | reconstructed),
  dup_across_countries, lid_lang, lid_is_local, is_code_mixed, mix_components,
  duration_s, has_description, has_tags, transcript_available, asr_status

Outputs in --out:
  descriptives.txt            every headline number, with the checks
  01_reconciliation.csv       rows -> multi-country removal -> frame, by label
  02_country.csv              per country: positives, negatives, prevalence,
                              decision source (screened / reconstructed)
  03_language_buckets.csv     country x language bucket (english / local / other)
                              x label, with code-mixed counts  -> candidate strata
  04_other_languages.csv      the languages inside the "other" bucket, per country
  05_covariates_by_label.csv  duration, description, tags, transcript, code-mixing
                              by country and label (are negatives comparable?)
  06_allocation_preview.csv   negative-arm allocation over the chosen strata
  07_sample_size_table.csv    the sample-size formula for a grid of p and margins

Usage (Spark, project folder):
  python3 frame_descriptives.py --master scripts/master.parquet --out descriptives
"""
import argparse
import math
from pathlib import Path

import pandas as pd

Z = 1.959964
ENGLISH = {"en", "eng", "eng_latn", "english"}


def sample_size(p, E, N):
    n0 = Z * Z * p * (1 - p) / (E * E)
    return n0 / (1 + (n0 - 1) / N)


def read_master(path):
    p = Path(path)
    if p.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(p)
    return pd.read_csv(p, dtype=str, low_memory=False)


def as_bool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def pct(a, b):
    return round(100 * a / b, 2) if b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="scripts/master.parquet")
    ap.add_argument("--out", default="descriptives")
    ap.add_argument("--expect-pos", type=int, default=8311)
    ap.add_argument("--expect-neg", type=int, default=98171)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--floor", type=int, default=20)
    ap.add_argument("--strata", choices=["country", "country_bucket"], default="country_bucket",
                    help="strata for the allocation preview")
    a = ap.parse_args()

    m = read_master(a.master)
    m.columns = [c.strip().lower() for c in m.columns]
    for need in ("country", "video_id", "decision"):
        if need not in m.columns:
            raise SystemExit(f"master lacks column '{need}'")
    m["country"] = m["country"].astype(str).str.strip().str.lower()
    m["video_id"] = m["video_id"].astype(str).str.strip()
    m["decision"] = m["decision"].astype(str).str.strip().str.upper()
    m["pos"] = (m["decision"] == "INCLUDE").astype(int)
    m["neg"] = (m["decision"] == "EXCLUDE").astype(int)
    L = ["FRAME DESCRIPTIVES (read-only)", f"master: {a.master}", ""]

    # ---------- 1. reconciliation ----------
    other_dec = m.loc[~m["decision"].isin(["INCLUDE", "EXCLUDE"]), "decision"].value_counts()
    per_vid = m.groupby("video_id")["country"].nunique()
    multi = set(per_vid[per_vid > 1].index)
    m["multi_computed"] = m["video_id"].isin(multi)
    if "dup_across_countries" in m.columns:
        m["dup_flag"] = as_bool(m["dup_across_countries"])
        agree = int((m["dup_flag"] == m["multi_computed"]).sum())
        L.append(f"dup_across_countries flag agrees with the computed multi-country rule "
                 f"on {agree:,} of {len(m):,} rows")
    frame = m[~m["multi_computed"]]
    dup_within = int(frame.duplicated("video_id").sum())
    frame = frame.drop_duplicates("video_id").copy()
    removed = m[m["multi_computed"]]
    rec = pd.DataFrame([
        {"step": "master rows (video x country)", "rows": len(m), "videos": m["video_id"].nunique(),
         "pos_rows": int(m["pos"].sum()), "neg_rows": int(m["neg"].sum())},
        {"step": "removed: video in >1 country", "rows": len(removed), "videos": len(multi),
         "pos_rows": int(removed["pos"].sum()), "neg_rows": int(removed["neg"].sum())},
        {"step": "frame (one country per video)", "rows": len(frame), "videos": len(frame),
         "pos_rows": int(frame["pos"].sum()), "neg_rows": int(frame["neg"].sum())},
    ])
    fp, fn = int(frame["pos"].sum()), int(frame["neg"].sum())
    L += [
        f"master: {len(m):,} rows, {m['video_id'].nunique():,} unique videos, {m['country'].nunique()} countries",
        f"decisions other than INCLUDE/EXCLUDE: {dict(other_dec) if len(other_dec) else 'none'}",
        f"removed (in >1 country): {len(multi):,} videos, {len(removed):,} rows "
        f"({int(removed['pos'].sum()):,} INCLUDE rows, {int(removed['neg'].sum()):,} EXCLUDE rows)",
        f"duplicate rows of the same video within one country: {dup_within:,}",
        f"FRAME: {len(frame):,} videos = {fp:,} positives + {fn:,} negatives "
        f"(prevalence {pct(fp, len(frame))}%)",
        f"CHECK vs expected {a.expect_pos:,} / {a.expect_neg:,}: "
        + ("MATCH" if (fp, fn) == (a.expect_pos, a.expect_neg) else "MISMATCH - resolve before sampling"),
        "",
    ]

    # ---------- 2. country + decision source ----------
    src = "decision_source" if "decision_source" in frame.columns else None
    g = frame.groupby("country")
    cty = pd.DataFrame({"positives": g["pos"].sum(), "negatives": g["neg"].sum()})
    cty["videos"] = cty["positives"] + cty["negatives"]
    cty["prevalence_pct"] = (100 * cty["positives"] / cty["videos"]).round(2)
    if src:
        s = frame.assign(src=frame[src].astype(str).str.lower())
        for v in sorted(s["src"].unique()):
            cty[f"neg_{v}"] = s[s["src"] == v].groupby("country")["neg"].sum()
        cty = cty.fillna(0)
        recon_neg = int(s.loc[s["src"] == "reconstructed", "neg"].sum())
        recon_c = sorted(s.loc[s["src"] == "reconstructed", "country"].unique())
        L += [f"negatives from a RECONSTRUCTED decision (ALL minus INCLUDE, no screener record): "
              f"{recon_neg:,} in {', '.join(recon_c) or 'none'}",
              "  -> these are 'not included', not screener-rejected; report them as their own stratum", ""]
    cty = cty.sort_values("videos", ascending=False)

    # ---------- 3. language buckets ----------
    has_lang = "lid_lang" in frame.columns
    if has_lang:
        lang = frame["lid_lang"].fillna("").astype(str).str.strip().str.lower()
        local = as_bool(frame["lid_is_local"]) if "lid_is_local" in frame.columns else pd.Series(False, index=frame.index)
        frame["bucket"] = "other"
        frame.loc[local, "bucket"] = "local"
        frame.loc[lang.isin(ENGLISH) | lang.str.startswith("eng"), "bucket"] = "english"
        frame.loc[lang == "", "bucket"] = "unknown"
        frame["code_mixed"] = as_bool(frame["is_code_mixed"]) if "is_code_mixed" in frame.columns else False
        gb = frame.groupby(["country", "bucket"])
        lb = pd.DataFrame({"N_pos": gb["pos"].sum(), "N_neg": gb["neg"].sum(),
                           "pos_code_mixed": gb.apply(lambda x: int((x["code_mixed"] & (x["pos"] == 1)).sum())),
                           "neg_code_mixed": gb.apply(lambda x: int((x["code_mixed"] & (x["neg"] == 1)).sum()))
                           }).reset_index()
        lb["pos_share_of_country_pct"] = (100 * lb["N_pos"] / lb.groupby("country")["N_pos"].transform("sum")).round(1)
        lb["neg_share_of_country_pct"] = (100 * lb["N_neg"] / lb.groupby("country")["N_neg"].transform("sum")).round(1)
        cand = lb[lb["bucket"].isin(["english", "local"])]
        L += [
            "language buckets (lid_lang, GlotLID on title+description+tags):",
            *[f"  {b:8s} positives {int(lb.loc[lb.bucket == b, 'N_pos'].sum()):>6,}   "
              f"negatives {int(lb.loc[lb.bucket == b, 'N_neg'].sum()):>7,}"
              for b in ["english", "local", "other", "unknown"]],
            f"country x {{english, local}} cells: {len(cand)}; "
            f"with >=100 positives {int((cand.N_pos >= 100).sum())}, "
            f">=60 {int((cand.N_pos >= 60).sum())}, >=40 {int((cand.N_pos >= 40).sum())}",
            f"smallest negative pool among those cells: {int(cand['N_neg'].min()):,}",
            f"code-mixed: {int((frame.code_mixed & (frame.pos == 1)).sum()):,} positives, "
            f"{int((frame.code_mixed & (frame.neg == 1)).sum()):,} negatives",
            "",
        ]
        oth = frame[frame["bucket"] == "other"]
        go = oth.assign(lang=lang[oth.index]).groupby(["country", "lang"])
        ol = pd.DataFrame({"N_pos": go["pos"].sum(), "N_neg": go["neg"].sum()}).reset_index()
        ol = ol.sort_values(["country", "N_pos", "N_neg"], ascending=[True, False, False])
    else:
        L += ["no lid_lang column: language strata cannot be formed from this master", ""]

    # ---------- 5. covariates by label ----------
    cov_cols = [c for c in ["duration_s", "has_description", "has_tags", "transcript_available"] if c in frame.columns]
    rows = []
    for (c, lab), x in frame.assign(label=frame["decision"]).groupby(["country", "label"]):
        r = {"country": c, "label": lab, "n": len(x)}
        if "duration_s" in x:
            d = pd.to_numeric(x["duration_s"], errors="coerce")
            r.update({"duration_median_s": d.median(), "duration_p25_s": d.quantile(.25),
                      "duration_p75_s": d.quantile(.75), "duration_missing": int(d.isna().sum())})
        for b in ["has_description", "has_tags"]:
            if b in x:
                r[f"{b}_pct"] = pct(int(as_bool(x[b]).sum()), len(x))
        if "transcript_available" in x:
            r["transcript_available_pct"] = pct(int(as_bool(x["transcript_available"]).sum()), len(x))
        if has_lang:
            r["code_mixed_pct"] = pct(int(x["code_mixed"].sum()), len(x))
        rows.append(r)
    cov = pd.DataFrame(rows)
    if "duration_s" in frame:
        for lab in ["INCLUDE", "EXCLUDE"]:
            d = pd.to_numeric(frame.loc[frame.decision == lab, "duration_s"], errors="coerce")
            L.append(f"duration {lab}: median {d.median():.0f} s, IQR {d.quantile(.25):.0f}-{d.quantile(.75):.0f} s")
        L.append("")

    # ---------- 6. allocation preview ----------
    keys = ["country", "bucket"] if (a.strata == "country_bucket" and has_lang) else ["country"]
    st = frame.groupby(keys)["neg"].sum().reset_index(name="N_neg")
    st = st[st["N_neg"] > 0]
    N = int(st["N_neg"].sum())
    n = math.ceil(sample_size(a.p, a.margin, N))
    st["n_h"] = (n * st["N_neg"] / N).round().astype(int).clip(lower=a.floor)
    st["n_h"] = st[["n_h", "N_neg"]].min(axis=1)
    st["f_h"] = (st["n_h"] / st["N_neg"]).round(4)
    st["weight"] = (st["N_neg"] / st["n_h"]).round(2)
    L += [
        f"ALLOCATION PREVIEW (strata = {' x '.join(keys)}): {len(st)} strata, pool N = {N:,}",
        f"  target n = {n:,} (p={a.p}, half-width={a.margin}); floor {a.floor}; "
        f"realised {int(st['n_h'].sum()):,}; strata lifted to the floor {int((st['n_h'] == a.floor).sum())}",
        f"  weights range {st['weight'].min():.1f} to {st['weight'].max():.1f}",
        "",
    ]

    grid = pd.DataFrame([{"p": p, "half_width": E, "n": math.ceil(sample_size(p, E, N))}
                         for p in (0.02, 0.05, 0.10, 0.20, 0.50) for E in (0.01, 0.02, 0.03)])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec.to_csv(out / "01_reconciliation.csv", index=False)
    cty.to_csv(out / "02_country.csv")
    if has_lang:
        lb.to_csv(out / "03_language_buckets.csv", index=False)
        ol.to_csv(out / "04_other_languages.csv", index=False)
    cov.to_csv(out / "05_covariates_by_label.csv", index=False)
    st.to_csv(out / "06_allocation_preview.csv", index=False)
    grid.to_csv(out / "07_sample_size_table.csv", index=False)
    (out / "descriptives.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"wrote {out}/ descriptives.txt and 01-07 CSV files")


if __name__ == "__main__":
    main()
