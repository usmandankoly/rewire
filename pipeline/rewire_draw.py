#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rewire_draw.py  -  Draw the REWIRE classification sample from scripts/master.parquet.
READ-ONLY on the master; writes only into --out (default rewire_sample/).

Design (Methods 3.2, registered):
  frame     one country per video: videos retrieved for >1 country are removed
  strata    the 27 registered country x language strata (14 English, 13 local)
            language bucket from the master: english = lid_lang 'en'/'eng*';
            local = lid_is_local True; everything else (incl. code-mixed) = outside
  positives all eligible, or 100 drawn at random per stratum (cap 100)
  negatives m per stratum, equal allocation (m = 500: smallest value in
            {200,...,600} with >=90% per-model H1 power in the planning simulation)

Eligibility is not known in advance (deleted / private / age-restricted videos).
So each stratum is put in a seeded random order and a BUFFER is drawn: the first
m + buffer negatives (and all positives, ranked). After speech-to-text, `finalise`
takes the first m (or 100) per stratum, in rank order, whose ASR status is 'ok'
or 'none' (none = available, no speech). Taking the first available units of a
random order is an equal-probability sample of the available videos.

Commands
  draw       python3 rewire_draw.py draw --master scripts/master.parquet
  finalise   python3 rewire_draw.py finalise --neg-transcripts rewire_sample/transcripts_neg \
                 --pos-transcripts transcripts
Outputs (draw)
  ranked_negatives.csv     every drawn negative with stratum, rank, N_h
  ranked_positives.csv     every positive in the 27 strata, ranked
  asr_negatives.csv        input for asr_local.py (country, video_id, url, decision)
  positives_missing_asr.csv  sampled-rank positives with no transcript yet
  draw_summary.txt         per-stratum N, m, buffer, seed, totals
Outputs (finalise)
  final_sample.csv         the registered sample: 100-cap positives + m negatives
  finalise_summary.txt     per-stratum counts, replacements used, any shortfall
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ENGLISH = {"en", "eng", "eng_latn", "english"}
STRATA_EN = ["australia", "bangladesh", "canada", "china", "denmark", "egypt", "france", "georgia",
             "india", "indonesia", "iran", "japan", "kazakhstan", "kenya"]
STRATA_LOCAL = ["azerbaijan", "canada", "china", "denmark", "egypt", "estonia", "france", "georgia",
                "indonesia", "iran", "japan", "kazakhstan", "latvia"]
REGISTERED = [(c, "english") for c in STRATA_EN] + [(c, "local") for c in STRATA_LOCAL]
SECONDARY = [("estonia", "english")]   # meets the 40-positive floor; secondary extension


def as_bool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def load_frame(path):
    p = Path(path)
    m = pd.read_parquet(p) if p.suffix.lower() in (".parquet", ".pq") else pd.read_csv(p, dtype=str, low_memory=False)
    m.columns = [c.strip().lower() for c in m.columns]
    m["country"] = m["country"].astype(str).str.strip().str.lower()
    m["video_id"] = m["video_id"].astype(str).str.strip()
    m["decision"] = m["decision"].astype(str).str.strip().str.upper()
    per = m.groupby("video_id")["country"].nunique()
    m = m[~m["video_id"].isin(per[per > 1].index)].drop_duplicates("video_id").copy()
    lang = m["lid_lang"].fillna("").astype(str).str.strip().str.lower()
    m["bucket"] = "outside"
    m.loc[as_bool(m["lid_is_local"]), "bucket"] = "local"
    m.loc[lang.isin(ENGLISH) | lang.str.startswith("eng"), "bucket"] = "english"
    if "url" not in m.columns:
        m["url"] = "https://www.youtube.com/watch?v=" + m["video_id"]
    m["stratum"] = m["country"] + ":" + m["bucket"]
    return m


def rank_within(df, seed):
    """Seeded random order within each stratum; reproducible from (seed, stratum)."""
    out = []
    for st, g in df.groupby("stratum", sort=True):
        s = int(hashlib.sha256(f"{seed}:{st}".encode()).hexdigest()[:8], 16)
        g = g.sample(frac=1.0, random_state=np.random.RandomState(s)).copy()
        g["rank"] = np.arange(1, len(g) + 1)
        g["N_h"] = len(g)
        out.append(g)
    return pd.concat(out) if out else df.assign(rank=[], N_h=[])


def cmd_draw(a):
    fr = load_frame(a.master)
    keep = set(f"{c}:{b}" for c, b in REGISTERED)
    sec = set(f"{c}:{b}" for c, b in SECONDARY)
    fr["tier"] = np.where(fr["stratum"].isin(keep), "primary", np.where(fr["stratum"].isin(sec), "secondary", ""))
    fr = fr[fr["tier"] != ""]
    found = set(fr["stratum"])
    missing = sorted(keep - found)
    if missing:
        raise SystemExit(f"registered strata not found in the master: {missing}")

    neg = rank_within(fr[fr["decision"] == "EXCLUDE"], a.seed)
    pos = rank_within(fr[fr["decision"] == "INCLUDE"], a.seed + 1)
    take = a.m + a.buffer
    neg_d = neg[neg["rank"] <= take].copy()
    neg_d["in_target"] = neg_d["rank"] <= a.m
    pos["in_target"] = pos["rank"] <= a.cap

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["tier", "stratum", "country", "bucket", "video_id", "url", "decision", "rank", "N_h", "in_target"]
    extra = [c for c in ["decision_source", "lid_lang", "duration_s"] if c in neg_d.columns]
    neg_d[cols + extra].sort_values(["stratum", "rank"]).to_csv(out / "ranked_negatives.csv", index=False)
    pos[cols + extra].sort_values(["stratum", "rank"]).to_csv(out / "ranked_positives.csv", index=False)
    # phase 2: speech-to-text only for the first ranks of each PRIMARY stratum (nested random subsample)
    asr = neg_d[(neg_d["tier"] == "primary") & (neg_d["rank"] <= a.asr_per_stratum)]
    asr[["country", "video_id", "url", "decision"]].to_csv(out / "asr_negatives.csv", index=False)

    # positives inside the cap (plus a buffer of the same size) that have no transcript yet
    tdir = Path(a.pos_transcripts)
    pcand = pos[pos["rank"] <= a.cap + a.pos_buffer].copy()
    pcand["has_transcript"] = [(tdir / c / f"{v}.json").exists() for c, v in zip(pcand["country"], pcand["video_id"])]
    miss = pcand[~pcand["has_transcript"]]
    miss[["country", "video_id", "url", "decision", "stratum", "rank"]].to_csv(out / "positives_missing_asr.csv", index=False)

    rows = []
    for st, g in fr.groupby("stratum"):
        Np, Nn = int((g.decision == "INCLUDE").sum()), int((g.decision == "EXCLUDE").sum())
        rows.append({"stratum": st, "tier": g["tier"].iloc[0], "N_pos": Np, "N_neg": Nn,
                     "pos_target": min(a.cap, Np), "neg_target": min(a.m, Nn),
                     "neg_drawn": min(take, Nn),
                     "pos_missing_asr": int((miss["stratum"] == st).sum())})
    t = pd.DataFrame(rows)
    t.to_csv(out / "draw_plan.csv", index=False)
    pr = t[t.tier == "primary"]
    lines = [
        "REWIRE SAMPLE DRAW", f"master: {a.master}   seed: {a.seed}",
        f"m = {a.m} negatives per stratum (equal allocation), buffer {a.buffer}; positives cap {a.cap}",
        f"primary strata: {len(pr)}   secondary: {', '.join(t[t.tier == 'secondary'].stratum) or 'none'}",
        f"PRIMARY targets: positives {int(pr.pos_target.sum()):,}  negatives {int(pr.neg_target.sum()):,}  "
        f"total {int(pr.pos_target.sum() + pr.neg_target.sum()):,}",
        f"negatives ranked (m + buffer, all tiers): {len(neg_d):,}",
        f"PHASE 2 speech-to-text: first {a.asr_per_stratum} ranks per primary stratum = {len(asr):,} negatives "
        f"(target {a.asr_target} per stratum after unavailable videos)",
        f"positives in the cap+buffer without a transcript: {len(miss):,}",
        f"smallest primary negative pool: {int(pr.N_neg.min()):,} ({pr.loc[pr.N_neg.idxmin(), 'stratum']})",
        "", t.to_string(index=False),
    ]
    # channel clustering of the target negatives (and of all positives in the primary strata)
    def chan(df, name):
        if "channel_id" not in df.columns or df.empty:
            return [f"{name}: no channel_id column"]
        c = df["channel_id"].fillna("").astype(str)
        c = c.where(c != "", "missing:" + df["video_id"])
        m_c = c.value_counts()
        rep = m_c[m_c > 1]
        deff_term = (m_c ** 2).sum() / m_c.sum() - 1
        return [f"{name}: {len(df):,} videos from {len(m_c):,} channels; max per channel {int(m_c.max())}; "
                f"videos in repeated channels {int(rep.sum()):,} ({100 * rep.sum() / len(df):.1f}%); "
                f"sum(m^2)/sum(m) - 1 = {deff_term:.3f}  (DEFF = 1 + rho_D x this)"]
    keepc = [c for c in ["channel_id"] if c in fr.columns]
    tneg = neg_d[(neg_d["tier"] == "primary") & neg_d["in_target"]]
    if keepc:
        tneg = tneg.merge(fr[["video_id"] + keepc], on="video_id", how="left") if "channel_id" not in tneg else tneg
        ppos = pos[pos["tier"] == "primary"].merge(fr[["video_id"] + keepc], on="video_id", how="left") \
            if "channel_id" not in pos else pos[pos["tier"] == "primary"]
    else:
        ppos = pos[pos["tier"] == "primary"]
    lines += ["", "CHANNEL CLUSTERING (before classification)"] + chan(tneg, "target negatives") + chan(ppos, "primary positives")
    if keepc:
        by = tneg.groupby("stratum")["channel_id"].apply(lambda x: int(x.value_counts().max())).sort_values(ascending=False)
        lines.append("strata with the most videos from one channel: " + ", ".join(f"{k} {v}" for k, v in by.head(5).items()))
    (out / "draw_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "draw_settings.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")
    print("\n".join(lines[:10]))
    print(f"\nwrote {out}/ ranked_negatives.csv, ranked_positives.csv, asr_negatives.csv, "
          f"positives_missing_asr.csv, draw_plan.csv, draw_summary.txt")


def status_map(roots):
    st = {}
    for root in [r for r in str(roots).split(",") if r]:
        st.update(_status_one(root))
    return st


def _status_one(root):
    st = {}
    for mf in Path(root).glob("*/_asr_manifest.csv"):
        try:
            d = pd.read_csv(mf, dtype=str)
            s = d["status"].fillna("")
            if "reason" in d.columns:
                # asr_local writes status 'none' + reason 'unavailable' when the video could not
                # be downloaded (private/deleted). That is NOT an available unit: keep it out.
                s = s.mask(s.eq("none") & d["reason"].fillna("").eq("unavailable"), "unavailable")
            st.update(dict(zip(d["video_id"], s)))   # later rows win (retries)
        except Exception:  # noqa: BLE001
            pass
    for j in Path(root).glob("*/*.json"):
        st.setdefault(j.stem, "ok")
    return st


def cmd_finalise(a):
    """Primary sample: first m available negatives / first `cap` available positives per stratum.
    Availability: negatives from --neg-status (e.g. the caption fetch's caption_status.csv:
    ok/none = available, error = unavailable) or, if absent, available unless ASR failed.
    Phase 2 (ASR analysis): first --asr-target negatives per primary stratum with ASR ok/none."""
    out = Path(a.out)
    neg = pd.read_csv(out / "ranked_negatives.csv", dtype={"video_id": str})
    pos = pd.read_csv(out / "ranked_positives.csv", dtype={"video_id": str})
    sn, sp = status_map(a.neg_transcripts), status_map(a.pos_transcripts)
    neg["asr_status"] = neg["video_id"].map(sn).fillna("not_run")
    pos["asr_status"] = pos["video_id"].map(sp).fillna("not_run")
    ok = {"ok", "none"}
    if a.neg_status:
        cs = pd.read_csv(a.neg_status, dtype=str)
        cs.columns = [c.lower() for c in cs.columns]
        scol = "status" if "status" in cs.columns else cs.columns[1]
        cmap = dict(zip(cs["video_id"], cs[scol].str.lower()))
        neg["available"] = neg["video_id"].map(cmap).isin(ok | {"ok", "none"})
        neg.loc[neg["video_id"].map(cmap).isna(), "available"] = False
    else:
        # failed (age-restricted, expired live) and unavailable (deleted/private) are not
        # retrievable units; not_run (ranks never sent to ASR, e.g. the secondary stratum) stays
        # available for the metadata-only analysis.
        neg["available"] = ~neg["asr_status"].isin({"failed", "unavailable"})
    pos["available"] = pos["asr_status"].isin(ok)
    picks, rows = [], []
    for arm, df, target in (("negative", neg, a.m), ("positive", pos, a.cap)):
        for st, g in df.sort_values("rank").groupby("stratum"):
            take = g[g["available"]].head(target).copy()
            cut = take["rank"].max() if len(take) else 0
            r = {"arm": arm, "stratum": st, "tier": g["tier"].iloc[0], "target": min(target, len(g)),
                 "selected": len(take), "replaced_unavailable": int((~g[g["rank"] <= cut]["available"]).sum()),
                 "shortfall": max(0, min(target, len(g)) - len(take))}
            if arm == "negative":
                ph = g[g["asr_status"].isin(ok) & g["video_id"].isin(take["video_id"])].head(a.asr_target)
                pcut = ph["rank"].max() if len(ph) else 0
                r["phase2_asr"] = len(ph)
                r["phase2_unrun_before_cut"] = int((g[g["rank"] <= pcut]["asr_status"] == "not_run").sum())
                take["phase2_asr"] = take["video_id"].isin(ph["video_id"])
            else:
                take["phase2_asr"] = take["asr_status"].isin(ok)
            picks.append(take.assign(arm=arm))
            rows.append(r)
    fin = pd.concat(picks)
    fin.to_csv(out / "final_sample.csv", index=False)
    t = pd.DataFrame(rows)
    t.to_csv(out / "finalise_by_stratum.csv", index=False)
    p = t[t.tier == "primary"]
    pn = p[p.arm == "negative"]
    lines = ["REWIRE SAMPLE FINALISE",
             f"primary: positives {int(p[p.arm == 'positive'].selected.sum()):,} / {int(p[p.arm == 'positive'].target.sum()):,}   "
             f"negatives {int(pn.selected.sum()):,} / {int(pn.target.sum()):,}",
             f"phase 2 (ASR) negatives: {int(pn.phase2_asr.sum()):,} (target {a.asr_target} x {len(pn)} = {a.asr_target * len(pn):,}); "
             f"strata short: {int((pn.phase2_asr < a.asr_target).sum())}",
             f"strata with a primary shortfall: {int((t.shortfall > 0).sum())}",
             "ASR status, all ranked negatives: " + ", ".join(f"{k} {v:,}" for k, v in neg["asr_status"].value_counts().items()),
             "ASR status, selected negatives:   " + ", ".join(f"{k} {v:,}" for k, v in fin[fin.arm == "negative"]["asr_status"].value_counts().items()),
             "ASR status, selected positives:   " + ", ".join(f"{k} {v:,}" for k, v in fin[fin.arm == "positive"]["asr_status"].value_counts().items()),
             "", t.to_string(index=False)]
    (out / "finalise_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:8]))
    print(f"wrote {out}/final_sample.csv, finalise_by_stratum.csv, finalise_summary.txt")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--master", default="scripts/master.parquet")
    d.add_argument("--out", default="rewire_sample")
    d.add_argument("--m", type=int, default=111)
    d.add_argument("--buffer", type=int, default=11, help="extra ranked negatives per stratum for unavailable videos")
    d.add_argument("--cap", type=int, default=1000000, help="positives per stratum; default = all")
    d.add_argument("--pos-buffer", type=int, default=10)
    d.add_argument("--asr-per-stratum", type=int, default=122, help="ranks per primary stratum sent to speech-to-text")
    d.add_argument("--asr-target", type=int, default=111, help="phase-2 negatives per stratum kept for the ASR analysis")
    d.add_argument("--seed", type=int, default=20261105)
    d.add_argument("--pos-transcripts", default="transcripts")
    f = sub.add_parser("finalise")
    f.add_argument("--out", default="rewire_sample")
    f.add_argument("--m", type=int, default=111)
    f.add_argument("--cap", type=int, default=1000000)
    f.add_argument("--asr-target", type=int, default=111)
    f.add_argument("--neg-status", default="", help="CSV video_id,status giving availability (e.g. caption_status.csv)")
    f.add_argument("--neg-transcripts", default="rewire_sample/transcripts_neg")
    f.add_argument("--pos-transcripts", default="transcripts,rewire_sample/transcripts_pos",
                   help="comma-separated transcript roots for positives")
    a = ap.parse_args()
    cmd_draw(a) if a.cmd == "draw" else cmd_finalise(a)


if __name__ == "__main__":
    main()
