# -*- coding: utf-8 -*-
"""
concordance_study.py — Bridging study between the validated OpenAI baseline
and the Spark-served local model. THE gate before trusting country #2 onward.
===============================================================================
Compares two result files from the UNTOUCHED app.py (e.g.,
cache/screened_youtube_videos_final.xlsx from each pipeline) on the same
videos. Reports:

  * Overall percent agreement + Cohen's kappa (with 95% CI, bootstrap)
  * Per-region kappa/agreement (the cross-cultural clustering check)
  * Confidence-weighted disagreement profile
  * disagreements.xlsx — every conflicting video, ready for manual adjudication

Interpretation guide (printed with results):
  kappa >= 0.85 overall AND no region below ~0.70  -> migrate with confidence
  kappa 0.70-0.85                                   -> adjudicate disagreements;
                                                       likely acceptable with a
                                                       documented error analysis
  kappa < 0.70 or strong regional clustering        -> do not migrate yet;
                                                       try the other candidate
                                                       model (or report to me)

Usage:
    python concordance_study.py baseline_openai.xlsx spark_qwen.xlsx
    python concordance_study.py baseline.xlsx spark_a.xlsx --label-b Qwen27B
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path


def cohens_kappa(a: pd.Series, b: pd.Series) -> float:
    cats = sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(cats)}
    n = len(a)
    cm = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        cm[idx[x], idx[y]] += 1
    po = np.trace(cm) / n
    pe = float(np.sum(cm.sum(0) * cm.sum(1)) / (n * n))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_kappa_ci(a, b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    ks = []
    for _ in range(n_boot):
        s = rng.integers(0, len(a), len(a))
        ks.append(cohens_kappa(pd.Series(a[s]), pd.Series(b[s])))
    return float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path, help="Results xlsx from the OpenAI (validated) run")
    ap.add_argument("candidate", type=Path, help="Results xlsx from the Spark run")
    ap.add_argument("--label-a", default="OpenAI-baseline")
    ap.add_argument("--label-b", default="Spark-local")
    ap.add_argument("--out", type=Path, default=Path("concordance_report"))
    args = ap.parse_args()

    A = pd.read_excel(args.baseline)
    B = pd.read_excel(args.candidate)
    need = {"id", "decision"}
    for name, df in ((args.baseline, A), (args.candidate, B)):
        if not need <= set(df.columns):
            raise SystemExit(f"{name} missing required columns {need - set(df.columns)}")

    keep_a = ["id", "decision", "confidence", "detected_language_region",
              "title", "reasoning", "transcript_available"]
    keep_b = ["id", "decision", "confidence", "reasoning"]
    A2 = A[[c for c in keep_a if c in A.columns]].rename(
        columns={c: f"{c}_A" for c in keep_a if c != "id"})
    B2 = B[[c for c in keep_b if c in B.columns]].rename(
        columns={c: f"{c}_B" for c in keep_b if c != "id"})
    M = A2.merge(B2, on="id", how="inner")
    if M.empty:
        raise SystemExit("No overlapping video ids between the two files.")
    print(f"\nMatched videos: {len(M)}  "
          f"(baseline {len(A)}, candidate {len(B)})\n")

    a, b = M["decision_A"].astype(str), M["decision_B"].astype(str)
    agree = float((a == b).mean())
    k = cohens_kappa(a, b)
    lo, hi = bootstrap_kappa_ci(a.values, b.values)
    print(f"OVERALL  agreement={agree:.3f}   kappa={k:.3f}  (95% CI {lo:.3f}–{hi:.3f})")

    # Decision-mix shift (systematic INCLUDE/EXCLUDE drift)
    for lbl, s in ((args.label_a, a), (args.label_b, b)):
        inc = float((s == "INCLUDE").mean())
        print(f"  {lbl}: INCLUDE rate = {inc:.3f}")

    # Per-region — the clustering check that matters for a cross-cultural study
    if "detected_language_region_A" in M.columns:
        print("\nPER-REGION (n>=10 shown):")
        rows = []
        for region, g in M.groupby("detected_language_region_A"):
            if len(g) < 10:
                continue
            ka = cohens_kappa(g["decision_A"].astype(str), g["decision_B"].astype(str))
            ag = float((g["decision_A"] == g["decision_B"]).mean())
            rows.append((region, len(g), ag, ka))
            flag = "  ⚠ CLUSTERED DISAGREEMENT" if ka < 0.70 else ""
            print(f"  {region:<22} n={len(g):<5} agree={ag:.3f}  kappa={ka:.3f}{flag}")
        if rows:
            pd.DataFrame(rows, columns=["region", "n", "agreement", "kappa"]) \
              .to_csv("concordance_by_region.csv", index=False)

    # Disagreement export for manual adjudication
    D = M[a != b].copy()
    args.out.mkdir(exist_ok=True)
    dis_path = args.out / "disagreements.xlsx"
    D.to_excel(dis_path, index=False)
    print(f"\nDisagreements: {len(D)}  -> {dis_path}")
    if "confidence_A" in D.columns and "confidence_B" in D.columns and len(D):
        both_confident = D[(pd.to_numeric(D["confidence_A"], errors="coerce") >= 4) &
                           (pd.to_numeric(D["confidence_B"], errors="coerce") >= 4)]
        print(f"  of which BOTH models confident (>=4): {len(both_confident)} "
              f"<- adjudicate these first; they reveal true criterion differences")

    print("""
DECISION GUIDE
  kappa >= 0.85 and no region < 0.70  -> migrate; cite this study in methods.
  kappa 0.70-0.85                     -> adjudicate disagreements.xlsx by hand.
  kappa < 0.70 or regional clustering -> hold; test the other candidate model.
""")


if __name__ == "__main__":
    main()
