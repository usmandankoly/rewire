#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_positives_vs_excluded.py
================================
Positives (daily-life INCLUDE) vs excluded (off-topic) language comparison.

Reads the language-ID workbooks produced by language_identification_v2/v3.py:
  * POSITIVES : language_identification_v2*.xlsx   (INCLUDE sets)
  * EXCLUDED  : langid_EXCLUDED*.xlsx              (EXCLUDE / reconstructed sets)

For every country present on BOTH sides it computes, as a share of that side's
videos:
  * English share     final_lang == 'en'
  * Code-mixed share  final_lang == 'code-mixed'
  * Local share       final_lang in that country's national language(s)
and the INCLUDE−EXCLUDE delta for each. Writes a table (stdout + xlsx + CSV)
and a grouped-bar chart (default: English share, daily-life vs off-topic).

The thesis under test: daily-life content pulls toward the local language,
off-topic content toward English. The chart makes that visible per country.

Usage:
  python3 compare_positives_vs_excluded.py
  python3 compare_positives_vs_excluded.py --metric local      # chart local share instead
  python3 compare_positives_vs_excluded.py \
      --pos language_identification_v2.xlsx language_identification_v2_batch2.xlsx \
      --excl langid_EXCLUDED.xlsx langid_EXCLUDED_recon.xlsx
"""

import sys
import glob
import argparse
from pathlib import Path

import pandas as pd

# National language(s) per country, EXCLUDING English (English-native countries
# therefore have an empty set and show '—' for local share). Edit to taste.
COUNTRY_LOCAL = {
    "australia":  set(),                 # English is the national language
    "canada":     {"fr"},
    "france":     {"fr"},
    "denmark":    {"da"},
    "estonia":    {"et"},
    "latvia":     {"lv"},
    "china":      {"zh", "yue", "wuu"},
    "japan":      {"ja"},
    "egypt":      {"ar"},
    "iran":       {"fa"},
    "indonesia":  {"id"},
    "georgia":    {"ka"},
    "azerbaijan": {"az"},
    "kazakhstan": {"kk"},
    "india":      {"hi", "bn", "pa", "gu", "mr", "ta", "te", "kn", "ml",
                   "or", "as", "ur"},
    "bangladesh": {"bn"},
    "kenya":      {"sw"},
    "cambodia":   {"km"},
    "ethiopia":   {"am", "ti"},
}


def load_counts(files):
    """Concat + aggregate counts_by_country across workbooks -> {country: Series}."""
    parts = []
    for f in files:
        try:
            parts.append(pd.read_excel(f, sheet_name="counts_by_country"))
        except Exception as e:
            print(f"warn: could not read {f}: {e}", file=sys.stderr)
    if not parts:
        return {}
    df = pd.concat(parts, ignore_index=True)
    df = df.groupby(["country", "final_lang"], as_index=False)["count"].sum()
    out = {}
    for c, sub in df.groupby("country"):
        out[c] = sub.set_index("final_lang")["count"]
    return out


def shares(series: pd.Series, country: str):
    total = int(series.sum())
    if total == 0:
        return total, 0.0, 0.0, None
    en = int(series.get("en", 0))
    mix = int(series.get("code-mixed", 0))
    locset = COUNTRY_LOCAL.get(country, set())
    loc = int(series[series.index.isin(locset)].sum()) if locset else None
    return (total,
            100 * en / total,
            100 * mix / total,
            (100 * loc / total) if loc is not None else None)


def fmt(x):
    return "   —  " if x is None else f"{x:5.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", nargs="+", default=None,
                    help="positive (INCLUDE) workbooks. Default: language_identification_v2*.xlsx")
    ap.add_argument("--excl", nargs="+", default=None,
                    help="excluded workbooks. Default: langid_EXCLUDED*.xlsx")
    ap.add_argument("--metric", default="english",
                    choices=["english", "mixed", "local"],
                    help="which share the chart plots (default english)")
    ap.add_argument("--out-xlsx", default="comparison_pos_vs_excl.xlsx")
    ap.add_argument("--out-csv", default="comparison_pos_vs_excl.csv")
    ap.add_argument("--out-chart", default="comparison_pos_vs_excl.png")
    a = ap.parse_args()

    pos_files = a.pos or sorted(glob.glob("language_identification_v2*.xlsx"))
    exc_files = a.excl or sorted(glob.glob("langid_EXCLUDED*.xlsx"))
    pos_files = [f for f in pos_files if Path(f).exists()]
    exc_files = [f for f in exc_files if Path(f).exists()]
    if not pos_files or not exc_files:
        print("FATAL: need both positive and excluded workbooks.\n"
              f"  positives found: {pos_files}\n  excluded found: {exc_files}",
              file=sys.stderr)
        sys.exit(1)
    print(f"positives : {', '.join(pos_files)}")
    print(f"excluded  : {', '.join(exc_files)}\n")

    pos = load_counts(pos_files)
    exc = load_counts(exc_files)
    countries = [c for c in COUNTRY_LOCAL if c in pos and c in exc]
    # include any other shared countries not in the map, at the end
    countries += sorted((set(pos) & set(exc)) - set(countries))

    rows = []
    for c in countries:
        pn, pen, pmix, ploc = shares(pos[c], c)
        xn, xen, xmix, xloc = shares(exc[c], c)
        rows.append({
            "country": c,
            "incl_n": pn, "excl_n": xn,
            "incl_en%": round(pen, 1), "excl_en%": round(xen, 1),
            "d_en": round(pen - xen, 1),
            "incl_mix%": round(pmix, 1), "excl_mix%": round(xmix, 1),
            "d_mix": round(pmix - xmix, 1),
            "incl_local%": None if ploc is None else round(ploc, 1),
            "excl_local%": None if xloc is None else round(xloc, 1),
            "d_local": None if (ploc is None or xloc is None) else round(ploc - xloc, 1),
            "local_langs": ",".join(sorted(COUNTRY_LOCAL.get(c, set()))) or "(en)",
        })
    tbl = pd.DataFrame(rows)

    # ---- print ----------------------------------------------------------
    print("Daily-life (INCLUDE) vs off-topic (EXCLUDE) — % of each side")
    print("=" * 84)
    print(f"{'country':12s} {'n_in':>6} {'n_ex':>6} | "
          f"{'EN in':>5} {'EN ex':>5} {'ΔEN':>5} | "
          f"{'mix in':>6} {'mix ex':>6} | {'loc in':>6} {'loc ex':>6}")
    print("-" * 84)
    for r in rows:
        print(f"{r['country']:12s} {r['incl_n']:6d} {r['excl_n']:6d} | "
              f"{fmt(r['incl_en%'])} {fmt(r['excl_en%'])} {r['d_en']:+5.1f} | "
              f"{fmt(r['incl_mix%'])} {fmt(r['excl_mix%'])} | "
              f"{fmt(r['incl_local%'])} {fmt(r['excl_local%'])}")
    print("=" * 84)
    mean_den = tbl["d_en"].mean()
    n_local = int((tbl["d_en"] < 0).sum())   # daily-life LESS English = thesis holds
    n_eng = int((tbl["d_en"] > 0).sum())
    print(f"mean ΔEN (INCLUDE − EXCLUDE English share): {mean_den:+.1f} pts")
    print("  ΔEN = incl_en − excl_en.  NEGATIVE ΔEN = daily-life is LESS English "
          "(more local) than off-topic  [thesis holds].")
    print("  POSITIVE ΔEN = daily-life is MORE English than off-topic  [thesis reversed].")
    print(f"  thesis holds (ΔEN<0): {n_local} countries   |   "
          f"reversed (ΔEN>0): {n_eng} countries")

    # ---- write table ----------------------------------------------------
    tbl.to_csv(a.out_csv, index=False)
    with pd.ExcelWriter(a.out_xlsx, engine="openpyxl") as xw:
        tbl.to_excel(xw, sheet_name="comparison", index=False)
    print(f"\nwrote {a.out_xlsx} and {a.out_csv}")

    # ---- chart ----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        col = {"english": ("incl_en%", "excl_en%", "English share"),
               "mixed":   ("incl_mix%", "excl_mix%", "Code-mixed share"),
               "local":   ("incl_local%", "excl_local%", "Local-language share")}[a.metric]
        ci, ce, label = col
        d = tbl.dropna(subset=[ci, ce]).copy()
        d = d.sort_values(ci, ascending=True)   # horizontal bars, biggest on top

        import numpy as np
        y = np.arange(len(d))
        h = 0.38
        fig, ax = plt.subplots(figsize=(8.5, max(4, 0.55 * len(d) + 1)))
        c_in, c_ex = "#1f77b4", "#ff7f0e"       # daily-life vs off-topic
        ax.barh(y + h/2, d[ci], height=h, label="Daily-life (INCLUDE)", color=c_in)
        ax.barh(y - h/2, d[ce], height=h, label="Off-topic (EXCLUDE)", color=c_ex)
        for yi, (vi, ve) in enumerate(zip(d[ci], d[ce])):
            ax.text(vi + 0.6, yi + h/2, f"{vi:.0f}", va="center", fontsize=8)
            ax.text(ve + 0.6, yi - h/2, f"{ve:.0f}", va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels([c.capitalize() for c in d["country"]])
        ax.set_xlabel(f"{label} (% of side)")
        ax.set_title(f"{label}: daily-life vs off-topic videos, by country")
        ax.legend(loc="lower right", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, max(d[ci].max(), d[ce].max()) * 1.12 + 2)
        fig.tight_layout()
        fig.savefig(a.out_chart, dpi=150)
        print(f"wrote {a.out_chart}")
    except Exception as e:
        print(f"warn: chart not written ({e}). Table outputs are still complete.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
