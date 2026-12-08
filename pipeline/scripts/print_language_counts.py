#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
print_language_counts.py — confirm the per-language counts per country.

Reads the workbook written by language_identification_v2.py
(default: language_identification_v2.xlsx) and prints, for each selected
country, the final-language distribution over its screened INCLUDE set, plus
the code-mixed component breakdown. Read-only; prints to the terminal.

Usage:
  python3 print_language_counts.py
  python3 print_language_counts.py --file language_identification_v2.xlsx
  python3 print_language_counts.py --only india,china,kenya
  python3 print_language_counts.py --min-count 2     # hide long tail below N
  python3 print_language_counts.py --csv counts_flat.csv   # also dump a flat CSV
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

DEFAULT_TARGETS = [
    "canada", "australia", "france", "denmark", "estonia", "latvia",
    "india", "china", "egypt", "japan", "kenya", "georgia", "bangladesh",
]


def bar(frac, width=24):
    n = int(round(frac * width))
    return "█" * n + "·" * (width - n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", nargs="+", default=None,
                    help="one or more workbooks from language_identification_v2.py. "
                         "Default: every language_identification_v2*.xlsx in the folder "
                         "(so both the 13-country and batch-2 files are read together).")
    ap.add_argument("--only", default="", help="comma-separated country slugs")
    ap.add_argument("--min-count", type=int, default=1,
                    help="hide languages with fewer than N videos (default 1)")
    ap.add_argument("--collapse-below", type=int, default=0, metavar="N",
                    help="sum real languages with fewer than N videos into a single "
                         "'other' row (keeps totals exact; code-mixed and und-Latn "
                         "are never collapsed). 0 = off.")
    ap.add_argument("--collapse-pct", type=float, default=0.0, metavar="PCT",
                    help="like --collapse-below but as a %% of the country's total "
                         "(e.g. 1.0 folds every language under 1%%). Works per-country, "
                         "so it is fair across different corpus sizes. 0 = off.")
    ap.add_argument("--csv", default="", help="also write a flat country,lang,count,pct CSV")
    a = ap.parse_args()

    # resolve the input workbook(s)
    if a.file:
        files = [Path(x) for x in a.file]
    else:
        import glob
        files = sorted(Path(p) for p in glob.glob("language_identification_v2*.xlsx"))
    files = [f for f in files if f.exists()]
    if not files:
        print("FATAL: no workbook found. Run language_identification_v2.py first, "
              "or pass --file <xlsx> [<xlsx> ...].", file=sys.stderr)
        sys.exit(1)

    # read + merge counts and components across all workbooks
    count_parts, comp_parts = [], []
    for f in files:
        xl = pd.ExcelFile(f)
        count_parts.append(pd.read_excel(xl, "counts_by_country"))
        try:
            comp_parts.append(pd.read_excel(xl, "code_mix_components"))
        except Exception:
            pass
    counts = pd.concat(count_parts, ignore_index=True)
    # a country in two files (shouldn't happen across batches) sums rather than dupes
    counts = (counts.groupby(["country", "final_lang"], as_index=False)["count"].sum())
    comps = (pd.concat(comp_parts, ignore_index=True) if comp_parts
             else pd.DataFrame(columns=["country", "mix_components", "count"]))
    if len(comps):
        comps = comps.groupby(["country", "mix_components"], as_index=False)["count"].sum()
    print(f"read {len(files)} workbook(s): {', '.join(f.name for f in files)}\n")

    present = list(dict.fromkeys(counts["country"].tolist()))  # countries found
    if a.only:
        targets = [s.strip().lower() for s in a.only.split(",") if s.strip()]
    else:
        # default to every country actually in the workbook (not a fixed list)
        targets = present
    targets = [t for t in targets if t in set(present)]
    if not targets:
        print(f"No matching countries in {f}. Present: {', '.join(present)}",
              file=sys.stderr)
        sys.exit(1)

    flat_rows = []
    grand = 0
    grand_mixed = 0

    NEVER_COLLAPSE = {"code-mixed", "und-Latn", "und"}

    for country in targets:
        sub = (counts[counts["country"] == country]
               .sort_values("count", ascending=False))
        total = int(sub["count"].sum())
        grand += total
        mixed = int(sub.loc[sub["final_lang"] == "code-mixed", "count"].sum())
        grand_mixed += mixed

        # flat CSV always gets the un-collapsed truth
        for _, r in sub.iterrows():
            lang, c = str(r["final_lang"]), int(r["count"])
            flat_rows.append({"country": country, "language": lang,
                              "count": c, "pct": round(100 * c / total, 1) if total else 0})

        # optionally fold the small real-language tail into one 'other' row
        rows = [(str(r["final_lang"]), int(r["count"])) for _, r in sub.iterrows()]
        thr = a.collapse_below
        if a.collapse_pct > 0:
            thr = max(thr, a.collapse_pct / 100.0 * total)   # per-country threshold
            label = f"other (<{a.collapse_pct:g}%)"
        else:
            label = f"other (<{a.collapse_below})"
        if thr > 0:
            kept, other = [], 0
            for lang, c in rows:
                if lang not in NEVER_COLLAPSE and c < thr:
                    other += c
                else:
                    kept.append((lang, c))
            if other:
                kept.append((label, other))
            rows = sorted(kept, key=lambda x: -x[1])

        print(f"\n{'='*58}")
        print(f"  {country.upper()}   —   {total} INCLUDE videos")
        print(f"{'='*58}")
        for lang, c in rows:
            pct = c / total if total else 0
            if c < a.min_count:
                continue
            star = " *" if lang == "code-mixed" else "  "
            print(f"  {lang:<16}{c:>6}  {100*pct:5.1f}%  {bar(pct)}{star}")

        # code-mixed component detail for this country
        csub = (comps[comps["country"] == country]
                .sort_values("count", ascending=False)) if len(comps) else comps
        if len(csub):
            pairs = ", ".join(f"{row['mix_components']}:{int(row['count'])}"
                              for _, row in csub.iterrows()
                              if int(row["count"]) >= a.min_count)
            if pairs:
                print(f"  └─ code-mixed ({mixed}, {100*mixed/max(total,1):.1f}%): {pairs}")

    print(f"\n{'='*58}")
    print(f"  TOTAL: {grand} videos across {len(targets)} countries | "
          f"{grand_mixed} code-mixed ({100*grand_mixed/max(grand,1):.1f}%)")
    print(f"{'='*58}  ( * = code-mixed bucket )")

    if a.csv:
        pd.DataFrame(flat_rows).to_csv(a.csv, index=False)
        print(f"\nflat counts written to {a.csv}")


if __name__ == "__main__":
    main()
