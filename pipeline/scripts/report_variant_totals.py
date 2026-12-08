# -*- coding: utf-8 -*-


"""
Report variant-level Apify inputs by country (complete list).
Scans: outputs/apify_inputs/<COUNTRY>/<VARIANT>/{01,02,03}_*.json

Usage:
  python scripts/report_variant_totals.py
  python scripts/report_variant_totals.py --csv reports/variant_totals.csv
  python scripts/report_variant_totals.py --verbose
  python scripts/report_variant_totals.py --country INDIA --verbose
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, List, Tuple


IGNORE_VARIANT_COUNTRIES = {"GLOBAL"}

APIFY_DIR = Path("outputs/apify_inputs")

def _load_queries(p: Path) -> int:
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        q = data.get("searchQueries", [])
        if isinstance(q, list):
            return len(q)
    except Exception:
        pass
    return 0

def _variant_totals(country_dir: Path) -> List[Tuple[str, int]]:
    """Return list of (variant_name, total_queries_across_3_files)."""
    out: List[Tuple[str,int]] = []
    for vdir in sorted([d for d in country_dir.iterdir() if d.is_dir()]):
        # Expect the 3 files (some may be missing)
        f1 = vdir / "01_discovery.json"
        f2 = vdir / "02_patterns.json"
        f3 = vdir / "03_demographics.json"
        total = _load_queries(f1) + _load_queries(f2) + _load_queries(f3)
        out.append((vdir.name, total))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="Write a CSV with all country totals (and per-variant if --verbose).")
    ap.add_argument("--verbose", action="store_true", help="Also print per-variant totals.")
    ap.add_argument("--country", help="Filter to a single COUNTRY folder (case-insensitive).")
    args = ap.parse_args()

    if not APIFY_DIR.exists():
        print(f"Not found: {APIFY_DIR}")
        return

    # Gather all countries
    countries = sorted([d for d in APIFY_DIR.iterdir() if d.is_dir() and d.name != "countries" and d.name.upper().strip() not in IGNORE_VARIANT_COUNTRIES], key=lambda p: p.name.lower())
#    countries = sorted([d for d in APIFY_DIR.iterdir() if d.is_dir()], key=lambda p: p.name.lower())

    # Optional filter
    if args.country:
        want = args.country.strip().lower()
        countries = [d for d in countries if d.name.lower() == want]
        if not countries:
            print(f"No country folder matching: {args.country}")
            return

    rows: List[Dict[str, str | int]] = []

    # Print header
    print("Complete country list (variant-level Apify inputs)\n")
    print(f"{'COUNTRY':<28} {'variants':>9} {'total_queries':>15}")
    print("-" * 55)

    for cdir in countries:
        variants = _variant_totals(cdir)
        n_variants = len(variants)
        total_queries = sum(t for _, t in variants)

        print(f"{cdir.name:<28} {n_variants:>9} {total_queries:>15}")

        if args.verbose:
            for vname, tq in variants:
                print(f"    - {vname:<40} {tq:>6}")

        rows.append({
            "country": cdir.name,
            "n_variants": n_variants,
            "total_queries": total_queries,
        })
        if args.verbose:
            # Also push per-variant lines if writing CSV
            for vname, tq in variants:
                rows.append({
                    "country": cdir.name,
                    "variant": vname,
                    "variant_total_queries": tq,
                })

    # Optional CSV
    if args.csv:
        import csv
        outp = Path(args.csv)
        outp.parent.mkdir(parents=True, exist_ok=True)
        # detect columns
        all_keys = set()
        for r in rows:
            all_keys.update(r.keys())
        fieldnames = sorted(all_keys)
        with outp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nCSV written → {outp}")

    print("\nNote: 'GLOBAL' is a convenience country-level set and is intentionally " "ignored in all variant-level counts and runners.")

if __name__ == "__main__":
    main()
