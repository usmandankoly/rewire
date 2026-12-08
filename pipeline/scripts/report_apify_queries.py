# -*- coding: utf-8 -*-


"""
Report Apify searchQueries totals and zero-query files.

Scans:
  Country-level: outputs/apify_inputs/countries/<COUNTRY>/{01,02,03}_*.json
  Variant-level: outputs/apify_inputs/<COUNTRY>/<VARIANT>/{01,02,03}_*.json

Usage:
  python scripts/report_apify_queries.py
  python scripts/report_apify_queries.py --csv reports/apify_query_totals.csv
  python scripts/report_apify_queries.py --country INDIA --verbose
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, List, Tuple


IGNORE_VARIANT_COUNTRIES = {"GLOBAL"}

APIFY_ROOT = Path("outputs/apify_inputs")
COUNTRY_LEVEL_DIR = APIFY_ROOT / "countries"   # country-level inputs live here

def _load_qcount(p: Path) -> int:
    """Return length of searchQueries list in JSON, or 0 if missing/invalid."""
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        sq = data.get("searchQueries", [])
        return len(sq) if isinstance(sq, list) else 0
    except Exception:
        return 0

def _three_files(dirpath: Path) -> List[Path]:
    """Return the three expected files if they exist (may be missing)."""
    return [dirpath / "01_discovery.json",
            dirpath / "02_patterns.json",
            dirpath / "03_demographics.json"]

# ---------- COUNTRY-LEVEL (outputs/apify_inputs/countries/<COUNTRY>) ----------
def scan_country_level(target_country: str | None = None):
    out_rows = []
    zero_files = []
    total_countries = 0
    total_queries = 0

    if not COUNTRY_LEVEL_DIR.exists():
        return out_rows, zero_files, 0, 0

    countries = sorted([d for d in COUNTRY_LEVEL_DIR.iterdir() if d.is_dir()],
                       key=lambda p: p.name.lower())
    if target_country:
        countries = [d for d in countries if d.name.lower() == target_country.lower()]

    for cdir in countries:
        total_countries += 1
        c_sum = 0
        for f in _three_files(cdir):
            if f.exists():
                q = _load_qcount(f)
                c_sum += q
                if q == 0:
                    zero_files.append(f)
            # silently ignore missing files; we only sum what exists
        out_rows.append({
            "level": "country",
            "country": cdir.name,
            "variant": "",
            "queries": c_sum
        })
        total_queries += c_sum

    return out_rows, zero_files, total_countries, total_queries

# ---------- VARIANT-LEVEL (outputs/apify_inputs/<COUNTRY>/<VARIANT>) ----------
# def scan_variant_level(target_country: str | None = None, verbose=False):
#     out_rows = []
#     zero_files = []
#     countries_seen: Dict[str, int] = {}   # country -> total queries
#     variants_count: Dict[str, int] = {}   # country -> number of variant folders

#     if not APIFY_ROOT.exists():
#         return out_rows, zero_files, {}, {}

#     # Any top-level dir in APIFY_ROOT that is not "countries" is assumed to be a COUNTRY with variants
#     country_dirs = [d for d in APIFY_ROOT.iterdir() if d.is_dir() and d.name != "countries" and d.name.upper().strip() not in IGNORE_VARIANT_COUNTRIES]
# #    country_dirs = [d for d in APIFY_ROOT.iterdir() if d.is_dir() and d.name != "countries"]
#     country_dirs = sorted(country_dirs, key=lambda p: p.name.lower())
#     if target_country:
#         country_dirs = [d for d in country_dirs if d.name.lower() == target_country.lower()]

#     for cdir in country_dirs:
#         c_total = 0
#         vdirs = sorted([d for d in cdir.iterdir() if d.is_dir()], key=lambda p: p.name.lower())
#         variants_count[cdir.name] = len(vdirs)
#         for vdir in vdirs:
#             v_sum = 0
#             for f in _three_files(vdir):
#                 if f.exists():
#                     q = _load_qcount(f)
#                     v_sum += q
#                     if q == 0:
#                         zero_files.append(f)
#             c_total += v_sum
#             if verbose:
#                 out_rows.append({
#                     "level": "variant",
#                     "country": cdir.name,
#                     "variant": vdir.name,
#                     "queries": v_sum
#                 })
#         countries_seen[cdir.name] = c_total

#     # Add country totals as rows
#     for cname, qsum in countries_seen.items():
#         out_rows.append({
#             "level": "variant_total",
#             "country": cname,
#             "variant": "",
#             "queries": qsum
#         })

#     return out_rows, zero_files, variants_count, countries_seen

def scan_variant_level(target_country: str | None = None, verbose=False):
    out_rows = []
    zero_files = []
    countries_seen: Dict[str, int] = {}   # country -> total queries
    variants_count: Dict[str, int] = {}   # country -> number of variant folders
    # Collect variants whose total queries across the 3 JSONs are very low
    low_variants: List[Tuple[str, str, int]] = []
    LOW_THRESHOLD = 12  # tweak as needed

    if not APIFY_ROOT.exists():
        return out_rows, zero_files, {}, {}, []

    # Any top-level dir in APIFY_ROOT that is not "countries" is assumed to be a COUNTRY with variants
    country_dirs = [d for d in APIFY_ROOT.iterdir() if d.is_dir() and d.name != "countries"]
    country_dirs = sorted(country_dirs, key=lambda p: p.name.lower())
    if target_country:
        country_dirs = [d for d in country_dirs if d.name.lower() == target_country.lower()]

    for cdir in country_dirs:
        c_total = 0
        vdirs = sorted([d for d in cdir.iterdir() if d.is_dir()], key=lambda p: p.name.lower())
        variants_count[cdir.name] = len(vdirs)
        for vdir in vdirs:
            v_sum = 0
            for f in _three_files(vdir):
                if f.exists():
                    q = _load_qcount(f)
                    v_sum += q
                    if q == 0:
                        zero_files.append(f)
            # Flag low-yield variants (sum across the three files)
            if v_sum < LOW_THRESHOLD:
                low_variants.append((cdir.name, vdir.name, v_sum))

            c_total += v_sum
            if verbose:
                out_rows.append({
                    "level": "variant",
                    "country": cdir.name,
                    "variant": vdir.name,
                    "queries": v_sum
                })
        countries_seen[cdir.name] = c_total

    # Add country totals as rows
    for cname, qsum in countries_seen.items():
        out_rows.append({
            "level": "variant_total",
            "country": cname,
            "variant": "",
            "queries": qsum
        })

    return out_rows, zero_files, variants_count, countries_seen, low_variants

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", help="Filter to one country (case-insensitive)")
    ap.add_argument("--verbose", action="store_true", help="For variants: also output per-variant lines")
    ap.add_argument("--csv", help="Write a CSV report")
    args = ap.parse_args()

    # Country-level
    c_rows, c_zeros, c_n, c_q = scan_country_level(args.country)

    # Variant-level
    v_rows, v_zeros, v_counts, v_totals, v_low = scan_variant_level(args.country, verbose=args.verbose)
   # v_rows, v_zeros, v_counts, v_totals = scan_variant_level(args.country, verbose=args.verbose)

    # ----- PRINT SUMMARY -----
    print("\n=== COUNTRY-LEVEL (outputs/apify_inputs/countries) ===")
    if c_n == 0:
        print("No country-level inputs found.")
    else:
        print(f"Countries with country-level inputs: {c_n}")
        print(f"{'COUNTRY':<28} {'queries':>10}")
        print("-" * 42)
        for r in sorted([x for x in c_rows if x['level']=='country'],
                        key=lambda z: z['country'].lower()):
            print(f"{r['country']:<28} {r['queries']:>10}")
        print(f"\nTotal country-level queries: {c_q}")

    print("\n=== VARIANT-LEVEL (outputs/apify_inputs/<COUNTRY>/<VARIANT>) ===")
    if not v_counts:
        print("No variant-level inputs found.")
    else:
        print(f"Countries with variant folders: {len(v_counts)}")
        print(f"{'COUNTRY':<28} {'variants':>9} {'queries':>12}")
        print("-" * 54)
        for cname in sorted(v_counts.keys(), key=lambda s: s.lower()):
            print(f"{cname:<28} {v_counts[cname]:>9} {v_totals[cname]:>12}")

        if args.verbose:
            print("\nPer-variant breakdown:")
            for r in [x for x in v_rows if x['level']=='variant']:
                print(f"  {r['country']}/{r['variant']}: {r['queries']}")

    # Zero-query files (both levels)
    zeros = c_zeros + v_zeros
    if zeros:
        print("\n⚠️  JSON files with zero searchQueries:")
        for z in zeros:
            print(" -", z)

    # Low-yield variants
    if v_low:
        print(f"\n⚠️  LOW-QUERY variants (< {LOW_THRESHOLD} total queries across 3 files):")
        for country, variant, total in sorted(v_low, key=lambda x: (x[0].lower(), x[1].lower())):
            print(f" - {country}/{variant}: {total}")

    # ----- CSV -----
    if args.csv:
        import csv
        outp = Path(args.csv)
        outp.parent.mkdir(parents=True, exist_ok=True)
        # combine rows
        rows = c_rows + v_rows
        # ensure uniform columns
        cols = ["level", "country", "variant", "queries"]
        with outp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in cols})
        print(f"\nCSV written → {outp}")

    print(
        "\nNote: 'GLOBAL' is a convenience country-level set and is intentionally "
        "ignored in all variant-level counts and runners."
    )

if __name__ == "__main__":
    main()

