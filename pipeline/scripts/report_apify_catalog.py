from pathlib import Path
from collections import defaultdict

ROOT = Path("outputs/apify_inputs")

def check_country_level():
    base = ROOT / "countries"
    ok = 0; missing = []
    if base.exists():
        for d in base.iterdir():
            if not d.is_dir(): continue
            need = ["01_discovery.json","02_patterns.json","03_demographics.json"]
            miss = [f for f in need if not (d / f).exists()]
            if not miss: ok += 1
            else: missing.append((d.name, ", ".join(miss)))
    print(f"Country-level complete sets: {ok}")
    if missing:
        print("Country-level missing:")
        for c,m in missing: print(f"  {c}: {m}")

def check_variants():
    totals = 0
    per_country = defaultdict(int)
    missing = []
    for ctry in ROOT.iterdir():
        if not ctry.is_dir() or ctry.name == "countries": continue
        for vdir in ctry.iterdir():
            if not vdir.is_dir(): continue
            totals += 1
            per_country[ctry.name] += 1
            need = ["01_discovery.json","02_patterns.json","03_demographics.json"]
            miss = [f for f in need if not (vdir / f).exists()]
            if miss:
                missing.append((ctry.name, vdir.name, ", ".join(miss)))
    print(f"Variant-level folders: {totals}")
    if per_country:
        print("Top 10 by variant folders:")
        for c,n in sorted(per_country.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {c:25s} {n:5d}")
    if missing:
        print("Variant-level missing files:")
        for c,v,m in missing:
            print(f"  {c}/{v}: {m}")

if __name__ == "__main__":
    check_country_level()
    check_variants()
