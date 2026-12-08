# -*- coding: utf-8 -*-
"""
Generate COUNTRY-level (broad recall) YouTube search queries, non-LLM.

Reads:
  countries/notes/_countries.json

Builds 3 lists (country-wide):
  discovery / patterns / demographics

Writes (by country *slug*, lowercase):
  outputs/queries_raw/countries/<slug>/country.json
  outputs/queries_clean/countries/<slug>/country.json

CLI:
  python scripts/generate_country_queries.py --country afghanistan
  python scripts/generate_country_queries.py --all
  Add --force to overwrite existing outputs.
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, List

# --- robust import of utils regardless of how the script is launched ---
try:
    from utils import guardrail_lists, save_json
except ModuleNotFoundError:
    # add this script's directory to sys.path and retry
    import sys, pathlib
    sys.path.append(str(pathlib.Path(__file__).resolve().parent))
    from utils import guardrail_lists, save_json

# --- robust import of utils regardless of how the script is launched ---
try:
    from utils import save_json
except ModuleNotFoundError:
    import sys, pathlib
    sys.path.append(str(pathlib.Path(__file__).resolve().parent))
    from utils import save_json


from utils import guardrail_lists, save_json

COUNTRIES_DIR = Path("countries/notes")
COUNTRIES_FILE = COUNTRIES_DIR / "_countries.json"

RAW_DIR   = Path("outputs/queries_raw/countries")
CLEAN_DIR = Path("outputs/queries_clean/countries")


import re  # <-- add

def _slugify_city_from_variant_slug(variant_slug: str) -> str:
    # e.g., "kabul_dari" -> "kabul" ; "mazar-i-sharif_uzbek" -> "mazar-i-sharif"
    return re.split(r"[_]", variant_slug, maxsplit=1)[0].lower()

def _translit_sprinkles(country_slug: str, variant_slugs: list[str], k: int = 6) -> dict[str, list[str]]:
    """
    Build a small set of ASCII/translit queries using slugs only.
    Returns dict with keys discovery/patterns/demographics.
    """
    # take a few distinct city slugs
    cities = []
    seen = set()
    for vs in variant_slugs:
        c = _slugify_city_from_variant_slug(vs)
        if c and c not in seen:
            seen.add(c); cities.append(c)
        if len(cities) >= 6:
            break

    out = {"discovery": [], "patterns": [], "demographics": []}
    # discovery
    for c in cities[:3]:
        out["discovery"].append(f"{country_slug} daily vlog")
        out["discovery"].append(f"life in {c}")
        out["discovery"].append(f"{c} daily life")
        if len(out["discovery"]) >= 3:
            break
    # patterns
    for c in cities[:2]:
        out["patterns"].append(f"study vlog {c}")
        out["patterns"].append(f"morning routine {c}")
        if len(out["patterns"]) >= 2:
            break
    # demographics
    if cities:
        out["demographics"].append(f"student life {cities[0]}")

    # trim totals to k across all buckets (keep order)
    flat = out["discovery"] + out["patterns"] + out["demographics"]
    flat = flat[:k]
    # re-split with simple proportions: 3/2/1
    d, p, g = [], [], []
    for q in flat:
        if len(d) < 3: d.append(q); continue
        if len(p) < 2: p.append(q); continue
        if len(g) < 1: g.append(q); continue
    return {"discovery": d, "patterns": p, "demographics": g}


def _jload(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def _list_countries() -> List[Dict]:
    # [{ "name": "...", "slug": "...", "variants":[...] }, ...]
    return _jload(COUNTRIES_FILE)

def _find_country(key: str, all_countries: List[Dict]) -> Dict:
    k = (key or "").strip().lower()
    for c in all_countries:
        if c.get("slug","").lower() == k or c.get("name","").lower() == k:
            return c
    raise ValueError(f"Country not found (use slug or name from _countries.json): {key}")

def _cities_from_variants(country: Dict) -> List[str]:
    cities = []
    for v in country.get("variants", []):
        name = v.get("name","")
        parts = [p.strip() for p in name.replace("—","-").split("-", 1)]
        city = parts[0].strip() if parts else ""
        if city:
            cities.append(city)
    # de-dup preserve order
    seen, out = set(), []
    for x in cities:
        if x not in seen:
            seen.add(x); out.append(x)
    return out

def _build_country_queries(country: Dict, country_name: str, country_slug: str, cities: List[str]) -> Dict[str, List[str]]:
    # Broad, English recall (country-level); cities used to widen recall
    discovery: List[str] = [
        f"{country_name} daily life",
        f"life in {country_name}",
        f"{country_name} day in my life",
        f"{country_name} daily vlog",
        f"living in {country_name}",
        f"{country_name} lifestyle vlog",
        f"{country_name} realistic day",
        f"my day {country_name}",

    ]
    for city in cities[:6]:
        discovery += [
            f"life in {city} {country_name}",
            f"{city} {country_name} daily life",
            f"{city} {country_name} daily vlog",
        ]

    patterns: List[str] = [
        f"morning routine {country_name}",
        f"evening routine {country_name}",
        f"night routine {country_name}",
        f"daily routine {country_name}",
        f"week in my life {country_name}",
        f"study vlog {country_name}",
        f"uni vlog {country_name}",
        f"work day in my life {country_name}",
        f"spend the day with me {country_name}",
        f"realistic day {country_name}",
        f"productive day {country_name}",
        f"VLOG #7 {country_name}",
        f"EP 3 {country_name}",
    ]
    for city in cities[:4]:
        patterns += [
            f"morning routine {city}",
            f"evening routine {city}",
            f"{city} daily vlog",
        ]

    demographics: List[str] = [
        f"student life {country_name}",
        f"university vlog {country_name}",
        f"family life {country_name}",
        f"mom vlog {country_name}",
        f"dad vlog {country_name}",
        f"working in {country_name}",
        f"apprentice day {country_name}",
        f"vendor day {country_name}",
        f"market day {country_name}",
        f"commuter day {country_name}",
        f"expat life {country_name}",
        f"monday in {country_name}",
        f"friday in {country_name}",
        f"weekend in {country_name}",
        f"sunday in {country_name}",
    ]
    for city in cities[:4]:
        demographics += [
            f"student life {city}",
            f"weekend in {city}",
            f"work day {city}",
        ]

    # --- translit sprinkles from slugs (minimal, language-agnostic) ---
    variant_slugs = [v.get("slug","") for v in country.get("variants", []) if v.get("slug")]
    spr = _translit_sprinkles(country_slug, variant_slugs, k=6)

    # Sprinkle before guardrails (dedupe later will handle collisions)
    discovery.extend(spr["discovery"])
    patterns.extend(spr["patterns"])
    demographics.extend(spr["demographics"])

    return {"discovery": discovery, "patterns": patterns, "demographics": demographics}

def _write_outputs(slug: str, raw_payload: Dict[str, List[str]], force: bool = False) -> None:
    slug = slug.lower()
    raw_dir   = RAW_DIR / slug
    clean_dir = CLEAN_DIR / slug
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    raw_path   = raw_dir / "country.json"
    clean_path = clean_dir / "country.json"

    if raw_path.exists() and not force:
        print(f"⏭️  Skipping (exists): {raw_path}")
    else:
        save_json(raw_payload, raw_path)
        print(f"✅ Wrote raw:   {raw_path}")

    clean_payload = guardrail_lists(raw_payload)

    if clean_path.exists() and not force:
        print(f"⏭️  Skipping (exists): {clean_path}")
    else:
        save_json(clean_payload, clean_path)
        print(f"✅ Wrote clean: {clean_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--country", help="Country slug or name (e.g., afghanistan or Afghanistan)")
    parser.add_argument("--all", action="store_true", help="Generate for ALL countries in _countries.json")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    args = parser.parse_args()

    countries = _list_countries()

    targets: List[Dict]
    if args.all:
        targets = countries
    else:
        if not args.country:
            parser.error("Provide --country or use --all.")
        targets = [_find_country(args.country, countries)]

    for c in targets:
        name = (c.get("name") or "").strip()
        slug = (c.get("slug") or "").strip().lower()
        if not name or not slug:
            print(f"❌ Skipping malformed country record: {c}")
            continue
        cities = _cities_from_variants(c)
        payload = _build_country_queries(c, name, slug, cities)
        _write_outputs(slug, payload, force=args.force)

if __name__ == "__main__":
    main()
