# scripts/patch_zero_queries.py
# -*- coding: utf-8 -*-
from __future__ import annotations
from pathlib import Path
import json, shutil

APIFY = Path("outputs/apify_inputs")
COUNTRY_BUCKET = APIFY / "countries"
GLOBAL_BUCKET = COUNTRY_BUCKET / "global"  # or rename to your actual GLOBAL folder name

MIN_SEEDS = {
    # per-file minimal safe seeds; keep short to avoid over-scrape on patch
    "01_discovery.json": [
        "day in my life vlog",
        "a day in my life",
        "daily vlog"
    ],
    "02_patterns.json": [
        "morning routine vlog",
        "evening routine vlog",
        "study day vlog"
    ],
    "03_demographics.json": [
        "family day vlog",
        "work day vlog",
        "student life vlog"
    ],
}

def load_qs(p: Path) -> list:
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        v = data.get("searchQueries", [])
        return v if isinstance(v, list) else []
    except Exception:
        return []

def save_with(p: Path, queries: list):
    try:
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        data = {}
    data["searchQueries"] = queries
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def first_nonempty(*candidates: Path) -> list | None:
    for c in candidates:
        if c and c.exists():
            qs = load_qs(c)
            if qs:
                return qs
    return None

def patch_file(vfile: Path, country: str):
    # try variant-local (no change), then country-level twin, then GLOBAL template, then MIN_SEEDS
    if load_qs(vfile):
        return False  # already has queries
    basename = vfile.name

    country_level = COUNTRY_BUCKET / country.lower() / basename
    global_level  = GLOBAL_BUCKET / basename

    source = first_nonempty(country_level, global_level)
    if source is None:
        qs = MIN_SEEDS.get(basename, MIN_SEEDS["01_discovery.json"])
    else:
        qs = source

    save_with(vfile, qs)
    return True

def main():
    patched = []
    for cdir in [d for d in APIFY.iterdir() if d.is_dir() and d.name != "countries"]:
        country = cdir.name
        for vdir in [d for d in cdir.iterdir() if d.is_dir()]:
            for fname in ("01_discovery.json", "02_patterns.json", "03_demographics.json"):
                vfile = vdir / fname
                # only act on present files; don’t fabricate missing ones
                if vfile.exists() and not load_qs(vfile):
                    if patch_file(vfile, country):
                        patched.append(str(vfile))
    if patched:
        print("Patched zero-query files:")
        print("\n".join(f" - {p}" for p in patched))
    else:
        print("No zero-query files needed patching.")

if __name__ == "__main__":
    main()
