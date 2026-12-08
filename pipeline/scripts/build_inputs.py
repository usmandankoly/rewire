# -*- coding: utf-8 -*-
from pathlib import Path
from typing import Dict, Any, List
import json

CATALOG_DIR = Path("countries/notes")

def _jload(p: Path) -> Any:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def _parse_variant_name(name: str) -> Dict[str, str]:
    # "Kabul — Dari" or "Kabul - Dari" -> city="Kabul", language_label="Dari"
    if not name:
        return {"city": "", "language_label": ""}
    s = name.replace("—", "-")
    parts = [x.strip() for x in s.split("-", 1)]
    if len(parts) == 2:
        return {"city": parts[0], "language_label": parts[1]}
    return {"city": name.strip(), "language_label": ""}

def load_catalogs() -> Dict[str, Any]:
    """
    Reads exactly your three sources:
      - countries/notes/_countries.json  (list of {name, slug, variants})
      - countries/notes/_catalog.json    ({items: [{region, variant:{slug}, file}]})
      - per-variant cue JSONs (opened later)
    Also builds fast indices by slug and by lowercase name.
    """
    countries_list = _jload(CATALOG_DIR / "_countries.json")
    catalog_raw    = _jload(CATALOG_DIR / "_catalog.json")

    if not isinstance(countries_list, list):
        raise ValueError("_countries.json must be a list of country objects")

    by_slug: Dict[str, Dict[str, Any]] = {}
    by_name: Dict[str, Dict[str, Any]] = {}

    for c in countries_list:
        slug = (c.get("slug") or "").strip().lower()
        name = (c.get("name") or "").strip()
        if not (slug or name):
            continue
        c["_name_lc"] = name.lower()
        by_slug[slug] = c
        if name:
            by_name[name.lower()] = c

    # (country_slug, variant_slug) -> file
    cat_index: Dict[tuple, str] = {}
    for item in catalog_raw.get("items", []):
        cslug = (item.get("region") or "").strip().lower()
        vslug = ((item.get("variant") or {}).get("slug") or "").strip().lower()
        fname = (item.get("file") or "").strip()
        if cslug and vslug and fname:
            cat_index[(cslug, vslug)] = fname

    return {
        "countries_by_slug": by_slug,
        "countries_by_name": by_name,
        "catalog_index": cat_index,
    }

def _resolve_country(catalogs: Dict[str, Any], key: str) -> Dict[str, Any]:
    """
    Resolve by slug or name (case-insensitive).
    Your _countries.json has no ISO codes, so 'AF' will not match.
    Use 'afghanistan' or 'Afghanistan'.
    """
    k = (key or "").strip()
    if not k:
        raise ValueError("Empty country key.")
    kl = k.lower()
    return (
        catalogs["countries_by_slug"].get(kl) or
        catalogs["countries_by_name"].get(kl) or
        (_ for _ in ()).throw(ValueError(f"Unknown country identifier: {key}"))
    )

def variant_record(country_key: str, variant_slug: str, catalogs: Dict[str, Any]) -> Dict[str, Any]:
    country = _resolve_country(catalogs, country_key)
    cslug = country.get("slug", "").lower()
    vslug = (variant_slug or "").strip().lower()

    # find variant entry in _countries.json
    vname = ""
    for v in country.get("variants", []):
        if (v.get("slug") or "").strip().lower() == vslug:
            vname = v.get("name", "")
            break
    if not vname:
        raise ValueError(f"Variant slug '{variant_slug}' not found for country '{country.get('name')}'.")

    # cues file from _catalog.json (fallback to conventional name)
    fname = catalogs["catalog_index"].get((cslug, vslug), f"{cslug}__{vslug}.json")
    vfile = CATALOG_DIR / fname
    if not vfile.exists():
        raise FileNotFoundError(f"Variant file not found: {vfile}")

    vjson = _jload(vfile)
    cues = vjson.get("cues", []) if isinstance(vjson, dict) else []

    parsed = _parse_variant_name(vname)

    return {
        "country_name": country.get("name", ""),
        "country_slug": cslug,
        "variant_slug": vslug,
        "city": parsed["city"],                       # e.g., "Kabul"
        "language_label": parsed["language_label"],  # e.g., "Dari"
        "cues": cues,
        # Optional extras (if you later add them to per-variant JSONs):
        "secondary_languages": vjson.get("secondary_languages", []),
        "daily_rhythms": vjson.get("daily_rhythms", ""),
        "youtube_culture_notes": vjson.get("youtube_culture_notes", ""),
        # neutral defaults (we’re not guessing):
        "script": vjson.get("script", "auto"),
        "rtl": bool(vjson.get("rtl", False)),
        "language": vjson.get("language", "") or parsed["language_label"] or "local language",
        "slug": vslug,
        "extra_cues": vjson.get("extra_cues", []),
    }

def render_prompt(template_text: str, rec: Dict[str, Any]) -> str:
    # merge cues
    cues = []
    if rec.get("cues"): cues += rec["cues"]
    if rec.get("extra_cues"): cues += rec["extra_cues"]
    bulleted = "\n  - " + "\n  - ".join(cues) if cues else "\n  - (none)"

    secondary_languages = rec.get("secondary_languages", [])
    if isinstance(secondary_languages, list):
        secondary_languages = ", ".join(secondary_languages)
    elif not secondary_languages:
        secondary_languages = "(none)"

    values = {
        "country": rec.get("country_name", ""),
        "city": rec.get("city", ""),
        "language": rec.get("language", "") or rec.get("language_label", "local language"),
        "script": rec.get("script", "auto"),
        "rtl": str(bool(rec.get("rtl", False))).lower(),
        "variant_slug": rec.get("variant_slug", ""),
        "bulleted_cues": bulleted,
        "secondary_languages": secondary_languages,
        "daily_rhythms": rec.get("daily_rhythms", "(none)"),
        "youtube_culture_notes": rec.get("youtube_culture_notes", "(none)"),
    }

    # protect our placeholders → escape everything else → restore placeholders
    protected = template_text
    for k in list(values.keys()):
        protected = protected.replace("{"+k+"}", f"@@{k}@@")
    protected = protected.replace("{", "{{").replace("}", "}}")
    for k in list(values.keys()):
        protected = protected.replace(f"@@{k}@@", "{"+k+"}")
    return protected.format(**values)











# # -*- coding: utf-8 -*-
# from pathlib import Path
# from typing import Dict, Any
# import json

# # ---- paths: use your actual repo layout ----
# CATALOG_DIR = Path("countries/notes")

# def _jload(p: Path) -> Any:
#     with p.open("r", encoding="utf-8") as f:
#         return json.load(f)

# def load_catalogs() -> Dict[str, Any]:
#     """
#     Reads exactly your three sources:
#       - countries/notes/_countries.json
#       - countries/notes/_catalog.json
#       - per-variant cue JSONs (on demand)
#     Returns a small in-memory index we can query.
#     """
#     countries = _jload(CATALOG_DIR / "_countries.json")
#     catalog   = _jload(CATALOG_DIR / "_catalog.json")

#     # Build an index: (country_slug, variant_slug) -> file name
#     cat_index: Dict[tuple, str] = {}
#     for item in catalog.get("items", []):
#         cslug = item.get("region")                     # e.g., "afghanistan"
#         vslug = (item.get("variant") or {}).get("slug")# e.g., "herat_dari"
#         fname = item.get("file")                       # e.g., "afghanistan__herat_dari.json"
#         if cslug and vslug and fname:
#             cat_index[(cslug, vslug)] = fname

#     # Also a quick map: country_slug -> country_name + variants (from _countries.json)
#     country_map: Dict[str, Dict[str, Any]] = {}
#     for c in countries:
#         country_map[c["slug"]] = {
#             "name": c.get("name"),
#             "variants": c.get("variants", [])
#         }

#     return {"countries": country_map, "index": cat_index}

# def _parse_variant_name(name: str) -> Dict[str, str]:
#     """
#     Your variant 'name' is often like: 'Herat — Dari'  (city — language)
#     We split on an em/en dash if present; fall back to the whole string as 'city'.
#     """
#     if not name:
#         return {"city": "", "language_label": ""}
#     parts = [p.strip() for p in name.replace("—", "-").split("-", 1)]
#     if len(parts) == 2:
#         return {"city": parts[0], "language_label": parts[1]}
#     return {"city": name.strip(), "language_label": ""}

# def variant_record(country_slug: str, variant_slug: str, catalogs: Dict[str, Any]) -> Dict[str, Any]:
#     """
#     Returns a dict with:
#       - country_name
#       - country_slug
#       - variant_slug
#       - city (parsed from variant.name if possible)
#       - language_label (parsed label like 'Dari', 'Pashto', etc., if present)
#       - cues (list[str]) from the per-variant file
#     """
#     country_slug = country_slug.lower()
#     variant_slug = variant_slug.lower()

#     countries = catalogs["countries"]
#     cat_index = catalogs["index"]

#     if country_slug not in countries:
#         raise ValueError(f"Unknown country slug: {country_slug}")

#     # find the human-readable variant name from _countries.json
#     vname = ""
#     for v in countries[country_slug]["variants"]:
#         if v.get("slug", "").lower() == variant_slug:
#             vname = v.get("name", "")
#             break

#     # fetch cues by opening the per-variant file (name comes from _catalog.json)
#     fname = cat_index.get((country_slug, variant_slug), f"{country_slug}__{variant_slug}.json")
#     vfile = CATALOG_DIR / fname
#     if not vfile.exists():
#         raise FileNotFoundError(f"Variant file not found: {vfile}")

#     vjson = _jload(vfile)
#     cues = vjson.get("cues", [])

#     parsed = _parse_variant_name(vname)

#     return {
#         "country_name": countries[country_slug]["name"],
#         "country_slug": country_slug,
#         "variant_slug": variant_slug,
#         "city": parsed["city"],                 # e.g., "Herat"
#         "language_label": parsed["language_label"],  # e.g., "Dari" (optional)
#         "cues": cues
#     }

# def render_prompt(template_text: str, rec: Dict[str, Any]) -> str:
#     # ---------- build values ----------
#     cues = rec.get("cues") or []
#     bulleted = "\n  - " + "\n  - ".join(cues) if cues else "\n  - (none)"

#     secondary_languages = rec.get("secondary_languages", [])
#     if isinstance(secondary_languages, list):
#         secondary_languages = ", ".join(secondary_languages)
#     elif not secondary_languages:
#         secondary_languages = "(none)"

#     values = {
#         "country": rec.get("country_name",""),
#         "city": rec.get("city",""),
#         "language": rec.get("language",""),
#         "script": rec.get("script",""),
#         "rtl": str(bool(rec.get("rtl", False))).lower(),
#         "variant_slug": rec.get("slug",""),
#         "bulleted_cues": bulleted,
#         "secondary_languages": secondary_languages,
#         "daily_rhythms": rec.get("daily_rhythms", "(none)"),
#         "youtube_culture_notes": rec.get("youtube_culture_notes", "(none)"),
#     }

#     # ---------- protect placeholders, then escape other braces ----------
#     # placeholders we support in the template:
#     keys = list(values.keys())

#     protected = template_text
#     # 1) temporarily replace our {key} with sentinels so they don't get escaped
#     for k in keys:
#         protected = protected.replace("{"+k+"}", f"@@{k}@@")

#     # 2) escape every remaining brace (these are literal JSON/example braces)
#     protected = protected.replace("{", "{{").replace("}", "}}")

#     # 3) restore our placeholders
#     for k in keys:
#         protected = protected.replace(f"@@{k}@@", "{"+k+"}")

#     # 4) final format
#     return protected.format(**values)


