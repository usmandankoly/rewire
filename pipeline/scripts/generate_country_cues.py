# scripts/generate_country_cues.py
# One-time generator for LLM cultural *cues* per country/region.
# Run:
#   python scripts/generate_country_cues.py --model gpt-4o-mini
# Requires:
#   pip install openai python-dotenv

import os, json, argparse, time, re
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime, timezone

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError, RateLimitError

# -------------------------
# Load API key from .env
# -------------------------
load_dotenv()  # pulls OPENAI_API_KEY into os.environ

# -------------------------
# Paths
# -------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]   # project root
NOTES_DIR = ROOT_DIR / "countries" / "notes"     # keep folder path the same
NOTES_DIR.mkdir(parents=True, exist_ok=True)

COUNTRIES_JSON = NOTES_DIR / "_countries.json"   # optional machine-readable scope
CATALOG_JSON   = NOTES_DIR / "_catalog.json"

# -------------------------
# Default (fallback) scope
# If _countries.json is missing, we at least cover your core regions
# -------------------------
DEFAULT_COUNTRY_SCHEME = [
    {"name": "China",  "slug": "china",  "variants": [
        {"name": "Mainland", "slug": "mainland"},
        {"name": "Hong Kong SAR", "slug": "hong_kong"}
    ]},
    {"name": "India",  "slug": "india",  "variants": [
        {"name": "Hindi", "slug": "hindi"},
        {"name": "Tamil", "slug": "tamil"},
        {"name": "Telugu", "slug": "telugu"},
        {"name": "Bengali", "slug": "bengali"},
    ]},
    {"name": "Israel", "slug": "israel", "variants": []},
    {"name": "UAE",    "slug": "uae",    "variants": [
        {"name": "GCC (Arabic/English)", "slug": "gcc"}
    ]},
    {"name": "Middle East (general)", "slug": "middle_east", "variants": []},
    {"name": "Global", "slug": "global", "variants": []},
]

# -------------------------
# Prompt (now uses "cues")
# -------------------------
PROMPT_TEMPLATE = """You are drafting concise sociocultural context **cues** for identifying **genuine daily vlogs**.

Target:
- Country/Region: {display_name}
- Internal slug: {slug}
{variant_block}

Write 6–10 bullet points (short phrases) that help an algorithm judge whether a YouTube video documents a *single-day personal routine*. Keep it practical for evidence-finding.

Cover:
- daily/weekly structure (work/school/rest days; Sabbath/Friday patterns if relevant)
- routine activities & settings (home, commute, markets, food, prayer)
- time markers & mealtime phrasing (include local language snippets if helpful)
- platform norms (code-switching, subtitles, narration vs. silent vlog)
- culturally typical filming constraints (privacy/public norms)
- recall-friendly heuristics (what *counts* as mundane routine)

**Output STRICTLY as a single JSON object**:
{{
  "region": "{slug}",
  "variant": {variant_json},
  "cues": [
    "point 1",
    "point 2"
  ],
  "version": "v1",
  "source": "llm",
  "updated_utc": ""
}}

Rules:
- 6–10 bullets only; no paragraphs; no numbering.
- Be concrete, locally grounded; short telegraphic phrases.
- Keep to JSON; no extra commentary.
"""

# -------------------------
# Helpers
# -------------------------
def sanitize_filename(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^\w\-]+", "", s)
    return s

def ensure_json(content: str) -> Dict:
    try:
        return json.loads(content)
    except Exception:
        content = content.strip()
        content = re.sub(r"^```json\s*|\s*```$", "", content, flags=re.I)
        return json.loads(content)

def validate_cues(obj: dict) -> bool:
    """6–10 short bullets; no multi-line paragraphs."""
    cues = obj.get("cues", [])
    if not isinstance(cues, list) or not (6 <= len(cues) <= 10):
        return False
    for c in cues:
        if not isinstance(c, str):
            return False
        if len(c) > 200:            # keep them short-ish
            return False
        if "\n" in c.strip():       # avoid paragraphs
            return False
    return True

def call_llm(client: OpenAI, model: str, prompt: str) -> Dict:
    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        max_tokens=650,
        messages=[{"role": "user", "content": prompt}],
    )
    return ensure_json(resp.choices[0].message.content)

def backoff_retry(fn, *args, max_tries=6, base=2.0, **kwargs):
    tries = 0
    while True:
        tries += 1
        try:
            return fn(*args, **kwargs)
        except (RateLimitError, OpenAIError, Exception) as e:
            if tries >= max_tries:
                raise
            sleep = base * (2 ** (tries - 1))
            print(f"[warn] {e} — retry in {sleep:.1f}s ({tries}/{max_tries})")
            time.sleep(sleep)

def write_cues(file_path: Path, obj: dict):
    obj["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    file_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def load_scope() -> list[dict]:
    """Load scope from _countries.json if present; else fall back."""
    if COUNTRIES_JSON.exists():
        try:
            data = json.loads(COUNTRIES_JSON.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    return DEFAULT_COUNTRY_SCHEME

# -------------------------
# Generation
# -------------------------
def generate_one(client: OpenAI, model: str, country: Dict, variant: Optional[Dict] = None, force: bool = False) -> Path:
    slug = sanitize_filename(country["slug"])
    display = country["name"]

    variant_block = ""
    variant_json = "null"
    filename = f"{slug}.json"

    if variant:
        vslug = sanitize_filename(variant["slug"])
        display = f"{display} — {variant['name']}"
        variant_block = f"- Sub-Region/Variant: {variant['name']} (slug: {variant['slug']})"
        variant_json = json.dumps({"name": variant["name"], "slug": variant["slug"]})
        filename = f"{slug}__{vslug}.json"

    out_path = NOTES_DIR / filename
    if out_path.exists() and not force:
        print(f"[skip] exists: {out_path.name}")
        return out_path

    prompt = PROMPT_TEMPLATE.format(
        display_name=display,
        slug=country["slug"],
        variant_block=variant_block,
        variant_json=variant_json
    )

    data = backoff_retry(call_llm, client, model, prompt=prompt)

    if not isinstance(data, dict) or not validate_cues(data):
        raise ValueError(f"Invalid cues JSON for {display}")

    write_cues(out_path, data)
    print(f"[ok] wrote: {out_path.name}")
    return out_path

def build_catalog() -> Dict:
    items = []
    for p in sorted(NOTES_DIR.glob("*.json")):
        if p.name == CATALOG_JSON.name:
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            items.append({
                "file": p.name,
                "region": obj.get("region"),
                "variant": obj.get("variant"),
                "n_cues": len(obj.get("cues", [])),
                "version": obj.get("version", "v1"),
                "source": obj.get("source", "llm"),
                "updated_utc": obj.get("updated_utc", "")
            })
        except Exception as e:
            print(f"[warn] could not parse {p.name}: {e}")

    CATALOG_JSON.write_text(json.dumps({"count": len(items), "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] catalog: {CATALOG_JSON.name} ({len(items)} items)")
    return {"count": len(items), "items": items}

# -------------------------
# CLI
# -------------------------
def main():
    ap = argparse.ArgumentParser(description="Generate LLM cultural cues per country/region.")
    ap.add_argument("--model", default="gpt-4o-mini", help="OpenAI model to use (match experiment model for consistency)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing JSON files")
    args = ap.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("❌ OPENAI_API_KEY not set in .env")

    client = OpenAI(api_key=api_key)

    scope = load_scope()
    generated = 0

    for country in scope:
        # base file
        generate_one(client, args.model, country, variant=None, force=args.force)
        generated += 1
        # variants
        for v in country.get("variants", []):
            generate_one(client, args.model, country, variant=v, force=args.force)
            generated += 1

    build_catalog()
    print(f"\nDone. Generated/checked {generated} file(s). Output → {NOTES_DIR}")

if __name__ == "__main__":
    main()
