# -*- coding: utf-8 -*-
"""
Batch-run LLM variant generation in controlled chunks.

Usage examples:
  # Run first 50 variants globally (skipping those already cleaned)
  python scripts/run_batches.py --limit 50 --sleep 0.8

  # Run all variants for a few countries (by slug or name)
  python scripts/run_batches.py --countries afghanistan,albania,algeria --sleep 0.8

  # Force re-run for one country only
  python scripts/run_batches.py --countries afghanistan --force

  # Continue where you left off, but cap to 100 this pass
  python scripts/run_batches.py --limit 100
"""
from __future__ import annotations
import argparse, json, time, sys
from pathlib import Path
from typing import Dict, List, Tuple

# local imports (ensure PYTHONPATH or run from repo root)
sys.path.append("scripts")

from build_inputs import load_catalogs, variant_record, render_prompt
from utils import save_json
from llm_guard import guard_payload
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

PROMPT_PATH = Path("scripts/prompt_template.txt")
RAW_DIR = Path("outputs/queries_raw")
CLEAN_DIR = Path("outputs/queries_clean")
QC_DIR = Path("logs/qc_reports")
AUDIT_DIR = Path("logs/llm_runs")

MODEL = Path(".env").read_text(encoding="utf-8") if False else None  # noop just to hint .env usage

def _countries_list() -> List[Dict]:
    p = Path("countries/notes/_countries.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    return data  # [{name,slug,variants:[{name,slug}...]}...]

def _iter_variants(selected_countries: List[str] | None) -> List[Tuple[str,str]]:
    """
    Yield (country_slug, variant_slug) across selected countries or all.
    """
    selected = set([s.strip().lower() for s in (selected_countries or []) if s.strip()])

    rows: List[Tuple[str,str]] = []
    for c in _countries_list():
        cslug = (c.get("slug") or "").lower()
        if selected and cslug not in selected and (c.get("name","").lower() not in selected):
            continue
        for v in c.get("variants", []):
            vslug = (v.get("slug") or "").lower()
            if cslug and vslug:
                rows.append((cslug, vslug))
    return rows

def _already_done(country_slug: str, variant_slug: str) -> bool:
    p = CLEAN_DIR / country_slug.upper() / f"{variant_slug}.json"
    return p.exists()

def _call_llm(prompt: str, model: str) -> Dict:
    # strict JSON return
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role":"system","content":"Return valid JSON only. No commentary."},
            {"role":"user","content": prompt}
        ],
        temperature=0.2
    )
    txt = resp.choices[0].message.content.strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.startswith("json"):
            txt = txt[4:].strip()
    return json.loads(txt)

def _run_one(country_slug: str, variant_slug: str, catalogs: Dict, model: str, force: bool) -> bool:
    """
    Returns True if generated (or re-generated), False if skipped.
    """
    out_raw = RAW_DIR / country_slug.upper() / f"{variant_slug}.json"
    out_clean = CLEAN_DIR / country_slug.upper() / f"{variant_slug}.json"
    out_qc = QC_DIR / country_slug.upper() / f"{variant_slug}.json"
    audit_dir = AUDIT_DIR / country_slug.upper() / variant_slug
    audit_dir.mkdir(parents=True, exist_ok=True)

    if out_clean.exists() and not force:
        print(f"⏭️  Skip (exists): {country_slug}/{variant_slug}")
        return False

    # Build prompt
    rec = variant_record(country_slug, variant_slug, catalogs)
    prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
    prompt = render_prompt(prompt_template, rec)

    (audit_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    # Call LLM
    raw = _call_llm(prompt, model=os.getenv("OPENAI_MODEL","gpt-4.1-mini"))

    save_json(raw, audit_dir / "raw_response.json")
    save_json(raw, out_raw)

    # Guard
    cleaned, qc = guard_payload(raw, native_script_hint=rec.get("script","auto"))
    out_clean.parent.mkdir(parents=True, exist_ok=True)
    out_qc.parent.mkdir(parents=True, exist_ok=True)
    save_json(cleaned, out_clean)
    save_json(qc, out_qc)

    print(f"✅ {country_slug}/{variant_slug} → raw+clean+qc")
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", help="Comma-separated country slugs or names to include", default="")
    ap.add_argument("--limit", type=int, default=0, help="Max variants to process this run (0 = all)")
    ap.add_argument("--sleep", type=float, default=0.8, help="Seconds to sleep between LLM calls")
    ap.add_argument("--force", action="store_true", help="Re-generate even if cleaned exists")
    args = ap.parse_args()

    selected = [s for s in args.countries.split(",") if s.strip()] if args.countries else None
    rows = _iter_variants(selected)

    catalogs = load_catalogs()
    processed = 0
    total = len(rows)
    for (cslug, vslug) in rows:
        if args.limit and processed >= args.limit:
            break
        try:
            did = _run_one(cslug, vslug, catalogs, model=os.getenv("OPENAI_MODEL","gpt-4.1-mini"), force=args.force)
            if did:
                processed += 1
            time.sleep(max(0.0, args.sleep))
        except KeyboardInterrupt:
            print("\n🛑 Interrupted. Exiting cleanly.")
            return
        except Exception as e:
            print(f"❌ {cslug}/{vslug}: {e}")

    print(f"Done. Processed this run: {processed} / total variants scanned: {total}")

if __name__ == "__main__":
    import os
    main()
