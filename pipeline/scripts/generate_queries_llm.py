# -*- coding: utf-8 -*-
"""
Generate per-variant YouTube search queries via LLM, with post-gen guardrails.

Inputs (via build_inputs):
- countries/notes/_countries.json
- countries/notes/_catalog.json
- countries/notes/country_variants.json

Outputs:
- outputs/queries_raw/<ISO>/<variant>.json       (raw LLM JSON)
- outputs/queries_clean/<ISO>/<variant>.json     (guarded/cleaned JSON)
- logs/qc_reports/<ISO>/<variant>.json           (QC stats)
- logs/llm_runs/<ISO>/<variant>/prompt.txt       (audit prompt)
- logs/llm_runs/<ISO>/<variant>/raw_response.json (audit raw LLM text/JSON)
"""

import os
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List

from dotenv import load_dotenv
load_dotenv()  # loads OPENAI_API_KEY, OPENAI_MODEL from .env if present

from utils import save_json
from build_inputs import load_catalogs, variant_record, render_prompt
from llm_guard import guard_payload, DEFAULT_RATIOS, MAX_LIST

# OpenAI client (uses your .env)
# pip install openai>=1.0.0
from openai import OpenAI
client = OpenAI()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
PROMPT_PATH = Path("scripts/prompt_template.txt")

# ------------- LLM call helper -------------
def _strip_code_fences(txt: str) -> str:
    t = txt.strip()
    if t.startswith("```") and t.endswith("```"):
        t = t.strip("`").strip()
        if t.lower().startswith("json"):
            t = t[4:].strip()
    return t

def call_llm(prompt: str, max_retries: int = 3) -> Dict[str, Any]:
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "Return valid JSON only. Do not include commentary, code fences, or explanations."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            txt = resp.choices[0].message.content or ""
            txt = _strip_code_fences(txt)
            return json.loads(txt)
        except Exception as e:
            last_err = e
            time.sleep(0.8 * attempt)
    raise RuntimeError(f"LLM failed after {max_retries} tries: {last_err}")

# ------------- Core per-variant generation -------------
def generate_variant(country_code: str, variant_slug: str) -> Dict[str, Any]:
    """
    Builds the prompt for (country_code, variant_slug), calls the LLM,
    runs guardrails, and writes raw+cleaned outputs + QC.
    """
    catalogs = load_catalogs()  # this reads countries/notes/*.json
    rec = variant_record(country_code, variant_slug, catalogs)

    # Load and render the approved prompt template
    prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
    rendered = render_prompt(prompt_template, rec)

    # Audit directory
    audit_dir = Path("logs/llm_runs") / country_code.upper() / variant_slug
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "prompt.txt").write_text(rendered, encoding="utf-8")

    # Call LLM
    raw_payload = call_llm(rendered)
    # Save raw LLM JSON
    save_json(raw_payload, audit_dir / "raw_response.json")

    # Guard + clean
    script_hint = rec.get("script")  # e.g., "Arab", "Latn", "Cyrl", "CJK"
    cleaned_payload, qc_report = guard_payload(
        raw_payload,
        native_script_hint=script_hint,
        ratios=DEFAULT_RATIOS,
        max_per_list=MAX_LIST,
    )

    # Output paths
    out_raw = Path("outputs/queries_raw") / country_code.upper()
    out_clean = Path("outputs/queries_clean") / country_code.upper()
    qc_dir = Path("logs/qc_reports") / country_code.upper()

    out_raw.mkdir(parents=True, exist_ok=True)
    out_clean.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)

    save_json(raw_payload, out_raw / f"{variant_slug}.json")
    save_json(cleaned_payload, out_clean / f"{variant_slug}.json")
    save_json(qc_report, qc_dir / f"{variant_slug}.json")

    print(f"[{country_code.upper()} / {variant_slug}] "
          f"raw→ {out_raw / (variant_slug + '.json')}, "
          f"clean→ {out_clean / (variant_slug + '.json')}, "
          f"qc→ {qc_dir / (variant_slug + '.json')}")

    return cleaned_payload

# ------------- Batch runner -------------
def list_all_variants(catalogs: Dict[str, Any]) -> List[tuple]:
    """
    Flatten your country_variants mapping into [(ISO, slug), ...].
    country_variants.json is expected like:
        { "AF": [ {"slug": "kabul_dari", ...}, ...], "AL": [ ... ], ... }
    """
    variants = catalogs["variants"]
    items: List[tuple] = []
    for iso, vlist in variants.items():
        for v in vlist:
            slug = v.get("slug")
            if slug:
                items.append((iso.upper(), slug))
    return items

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--country", help="ISO code (e.g., AF). If omitted with --variant, will infer from catalogs.", default=None)
    parser.add_argument("--variant", help="Variant slug (e.g., kabul_dari). If omitted and --all is set, runs all variants.", default=None)
    parser.add_argument("--all", action="store_true", help="Run all variants in country_variants.json")
    args = parser.parse_args()

    catalogs = load_catalogs()

    targets: List[tuple] = []
    if args.all:
        targets = list_all_variants(catalogs)
    elif args.country and args.variant:
        targets = [(args.country.upper(), args.variant)]
    else:
        parser.error("Provide --country and --variant, or use --all.")

    for iso, slug in targets:
        try:
            generate_variant(iso, slug)
        except Exception as e:
            print(f"!! Error for {iso}/{slug}: {e}")

if __name__ == "__main__":
    main()
