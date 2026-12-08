# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
from typing import Dict, Any
from generate_queries_llm import generate_variant
from utils import save_json, guardrail_lists
from generate_apify_json import write_apify_inputs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True, help="ISO code, e.g., AF")
    ap.add_argument("--variant", required=True, help="variant slug, e.g., kabul_dari")
    args = ap.parse_args()

    iso = args.country.upper()
    slug = args.variant

    # 1) generate raw queries from LLM
    raw = generate_variant(iso, slug)
    raw_path = Path("outputs/queries_raw") / iso / f"{slug}.json"
    save_json(raw, raw_path)

    # 2) QC guardrails (dedupe, ratios, caps, ≤6 words, strip forbidden)
    clean = guardrail_lists(raw)
    clean_path = Path("outputs/queries_clean") / iso / f"{slug}.json"
    save_json(clean, clean_path)

    # 3) Emit Apify UI JSONs (01/02/03)
    write_apify_inputs(iso, slug, clean)

    print(f"✅ Done.\n- Raw:    {raw_path}\n- Clean:  {clean_path}\n- Apify:  outputs/apify_inputs/{iso}/{slug}/01_*.json")

if __name__ == "__main__":
    main()
