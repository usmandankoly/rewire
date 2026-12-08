# scripts/run_all_countries.py
# -*- coding: utf-8 -*-
"""
Multi-country orchestrator for the Apify YouTube scraper pipeline.

- Auto-discovers countries from both layouts:
    outputs/apify_inputs/COUNTRY_UPPER/...
    outputs/apify_inputs/countries/country_lower/...

- For each country:
    * monkey-patches the single-country runner (scripts/run_apidojo_afghanistan)
      to set COUNTRY_UPPER/LOWER/DISPLAY and all per-country output/checkpoint paths
    * calls its async main() to run batches, resume via per-country checkpoints,
      dedupe, and write JSONL exports.

Exports (per country):
  outputs/exports/<COUNTRY>/
    <COUNTRY>.country.jsonl
    <COUNTRY>.variants.jsonl
    (optional) per-type JSONLs
    <COUNTRY>.RunLog.jsonl
  outputs/checkpoints/<COUNTRY>.progress.json
"""

# scripts/run_all_countries.py
# -*- coding: utf-8 -*-
import asyncio
import importlib.util
from pathlib import Path
from typing import List, Set, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_FILE = REPO_ROOT / "scripts" / "run_apidojo_afghanistan.py"

APIFY_INPUTS_UPPER = REPO_ROOT / "outputs" / "apify_inputs"
APIFY_INPUTS_LOWER = REPO_ROOT / "outputs" / "apify_inputs" / "countries"
EXPORTS_ROOT = REPO_ROOT / "outputs" / "exports"
CHECKPOINTS_ROOT = REPO_ROOT / "outputs" / "checkpoints"

QUERY_FILES = ("01_discovery.json", "02_patterns.json", "03_demographics.json")


def _has_any_query_files(base: Path) -> bool:
    return any((base / f).exists() for f in QUERY_FILES)


def _discover_countries() -> List[str]:
    countries: Set[str] = set()

    # Layout 1: outputs/apify_inputs/COUNTRY_UPPER
    if APIFY_INPUTS_UPPER.exists():
        for p in APIFY_INPUTS_UPPER.iterdir():
            if p.is_dir() and p.name.isupper():
                if _has_any_query_files(p):
                    countries.add(p.name)
                else:
                    # Variant subdirs
                    for v in p.iterdir():
                        if v.is_dir() and _has_any_query_files(v):
                            countries.add(p.name)
                            break

    # Layout 2: outputs/apify_inputs/countries/country_lower
    if APIFY_INPUTS_LOWER.exists():
        for p in APIFY_INPUTS_LOWER.iterdir():
            if p.is_dir():
                countries.add(p.name.upper())

    return sorted(countries)


def _title_case_country(c_upper: str) -> str:
    return c_upper.title()


def _ensure_paths(country_upper: str) -> Dict[str, Path]:
    export_dir = EXPORTS_ROOT / country_upper
    export_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_ROOT.mkdir(parents=True, exist_ok=True)

    return {
        "export_dir": export_dir,
        "checkpoint_file": CHECKPOINTS_ROOT / f"{country_upper}.progress.json",
        "jsonl_discovery": export_dir / f"{country_upper}_Discovery.jsonl",
        "jsonl_patterns": export_dir / f"{country_upper}_Patterns.jsonl",
        "jsonl_demographics": export_dir / f"{country_upper}_Demographics.jsonl",
        "runlog_json": export_dir / f"{country_upper}_RunLog.json",
        "excel_path": export_dir / f"{country_upper}_youtube_scrape.xlsx",
    }


def _load_runner_module():
    """Load run_apidojo_afghanistan.py by path as a fresh module object."""
    if not RUNNER_FILE.exists():
        raise FileNotFoundError(f"Runner not found: {RUNNER_FILE}")
    spec = importlib.util.spec_from_file_location("runner_module", RUNNER_FILE)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


async def _run_country(country_upper: str):
    country_lower = country_upper.lower()
    country_display = _title_case_country(country_upper)
    paths = _ensure_paths(country_upper)

    # Fresh load of the runner for each country
    mod = _load_runner_module()

    # Patch country identity
    mod.COUNTRY_UPPER = country_upper
    mod.COUNTRY_LOWER = country_lower
    mod.COUNTRY_DISPLAY = country_display

    # Patch output/checkpoint paths
    mod.OUTPUT_DIR = paths["export_dir"]
    mod.EXCEL_PATH = paths["excel_path"]
    mod.CHECKPOINT_DIR = CHECKPOINTS_ROOT
    mod.CHECKPOINT_PATH = paths["checkpoint_file"]

    # Patch JSONL paths
    mod.JSONL_DISCOVERY = paths["jsonl_discovery"]
    mod.JSONL_PATTERNS = paths["jsonl_patterns"]
    mod.JSONL_DEMOGRAPHICS = paths["jsonl_demographics"]
    mod.RUNLOG_JSON = paths["runlog_json"]

    print(f"\n=== Running {country_upper} ({country_display}) ===")
    print(f"Exports   -> {paths['export_dir'].relative_to(REPO_ROOT)}")
    print(f"Checkpoint-> {paths['checkpoint_file'].relative_to(REPO_ROOT)}")

    # Call the runner's async main()
    await mod.main()


async def main():
    countries = _discover_countries()
    if not countries:
        raise RuntimeError(
            "No countries discovered. Ensure your inputs exist in:\n"
            f"  - {APIFY_INPUTS_UPPER}\n"
            f"  - {APIFY_INPUTS_LOWER}\n"
            "and include at least one of: 01_discovery.json, 02_patterns.json, 03_demographics.json"
        )

    print("Discovered countries:", ", ".join(countries))

    # Sequential loop (keeps Apify usage predictable)
    for c_upper in countries:
        try:
            await _run_country(c_upper)
        except Exception as e:
            print(f"⚠️  {c_upper}: halted with error -> {e}")


if __name__ == "__main__":
    asyncio.run(main())

