# scripts/run_one_country.py
# -*- coding: utf-8 -*-
import asyncio
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_FILE = REPO_ROOT / "scripts" / "run_apidojo_afghanistan.py"
CHECKPOINTS_ROOT = REPO_ROOT / "outputs" / "checkpoints"
EXPORTS_ROOT = REPO_ROOT / "outputs" / "exports"

def _load_runner_module():
    spec = importlib.util.spec_from_file_location("runner_module", RUNNER_FILE)
    if not spec or not spec.loader:
        raise RuntimeError(f"Cannot load runner at {RUNNER_FILE}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod

async def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/run_one_country.py <COUNTRY_UPPER>")
    country_upper = sys.argv[1]
    country_lower = country_upper.lower()
    country_display = country_upper.title()

    # prepare paths
    export_dir = (EXPORTS_ROOT / country_upper)
    export_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_ROOT.mkdir(parents=True, exist_ok=True)

    # load fresh runner module
    mod = _load_runner_module()

    # patch identity + paths
    mod.COUNTRY_UPPER = country_upper
    mod.COUNTRY_LOWER = country_lower
    mod.COUNTRY_DISPLAY = country_display

    mod.OUTPUT_DIR = export_dir
    mod.EXCEL_PATH = export_dir / f"{country_upper}_youtube_scrape.xlsx"
    mod.CHECKPOINT_DIR = CHECKPOINTS_ROOT
    mod.CHECKPOINT_PATH = CHECKPOINTS_ROOT / f"{country_upper}.progress.json"

    mod.JSONL_DISCOVERY = export_dir / f"{country_upper}_Discovery.jsonl"
    mod.JSONL_PATTERNS = export_dir / f"{country_upper}_Patterns.jsonl"
    mod.JSONL_DEMOGRAPHICS = export_dir / f"{country_upper}_Demographics.jsonl"
    mod.RUNLOG_JSON = export_dir / f"{country_upper}_RunLog.json"

    # IMPORTANT: resume-only means SUCCEEDED batches are skipped; FAILED/PENDING run again
    mod.RESUME_ONLY = True

    print(f"\n=== Re-running {country_upper} (resume) ===")
    await mod.main()

if __name__ == "__main__":
    asyncio.run(main())
