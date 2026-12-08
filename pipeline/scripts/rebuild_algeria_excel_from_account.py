# -*- coding: utf-8 -*-
"""
Rebuild ALGERIA Excel without re-scraping:
- Scans account-wide runs (actors & tasks) for youtube-scraper.
- Filters runs where input.keywords suggest Algeria (our variant-injection added "Algeria").
- Fetches dataset items from those runs and treats them as Demographics (for a recent demographics-only rerun).
- Loads existing Excel (if present) for Discovery/Patterns and preserves them.
- Writes a new Excel alongside the old one, sanitizing illegal Excel chars.

Usage:
  python scripts/rebuild_algeria_excel_from_account.py --since "2025-11-20T00:00:00Z"
"""

import os
import re
import json
import argparse
import asyncio
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClientAsync

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = REPO_ROOT / "outputs" / "exports" / "ALGERIA"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

EXISTING_XLSX = EXPORT_DIR / "ALGERIA_youtube_scrape.xlsx"
NEW_XLSX      = EXPORT_DIR / "ALGERIA_youtube_scrape_rebuilt.xlsx"

COUNTRY_TAG = "algeria"  # used to filter keywords (case-insensitive)
ACTOR_MATCH_SUBSTR = "youtube-scraper"  # matches official or clones

# -------- Helpers

def parse_iso8601(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)

def keywords_look_like_country(kw_list: List[str], country_tag: str) -> bool:
    c = country_tag.lower()
    for s in kw_list:
        if c in (s or "").lower():
            return True
    return False

async def list_recent_runs(client: ApifyClientAsync, since: Optional[datetime]) -> List[Dict[str, Any]]:
    """Scan account-wide runs; keep those whose actor title/id includes youtube-scraper."""
    runs = []
    coll = client.runs()
    offset = 0
    per_page = 100
    max_pages = 200  # widen if needed
    for _ in range(max_pages):
        page = await coll.list(limit=per_page, offset=offset, desc=True)
        items = page.items or []
        if not items:
            break
        for it in items:
            # Filter by actor naming
            act_title = (it.get("actorTitle") or it.get("actTitle") or "") or ""
            act_id    = (it.get("actorId") or it.get("actId") or "") or ""
            if (ACTOR_MATCH_SUBSTR in act_title.lower()) or (ACTOR_MATCH_SUBSTR in act_id.lower()):
                # Filter by time if requested
                started_at = it.get("startedAt") or it.get("createdAt")
                try:
                    started_dt = parse_iso8601(started_at) if started_at else None
                except Exception:
                    started_dt = None
                if since and started_dt and started_dt < since:
                    continue
                runs.append(it)
        if len(items) < per_page:
            break
        offset += per_page
    return runs

async def get_run_input(client: ApifyClientAsync, run_id: str) -> Dict[str, Any]:
    run = await client.run(run_id).get()
    return run.get("input", {}) or {}

async def list_items_from_dataset(client: ApifyClientAsync, dataset_id: str, page_size: int = 1000) -> List[Dict[str, Any]]:
    ds = client.dataset(dataset_id)
    out: List[Dict[str, Any]] = []
    offset = 0
    while True:
        page = await ds.list_items(limit=page_size, offset=offset)
        items = page.items or []
        out.extend(items)
        if offset + page_size >= page.total:
            break
        offset += page_size
    return out

_ILLEGAL_XML_RE = re.compile(
    u"[\x00-\x08\x0b\x0c\x0e-\x1f]"
)

def sanitize_for_excel(val: Any) -> Any:
    if isinstance(val, str):
        return _ILLEGAL_XML_RE.sub("", val)
    return val

def sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        df[col] = df[col].map(sanitize_for_excel)
    return df

def load_existing_sheets() -> Dict[str, pd.DataFrame]:
    """Load Discovery/Patterns from existing Excel if present, return dict with DataFrames."""
    result = {"Discovery": pd.DataFrame(), "Patterns": pd.DataFrame(), "Demographics": pd.DataFrame()}
    if not EXISTING_XLSX.exists():
        return result
    try:
        x = pd.ExcelFile(EXISTING_XLSX)
        for name in ("Discovery", "Patterns", "Demographics"):
            if name in x.sheet_names:
                df = pd.read_excel(EXISTING_XLSX, sheet_name=name, dtype=object)
                result[name] = df
    except Exception as e:
        print(f"⚠️  Could not read existing Excel ({EXISTING_XLSX.name}): {e}")
    return result

def write_excel(sheets: Dict[str, pd.DataFrame], out_path: Path) -> None:
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for name in ("Discovery", "Patterns", "Demographics"):
            df = sheets.get(name, pd.DataFrame())
            if df is None or df.empty:
                pd.DataFrame(columns=[]).to_excel(writer, sheet_name=name, index=False)
            else:
                sanitize_df(df).to_excel(writer, sheet_name=name, index=False)

# -------- Main

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--since", type=str, default=None,
                        help='ISO time to limit search, e.g. "2025-11-20T00:00:00Z". Optional but recommended.')
    args = parser.parse_args()

    load_dotenv(dotenv_path=REPO_ROOT / ".env")
    token = os.getenv("APIFY_TOKEN")
    if not token:
        raise RuntimeError(f"APIFY_TOKEN not set; expected in {REPO_ROOT / '.env'}")

    since_dt = parse_iso8601(args.since) if args.since else None

    client = ApifyClientAsync(
        token=token,
        max_retries=8,
        min_delay_between_retries_millis=500,
        timeout_secs=360,
    )

    print("🔎 Scanning account runs for youtube-scraper…")
    runs = await list_recent_runs(client, since_dt)
    if not runs:
        raise RuntimeError("No youtube-scraper runs found in your account feed. Broaden --since or verify APIFY_TOKEN/account.")

    # Narrow to runs whose input keywords include "Algeria"
    print("🔎 Filtering runs to Algeria by keywords…")
    matched_runs = []
    for r in runs:
        run_id = r["id"]
        try:
            inp = await get_run_input(client, run_id)
            kws = inp.get("keywords") or []
            if isinstance(kws, list) and keywords_look_like_country(kws, COUNTRY_TAG):
                matched_runs.append(r)
        except Exception:
            # ignore runs we cannot open
            pass

    if not matched_runs:
        raise RuntimeError("No recent youtube-scraper runs with keywords suggesting 'Algeria'. Adjust --since or confirm the rerun happened.")

    # Pull datasets from matched runs
    print(f"📦 Found {len(matched_runs)} Algeria-ish runs. Fetching datasets…")
    all_items: List[Dict[str, Any]] = []
    for r in matched_runs:
        ds_id = r.get("defaultDatasetId")
        if not ds_id:
            continue
        try:
            items = await list_items_from_dataset(client, ds_id)
            all_items.extend(items)
        except Exception as e:
            print(f"⚠️  Could not list items for dataset {ds_id}: {e}")

    if not all_items:
        raise RuntimeError("No dataset items retrieved from matched runs. Nothing to add to Demographics.")

    # Build DataFrame for Demographics (treat all fetched here as the demographics-only rerun)
    df_demo = pd.json_normalize(all_items, sep=".")
    # OPTIONAL: drop dupes by video id if present
    vidcol = None
    for c in ("videoId", "id", "url"):
        if c in df_demo.columns:
            vidcol = c
            break
    if vidcol:
        df_demo = df_demo.drop_duplicates(subset=[vidcol])

    # Load existing sheets, keep Discovery/Patterns as-is
    sheets = load_existing_sheets()
    sheets["Demographics"] = df_demo

    # Write new Excel
    write_excel(sheets, NEW_XLSX)
    print(f"✅ Rebuilt Excel written: {NEW_XLSX}")

    await client.http_client.close()

if __name__ == "__main__":
    asyncio.run(main())
