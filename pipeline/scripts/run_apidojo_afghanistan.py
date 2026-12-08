# scripts/run_apidojo_afghanistan.py
import os
import json
import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import pandas as pd
from apify_client import ApifyClientAsync


# ──────────────────────────────────────────────────────────────────────────────
# ENV / TOKEN
# ──────────────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = REPO_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH)

APIFY_TOKEN = os.getenv("APIFY_TOKEN")
if not APIFY_TOKEN:
    raise RuntimeError(f"APIFY_TOKEN not set. Looked for .env at: {ENV_PATH}")


# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
COUNTRY_LOWER = "afghanistan"
COUNTRY_UPPER = "AFGHANISTAN"

# We’re using the Store actor you actually ran in logs:
ACTOR_ID = "1p1aa7gcSydPkAE0d"

# Concurrency / batching
CONCURRENCY = 8
QUERY_CHUNK_SIZE = 35  # keep batches small so runs finish reliably

# Aggressive maxResults overrides (tweak as you see fit)
MAXRESULTS_OVERRIDE = {
    "discovery": 2,
    "patterns": 15,
    "demographics": 15,
}

# Output
EXPORT_DIR = Path("outputs/exports")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
EXCEL_PATH = EXPORT_DIR / f"{COUNTRY_UPPER}_youtube_scrape.xlsx"


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def safe_load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def normalize_query_type(filename: str) -> str:
    name = filename.lower()
    if "discovery" in name:
        return "discovery"
    if "pattern" in name:
        return "patterns"
    if "demographic" in name:
        return "demographics"
    raise ValueError(f"Unknown query file: {filename}")

def dedupe_queries(raw_qs: List[Any]) -> List[str]:
    qs: List[str] = []
    seen = set()
    for q in raw_qs or []:
        if not isinstance(q, str):
            continue
        s = q.strip()
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        qs.append(s)
    return qs

def build_actor_input(cfg: Dict[str, Any], qtype: str, queries: List[str]) -> Dict[str, Any]:
    """Map our config → apify/youtube-scraper input."""
    return {
        # the critical field the actor requires:
        "keywords": queries,                     # <— IMPORTANT
        # collection breadth:
        "maxResults": MAXRESULTS_OVERRIDE[qtype],
        # sensible defaults (safe & simple):
        "searchType": "video",
        "includeShorts": False,
        "limitToChannels": [],                   # optional
        "proxyConfiguration": {"useApifyProxy": True},
    }

def chunk(lst: List[Any], n: int) -> List[List[Any]]:
    return [lst[i:i+n] for i in range(0, len(lst), n)]

def discover_country_configs() -> List[Tuple[Path, str, str, str]]:
    """
    Returns (path, scope, country, variant) for country-level files.
    scope == "country"
    """
    base = Path("outputs") / "apify_inputs" / "countries" / COUNTRY_LOWER
    if not base.exists():
        return []
    results: List[Tuple[Path, str, str, str]] = []
    for fname in ("01_discovery.json", "02_patterns.json", "03_demographics.json"):
        p = base / fname
        if p.exists():
            results.append((p, "country", COUNTRY_UPPER, ""))
    return results

def discover_variant_configs() -> List[Tuple[Path, str, str, str]]:
    """
    Returns (path, scope, country, variant) for variant-level files.
    scope == "variant"
    """
    base = Path("outputs") / "apify_inputs" / COUNTRY_UPPER
    if not base.exists():
        return []
    results: List[Tuple[Path, str, str, str]] = []
    for variant_dir in sorted([p for p in base.iterdir() if p.is_dir()]):
        for fname in ("01_discovery.json", "02_patterns.json", "03_demographics.json"):
            p = variant_dir / fname
            if p.exists():
                results.append((p, "variant", COUNTRY_UPPER, variant_dir.name))
    return results

def flatten_items(items: List[Dict[str, Any]],
                  scope: str,
                  country: str,
                  variant: str,
                  qtype: str,
                  query_batch_id: int,
                  source_file: str,
                  passed_queries: List[str]) -> List[Dict[str, Any]]:
    """Attach consistent metadata to each scraped item."""
    out: List[Dict[str, Any]] = []
    batch_preview = ", ".join(passed_queries[:5]) + (" ..." if len(passed_queries) > 5 else "")
    for it in items:
        row = {
            "scope": scope,
            "country": country,
            "variant": variant or None,
            "query_type": qtype,
            "query_batch_id": query_batch_id,
            "source_file": source_file.replace("\\", "/"),
            "queries_in_batch": batch_preview,
        }
        # Ensure url visible even if actor returns only id
        if "url" not in it:
            vid = it.get("id") or it.get("videoId")
            if isinstance(vid, str) and vid:
                row["url"] = f"https://www.youtube.com/watch?v={vid}"
        row.update(it)
        out.append(row)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# APIFY
# ──────────────────────────────────────────────────────────────────────────────
async def run_one_batch(client: ApifyClientAsync,
                        actor_id: str,
                        run_input: Dict[str, Any],
                        meta: Dict[str, Any],
                        timeout_secs: int = 2400) -> Dict[str, Any]:
    actor = client.actor(actor_id)
    run = await actor.call(run_input=run_input, timeout_secs=timeout_secs, memory_mbytes=1024)
    if not run:
        return {"status": "FAILED", "error": "Actor returned None", **meta}
    return {
        "status": "SUCCEEDED",
        "dataset_id": run.get("defaultDatasetId"),
        "run_id": run.get("id"),
        **meta,
    }

async def fetch_dataset_items(client: ApifyClientAsync, dataset_id: str, page_size: int = 1000) -> List[Dict[str, Any]]:
    ds = client.dataset(dataset_id)
    all_items: List[Dict[str, Any]] = []
    offset = 0
    while True:
        page = await ds.list_items(limit=page_size, offset=offset)
        items = page.items or []
        all_items.extend(items)
        if offset + page.limit >= page.total:
            break
        offset += page.limit
    return all_items


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
async def main() -> None:
    client = ApifyClientAsync(
        token=APIFY_TOKEN,
        max_retries=8,
        min_delay_between_retries_millis=500,
        timeout_secs=360,
    )

    # discover files (both layouts)
    specs: List[Tuple[Path, str, str, str]] = []
    specs += discover_country_configs()
    specs += discover_variant_configs()

    if not specs:
        raise RuntimeError("No Afghanistan configs found in either layout. Check paths.")

    sem = asyncio.Semaphore(CONCURRENCY)

    async def guard(coro):
        async with sem:
            return await coro

    # Sheets
    rows_discovery: List[Dict[str, Any]] = []
    rows_patterns: List[Dict[str, Any]] = []
    rows_demographics: List[Dict[str, Any]] = []
    run_log: List[Dict[str, Any]] = []

    # Schedule all runs (chunked)
    run_tasks = []
    meta_for_runs: List[Dict[str, Any]] = []

    for (json_path, scope, country, variant) in specs:
        qtype = normalize_query_type(json_path.name)
        cfg = safe_load_json(json_path)

        # our JSON uses "searchQueries"
        all_queries = dedupe_queries(cfg.get("searchQueries", []))
        if not all_queries:
            run_log.append({
                "status": "FAILED",
                "error": f"No queries in {json_path}",
                "scope": scope, "country": country, "variant": variant, "query_type": qtype,
            })
            continue

        for batch_id, qs in enumerate(chunk(all_queries, QUERY_CHUNK_SIZE), start=1):
            run_input = build_actor_input(cfg, qtype, qs)
            meta = {
                "scope": scope,
                "country": country,
                "variant": variant,
                "query_type": qtype,
                "query_batch_id": batch_id,
                "source_file": str(json_path),
                "query_count": len(qs),
            }
            meta_for_runs.append(meta)
            run_tasks.append(guard(run_one_batch(client, ACTOR_ID, run_input, meta)))

    # execute runs
    run_results = await asyncio.gather(*run_tasks, return_exceptions=True)

    # fetch datasets
    fetch_tasks: List[asyncio.Task] = []
    resolved_meta: List[Dict[str, Any]] = []

    for res in run_results:
        if isinstance(res, Exception):
            run_log.append({"status": "FAILED", "error": str(res)})
            continue
        resolved_meta.append(res)
        run_log.append({k: res.get(k) for k in ["status", "run_id", "dataset_id", "scope", "country", "variant", "query_type", "query_batch_id", "source_file", "query_count"]})
        if res.get("status") == "SUCCEEDED" and res.get("dataset_id"):
            fetch_tasks.append(asyncio.create_task(fetch_dataset_items(client, res["dataset_id"])))
        else:
            fetch_tasks.append(asyncio.create_task(asyncio.sleep(0, result=[])))  # placeholder

    fetched = await asyncio.gather(*fetch_tasks)

    # align fetched → meta, decorate rows
    fi = 0
    for meta in resolved_meta:
        if meta.get("status") != "SUCCEEDED":
            continue
        items = fetched[fi]
        fi += 1

        # Re-read to reconstruct the exact batch queries (pretty preview)
        cfg = safe_load_json(Path(meta["source_file"]))
        all_qs = dedupe_queries(cfg.get("searchQueries", []))
        start = (meta["query_batch_id"] - 1) * QUERY_CHUNK_SIZE
        end = start + QUERY_CHUNK_SIZE
        batch_qs = all_qs[start:end]

        flat = flatten_items(
            items,
            scope=meta["scope"],
            country=meta["country"],
            variant=meta.get("variant", ""),
            qtype=meta["query_type"],
            query_batch_id=meta["query_batch_id"],
            source_file=meta["source_file"],
            passed_queries=batch_qs,
        )

        if meta["query_type"] == "discovery":
            rows_discovery.extend(flat)
        elif meta["query_type"] == "patterns":
            rows_patterns.extend(flat)
        else:
            rows_demographics.extend(flat)

    # Build DataFrames
    def df_from_rows(rows: List[Dict[str, Any]]) -> pd.DataFrame:
        return pd.json_normalize(rows, sep=".") if rows else pd.DataFrame()

    df_discovery = df_from_rows(rows_discovery)
    df_patterns = df_from_rows(rows_patterns)
    df_demographics = df_from_rows(rows_demographics)
    df_runlog = pd.DataFrame(run_log)

    # Write Excel
    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
        def write_sheet(df: pd.DataFrame, name: str):
            meta = ["scope","country","variant","query_type","query_batch_id","source_file","queries_in_batch","url"]
            if df.empty:
                pd.DataFrame(columns=meta).to_excel(writer, sheet_name=name, index=False)
                return
            cols = [c for c in meta if c in df.columns] + [c for c in df.columns if c not in meta]
            df.loc[:, cols].to_excel(writer, sheet_name=name, index=False)

        write_sheet(df_discovery, "Discovery")
        write_sheet(df_patterns, "Patterns")
        write_sheet(df_demographics, "Demographics")
        if not df_runlog.empty:
            df_runlog.to_excel(writer, sheet_name="RunLog", index=False)

    print(f"✅ Done. Excel written to: {EXCEL_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
