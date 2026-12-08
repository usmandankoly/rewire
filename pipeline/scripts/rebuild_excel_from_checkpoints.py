# scripts/rebuild_excel_from_checkpoints.py
import os, json, asyncio
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClientAsync

COUNTRY_UPPER = "AFGHANISTAN"
OUTPUT_DIR = Path("outputs/exports")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXCEL_PATH = OUTPUT_DIR / f"{COUNTRY_UPPER}_youtube_scrape.xlsx"

CHECKPOINTS_DIR = Path("outputs/checkpoints")
CHECKPOINT_FILE = CHECKPOINTS_DIR / f"{COUNTRY_UPPER}.progress.json"

load_dotenv(dotenv_path=Path(".env"))
TOKEN = os.getenv("APIFY_TOKEN")
if not TOKEN:
    raise RuntimeError("APIFY_TOKEN not set")

def _norm(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.json_normalize(rows, sep=".") if rows else pd.DataFrame()

async def fetch_dataset_items(client: ApifyClientAsync, dataset_id: str, page_size: int = 1000) -> List[Dict[str, Any]]:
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

def flatten_items(items: List[Dict[str, Any]], meta: Dict[str, Any], passed_queries: List[str]) -> List[Dict[str, Any]]:
    flat = []
    for it in items:
        row = {
            "scope": meta.get("scope"),
            "country": meta.get("country"),
            "variant": meta.get("variant") or None,
            "query_type": meta.get("query_type"),
            "query_batch_id": meta.get("query_batch_id"),
            "source_file": meta.get("source_file"),
            "queries_in_batch": ", ".join(passed_queries[:5]) + (" ..." if len(passed_queries) > 5 else ""),
        }
        # best-effort url
        vid = it.get("id") or it.get("videoId")
        if "url" not in it and vid:
            row["url"] = f"https://www.youtube.com/watch?v={vid}"
        row.update(it)
        flat.append(row)
    return flat

async def main():
    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_FILE}")

    data = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
    batches: List[Dict[str, Any]] = data.get("batches", [])

    client = ApifyClientAsync(token=TOKEN, timeout_secs=360)

    rows_discovery, rows_patterns, rows_demographics = [], [], []
    runlog_rows = []

    for b in batches:
        status = b.get("status")
        qtype = b.get("query_type")
        if status != "SUCCEEDED":
            # keep in log for visibility
            runlog_rows.append({k: b.get(k) for k in ("status","error","query_type","query_batch_id","dataset_id")})
            continue

        dataset_id = b.get("dataset_id")
        if not dataset_id:
            runlog_rows.append({"status": "FAILED", "error": "missing dataset_id", "query_type": qtype, "query_batch_id": b.get("query_batch_id")})
            continue

        # refetch items
        items = await fetch_dataset_items(client, dataset_id)
        # reconstruct passed queries (stored in checkpoint)
        passed_queries = b.get("queries", [])
        flat = flatten_items(items, meta=b, passed_queries=passed_queries)

        if qtype == "discovery":
            rows_discovery.extend(flat)
        elif qtype == "patterns":
            rows_patterns.extend(flat)
        elif qtype == "demographics":
            rows_demographics.extend(flat)

        runlog_rows.append({
            "status": "REFETCHED",
            "query_type": qtype,
            "query_batch_id": b.get("query_batch_id"),
            "dataset_id": dataset_id,
            "items_in_dataset": len(items),
            "items_after_flatten": len(flat),
        })

    df_discovery = _norm(rows_discovery)
    df_patterns = _norm(rows_patterns)
    df_demographics = _norm(rows_demographics)
    df_runs = pd.DataFrame(runlog_rows)

    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as w:
        def write(df: pd.DataFrame, name: str):
            if df.empty:
                meta_cols = ["scope","country","variant","query_type","query_batch_id","source_file","queries_in_batch","url"]
                pd.DataFrame(columns=meta_cols).to_excel(w, sheet_name=name, index=False)
            else:
                meta = [c for c in ["scope","country","variant","query_type","query_batch_id","source_file","queries_in_batch","url"] if c in df.columns]
                others = [c for c in df.columns if c not in meta]
                df.loc[:, meta + others].to_excel(w, sheet_name=name, index=False)

        write(df_discovery, "Discovery")
        write(df_patterns, "Patterns")
        write(df_demographics, "Demographics")
        if not df_runs.empty:
            df_runs.to_excel(w, sheet_name="RunLog", index=False)

    # also write CSVs for quick inspection
    df_discovery.to_csv(OUTPUT_DIR / f"{COUNTRY_UPPER}_discovery.csv", index=False, encoding="utf-8")
    df_patterns.to_csv(OUTPUT_DIR / f"{COUNTRY_UPPER}_patterns.csv", index=False, encoding="utf-8")
    df_demographics.to_csv(OUTPUT_DIR / f"{COUNTRY_UPPER}_demographics.csv", index=False, encoding="utf-8")
    df_runs.to_csv(OUTPUT_DIR / f"{COUNTRY_UPPER}_runlog_refetch.csv", index=False, encoding="utf-8")

    print("Rows -> Discovery:", len(df_discovery), "Patterns:", len(df_patterns), "Demographics:", len(df_demographics))
    print(f"Excel rebuilt at: {EXCEL_PATH}")

if __name__ == "__main__":
    asyncio.run(main())
