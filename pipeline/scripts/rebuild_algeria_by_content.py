# -*- coding: utf-8 -*-
"""
Rebuild ALGERIA Excel by scanning SUCCEEDED Apify datasets and classifying by content (no re-scrape).
- Detect Algeria via lexicon on sample items (title/description/tags/channel).
- If a dataset looks Algerian, pull its items and append.
- Write Excel with "All (Algeria)" + heuristic Discovery/Patterns/Demographics sheets.

Usage:
  python scripts/rebuild_algeria_by_content.py --scan 400 --sample 250 --pull 20000
"""

import os, re, asyncio, argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter

import pandas as pd
from dotenv import load_dotenv
from apify_client import ApifyClientAsync

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = REPO_ROOT / "outputs" / "exports" / "ALGERIA"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_XLSX = EXPORT_DIR / "ALGERIA_youtube_scrape.xlsx"

# --- Algeria lexicon (cities + country, EN/FR/AR variants) ---
ALGERIA_TOKENS = [
    r"\balgeria\b", r"\balgérie\b", r"\balg\b", r"\balger\b", r"\balgiers\b",
    r"\boran\b", r"\bannaba\b", r"\bconstantine\b", r"\btizi[-\s]?ouzou\b",
    r"\bblida\b", r"\bsetif\b", r"\bbatna\b", r"\bm'sila\b", r"\bmsila\b",
    r"\bbejaia\b", r"\bbejaïa\b", r"\bskikda\b", r"\btlemcen\b", r"\bghardaia\b",
    r"الجزائر", r"الجزائر العاصمة", r"وهران", r"عنابة", r"قسنطينة", r"تيزي وزو",
    r"البليدة", r"سكيكدة", r"تيارت", r"سطيف", r"باتنة", r"بجاية", r"غرداية",
    r"قسنطينة اليوم", r"القبائل", r"قبائلي", r"kabyle", r"kabylie"
]
ALGERIA_RE = re.compile("|".join(ALGERIA_TOKENS), re.IGNORECASE)

# Simple heuristics to split sheets (best-effort)
PATTERNS_HINTS = re.compile(
    r"\b(routine|daily|day in the life|jour de|vlog|schedule|morning|evening|study|work|shift|train|trajet|commute)\b",
    re.IGNORECASE)
DEMOG_HINTS = re.compile(
    r"\b(age|ages|female|women|girls|male|men|boys|youth|teen|adults?|seniors?|elderly|gender|demograph)\b",
    re.IGNORECASE)

def text_blob(item: Dict[str, Any]) -> str:
    parts = [
        item.get("title", ""),
        item.get("description", ""),
        " ".join(item.get("tags", []) or []),
        item.get("channelTitle", ""),
    ]
    return " ".join(p for p in parts if isinstance(p, str))

def looks_algerian(sample: List[Dict[str, Any]], min_hits: int = 6, ratio: float = 0.25) -> bool:
    hits = 0
    for it in sample:
        if ALGERIA_RE.search(text_blob(it)):
            hits += 1
    return hits >= min_hits and (hits / max(1, len(sample))) >= ratio

def infer_qtype(items: List[Dict[str, Any]]) -> str:
    # best-effort: majority vote on hints in titles/descriptions/tags
    c = Counter()
    for it in items[:500]:  # cap for speed
        blob = text_blob(it)
        if DEMOG_HINTS.search(blob):
            c["demographics"] += 1
        if PATTERNS_HINTS.search(blob):
            c["patterns"] += 1
    if not c:
        return "discovery"
    return c.most_common(1)[0][0]

async def list_recent_runs(client: ApifyClientAsync, scan: int) -> List[Dict[str, Any]]:
    page = await client.runs().list(limit=scan, offset=0, desc=True)
    return page.items or []

async def fetch_dataset_items(client: ApifyClientAsync, dataset_id: str, limit: int, sample_only: bool) -> List[Dict[str, Any]]:
    ds = client.dataset(dataset_id)
    out, offset = [], 0
    page_size = 1000
    while True:
        page = await ds.list_items(limit=page_size, offset=offset)
        items = page.items or []
        out.extend(items)
        if sample_only and len(out) >= limit:
            break
        if offset + page_size >= page.total:
            break
        offset += page_size
        if not sample_only and len(out) >= limit:
            break
    return out[:limit] if sample_only else out

def clean_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    def scrub(v):
        if not isinstance(v, str): return v
        # strip Excel-illegal control chars
        return re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", " ", v)
    return df.applymap(scrub)

def normalize_df(rows: List[Dict[str, Any]], qtype: str) -> pd.DataFrame:
    df = pd.json_normalize(rows, sep=".")
    # helpful columns up front
    for col, val in [("country", "ALGERIA"), ("query_type", qtype)]:
        if col not in df.columns:
            df.insert(0, col, val)
    # construct url if missing
    if "url" not in df.columns:
        if "id" in df.columns:
            df.insert(2, "url", "https://www.youtube.com/watch?v=" + df["id"].astype(str))
        elif "videoId" in df.columns:
            df.insert(2, "url", "https://www.youtube.com/watch?v=" + df["videoId"].astype(str))
    return clean_for_excel(df)

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=int, default=400, help="How many recent runs to scan")
    ap.add_argument("--sample", type=int, default=200, help="Sample size per dataset to test country")
    ap.add_argument("--pull", type=int, default=20000, help="Max rows to pull per matched dataset")
    args = ap.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("APIFY_TOKEN")
    if not token:
        raise RuntimeError("APIFY_TOKEN missing in .env")

    client = ApifyClientAsync(token=token)

    runs = await list_recent_runs(client, args.scan)
    # take only SUCCEEDED with a dataset
    cand = [(r["id"], r["defaultDatasetId"]) for r in runs if r.get("status") == "SUCCEEDED" and r.get("defaultDatasetId")]
    if not cand:
        raise RuntimeError("No SUCCEEDED runs with datasets found. Increase --scan.")

    print(f"🔎 Considering {len(cand)} SUCCEEDED datasets…")

    algerian_dsids: List[Tuple[str, str]] = []  # (run_id, dataset_id)
    for rid, dsid in cand:
        sample = await fetch_dataset_items(client, dsid, limit=args.sample, sample_only=True)
        if not sample:
            continue
        if looks_algerian(sample):
            algerian_dsids.append((rid, dsid))

    if not algerian_dsids:
        raise RuntimeError("No datasets looked like ALGERIA by content. Increase --scan or relax detection thresholds.")

    print(f"✅ Matched {len(algerian_dsids)} Algeria-like datasets. Pulling rows…")

    # Pull rows and split by heuristic qtype
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)  # qtype -> rows
    all_rows: List[Dict[str, Any]] = []

    for rid, dsid in algerian_dsids:
        rows = await fetch_dataset_items(client, dsid, limit=args.pull, sample_only=False)
        if not rows:
            continue
        qtype = infer_qtype(rows)
        buckets[qtype].extend(rows)
        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("Matched datasets had no rows (unexpected).")

    # Build dataframes
    df_all = normalize_df(all_rows, qtype="mixed")
    dfs = {"All (Algeria)": df_all}
    for key in ("discovery", "patterns", "demographics"):
        if buckets.get(key):
            dfs[key.capitalize()] = normalize_df(buckets[key], qtype=key)

    # Write Excel
    with pd.ExcelWriter(EXPORT_XLSX, engine="openpyxl") as w:
        for sheet_name, df in dfs.items():
            df.to_excel(w, sheet_name=sheet_name, index=False)

    print(f"📄 Wrote: {EXPORT_XLSX}")

if __name__ == "__main__":
    asyncio.run(main())
