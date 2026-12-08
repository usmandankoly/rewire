# scripts/probe_datasets_for_country.py
import os, asyncio
from pathlib import Path
from collections import defaultdict, Counter
from dotenv import load_dotenv
from apify_client import ApifyClientAsync

REPO_ROOT = Path(__file__).resolve().parents[1]

async def fetch_some_items(client, dataset_id, limit=200):
    ds = client.dataset(dataset_id)
    page = await ds.list_items(limit=limit, offset=0)
    return page.items or []

def infer_meta(items):
    # Prefer explicit metadata your flattener added
    countries = [it.get("country") for it in items if it.get("country")]
    qtypes    = [it.get("query_type") for it in items if it.get("query_type")]
    scopes    = [it.get("scope") for it in items if it.get("scope")]
    variants  = [it.get("variant") for it in items if it.get("variant")]

    c = Counter([c for c in countries if isinstance(c, str)])
    t = Counter([q for q in qtypes    if isinstance(q, str)])
    s = Counter([s for s in scopes    if isinstance(s, str)])
    v = Counter([v for v in variants  if isinstance(v, str)])

    def top(counter): 
        return counter.most_common(1)[0][0] if counter else None

    return {
        "country": top(c),
        "query_type": top(t),
        "scope": top(s),
        "variant_example": top(v),
        "samples": len(items),
    }

async def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("country_upper", help="e.g., ALGERIA")
    p.add_argument("--scan", type=int, default=80, help="How many recent runs to scan")
    p.add_argument("--pull", type=int, default=200, help="Items pulled per dataset to infer meta")
    args = p.parse_args()

    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("APIFY_TOKEN")
    if not token:
        raise RuntimeError("APIFY_TOKEN not set in .env")

    client = ApifyClientAsync(token=token)

    # List recent runs from your account (all actors)
    runs_page = await client.runs().list(limit=args.scan, offset=0, desc=True)
    runs = runs_page.items or []
    if not runs:
        print("No runs found.")
        return

    # Probe each dataset
    results = []
    for r in runs:
        dsid = r.get("defaultDatasetId")
        rid  = r.get("id")
        status = r.get("status")
        if not dsid or status != "SUCCEEDED":
            continue
        try:
            items = await fetch_some_items(client, dsid, limit=args.pull)
            meta = infer_meta(items)
            results.append((rid, dsid, status, meta))
        except Exception as e:
            print(f"⚠️  {dsid}: probe failed: {e}")

    # Partition by inferred country + type
    target = args.country_upper
    buckets = defaultdict(list)
    for rid, dsid, status, meta in results:
        if meta.get("country") == target:
            buckets[meta.get("query_type")].append((dsid, meta.get("samples"), meta.get("scope"), meta.get("variant_example")))

    if not buckets:
        print(f"⚠️  No datasets inferred for {target}. Try --scan bigger or re-check that items contain 'country' metadata.")
        return

    print(f"\nDatasets inferred for {target}:")
    for qtype in ("discovery", "patterns", "demographics"):
        rows = buckets.get(qtype, [])
        print(f"\n[{qtype.upper()}] ({len(rows)} dataset(s))")
        for dsid, n, scope, variant in rows:
            print(f"  - {dsid}  (samples={n}, scope={scope}, variant≈{variant})")

if __name__ == "__main__":
    asyncio.run(main())
