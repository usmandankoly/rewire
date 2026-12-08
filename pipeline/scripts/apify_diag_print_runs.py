# scripts/apify_diag_print_runs.py
import os, asyncio
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv
from apify_client import ApifyClientAsync

REPO_ROOT = Path(__file__).resolve().parents[1]

def ts(dt_str):
    try:
        return datetime.fromisoformat(dt_str.replace("Z","+00:00")).astimezone(timezone.utc)
    except Exception:
        return dt_str

async def main():
    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("APIFY_TOKEN")
    if not token:
        raise RuntimeError(f"APIFY_TOKEN not set in {REPO_ROOT / '.env'}")

    client = ApifyClientAsync(token=token)

    me = await client.user().get()
    print(f"✅ Authenticated as: {me.get('username')} ({me.get('id')})")

    coll = client.runs()
    page = await coll.list(limit=50, offset=0, desc=True)
    items = page.items or []
    if not items:
        print("⚠️  No runs visible for this account.")
        return

    print(f"📦 Found {len(items)} recent runs:")
    for r in items:
        rid = r.get('id')
        ds = r.get('defaultDatasetId')
        status = r.get('status')
        started = ts(r.get('startedAt') or r.get('createdAt') or "")
        # fetch full run to peek at input
        run = await client.run(rid).get()
        inp = (run or {}).get('input') or {}
        kws = inp.get('keywords') or []
        sample = ", ".join(kws[:2]) if isinstance(kws, list) else str(kws)[:120]
        print(f"- {rid} | status={status} | dataset={ds} | started={started} | keywords=[{sample}]")

if __name__ == "__main__":
    asyncio.run(main())
