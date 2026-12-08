# scripts/_preflight.py
from pathlib import Path
import json, sys

def qlen(p: Path) -> int:
    try:
        return len(json.loads(p.read_text(encoding="utf-8")).get("searchQueries", []))
    except Exception:
        return 0

def ensure_nonempty(root="outputs/apify_inputs"):
    roots = Path(root)
    bad = []
    for f in roots.rglob("0[1-3]_*.json"):
        if qlen(f) == 0:
            bad.append(str(f))
    if bad:
        print("ERROR: zero-query JSONs detected:\n" + "\n".join(f" - {b}" for b in bad))
        sys.exit(2)

if __name__ == "__main__":
    ensure_nonempty()
