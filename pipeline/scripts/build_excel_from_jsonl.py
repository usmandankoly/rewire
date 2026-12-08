# scripts/build_excel_from_jsonl.py
# -*- coding: utf-8 -*-
import json
import re
from pathlib import Path
from typing import Optional, Dict
import pandas as pd

ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0B-\x0C\x0E-\x1F]")

def clean_cell(x):
    if x is None:
        return x
    if isinstance(x, (list, dict)):
        try:
            x = json.dumps(x, ensure_ascii=False)
        except Exception:
            x = str(x)
    s = str(x)
    s = ILLEGAL_XLSX_RE.sub(" ", s)
    return s[:32767]  # Excel cell limit

def load_jsonl(fp: Path) -> pd.DataFrame:
    rows = []
    with fp.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    return df.applymap(clean_cell) if not df.empty else df

def load_json_array(fp: Path) -> pd.DataFrame:
    with fp.open(encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):   # guard: sometimes arrays wrapped
        # Try common keys
        for k in ("items", "data", "rows"):
            if isinstance(data.get(k), list):
                data = data[k]
                break
    if not isinstance(data, list):
        data = []
    df = pd.DataFrame(data)
    return df.applymap(clean_cell) if not df.empty else df

def find_input(country_upper: str, kind: str) -> Optional[Path]:
    """
    kind in {"Discovery","Patterns","Demographics"}.
    Search nested + flat export layouts and accept .jsonl or .json.
    """
    exports_root = Path("outputs/exports")
    candidates = [
        exports_root / country_upper / f"{country_upper}_{kind}.jsonl",
        exports_root / country_upper / f"{country_upper}_{kind}.json",
        exports_root / f"{country_upper}_{kind}.jsonl",
        exports_root / f"{country_upper}_{kind}.json",
    ]
    for fp in candidates:
        if fp.exists():
            return fp
    return None

def load_any(country_upper: str, kind: str) -> Optional[pd.DataFrame]:
    fp = find_input(country_upper, kind)
    if not fp:
        print(f"⚠️  Missing {kind} for {country_upper} (no JSONL/JSON found).")
        return None
    try:
        if fp.suffix.lower() == ".jsonl":
            df = load_jsonl(fp)
        else:
            df = load_json_array(fp)
        if df is None or df.empty:
            print(f"⚠️  {kind} file is empty: {fp}")
            return None
        print(f"✓ Loaded {kind} from: {fp}")
        return df
    except Exception as e:
        print(f"⚠️  Failed to load {fp}: {e}")
        return None

def build_excel_for_country(country_upper: str):
    out_dir = Path("outputs/exports") / country_upper
    out_dir.mkdir(parents=True, exist_ok=True)
    out_xlsx = out_dir / f"{country_upper}_youtube_scrape.xlsx"

    dfs: Dict[str, pd.DataFrame] = {}
    for kind in ("Discovery", "Patterns", "Demographics"):
        df = load_any(country_upper, kind)
        if df is not None and not df.empty:
            dfs[kind] = df

    if not dfs:
        # If nothing found, hint at what *does* exist for debugging.
        possible = list((Path("outputs/exports")).rglob(f"{country_upper}_*.json*"))
        if possible:
            print("Found these files, but they didn’t parse into sheets:")
            for p in possible:
                print(f" - {p}")
        raise FileNotFoundError(f"No JSON/JSONL found for {country_upper}.")

    # ALL sheet (union of columns + tag)
    all_cols = []
    for df in dfs.values():
        all_cols.extend(df.columns.tolist())
    # keep order and dedupe
    all_cols = list(dict.fromkeys(all_cols))

    frames = []
    for name, df in dfs.items():
        df2 = df.reindex(columns=all_cols)
        df2.insert(0, "bucket", name)
        frames.append(df2)
    df_all = pd.concat(frames, ignore_index=True)

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        for sheet, df in dfs.items():
            df.to_excel(w, sheet_name=sheet, index=False)
        df_all.to_excel(w, sheet_name="All", index=False)

    print(f"✅ Wrote Excel: {out_xlsx}")

if __name__ == "__main__":
    # Build for ALGERIA by default (you can change or pass arg parsing later)
    build_excel_for_country("ALGERIA")
