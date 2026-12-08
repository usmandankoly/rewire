#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
corpus_audit.py  -  READ-ONLY audit of the full Life-in-a-Day corpus.

Counts what actually exists on disk, so the paper can state counted numbers:
  * per country: rows and unique video ids in _ALL, _screened, _INCLUDE files
  * decision mix, error / parse-failure defaults, transcript_available share,
    any model column, in the screened (or INCLUDE) files
  * which files are missing per country
  * cross-country duplicate video ids
  * ASR manifest status (ok / none / failed) and pipeline version per country

It never writes into country folders or transcripts/. Outputs go to --out
(default: audit/), a new folder:
  audit_countries.csv  audit_duplicates.csv  audit_asr.csv  audit_summary.txt

Usage (project folder, .venv):
  python3 corpus_audit.py --root .
  python3 corpus_audit.py --root . --transcripts transcripts --out audit
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

KINDS = ("ALL", "screened", "INCLUDE")
PAT = re.compile(r"^(?P<country>.+?)_(?P<kind>ALL|screened|INCLUDE)\.(xlsx|csv|parquet)$", re.I)
ERR_PAT = re.compile(r"error|exception|parse|truncat|json|timeout|failed", re.I)
YT_ID = re.compile(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})")


def read_any(p):
    s = p.suffix.lower()
    if s == ".parquet":
        return pd.read_parquet(p)
    if s == ".csv":
        return pd.read_csv(p, dtype=str, low_memory=False)
    return pd.read_excel(p, dtype=str)  # first sheet


def find_col(df, *cands, contains=None):
    low = {c.lower().strip(): c for c in df.columns}
    for c in cands:
        if c in low:
            return low[c]
    if contains:
        for k, c in low.items():
            if contains in k:
                return c
    return None


def video_ids(df):
    c = find_col(df, "video_id", "videoid", "id")
    if c is not None:
        ids = df[c].astype(str).str.strip()
    else:
        u = find_col(df, "url", "video_url", "link", contains="url")
        if u is None:
            return None
        ids = df[u].astype(str).str.extract(YT_ID)[0]
    ids = ids[ids.notna() & ~ids.isin(["", "nan", "None"])]
    return ids


def norm_country(s):
    return re.sub(r"[\s_]+", " ", s).strip().lower()


def scan(root, skip):
    files = defaultdict(dict)  # country -> kind -> path
    for p in root.rglob("*"):
        if not p.is_file() or any(part in skip for part in p.parts):
            continue
        if p.name.startswith(("~$", ".")):
            continue
        m = PAT.match(p.name)
        if not m:
            continue
        k = {"all": "ALL", "screened": "screened", "include": "INCLUDE"}[m["kind"].lower()]
        c = norm_country(m["country"])
        prev = files[c].get(k)
        if prev is None or p.stat().st_mtime > prev.stat().st_mtime:  # newest wins
            files[c][k] = p
    return files


def decision_stats(df):
    out = {}
    d = find_col(df, "decision", "screening_decision", contains="decision")
    if d is not None:
        v = df[d].astype(str).str.strip().str.upper()
        out["n_include"] = int(v.str.startswith("INCL").sum())
        out["n_exclude"] = int(v.str.startswith("EXCL").sum())
        out["n_other_decision"] = int(len(v) - out["n_include"] - out["n_exclude"])
    r = find_col(df, "reason", "reasoning", "rationale", "explanation", contains="reason")
    if r is not None:
        out["n_error_reason"] = int(df[r].astype(str).str.contains(ERR_PAT).sum())
    t = find_col(df, "transcript_available", contains="transcript_avail")
    if t is not None:
        tv = df[t].astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])
        out["transcript_available_pct"] = round(100 * tv.mean(), 1) if len(tv) else None
    mcol = find_col(df, "model", "llm_model", "screening_model", contains="model")
    if mcol is not None:
        vc = df[mcol].astype(str).value_counts()
        out["models"] = "; ".join(f"{k}:{v}" for k, v in vc.head(4).items())
    return out


def asr_stats(tdir):
    rows = []
    if not tdir.exists():
        return pd.DataFrame()
    for man in sorted(tdir.glob("*/_asr_manifest.csv")):
        c = norm_country(man.parent.name)
        try:
            m = pd.read_csv(man, dtype=str)
        except Exception as e:  # noqa: BLE001
            rows.append({"country": c, "manifest_error": str(e)[:80]})
            continue
        st = find_col(m, "status")
        r = {"country": c, "manifest_rows": len(m)}
        if st is not None:
            vc = m[st].astype(str).str.lower().value_counts()
            for k in ("ok", "none", "failed"):
                r[f"asr_{k}"] = int(vc.get(k, 0))
        r["json_files"] = sum(1 for p in man.parent.glob("*.json"))
        pv = find_col(m, "pipeline")
        if pv is not None:
            r["pipelines"] = "; ".join(f"{k}:{v}" for k, v in m[pv].astype(str).value_counts().items())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--transcripts", default="transcripts")
    ap.add_argument("--out", default="audit")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    out = Path(a.out)
    if not out.is_absolute():
        out = root / out
    skip = {"transcripts", "audit", ".venv", ".venv_spark", "validation", "__pycache__", out.name}

    files = scan(root, skip)
    if not files:
        sys.exit(f"no *_ALL / *_screened / *_INCLUDE files found under {root}")
    print(f"countries with at least one file: {len(files)}")

    rows, id_owner = [], defaultdict(set)
    for i, c in enumerate(sorted(files), 1):
        r = {"country": c}
        for k in KINDS:
            p = files[c].get(k)
            if p is None:
                continue
            try:
                df = read_any(p)
            except Exception as e:  # noqa: BLE001
                r[f"{k}_read_error"] = str(e)[:80]
                continue
            ids = video_ids(df)
            r[f"{k}_rows"] = len(df)
            r[f"{k}_unique_ids"] = int(ids.nunique()) if ids is not None else None
            if k == "ALL" and ids is not None:
                for v in ids.unique():
                    id_owner[v].add(c)
            if k == "screened" or (k == "INCLUDE" and "screened" not in files[c]):
                for kk, vv in decision_stats(df).items():
                    r[f"{k}_{kk}"] = vv
        r["missing_files"] = ",".join(k for k in KINDS if k not in files[c])
        rows.append(r)
        print(f"  [{i}/{len(files)}] {c}", end="\r", flush=True)
    print()

    t = pd.DataFrame(rows)
    asr = asr_stats(root / a.transcripts)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "audit_countries.csv", index=False)
    if len(asr):
        asr.to_csv(out / "audit_asr.csv", index=False)

    dup = {v: s for v, s in id_owner.items() if len(s) > 1}
    pd.DataFrame([{"video_id": v, "n_countries": len(s), "countries": ";".join(sorted(s))}
                  for v, s in dup.items()]).to_csv(out / "audit_duplicates.csv", index=False)

    def tot(col):
        return int(pd.to_numeric(t[col], errors="coerce").fillna(0).sum()) if col in t else 0

    lines = [
        f"root: {root}",
        f"countries with any file: {len(t)}",
        *[f"countries with {k} file: {int(t.get(f'{k}_rows', pd.Series(dtype=float)).notna().sum())}" for k in KINDS],
        f"countries missing a screened file: {int(t['missing_files'].str.contains('screened').sum())}",
        "",
        f"_ALL rows total: {tot('ALL_rows')}   (sum of per-country unique ids: {tot('ALL_unique_ids')})",
        f"unique video ids across all _ALL files: {len(id_owner)}",
        f"ids found under more than one country: {len(dup)}",
        f"_screened rows total: {tot('screened_rows')}",
        f"_INCLUDE rows total: {tot('INCLUDE_rows')}",
        f"screened decisions: INCLUDE {tot('screened_n_include')}, EXCLUDE {tot('screened_n_exclude')}, "
        f"other {tot('screened_n_other_decision')}, reason text marks error/parse {tot('screened_n_error_reason')}",
    ]
    if len(asr):
        lines += ["", f"ASR manifests: {len(asr)} countries",
                  *[f"  asr_{k}: {int(asr[f'asr_{k}'].fillna(0).sum())}"
                    for k in ("ok", "none", "failed") if f"asr_{k}" in asr]]
    miss = t[t["missing_files"] != ""][["country", "missing_files"]]
    if len(miss):
        lines += ["", "countries with missing files:"] + [f"  {r.country}: {r.missing_files}" for r in miss.itertuples()]
    txt = "\n".join(lines)
    (out / "audit_summary.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print(f"\nwrote {out}/audit_countries.csv, audit_duplicates.csv"
          f"{', audit_asr.csv' if len(asr) else ''}, audit_summary.txt")
    print("Also run while vLLM is up:  curl -s localhost:8000/v1/models")


if __name__ == "__main__":
    main()
