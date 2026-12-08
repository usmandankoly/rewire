#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
probe_positives.py  -  settle REWIRE positives recorded as 'none' WITHOUT a reason.

The earlier runner wrote status 'none' with no reason column, so a silent video and a
deleted/private one look the same. Negatives were judged with the rule
"not retrievable (removed, private, age-restricted, expired live) = unavailable".
This applies the same rule to those positives by asking YouTube for metadata only
(no download), with the same cookies and pacing as the ASR runs.

Writes
  rewire_sample/positives_none_probe.csv              one row per probed video
  rewire_sample/transcripts_pos/_probe/_asr_manifest.csv
        status 'unavailable' for videos YouTube no longer serves; `finalise` reads it
        (transcripts_pos is read after transcripts, so these rows take precedence).
Transient errors (network, 429) are left as they are and reported; re-run to retry them.

Usage (Spark, project folder):
  python3 probe_positives.py --cookies cookies.txt
  python3 rewire_draw.py finalise --m 500 --asr-target 500 --cap 1000000
"""
import argparse
import glob
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PERMANENT = ("video unavailable", "private video", "has been removed", "age-restricted",
             "sign in to confirm your age", "not available", "account associated with this video has been terminated",
             "copyright", "members-only", "this video is no longer available")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="rewire_sample/final_sample.csv")
    ap.add_argument("--manifests", default="transcripts,rewire_sample/transcripts_pos")
    ap.add_argument("--cookies", default="cookies.txt")
    ap.add_argument("--sleep", type=float, default=4.0, help="mean seconds between requests")
    ap.add_argument("--out", default="rewire_sample/positives_none_probe.csv")
    ap.add_argument("--manifest-out", default="rewire_sample/transcripts_pos/_probe/_asr_manifest.csv")
    a = ap.parse_args()

    fs = [f for r in a.manifests.split(",") for f in glob.glob(f"{r}/*/_asr_manifest.csv")]
    d = pd.concat([pd.read_csv(f, dtype=str) for f in fs]).drop_duplicates("video_id", keep="last")
    if "reason" not in d:
        d["reason"] = pd.NA
    s = pd.read_csv(a.sample, dtype={"video_id": str})
    p = s[s.arm == "positive"].merge(d[["video_id", "status", "reason"]], on="video_id", how="left")
    todo = p[(p.asr_status == "none") & (p.status == "none") & p.reason.isna()]
    done = set()
    if Path(a.out).exists():
        prev = pd.read_csv(a.out, dtype=str)
        done = set(prev.loc[prev.result != "probe_error", "video_id"])
    todo = todo[~todo.video_id.isin(done)]
    print(f"positives 'none' without a reason to probe: {len(todo)} (already settled: {len(done)})")

    rows = []
    for i, r in enumerate(todo.itertuples(index=False), 1):
        url = f"https://www.youtube.com/watch?v={r.video_id}"
        cmd = ["yt-dlp", "--skip-download", "--ignore-no-formats-error", "--no-warnings", "--force-ipv4",
               "--cookies", a.cookies, "--print", "%(availability)s|%(duration)s", url]
        try:
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            out, err = pr.stdout.strip(), pr.stderr.strip()
        except subprocess.TimeoutExpired:
            out, err = "", "timeout"
        if out and pr.returncode == 0:
            res, msg = "reachable", out
        elif any(k in err.lower() for k in PERMANENT):
            res, msg = "unavailable", err.splitlines()[-1][:200]
        else:
            res, msg = "probe_error", (err.splitlines()[-1] if err else "no output")[:200]
        rows.append({"video_id": r.video_id, "stratum": r.stratum, "tier": r.tier, "result": res, "detail": msg})
        if i % 25 == 0 or i == len(todo):
            c = pd.Series([x["result"] for x in rows]).value_counts().to_dict()
            print(f"{i}/{len(todo)}  {c}", flush=True)
        time.sleep(random.uniform(0.5 * a.sleep, 1.5 * a.sleep))

    new = pd.DataFrame(rows, columns=["video_id", "stratum", "tier", "result", "detail"])
    if Path(a.out).exists():
        prev = pd.read_csv(a.out, dtype=str)
        new = pd.concat([prev[~prev.video_id.isin(new.video_id)], new])
    new.to_csv(a.out, index=False)

    un = new[new.result == "unavailable"]
    mo = Path(a.manifest_out)
    mo.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    pd.DataFrame({"video_id": un.video_id, "status": "unavailable", "reason": "probe:" + un.detail.str[:80],
                  "ts": now}).to_csv(mo, index=False)

    print("\nRESULT (all probed):", new.result.value_counts().to_dict())
    print("unavailable by reason:")
    print(un.detail.str.extract(r"(age|private|removed|terminated|unavailable|copyright|members|not available)",
                                expand=False).fillna("other").value_counts().to_string())
    print("unavailable by stratum:", un.groupby(["tier", "stratum"]).size().to_dict())
    if (new.result == "probe_error").any():
        print(f"\n{int((new.result == 'probe_error').sum())} probe errors (transient) - re-run the same command to retry them.")
    print(f"\nwrote {a.out} and {mo}")


if __name__ == "__main__":
    main()
