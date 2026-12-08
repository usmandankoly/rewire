# -*- coding: utf-8 -*-
"""
prefetch_transcripts.py — Standalone per-country transcript prefetcher
===============================================================================
Runs BEFORE screening, completely outside app.py. Goals:

  * Durable, original-language, FULL-length transcript store on disk
    (transcripts/<country>/<video_id>.json + _manifest.csv)
  * Byte-compatible cache seeding: writes cache/transcript_cache.json in the
    exact {video_id: text} format app.py loads — so screening runs with 100%
    cache hits and ZERO fetching (the Spark then runs at full LLM speed).
  * Fixes the permanent-None poisoning: transient failures (throttle/network)
    are recorded as status=failed in the manifest and RETRIED next run;
    only genuinely transcript-less videos (disabled/not found) are sealed
    as status=none — matching what the validated app would have seen.

FIDELITY: fetch_best_transcript_v2, the language-priority order, the region
inference and langdetect-on-(title + text[:500]) routing are ported VERBATIM
from app.py (same youtube-transcript-api==0.6.1 API). The evidence any video
gets at screening time is identical to a live fetch during a validated run.

UPGRADE (Apify fallback): when the free youtube-transcript-api path returns
'failed' (blocked / throttled — NOT 'none'), the fetch falls back to the
supreme_coder~youtube-transcript-scraper Apify actor (proxy-rotated). Only
'failed' triggers it, so genuine no-caption videos never cost money.

Usage:
    python prefetch_transcripts.py prepared/israel/israel_part01.xlsx --country israel
    python prefetch_transcripts.py prepared/israel/ --country israel          # whole folder
    python prefetch_transcripts.py prepared/israel/ --country israel --retry-failed
    python prefetch_transcripts.py prepared/israel/israel_part01.xlsx --country israel \
        --seed-cache runs/run_1/cache          # write app-compatible cache here

Politeness: --delay 1.5 (seconds between fetches, jittered) by default.
Resumable: already-fetched ids are skipped automatically.
"""
import os
import re
import json
import time
import random
import argparse
import logging
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled, NoTranscriptFound, VideoUnavailable,
)

try:
    from langdetect import detect_langs
except Exception:
    detect_langs = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prefetch")

# ════════════════════════════════════════════════════════════════════════════
# SECTION 1 — VERBATIM PORTS FROM app.py (do not "improve"; fidelity > style)
# ════════════════════════════════════════════════════════════════════════════
NOTES_DIR = Path("countries/notes")
CATALOG_JSON = NOTES_DIR / "_catalog.json"


@lru_cache(maxsize=1)
def load_catalog() -> dict:
    try:
        if CATALOG_JSON.exists():
            data = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "items" not in data:
                return {"count": 0, "items": []}
            if not isinstance(data.get("items"), list):
                return {"count": 0, "items": []}
            return data
    except Exception as e:
        logger.warning(f"Failed to load catalog: {e}")
    return {"count": 0, "items": []}


def _normalize_lang_code(code: str | None) -> str:
    if not code:
        return "en"
    c = str(code).strip().lower()
    alias = {"zh-cn": "zh", "zh-hans": "zh", "zh-hant": "zh",
             "iw": "he", "pt-br": "pt", "en-gb": "en"}
    return alias.get(c, c)


def _infer_language_from_region(region_slug: str) -> list[str]:
    inference_map = {
        "china": ["zh"], "hong_kong": ["zh", "en"], "taiwan": ["zh"],
        "japan": ["ja"], "korea": ["ko"], "south_korea": ["ko"], "north_korea": ["ko"],
        "spain": ["es"], "mexico": ["es"], "argentina": ["es"], "colombia": ["es"],
        "chile": ["es"], "peru": ["es"], "venezuela": ["es"],
        "brazil": ["pt"], "portugal": ["pt"],
        "france": ["fr"], "canada": ["fr", "en"], "belgium": ["fr", "nl"],
        "switzerland": ["de", "fr", "it"],
        "germany": ["de"], "austria": ["de"], "italy": ["it"], "netherlands": ["nl"],
        "russia": ["ru"], "ukraine": ["uk"], "poland": ["pl"],
        "india": ["hi", "en"], "pakistan": ["ur"], "bangladesh": ["bn"],
        "sri_lanka": ["ta", "si"],
        "saudi_arabia": ["ar"], "united_arab_emirates": ["ar"], "uae": ["ar"],
        "qatar": ["ar"], "egypt": ["ar"], "israel": ["he", "ar"], "palestine": ["ar"],
        "thailand": ["th"], "vietnam": ["vi"], "indonesia": ["id"], "malaysia": ["ms"],
        "kenya": ["sw", "en"], "nigeria": ["en"],
        "south_africa": ["en", "af", "zu", "xh"],
        "uk": ["en"], "united_kingdom": ["en"], "ireland": ["en"],
        "australia": ["en"], "new_zealand": ["en"],
        "turkey": ["tr"], "iran": ["fa"], "afghanistan": ["fa", "ps"],
    }
    return inference_map.get(region_slug, ["en"])


@lru_cache(maxsize=1)
def _build_language_index():
    cat = load_catalog()
    lang_to_regions: dict[str, set] = {}
    region_to_langs: dict[str, set] = {}

    def _add_pair(lang_code: str, region: str):
        full = _normalize_lang_code(lang_code)
        if not full or not region:
            return
        base = full.split('-')[0]
        lang_to_regions.setdefault(full, set()).add(region)
        lang_to_regions.setdefault(base, set()).add(region)
        region_to_langs.setdefault(region, set()).add(full)
        region_to_langs.setdefault(region, set()).add(base)

    for it in cat.get("items", []) or []:
        region = it.get("region")
        filename = it.get("file", "")
        if not region or not filename:
            continue
        try:
            fp = NOTES_DIR / filename
            langs = None
            if fp.exists():
                data = json.loads(fp.read_text(encoding="utf-8"))
                langs = data.get("languages") or data.get("language") or data.get("lang")
            if langs and isinstance(langs, list):
                for lc in langs:
                    _add_pair(str(lc), region)
            elif langs and isinstance(langs, str):
                for lc in re.split(r"[,\;/\s]+", langs):
                    _add_pair(lc, region)
            else:
                for lc in _infer_language_from_region(region):
                    _add_pair(lc, region)
        except Exception:
            for lc in _infer_language_from_region(region):
                _add_pair(lc, region)

    return {"lang_to_regions": lang_to_regions, "region_to_langs": region_to_langs}


def map_language_to_region(language_code: str) -> str:
    idx = _build_language_index()
    lang = _normalize_lang_code(language_code)
    regions = idx["lang_to_regions"].get(lang) or idx["lang_to_regions"].get(lang.split("-")[0])
    return sorted(regions)[0] if regions else "global"


def get_transcript_languages(region: str):
    idx = _build_language_index()
    langs = idx["region_to_langs"].get(region, set())
    bases = sorted({l.split('-')[0] for l in langs})
    if "en" not in bases:
        bases.append("en")
    bases.append("auto")
    return bases


def detect_prelim_region(row: dict) -> tuple[str, str]:
    """app.py's detect_video_language_and_region with transcript=None,
    as called in process_video() before fetching."""
    text_sources = []
    if row.get("title"):
        text_sources.append(str(row["title"]))
    if row.get("text"):
        text_sources.append(str(row["text"])[:500])
    combined = " ".join(t for t in text_sources if t).strip()
    language_code = "en"
    try:
        if combined and detect_langs:
            langs = detect_langs(combined)
            if langs:
                language_code = str(langs[0].lang).lower()
    except Exception:
        pass
    return language_code, map_language_to_region(language_code)


def extract_video_id(url):
    if not url or not isinstance(url, str):
        return None
    if not re.search(r"(youtube\.com|youtu\.be)", url, flags=re.I):
        return None
    for p in (r'(?:youtube\.com\/watch\?v=|youtu\.be\/)([^&\n?]+)',
              r'(?:youtube\.com\/shorts\/)([^&\n?]+)'):
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


def _safe_join_transcript(entries):
    try:
        return " ".join(e.get("text", "") for e in entries if isinstance(e, dict))
    except Exception:
        return None


# ════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Fetch with FAILURE-CLASS AWARENESS + APIFY FALLBACK
# ════════════════════════════════════════════════════════════════════════════
# Free youtube-transcript-api first (validated path). If it returns 'failed'
# (blocked/throttled — NOT 'none'), fall back to the Apify proxy-rotated actor.

APIFY_TOKEN = os.environ.get("APIFY_TOKEN", "")
APIFY_ACTOR = "supreme_coder~youtube-transcript-scraper"


def fetch_via_apify(video_id: str, langs: list):
    """(status, text, lang_code, is_generated) — same contract as fetch_classified.
    Call ONLY after the free path returned 'failed' (blocked/throttled),
    never after 'none' (genuinely no captions — Apify can't help, wastes money)."""
    if not APIFY_TOKEN:
        return "failed", None, "", False
    url = (f"https://api.apify.com/v2/acts/{APIFY_ACTOR}"
           f"/run-sync-get-dataset-items?token={APIFY_TOKEN}")
    priority = [l for l in langs if l != "auto"] or ["en"]
    body = {"urls": [{"url": f"https://www.youtube.com/watch?v={video_id}"}],
            "outputFormat": "json", "languages": priority}   # never translateTo
    try:
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            items = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        if e.code == 401:
            logger.error("Apify token invalid (401) — check APIFY_TOKEN")
        return "failed", None, "", False
    except Exception as e:
        logger.debug(f"{video_id}: apify transient {type(e).__name__}")
        return "failed", None, "", False

    if not items:
        return "failed", None, "", False
    it = items[0]
    err = it.get("error") or it.get("errorCode")
    if err:
        e = str(err)
        if any(k in e for k in ("TranscriptNotFound", "AgeRestricted", "VideoUnavailable")):
            return "none", None, "", False        # genuinely no transcript — final
        return "failed", None, "", False           # IpBlocked etc — retryable
    segs = it.get("transcript") or []
    text = " ".join(s.get("text", "") for s in segs).strip()
    if not text:
        return "failed", None, "", False
    return "ok", text, it.get("languageCode", ""), bool(it.get("isGenerated"))


def fetch_classified(video_id: str, region: str):
    """Returns (status, text, lang_code, is_generated); status in {'ok','none','failed'}.
    Free youtube-transcript-api first (validated path); Apify fallback on throttle."""
    langs = get_transcript_languages(region)
    try:
        transcripts = YouTubeTranscriptApi.list_transcripts(video_id)

        for lang in langs:
            try:
                t = transcripts.find_manually_created_transcript([lang])
                return "ok", _safe_join_transcript(t.fetch()), t.language_code, False
            except Exception:
                pass
        for lang in langs:
            try:
                t = transcripts.find_generated_transcript([lang])
                return "ok", _safe_join_transcript(t.fetch()), t.language_code, True
            except Exception:
                pass
        for t in transcripts:
            try:
                return "ok", _safe_join_transcript(t.fetch()), t.language_code, t.is_generated
            except Exception:
                continue
        # Track list existed but every fetch failed -> throttle -> try Apify
        return fetch_via_apify(video_id, langs)
    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable):
        return "none", None, "", False          # genuinely no transcript — final
    except Exception as e:                       # network / throttle / parse — retryable
        logger.debug(f"{video_id}: transient error {type(e).__name__}: {e}")
        return fetch_via_apify(video_id, langs)   # try Apify before giving up


# ════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Store, manifest, cache seeding
# ════════════════════════════════════════════════════════════════════════════
MANIFEST_COLS = ["id", "status", "language_code", "is_generated",
                 "char_count", "region_used", "fetched_at", "attempts"]


def load_manifest(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, dtype=str).fillna("")
    return pd.DataFrame(columns=MANIFEST_COLS)


def collect_input_rows(inp: Path) -> pd.DataFrame:
    files = sorted(inp.glob("*_part*.xlsx")) if inp.is_dir() else [inp]
    frames = []
    for f in files:
        df = pd.read_excel(f)
        if {"id", "title", "url"} <= set(df.columns):
            frames.append(df)
        else:
            logger.warning(f"Skipping {f.name}: missing id/title/url")
    if not frames:
        raise SystemExit("No valid input files found.")
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["id"])
    return out.fillna("")


def main():
    ap = argparse.ArgumentParser(description="Per-country transcript prefetcher")
    ap.add_argument("input", type=Path, help="prepared part file OR the prepared/<country>/ folder")
    ap.add_argument("--country", required=True)
    ap.add_argument("--delay", type=float, default=1.5, help="Base seconds between fetches (jittered)")
    ap.add_argument("--retry-failed", action="store_true",
                    help="Re-attempt rows previously marked status=failed")
    ap.add_argument("--seed-cache", type=Path, default=None,
                    help="Directory to write app-compatible cache/transcript_cache.json into "
                         "(e.g. runs/run_1/cache). 'none' statuses are written as null — "
                         "matching validated app behavior for transcript-less videos.")
    ap.add_argument("--store-root", type=Path, default=Path("transcripts"))
    args = ap.parse_args()

    store = args.store_root / args.country
    store.mkdir(parents=True, exist_ok=True)
    manifest_path = store / "_manifest.csv"
    manifest = load_manifest(manifest_path)
    done_ok = set(manifest.loc[manifest["status"] == "ok", "id"])
    done_none = set(manifest.loc[manifest["status"] == "none", "id"])
    failed_prev = set(manifest.loc[manifest["status"] == "failed", "id"])

    df = collect_input_rows(args.input)
    logger.info(f"{args.country}: {len(df)} unique videos in input; "
                f"{len(done_ok)} ok / {len(done_none)} none / {len(failed_prev)} failed in manifest")

    todo = []
    for _, row in df.iterrows():
        vid = extract_video_id(str(row.get("url", ""))) or str(row.get("id", ""))
        if not vid:
            continue
        if vid in done_ok or vid in done_none:
            continue
        if vid in failed_prev and not args.retry_failed:
            continue
        todo.append((vid, row.to_dict()))

    logger.info(f"To fetch this run: {len(todo)}")
    new_rows, consecutive_failures = [], 0

    for i, (vid, row) in enumerate(todo, 1):
        lang_code, region = detect_prelim_region(row)
        status, text, tlang, is_gen = fetch_classified(vid, region)

        prev = manifest.loc[manifest["id"] == vid, "attempts"]
        attempts = (int(prev.iloc[0]) if len(prev) and str(prev.iloc[0]).isdigit() else 0) + 1

        if status == "ok" and text:
            (store / f"{vid}.json").write_text(json.dumps({
                "video_id": vid, "language_code": tlang, "is_generated": is_gen,
                "region_used": region,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "char_count": len(text), "text": text,
            }, ensure_ascii=False), encoding="utf-8")
            consecutive_failures = 0
        elif status == "failed":
            consecutive_failures += 1

        new_rows.append({"id": vid, "status": status, "language_code": tlang,
                         "is_generated": str(is_gen), "char_count": str(len(text) if text else 0),
                         "region_used": region,
                         "fetched_at": datetime.now(timezone.utc).isoformat(),
                         "attempts": str(attempts)})

        if i % 25 == 0 or i == len(todo):
            merged = pd.concat([manifest, pd.DataFrame(new_rows)], ignore_index=True)
            merged = merged.drop_duplicates(subset=["id"], keep="last")
            merged.to_csv(manifest_path, index=False)
            oks = sum(1 for r in new_rows if r["status"] == "ok")
            logger.info(f"  {i}/{len(todo)}  (+{oks} ok this run)")

        if consecutive_failures >= 15:
            logger.error("15 consecutive transient failures — likely IP throttling. "
                         "Stopping politely; progress saved; re-run later with --retry-failed.")
            break
        time.sleep(args.delay + random.uniform(0, args.delay * 0.5))

    # final manifest write
    merged = pd.concat([manifest, pd.DataFrame(new_rows)], ignore_index=True)
    merged = merged.drop_duplicates(subset=["id"], keep="last")
    merged.to_csv(manifest_path, index=False)

    # ---- seed app-compatible cache --------------------------------------
    if args.seed_cache:
        args.seed_cache.mkdir(parents=True, exist_ok=True)
        wanted = [extract_video_id(str(r.get("url", ""))) or str(r.get("id", ""))
                  for _, r in df.iterrows()]
        cache: dict = {}
        m = merged.set_index("id")
        for vid in wanted:
            if not vid or vid not in m.index:
                continue
            stt = m.loc[vid, "status"]
            if stt == "ok":
                fp = store / f"{vid}.json"
                if fp.exists():
                    cache[vid] = json.loads(fp.read_text(encoding="utf-8"))["text"]
            elif stt == "none":
                cache[vid] = None       # exactly what a validated live run would cache
            # status == failed -> deliberately OMITTED so nothing false is sealed
        if len(cache) > 1000:
            logger.warning(f"Cache has {len(cache)} entries but app.py reloads only the "
                           f"first 1000 — shard this country into smaller parts.")
        out = args.seed_cache / "transcript_cache.json"
        out.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        ok_n = sum(1 for v in cache.values() if v)
        logger.info(f"✓ Seeded {out}  ({len(cache)} entries, {ok_n} with transcripts)")

    s = merged["status"].value_counts().to_dict()
    logger.info(f"✓ Manifest totals for {args.country}: {s}")
    if s.get("failed", 0):
        logger.info("  Re-run with --retry-failed once throttling cools down.")


if __name__ == "__main__":
    main()
