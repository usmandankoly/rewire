# scripts/llm_guard.py
# -*- coding: utf-8 -*-
"""
Guardrail utilities for LLM-generated search queries.

Pure functions; safe to import. No file I/O. No side effects.
"""

from __future__ import annotations
import re
import unicodedata
from typing import Dict, List, Tuple

# -----------------------------
# Config knobs (safe defaults)
# -----------------------------

MAX_WORDS = 6
MAX_LIST = {
    "discovery": 40,
    "patterns": 45,
    "demographics": 30,
}

# Hard filters: tokens that usually indicate non-vlog, commercial, or newsy content.
FORBIDDEN_TOKENS = {
    "official", "trailer", "music video", "mv", "reaction", "compilation",
    "full movie", "episode full", "news", "breaking", "documentary",
    "tour", "tourism", "travel guide", "hidden gem", "must see",
    "ad", "sponsored", "brand", "commercial"
}

# Series markers / emoji patterns
SERIES_PAT = re.compile(r"(?:\bEP\.?\s?\d+\b|\bVLOG\b\s?#?\d+|\bPART\s?\d+\b)", re.I)
EMOJI_PAT = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U00002600-\U000026FF]"
)

# Language mix targets (can be overridden at call time)
DEFAULT_RATIOS = {
    "native": 0.60,       # ≥ 60%
    "translit": 0.25,     # ~ 20–30%
    "english": 0.15,      # ≤ 15%
}

# -----------------------------
# Basic cleaners / helpers
# -----------------------------

ZW = re.compile(r"[\u200c\u200d\u200e\u200f]+")  # zero-width chars

def normalize_spaces(s: str) -> str:
    s = ZW.sub("", s)
    s = unicodedata.normalize("NFKC", s)
    s = " ".join(s.split())
    return s.strip(" \t")

def word_count(s: str) -> int:
    return len(s.split())

def contains_forbidden(s: str) -> bool:
    t = s.lower()
    return any(tok in t for tok in FORBIDDEN_TOKENS)

def is_series_like(s: str) -> bool:
    return bool(SERIES_PAT.search(s)) or bool(EMOJI_PAT.search(s))

def dedupe(seq: List[str]) -> List[str]:
    seen, out = set(), []
    for x in seq:
        k = x.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(x)
    return out

# -----------------------------
# Script / language bucketing
# -----------------------------

# Compact Unicode ranges for script hints
ARABIC = re.compile(r"[\u0600-\u06FF]")
CYRIL  = re.compile(r"[\u0400-\u04FF]")
CJK    = re.compile(r"[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")  # Han + Jpn + Kor
LATIN  = re.compile(r"[A-Za-z]")

EN_LIKE = re.compile(r"\b(day|life|vlog|routine|morning|evening|night|study|work|week|my|daily)\b", re.I)

def detect_bucket(q: str, native_script_hint: str | None = None) -> str:
    """
    Heuristic classification used only for ratio enforcement:
    returns one of {"native", "translit", "english"}.
    """
    s = q
    # Bias toward provided native script hint
    if native_script_hint:
        hint = native_script_hint.lower()
        if hint.startswith("arab") and ARABIC.search(s):
            return "native"
        if hint.startswith("cyrl") and CYRIL.search(s):
            return "native"
        if hint in {"han", "cjk", "jpan", "kore"} and CJK.search(s):
            return "native"
        if hint.startswith("latn") and LATIN.search(s) and not (ARABIC.search(s) or CYRIL.search(s) or CJK.search(s)):
            return "english" if EN_LIKE.search(s) else "translit"

    # Fallback by content
    if ARABIC.search(s) or CYRIL.search(s) or CJK.search(s):
        return "native"
    if LATIN.search(s):
        return "english" if EN_LIKE.search(s) else "translit"
    return "translit"

# -----------------------------
# List-level guards
# -----------------------------

def trim_len(items: List[str], max_words: int = MAX_WORDS) -> Tuple[List[str], int]:
    out, dropped = [], 0
    for s in items:
        if word_count(s) <= max_words:
            out.append(s)
        else:
            dropped += 1
    return out, dropped

def filter_forbidden(items: List[str]) -> Tuple[List[str], int]:
    out, dropped = [], 0
    for s in items:
        if contains_forbidden(s):
            dropped += 1
        else:
            out.append(s)
    return out, dropped

def cap_series_emoji(items: List[str], frac: float = 0.20) -> Tuple[List[str], int]:
    if not items:
        return items, 0
    max_keep = max(1, int(len(items) * frac))
    kept, series, dropped = [], 0, 0
    for s in items:
        if is_series_like(s):
            if series < max_keep:
                kept.append(s)
                series += 1
            else:
                dropped += 1
        else:
            kept.append(s)
    return kept, dropped

def enforce_language_mix(items: List[str], ratios: Dict[str, float], native_script_hint: str | None) -> Tuple[List[str], Dict[str, int]]:
    """
    Keep items while trying to meet ratio targets. We do not invent queries;
    we just downsample overrepresented buckets.
    """
    # Bucket the items
    by_bucket = {"native": [], "translit": [], "english": []}
    for s in items:
        b = detect_bucket(s, native_script_hint)
        by_bucket[b].append(s)

    total = len(items)
    # Caps (upper bounds)
    caps = {
        "native":   max(0, int(total * max(ratios.get("native", 0), 0))),
        "translit": max(0, int(total * max(ratios.get("translit", 0), 0))),
        "english":  max(0, int(total * max(ratios.get("english", 0), 0))),
    }

    counts = {"native": 0, "translit": 0, "english": 0}
    selected = []
    for s in items:  # preserve original order
        b = detect_bucket(s, native_script_hint)
        if counts[b] < caps[b]:
            selected.append(s); counts[b] += 1

    # Fill if under (we never drop below existing total cap)
    if len(selected) < total:
        for s in items:
            if s in selected:
                continue
            selected.append(s)
            if len(selected) >= total:
                break

    return selected, counts

# -----------------------------
# Top-level payload guard
# -----------------------------

def guard_payload(
    payload: Dict[str, List[str]],
    native_script_hint: str | None = None,
    ratios: Dict[str, float] | None = None,
    max_per_list: Dict[str, int] | None = None,
) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, int]]]:
    """
    Clean and constrain an LLM JSON payload in place.
    Returns (cleaned_payload, qc_report).
    """
    ratios = ratios or DEFAULT_RATIOS
    max_per_list = max_per_list or MAX_LIST

    qc: Dict[str, Dict[str, int]] = {}
    out: Dict[str, List[str]] = {}

    # Ensure keys
    for key in ("discovery", "patterns", "demographics"):
        if key not in payload or not isinstance(payload[key], list):
            payload[key] = []

    # Cross-list de-dup set
    seen_lower = set()

    for key in ("discovery", "patterns", "demographics"):
        raw = payload.get(key, []) or []

        # Normalize & de-dup within list
        cleaned = []
        for s in raw:
            if not isinstance(s, str):
                continue
            s = normalize_spaces(s)
            if not s:
                continue
            k = s.lower()
            if k in seen_lower:
                continue
            seen_lower.add(k)
            cleaned.append(s)

        before = len(cleaned)

        # Drop forbidden
        cleaned, n_forbid = filter_forbidden(cleaned)
        # Cap length
        cleaned, n_long = trim_len(cleaned, MAX_WORDS)
        # Cap series/emoji
        cleaned, n_series = cap_series_emoji(cleaned, 0.20)
        # Enforce ratio (downsample if needed)
        cleaned, bucket_counts = enforce_language_mix(cleaned, ratios, native_script_hint)
        # Cap to list size
        max_keep = max_per_list.get(key, len(cleaned))
        trimmed = cleaned[:max_keep]

        out[key] = trimmed
        qc[key] = {
            "input_items": before,
            "forbidden_dropped": n_forbid,
            "too_long_dropped": n_long,
            "series_emoji_dropped": n_series,
            "kept": len(trimmed),
            "bucket_kept_native": bucket_counts.get("native", 0),
            "bucket_kept_translit": bucket_counts.get("translit", 0),
            "bucket_kept_english": bucket_counts.get("english", 0),
        }

    return out, qc
