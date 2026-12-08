# -*- coding: utf-8 -*-
import json, re, unicodedata
from pathlib import Path
from typing import List, Dict, Any, Iterable, Tuple

# ----------------------------
# Constants & simple heuristics
# ----------------------------
FORBIDDEN_TOKENS = [
    "news", "breaking", "documentary", "compilation", "reaction", "travel guide",
    "tourism", "official", "government", "ministry", "press conference",
    "trailer", "music video", "mv", "teaser", "ad", "sponsored", "brand",
]
SERIES_MARKERS = ["vlog #", "ep ", "episode", "part ", "ditl", "grwm", "#"]
EMOJI_PATTERN = re.compile(r"[\U0001F300-\U0001FAFF]")

ENGLISH_WORD_HINT = re.compile(
    r"\b(day|life|routine|vlog|study|week|mom|dad|work|market|university|student|weekend)\b",
    re.IGNORECASE,
)

# ----------------------------
# File IO
# ----------------------------
def load_json(path: Path) -> Any:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def save_json(a, b=None, safe: bool = True) -> None:
    """
    Backward-compatible save:
      - save_json(obj, path)
      - save_json(path, obj)
    'safe=True' => do NOT overwrite if file exists.
    """
    if b is None:
        raise TypeError("save_json requires two positional arguments (obj, path) or (path, obj).")
    # Detect which arg is path
    if isinstance(a, (str, Path)) and not isinstance(b, (str, Path)):
        path = Path(a)
        obj = b
    else:
        obj = a
        path = Path(b)

    path.parent.mkdir(parents=True, exist_ok=True)
    if safe and path.exists():
        # do not overwrite
        return
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ----------------------------
# Text normalization helpers
# ----------------------------
def strip_zero_width(s: str) -> str:
    # remove common zero-width chars in Arabic/Persian scripts, etc.
    return re.sub(r"[\u200c\u200d\u200e\u200f]+", "", s)

def normalize_spaces(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = strip_zero_width(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# keep legacy alias used elsewhere
normalize_ws = normalize_spaces

def ascii_only(s: str) -> bool:
    try:
        s.encode("ascii")
        return True
    except Exception:
        return False

def word_count(s: str) -> int:
    return len(normalize_spaces(s).split())

# ----------------------------
# Basic filters
# ----------------------------
def is_forbidden(q: str) -> bool:
    ql = q.lower()
    return any(t in ql for t in FORBIDDEN_TOKENS)

def filter_forbidden_tokens(seq: List[str]) -> List[str]:
    return [q for q in seq if not is_forbidden(q)]

def has_series_or_emoji(q: str) -> bool:
    ql = q.lower()
    if any(t in ql for t in SERIES_MARKERS):
        return True
    return EMOJI_PATTERN.search(q) is not None

def cap_series_emoji(seq: List[str], max_frac: float = 0.20) -> List[str]:
    """Keep at most max_frac with series/emoji markers."""
    seq = [normalize_spaces(s) for s in seq if isinstance(s, str)]
    series = [q for q in seq if has_series_or_emoji(q)]
    plain = [q for q in seq if not has_series_or_emoji(q)]
    cap = int(max_frac * max(1, len(seq)))
    return dedupe(plain + series[:cap])

def trim_len(seq: List[str], max_words: int = 6) -> List[str]:
    return [q for q in seq if word_count(q) <= max_words]

def dedupe(seq: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for s in seq:
        if not isinstance(s, str):
            continue
        k = normalize_spaces(s.lower())
        if k in seen:
            continue
        seen.add(k)
        out.append(normalize_spaces(s))
    return out

# ----------------------------
# Language-mix enforcement
# ----------------------------
def split_by_language_mix(queries: List[str]) -> Dict[str, List[str]]:
    native, translit, english = [], [], []
    for q in queries:
        qn = normalize_spaces(q)
        if ascii_only(qn):
            # ASCII-only → translit or English; rough heuristic to detect English
            if ENGLISH_WORD_HINT.search(qn):
                english.append(qn)
            else:
                translit.append(qn)
        else:
            native.append(qn)
    return {"native": native, "translit": translit, "english": english}

def enforce_language_mix(
    queries: List[str],
    min_native: float = 0.60,
    max_english: float = 0.15,
) -> List[str]:
    """
    Keep overall order preference: native → translit → English.
    If native proportion is below min_native we keep what we have (no synthesis).
    English is trimmed to max_english proportion.
    """
    q = dedupe(queries)
    mix = split_by_language_mix(q)
    total = max(1, len(q))
    target_min_native = int(min_native * total)
    target_max_english = int(max_english * total)

    native = mix["native"]
    translit = mix["translit"]
    english = mix["english"][:target_max_english]

    # Reassemble preserving type priority
    rebuilt = native + translit + english
    # Pad with whatever remains to keep original length if needed
    if len(rebuilt) < len(q):
        pool = [x for x in q if x not in rebuilt]
        rebuilt.extend(pool[: (len(q) - len(rebuilt))])

    return dedupe(rebuilt[: len(q)])

# ----------------------------
# End-to-end guardrail for payloads
# ----------------------------
def enforce_mix_and_caps(
    queries: List[str],
    min_native: float = 0.60,
    max_english: float = 0.15,
    max_series_emoji: float = 0.20,
    max_words: int = 6,
) -> List[str]:
    q = [normalize_spaces(x) for x in queries if isinstance(x, str)]
    q = filter_forbidden_tokens(q)
    q = trim_len(q, max_words=max_words)
    q = dedupe(q)
    q = cap_series_emoji(q, max_frac=max_series_emoji)
    q = enforce_language_mix(q, min_native=min_native, max_english=max_english)
    return q

def guardrail_lists(payload: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """
    Apply all guardrails per list, then ensure cross-list uniqueness.
    Keys expected: discovery, patterns, demographics
    """
    out: Dict[str, List[str]] = {}
    for key, lst in payload.items():
        if not isinstance(lst, list):
            lst = []
        out[key] = enforce_mix_and_caps(lst)

    # Cross-list uniqueness in fixed order
    seen = set()
    final: Dict[str, List[str]] = {}
    for key in ["discovery", "patterns", "demographics"]:
        items = []
        for q in out.get(key, []):
            k = q.lower()
            if k in seen:
                continue
            seen.add(k)
            items.append(q)
        final[key] = items
    return final
