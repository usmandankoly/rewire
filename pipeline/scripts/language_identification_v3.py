#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
language_identification_v2.py
=============================
Final language counts for the screened INCLUDE sets, done properly.

Fixes the four weaknesses of the first pass (which ran lid-on-title with a
176-blind detector and forced everything into en/ru/zh buckets):

  1. FULL LANGUAGE COVERAGE   — GlotLID (2000+ langs, preferred) or fastText
                                lid.176 (176 langs) does the probabilistic call.
  2. DETERMINISTIC SCRIPT CHECK — a Unicode-block pass that *reliably* names
                                Georgian, Bengali, Kannada, Hangul and Han text
                                with no model at all, and overrides the model
                                for those unambiguous scripts.
  3. FULL TEXT                — title + description + tags (what the screener
                                LLM actually sees), not title+description alone.
  4. CODE-MIXED CATEGORY      — Hinglish and friends get their own 'code-mixed'
                                bucket instead of being forced into English,
                                detected both across scripts (Latin+Devanagari)
                                and within one script (en + romanized hi).

Two layers, by design:
  * SCRIPT LAYER (zero-dependency, deterministic) is authoritative for
    distinct-script languages — the hard non-Latin cases.
  * MODEL LAYER (GlotLID / lid.176) only disambiguates *within* a script
    (fr/en/da/et/lv/sw in Latin, zh-vs-ja for Han-only, ru-vs-uk in Cyrillic).
  If the model can't be loaded, script detection still runs and Latin-script
  rows are marked 'und-Latn' rather than crashing.

Targets (default): the 13 countries whose counts you want finalized.

------------------------------------------------------------------- install
GlotLID (preferred — has romanized variants like hin_Latn, which is what makes
Hinglish visible):
    pip install huggingface_hub fasttext-wheel   # or: pip install fasttext
    # model.bin is pulled from cis-lmu/glotlid automatically on first run.
fastText lid.176 fallback (auto-downloaded if GlotLID unavailable):
    # lid.176.bin (~126MB) fetched from dl.fbaipublicfiles.com on first run.
On aarch64 (DGX Spark) prefer `fasttext-wheel`; if it won't install, the script
still produces script-layer results for every non-Latin language.

------------------------------------------------------------------- usage
    python3 language_identification_v2.py --dir .            # the 13 targets
    python3 language_identification_v2.py --only india,china,japan
    python3 language_identification_v2.py --model /path/to/model.bin
    python3 language_identification_v2.py --out counts_final.xlsx
"""

import os
import re
import sys
import json
import argparse
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd

# ---------------------------------------------------------------- targets
DEFAULT_TARGETS = [
    "canada", "australia", "france", "denmark", "estonia", "latvia",
    "india", "china", "egypt", "japan", "kenya", "georgia", "bangladesh",
]

# ---------------------------------------------------------------- tunables
MIX_SCRIPT_MIN = 0.15     # a secondary script must be >=15% of alpha chars to count
LATIN_SEC_MIN  = 0.30     # ...but Latin-as-secondary needs >=30% (loanword/brand guard:
                          #    "vlog", brand names etc. pepper non-Latin metadata)
SEG_MIN_SHARE  = 0.30     # a minority language must be in >=30% of qualifying segments
SEG_MIN_COUNT  = 2        # ...and in at least this many segments (kills single mislabels)
SEG_MIN_CONF   = 0.65     # per-segment confidence floor (GlotLID is confidently wrong on
                          #   short/stylized English -> bump it up)
SEG_MIN_TOKENS = 5        # a segment needs this many tokens to be LID'd
SEG_MIN_CHARS  = 15       # ...and this many characters
SEG_MIN_QUALIFYING = 4    # need this many LID'd segments before trusting a same-script mix
FT_MAXCHARS    = 5000     # cap text length for the single full-text predict

# ---------------------------------------------------------------- script ranges
# (name -> list of (lo, hi) inclusive codepoint ranges)
SCRIPT_RANGES = {
    "Latin":      [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F),
                   (0x1E00, 0x1EFF)],
    "Cyrillic":   [(0x0400, 0x04FF), (0x0500, 0x052F), (0x2DE0, 0x2DFF),
                   (0xA640, 0xA69F)],
    "Arabic":     [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF),
                   (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "Han":        [(0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF),
                   (0x20000, 0x2A6DF)],
    "Hiragana":   [(0x3040, 0x309F)],
    "Katakana":   [(0x30A0, 0x30FF), (0x31F0, 0x31FF)],
    "Hangul":     [(0xAC00, 0xD7A3), (0x1100, 0x11FF), (0x3130, 0x318F),
                   (0xA960, 0xA97F)],
    "Georgian":   [(0x10A0, 0x10FF), (0x1C90, 0x1CBF), (0x2D00, 0x2D2F)],
    "Bengali":    [(0x0980, 0x09FF)],
    "Kannada":    [(0x0C80, 0x0CFF)],
    "Devanagari": [(0x0900, 0x097F), (0xA8E0, 0xA8FF)],
    "Tamil":      [(0x0B80, 0x0BFF)],
    "Telugu":     [(0x0C00, 0x0C7F)],
    "Malayalam":  [(0x0D00, 0x0D7F)],
    "Gurmukhi":   [(0x0A00, 0x0A7F)],
    "Gujarati":   [(0x0A80, 0x0AFF)],
    "Thai":       [(0x0E00, 0x0E7F)],
    "Lao":        [(0x0E80, 0x0EFF)],
    "Khmer":      [(0x1780, 0x17FF), (0x19E0, 0x19FF)],
    "Myanmar":    [(0x1000, 0x109F), (0xAA60, 0xAA7F)],
    "Sinhala":    [(0x0D80, 0x0DFF)],
    "Ethiopic":   [(0x1200, 0x137F), (0x1380, 0x139F), (0x2D80, 0x2DDF),
                   (0xAB00, 0xAB2F)],
    "Greek":      [(0x0370, 0x03FF), (0x1F00, 0x1FFF)],
    "Hebrew":     [(0x0590, 0x05FF), (0xFB1D, 0xFB4F)],
    "Armenian":   [(0x0530, 0x058F)],
}

# which script maps unambiguously to which language (script layer wins here)
SCRIPT_TO_LANG = {
    "Georgian": "ka", "Bengali": "bn", "Kannada": "kn", "Hangul": "ko",
    "Tamil": "ta", "Telugu": "te", "Malayalam": "ml", "Gurmukhi": "pa",
    "Gujarati": "gu", "Thai": "th", "Greek": "el", "Hebrew": "he",
    "Armenian": "hy", "Khmer": "km", "Lao": "lo", "Myanmar": "my",
    "Sinhala": "si",
}
# scripts that need the model to pick the exact language, with an allow-list
SCRIPT_MODEL_CHOICE = {
    "Han":        ({"zh", "zh-cn", "zh-tw", "zho", "yue", "wuu", "ja", "jpn"}, "zh"),
    "Arabic":     ({"ar", "ara", "arz", "fa", "fas", "pes", "ur", "urd",
                    "ps", "pbt", "ckb"}, "ar"),  # Iran -> fa, Egypt -> ar
    "Cyrillic":   ({"ru", "rus", "uk", "ukr", "bg", "bul", "sr", "srp", "mk",
                    "be", "kk", "kaz", "ky", "kir", "mn", "mon", "khk",
                    "tg", "uz", "uzn"}, "ru"),   # Kazakhstan -> kk
    "Devanagari": ({"hi", "hin", "mr", "mar", "ne", "nep", "sa", "san",
                    "bho", "mai"}, "hi"),
    "Ethiopic":   ({"am", "amh", "ti", "tir", "tig"}, "am"),  # Ethiopia -> am
}

# collapse the three Japanese scripts into one bucket for mix-counting
JP_SCRIPTS = {"Han", "Hiragana", "Katakana"}

# minimal ISO 639-3 -> 639-1 for readable labels (GlotLID emits 639-3)
ISO3_TO_2 = {
    "eng": "en", "fra": "fr", "dan": "da", "est": "et", "lav": "lv",
    "hin": "hi", "ben": "bn", "kan": "kn", "kat": "ka", "jpn": "ja",
    "zho": "zh", "cmn": "zh", "ara": "ar", "arz": "ar", "swa": "sw",
    "swh": "sw", "rus": "ru", "kor": "ko", "urd": "ur", "mar": "mr",
    "nep": "ne", "tam": "ta", "tel": "te", "mal": "ml", "pan": "pa",
    "guj": "gu", "tha": "th", "ell": "el", "heb": "he", "hye": "hy",
    "ukr": "uk", "bul": "bg", "nld": "nl", "deu": "de", "spa": "es",
    "por": "pt", "ita": "it", "tur": "tr", "pol": "pl", "fin": "fi",
    "swe": "sv", "nor": "no", "nob": "no",
    # --- GlotLID's standard ISO-639-3 / macrolanguage codes (FLORES set) ---
    "arb": "ar", "arz": "ar", "ary": "ar", "lvs": "lv", "ekk": "et",
    "lit": "lt", "nno": "no", "hrv": "hr", "srp": "sr", "slv": "sl",
    "ces": "cs", "slk": "sk", "ron": "ro", "hun": "hu", "afr": "af",
    "sqi": "sq", "vie": "vi", "ind": "id", "zsm": "ms", "msa": "ms",
    "tgl": "tl", "fil": "tl", "mya": "my", "khm": "km", "lao": "lo",
    "amh": "am", "hau": "ha", "yor": "yo", "ibo": "ig", "zul": "zu",
    "xho": "xh", "som": "so", "kin": "rw", "sin": "si", "asm": "as",
    "ory": "or", "ori": "or", "snd": "sd", "pnb": "pa", "khk": "mn",
    "mon": "mn", "azj": "az", "aze": "az", "kaz": "kk", "uzn": "uz",
    "uzb": "uz", "kir": "ky", "pes": "fa", "fas": "fa", "urd": "ur",
    "tir": "ti", "tig": "ti", "tgk": "tg", "prs": "fa",
}

# Languages credible as a code-mix partner in THIS corpus (the 13 countries +
# major world linguae francae). GlotLID systematically misfires on short,
# stylized English into low-resource codes (kiu, fur, srd, vec, fij, ilo, tpi,
# pcm, pis, dks, hns, ...); those are NOT here, so they get dropped as noise.
# All entries are post-normalization (2-letter where ISO3_TO_2 maps them).
CREDIBLE_LANGS = {
    "en", "zh", "ja", "ko", "vi", "th", "id", "ms", "tl", "my", "km", "lo",
    "hi", "bn", "pa", "gu", "mr", "ta", "te", "kn", "ml", "ur", "ne", "si",
    "as", "or", "sd",
    "ar", "fa", "he", "tr",
    "ru", "uk", "pl", "cs", "sk", "ro", "hu", "el", "bg", "hr", "sr", "sl",
    "fr", "de", "es", "pt", "it", "nl", "da", "sv", "no", "fi",
    "et", "lv", "lt", "sq",
    "sw", "am", "ha", "yo", "ig", "zu", "xh", "so", "rw", "af",
    "ka", "hy", "az", "kk", "uz", "ky", "mn", "ti", "tg", "ps", "ckb",
}
# non-languages / junk labels never count, even if "credible"-looking
_JUNK_LANGS = {"zxx", "und", "", None}


def credible(lang):
    """True if `lang` may count as a real code-mix component in this corpus."""
    return bool(lang) and lang not in _JUNK_LANGS and lang in CREDIBLE_LANGS


_WORD_RE = re.compile(r"\w+", re.UNICODE)
_LABEL_GLOT = re.compile(r"^([a-z]{3})_([A-Z][a-z]{3})$")


# ================================================================ model layer
class LID:
    """Thin wrapper over a fastText-format model (GlotLID or lid.176)."""

    def __init__(self, model_path: str):
        import fasttext
        # silence the "load_model does not return ... " warning on some builds
        try:
            fasttext.FastText.eprint = lambda *a, **k: None
        except Exception:
            pass
        self.m = fasttext.load_model(model_path)
        self.path = model_path

    @staticmethod
    def _norm(label: str):
        """__label__eng_Latn -> ('en','Latn'); __label__en -> ('en', None)."""
        lbl = label.replace("__label__", "")
        mm = _LABEL_GLOT.match(lbl)
        if mm:
            iso3, script = mm.group(1), mm.group(2)
            return ISO3_TO_2.get(iso3, iso3), script
        return lbl, None

    def predict(self, text: str, k: int = 1):
        """Return [(lang2, script_or_None, prob), ...] best-first.

        Calls fastText's underlying C predictor (self.m.f.predict) directly
        instead of the Python wrapper self.m.predict(), whose final line
        `np.array(probs, copy=False)` raises on NumPy >= 2 (fasttext-wheel
        0.9.2). The C call wants the line newline-terminated and returns a list
        of (prob, label) tuples; we tolerate either element order defensively.
        """
        t = text.replace("\n", " ").strip()
        if not t:
            return []
        if len(t) > FT_MAXCHARS:
            t = t[:FT_MAXCHARS]
        preds = self.m.f.predict(t + "\n", k, 0.0, "strict")
        out = []
        for a, b in preds:
            lbl, pr = (a, b) if isinstance(a, str) else (b, a)
            lang, script = self._norm(lbl)
            out.append((lang, script, float(pr)))
        return out

    def top(self, text: str):
        r = self.predict(text, k=1)
        return r[0] if r else (None, None, 0.0)


def resolve_model(model_arg: str) -> str:
    """Find or fetch a model file. Prefer GlotLID; fall back to lid.176."""
    if model_arg:
        if Path(model_arg).exists():
            return model_arg
        print(f"warn: --model {model_arg} not found; auto-resolving", file=sys.stderr)
    for env in ("GLOTLID_MODEL", "LID_MODEL"):
        p = os.environ.get(env)
        if p and Path(p).exists():
            return p
    # a GlotLID model already sitting next to the script
    for cand in ("glotlid.bin", "model.bin"):
        if Path(cand).exists():
            return str(Path(cand).resolve())
    # GlotLID via huggingface_hub, into a PROJECT-LOCAL cache (the user's
    # ~/.cache/huggingface was not writable). Preferred: has romanized
    # variants like hin_Latn, which is what makes Hinglish detectable.
    try:
        from huggingface_hub import hf_hub_download
        cache_dir = Path(os.environ.get("GLOTLID_CACHE", ".hf_cache")).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"fetching GlotLID (cis-lmu/glotlid) -> {cache_dir} ...",
              file=sys.stderr)
        return hf_hub_download(repo_id="cis-lmu/glotlid", filename="model.bin",
                               cache_dir=str(cache_dir))
    except Exception as e:
        print(f"warn: GlotLID fetch failed ({e}); trying lid.176", file=sys.stderr)
    # a lid.176 already downloaded next to the script
    for cand in ("lid.176.bin", "lid.176.ftz"):
        if Path(cand).exists():
            print(f"using local {cand}", file=sys.stderr)
            return str(Path(cand).resolve())
    # download lid.176.bin as a last resort
    try:
        import urllib.request
        url = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
        dst = Path("lid.176.bin")
        print(f"fetching {url} ...", file=sys.stderr)
        urllib.request.urlretrieve(url, dst)
        return str(dst.resolve())
    except Exception as e:
        print(f"warn: lid.176 fetch failed ({e})", file=sys.stderr)
    return ""


# ================================================================ script layer
def _script_of(cp: int):
    for name, ranges in SCRIPT_RANGES.items():
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return name
    return None


def script_profile(text: str):
    """Count alphabetic chars per script. Returns (counts, shares, total)."""
    counts = Counter()
    for ch in text:
        if ch.isspace() or ch.isdigit():
            continue
        cat = unicodedata.category(ch)
        if not cat.startswith("L"):   # letters only (skip punct/symbol/emoji)
            continue
        s = _script_of(ord(ch))
        if s:
            counts[s] += 1
    total = sum(counts.values())
    shares = {s: c / total for s, c in counts.items()} if total else {}
    return counts, shares, total


def collapse_japanese(shares: dict):
    """If kana present, merge Han+kana shares into one 'Japanese' pseudo-script."""
    if shares.get("Hiragana", 0) > 0 or shares.get("Katakana", 0) > 0:
        jp = sum(shares.get(s, 0) for s in JP_SCRIPTS)
        merged = {k: v for k, v in shares.items() if k not in JP_SCRIPTS}
        merged["Japanese"] = jp
        return merged
    return dict(shares)


# ================================================================ per-video
def segments_of(title: str, desc: str, tags: str, include_tags: bool = False):
    """Natural-language segments for per-segment LID. Tags are excluded by
    default: keyword/hashtag soup is the single biggest source of GlotLID
    misfires into low-resource languages, and it isn't running prose anyway."""
    segs = []
    if title.strip():
        segs.append(title.strip())
    for line in desc.splitlines():
        line = line.strip()
        if line:
            # split long lines into sentences too
            for s in re.split(r"(?<=[\.\!\?。！？])\s+", line):
                s = s.strip()
                if s:
                    segs.append(s)
    if include_tags:
        for t in tags.split("\x1f"):       # tags pre-joined with unit separator
            t = t.strip()
            if t:
                segs.append(t)
    return [s for s in segs
            if len(_WORD_RE.findall(s)) >= SEG_MIN_TOKENS and len(s) >= SEG_MIN_CHARS]


def classify(title: str, desc: str, tags: str, lid: "LID|None"):
    full = "\n".join(x for x in (title, desc, tags.replace("\x1f", " ")) if x).strip()
    counts, shares, total = script_profile(full)

    if total == 0:
        # no letters in any script we count — but there may still be text in a
        # script not in SCRIPT_RANGES. Fall back to the model rather than 'und'.
        ft_lang, _s, ft_prob = (lid.top(full) if lid else (None, None, 0.0))
        has_letters = any(unicodedata.category(c).startswith("L") for c in full)
        return {
            "final_lang": (ft_lang if credible(ft_lang) else
                           ("und-other" if has_letters else "und")),
            "is_code_mixed": False, "mix_components": "",
            "primary_script": ("other" if has_letters else ""),
            "script_shares": "{}",
            "ft_lang": ft_lang or "", "ft_prob": round(ft_prob, 3), "n_alpha": 0,
        }

    primary = max(counts, key=counts.get)
    ft_lang, ft_script, ft_prob = (lid.top(full) if lid else (None, None, 0.0))

    # --- base language from the script layer (authoritative for distinct scripts)
    if shares.get("Hiragana", 0) > 0 or shares.get("Katakana", 0) > 0:
        base = "ja"
    elif primary in SCRIPT_TO_LANG:
        base = SCRIPT_TO_LANG[primary]
    elif primary in SCRIPT_MODEL_CHOICE:
        allow, default = SCRIPT_MODEL_CHOICE[primary]
        base = ft_lang if (ft_lang in allow) else default
    elif primary == "Latin":
        base = ft_lang if credible(ft_lang) else "und-Latn"
    else:
        base = ft_lang if ft_lang else SCRIPT_TO_LANG.get(primary, "und")

    # --- code-mixing -------------------------------------------------------
    code_mixed = False
    components = []

    # (a) multi-script (collapse Japanese so kana+han isn't a false mix).
    #     Latin needs a higher floor as a secondary script so loanwords/brand
    #     tokens ("vlog") in native-script metadata don't false-flag; a native
    #     script injected into Latin text (Hinglish-in-metadata) flags at 15%.
    #     Script co-presence is strong, model-independent evidence of mixing,
    #     so the Latin component is simply labelled 'en' (in a non-Latin-primary
    #     video, Latin text is loanwords/hashtags/English — never Friulian).
    coll = collapse_japanese(shares)
    floor_primary = max(coll, key=coll.get) if coll else None
    sig = []
    for s, sh in coll.items():
        thr = LATIN_SEC_MIN if (s == "Latin" and s != floor_primary) else MIX_SCRIPT_MIN
        if sh >= thr:
            sig.append(s)
    if len(sig) >= 2:
        comps = []
        for s in sorted(sig, key=lambda x: -coll[x]):
            if s == "Japanese":
                comps.append("ja")
            elif s in SCRIPT_TO_LANG:
                comps.append(SCRIPT_TO_LANG[s])
            elif s in SCRIPT_MODEL_CHOICE:
                # use the model's actual language when it's plausible for this
                # script (Persian not Arabic, Kazakh not Russian), else default
                allow, default = SCRIPT_MODEL_CHOICE[s]
                comps.append(ft_lang if (ft_lang in allow) else default)
            elif s == "Latin":
                comps.append("en")
            else:
                comps.append(s.lower())
        comps = [c for c in dict.fromkeys(comps) if credible(c)]
        if len(comps) >= 2:
            code_mixed = True
            components = comps

    # (b) same-script mix (e.g. Hinglish: en + romanized hi, both Latin).
    #     Model-only evidence, so hardened against GlotLID's short-text misfires:
    #     prose segments only (no tags), longer/higher-confidence, credible
    #     languages only, and a minority language must appear in >=2 segments.
    elif primary == "Latin" and lid:
        seg_langs = Counter()
        n_seg = 0
        for seg in segments_of(title, desc, tags, include_tags=False):
            lang, _scr, pr = lid.top(seg)
            if credible(lang) and pr >= SEG_MIN_CONF:
                seg_langs[lang] += 1
                n_seg += 1
        if n_seg >= SEG_MIN_QUALIFYING:
            keep = [l for l, c in seg_langs.items()
                    if c >= SEG_MIN_COUNT and c / n_seg >= SEG_MIN_SHARE]
            if len(keep) >= 2:
                code_mixed = True
                components = sorted(keep, key=lambda l: -seg_langs[l])

    final_lang = "code-mixed" if code_mixed else base

    return {
        "final_lang": final_lang,
        "is_code_mixed": code_mixed,
        "mix_components": "+".join(components),
        "primary_script": primary,
        "script_shares": json.dumps({k: round(v, 3) for k, v in
                                     sorted(shares.items(), key=lambda x: -x[1])},
                                    ensure_ascii=False),
        "ft_lang": ft_lang or "",
        "ft_prob": round(ft_prob, 3),
        "n_alpha": total,
    }


# ================================================================ IO helpers
def _col(df, names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None


def _tags_to_str(val):
    """Normalize a tags cell (list, repr-string, or scalar) to US-joined text."""
    if isinstance(val, (list, tuple)):
        return "\x1f".join(str(x) for x in val)
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    if s[:1] in "[(" and s[-1:] in "])":
        try:
            import ast
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return "\x1f".join(str(x) for x in parsed)
        except Exception:
            pass
    # comma- or hashtag-separated fallback
    parts = re.split(r"[,#]", s)
    return "\x1f".join(p.strip() for p in parts if p.strip())


def load_rows(path: Path, decision: str) -> pd.DataFrame:
    """Read a workbook and keep rows matching `decision`
    (INCLUDE / EXCLUDE / ALL). ALL keeps every row regardless of decision."""
    df = pd.read_excel(path).fillna("")
    dcol = _col(df, ["decision"])
    want = decision.upper()
    if dcol and want in ("INCLUDE", "EXCLUDE"):
        df = df[df[dcol].astype(str).str.upper() == want]
    return df.reset_index(drop=True)


def has_decision_rows(path: Path, decision: str) -> bool:
    """Cheap check: does this workbook actually contain rows of this decision?"""
    want = decision.upper()
    if want == "ALL":
        return True
    try:
        df = pd.read_excel(path, usecols=None)
    except Exception:
        return False
    dcol = _col(df, ["decision"])
    if not dcol:
        return False
    return bool((df[dcol].astype(str).str.upper() == want).any())


def find_source(country: str, src: Path, decision: str) -> "Path|None":
    """Resolve the workbook that holds this country's rows for `decision`.
    INCLUDE lives in *_INCLUDE.xlsx; EXCLUDE/ALL live in the screened/all
    workbook, whose name varies by country (*_screened.xlsx or *_ALL.xlsx)."""
    want = decision.upper()
    if want == "INCLUDE":
        cands = [f"{country}_INCLUDE.xlsx", f"{country}_screened.xlsx",
                 f"{country}_ALL.xlsx"]
    else:  # EXCLUDE or ALL
        cands = [f"{country}_screened.xlsx", f"{country}_ALL.xlsx",
                 f"{country}_EXCLUDE.xlsx", f"{country}_INCLUDE.xlsx"]
    for name in cands:
        p = src / name
        if p.exists() and has_decision_rows(p, want):
            return p
    return None


def classify_df(df: pd.DataFrame, country: str, lid) -> pd.DataFrame:
    c_id   = _col(df, ["id", "video_id", "videoid"])
    c_ttl  = _col(df, ["title", "video_title"])
    c_desc = _col(df, ["description", "desc", "text", "snippet"])
    c_tags = _col(df, ["tags", "keywords", "video_tags", "hashtags"])

    rows = []
    for _, r in df.iterrows():
        title = str(r[c_ttl]) if c_ttl else ""
        desc  = str(r[c_desc]) if c_desc else ""
        tags  = _tags_to_str(r[c_tags]) if c_tags else ""
        res = classify(title, desc, tags, lid)
        rows.append({
            "country": country,
            "video_id": str(r[c_id]) if c_id else "",
            "title": title[:120],
            **res,
            "has_desc": bool(desc.strip()),
            "has_tags": bool(tags),
        })
    return pd.DataFrame(rows)


def enrich_with_all(df: pd.DataFrame, country: str, src: Path):
    """Join description (text) + tags (keywords) from <country>_ALL.xlsx by id,
    so the screened schema (title-only) is classified on full text too.
    Returns (df_with_description_and_tags_columns, enriched?)."""
    allp = src / f"{country}_ALL.xlsx"
    did = _col(df, ["id", "video_id", "videoid"])
    if not allp.exists() or not did:
        return df, False
    a = pd.read_excel(allp).fillna("")
    aid = _col(a, ["id", "video_id", "videoid"])
    atext = _col(a, ["text", "description", "desc", "snippet"])
    atags = _col(a, ["keywords", "tags", "video_tags", "hashtags"])
    if not aid or not (atext or atags):
        return df, False
    a = a.drop_duplicates(subset=[aid], keep="first")
    key = a[aid].astype(str)
    desc_map = dict(zip(key, a[atext].astype(str))) if atext else {}
    tags_map = dict(zip(key, a[atags].astype(str))) if atags else {}
    ids = df[did].astype(str)
    df = df.copy()
    df["description"] = ids.map(desc_map).fillna("")
    df["tags"] = ids.map(tags_map).fillna("")
    return df, True


def process_country(path: Path, country: str, lid, decision: str = "INCLUDE"):
    return classify_df(load_rows(path, decision), country, lid)


def reconstruct_exclude(country: str, src: Path):
    """For countries with no screened-EXCLUDE file: non-positives =
    <country>_ALL.xlsx rows whose id is NOT in <country>_INCLUDE.xlsx.
    Returns (df, note) or (None, reason)."""
    all_p = src / f"{country}_ALL.xlsx"
    inc_p = src / f"{country}_INCLUDE.xlsx"
    if not all_p.exists() or not inc_p.exists():
        return None, "missing _ALL or _INCLUDE"
    all_df = pd.read_excel(all_p).fillna("")
    inc_df = pd.read_excel(inc_p).fillna("")
    aid = _col(all_df, ["id", "video_id", "videoid"])
    iid = _col(inc_df, ["id", "video_id", "videoid"])
    if not aid or not iid:
        return None, "no id column in _ALL/_INCLUDE"
    inc_ids = set(inc_df[iid].astype(str))
    out = all_df[~all_df[aid].astype(str).isin(inc_ids)].reset_index(drop=True)
    note = f"{len(all_df)} ALL − {len(inc_ids)} INCLUDE = {len(out)} non-positive"
    return out, note


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".", help="folder with the screened workbooks")
    ap.add_argument("--only", default="", help="comma-separated country slugs "
                    "(default: the 13 targets)")
    ap.add_argument("--decision", default="INCLUDE",
                    choices=["INCLUDE", "EXCLUDE", "ALL", "include", "exclude", "all"],
                    help="which screened decision to language-ID (default INCLUDE). "
                         "EXCLUDE uses each country's *_screened.xlsx / *_ALL.xlsx.")
    ap.add_argument("--reconstruct-from-all", action="store_true",
                    help="for EXCLUDE: when a country has no screened-EXCLUDE file, "
                         "use its _ALL.xlsx minus _INCLUDE.xlsx ids (non-positives). "
                         "NOTE: includes videos that may never have been screened.")
    ap.add_argument("--enrich-from-all", action="store_true",
                    help="join description (text) + tags (keywords) from each "
                         "country's _ALL.xlsx by id, so the title-only screened "
                         "schema is classified on full title+description+tags. "
                         "Use this for uniform full-text language ID across countries.")
    ap.add_argument("--model", default="", help="path to GlotLID/lid.176 model")
    ap.add_argument("--out", default="language_identification_v2.xlsx")
    a = ap.parse_args()
    decision = a.decision.upper()

    targets = ([s.strip().lower() for s in a.only.split(",") if s.strip()]
               if a.only else DEFAULT_TARGETS)

    # resolve the model (script layer still works if this fails)
    lid = None
    mp = resolve_model(a.model)
    if mp:
        try:
            lid = LID(mp)
            print(f"model: {mp}")
        except Exception as e:
            print(f"warn: could not load model ({e}); "
                  f"running SCRIPT-LAYER ONLY (non-Latin langs fully covered, "
                  f"Latin rows -> und-Latn).", file=sys.stderr)
    else:
        print("warn: no model available; running SCRIPT-LAYER ONLY.", file=sys.stderr)

    src = Path(a.dir)
    # plan[slug] = ("file", path) | ("recon", df, note)
    plan = {}
    for slug in targets:
        p = find_source(slug, src, decision)
        if p:
            plan[slug] = ("file", p)
        elif decision == "EXCLUDE" and a.reconstruct_from_all:
            df, note = reconstruct_exclude(slug, src)
            if df is not None:
                plan[slug] = ("recon", df, note)

    missing = [t for t in targets if t not in plan]
    if missing:
        hint = ("" if a.reconstruct_from_all or decision != "EXCLUDE"
                else "  (try --reconstruct-from-all to use _ALL minus _INCLUDE)")
        print(f"note: no {decision} source for: {', '.join(missing)}{hint}",
              file=sys.stderr)
    if not plan:
        print(f"FATAL: no {decision} source workbooks found in {src.resolve()}",
              file=sys.stderr)
        sys.exit(1)

    details = []
    for slug in targets:
        if slug not in plan:
            continue
        kind = plan[slug][0]
        if kind == "file":
            df = load_rows(plan[slug][1], decision)
            srcinfo = plan[slug][1].name
        else:  # reconstructed non-positives
            df, note = plan[slug][1], plan[slug][2]
            srcinfo = f"RECONSTRUCTED ({note})"
        if a.enrich_from_all:
            df, ok = enrich_with_all(df, slug, src)
            srcinfo += "  +full-text" if ok else "  (NO _ALL — title only!)"
        print(f"  {slug}  <- {srcinfo} ...", flush=True)
        d = classify_df(df, slug, lid)
        details.append(d)
        n_mix = int(d["is_code_mixed"].sum())
        nd = int(d["has_desc"].sum()) if "has_desc" in d else 0
        print(f"    {len(d)} {decision} videos, {n_mix} code-mixed "
              f"({100*n_mix/max(len(d),1):.1f}%), {100*nd/max(len(d),1):.0f}% have description")

    detail = pd.concat(details, ignore_index=True)

    # long counts: country x final_lang
    long = (detail.groupby(["country", "final_lang"]).size()
            .reset_index(name="count")
            .sort_values(["country", "count"], ascending=[True, False]))

    # wide matrix: rows=country, cols=final_lang
    matrix = (detail.pivot_table(index="country", columns="final_lang",
                                 values="video_id", aggfunc="count", fill_value=0))
    matrix["TOTAL"] = matrix.sum(axis=1)

    # code-mix summary
    cm = (detail[detail["is_code_mixed"]]
          .groupby(["country", "mix_components"]).size()
          .reset_index(name="count")
          .sort_values(["country", "count"], ascending=[True, False]))
    cm_country = (detail.groupby("country")["is_code_mixed"]
                  .agg(["sum", "count"]).reset_index())
    cm_country["pct_code_mixed"] = (100 * cm_country["sum"]
                                    / cm_country["count"]).round(1)
    cm_country = cm_country.rename(columns={"sum": "n_code_mixed",
                                            "count": "n_include"})

    with pd.ExcelWriter(a.out, engine="openpyxl") as xw:
        matrix.to_excel(xw, sheet_name="counts_matrix")
        long.to_excel(xw, sheet_name="counts_by_country", index=False)
        cm_country.to_excel(xw, sheet_name="code_mix_rate", index=False)
        cm.to_excel(xw, sheet_name="code_mix_components", index=False)
        detail.to_excel(xw, sheet_name="detail", index=False)

    print(f"\nwrote {a.out}")
    print(f"  {len(detail)} videos across {detail['country'].nunique()} countries")
    print(f"  {int(detail['is_code_mixed'].sum())} code-mixed total")
    if lid is None:
        print("  (SCRIPT-LAYER ONLY — install GlotLID/fasttext for Latin-script "
              "disambiguation and Hinglish detection)")


if __name__ == "__main__":
    main()
