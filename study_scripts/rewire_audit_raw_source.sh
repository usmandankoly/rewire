#!/usr/bin/env bash
# =============================================================================
# REWIRE | raw-source traceability audit | 22 November 2026
# =============================================================================
# WHAT THIS DOES
#   Installs one read-only audit tool under REWIRE/audit/, proves it on this
#   machine, then runs it: it takes the three audit files of 22 November 2026
#   as the register of claims, finds the saved files each reported number was
#   computed from, fingerprints them, recomputes the number from the earliest
#   records it can reach, and writes one row per claim saying VERIFIED,
#   MISMATCH, NOT FOUND or NOT APPLICABLE.
#
# HOW IT READS THE SAMPLE AND THE SCORES
#   Through the project's own loaders: rewire.stages.analyse.videos_frame and
#   analyse.score_matrix, with rewire.config.load for the configuration, so the
#   frozen sample's real schema and the score matrix's part and mode come from
#   the project rather than from a file name. It puts REWIRE/code on the import
#   path itself; no PYTHONPATH is needed. Only those loaders are called: no
#   stage is executed and nothing that can reach a model provider is touched.
#   Every statistic is then recomputed with this tool's own arithmetic and
#   cross-checked against the project's own by_stratum. The registered
#   estimator itself is recomputed too, by calling
#   descriptives.class_frames and discrimination.observed_rate on those same
#   records, so a registered figure is reproduced rather than read.
#
# WHAT IT CHANGES
#   Only audit/raw_source_audit_20261122/ and the tool beside it. It opens
#   every project file read-only. It does not touch config/, code/,
#   artifacts/, tables/, results/, prompts/ or the freeze record, does not
#   amend the registered plan, does not import any stage that can send a
#   request to a model provider, and reruns no classification.
#
# WHAT IT WILL NOT TOUCH
#   cookies.txt, .env and anything whose name looks like a credential are
#   recorded by name, size and timestamp only: never opened, never hashed,
#   never printed. ~/Documents/youtube-screener beta is excluded from the
#   walk. Video text is never printed or copied: text columns are dropped the
#   moment a table is loaded.
#
# SAFE TO RE-RUN
#   Yes. It overwrites only its own outputs.
#
# USAGE
#   bash rewire_audit_raw_source.sh
#   PROJECT=~/Documents/REWIRE AUDIT_INPUTS=~/Documents/REWIRE/audit/inputs \
#     EXTRA_ROOTS="/mnt/archive_disk /srv/rewire_runs" HASH_ALL=1 \
#     bash rewire_audit_raw_source.sh
# =============================================================================
set -u

PROJECT="${PROJECT:-$HOME/Documents/REWIRE}"
AUDIT_DIR="$PROJECT/audit"
TOOL_DIR="$AUDIT_DIR/raw_source_audit_20261122"
AUDIT_INPUTS="${AUDIT_INPUTS:-$AUDIT_DIR/inputs}"
EXTRA_ROOTS="${EXTRA_ROOTS:-}"
HASH_ALL="${HASH_ALL:-}"

echo "=============================================================================="
echo "REWIRE raw-source traceability audit | install, prove, run | READ-ONLY"
echo "=============================================================================="
echo "  project      : $PROJECT"
echo "  audit inputs : $AUDIT_INPUTS"
echo "  outputs      : $TOOL_DIR"

if [ ! -d "$PROJECT" ]; then
  echo "  ! the project folder does not exist: $PROJECT"
  echo "    set PROJECT=/path/to/REWIRE and run again"
  exit 2
fi

PY=""
for candidate in "$PROJECT/.venv/bin/python" "$(command -v python3 || true)"; do
  if [ -n "$candidate" ] && [ -x "$candidate" ]; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then echo "  ! no python interpreter found"; exit 2; fi
echo "  interpreter  : $PY"
"$PY" - <<'PYCHECK'
import sys
print(f"  python       : {sys.version.split()[0]}")
try:
    import pandas, pyarrow
    print(f"  pandas       : {pandas.__version__} | pyarrow {pyarrow.__version__}")
except Exception as exc:
    print(f"  ! pandas or pyarrow missing ({exc.__class__.__name__}): parquet score "
          "tables cannot be read, and the audit will say so for every claim that "
          "needs them")
PYCHECK

mkdir -p "$TOOL_DIR"

replace_file() {
  # $1 = path. Writes stdin only when the content differs, so a re-run is quiet.
  local path="$1" tmp
  tmp="$(mktemp)"
  cat > "$tmp"
  if [ -f "$path" ] && cmp -s "$tmp" "$path"; then
    echo "  already identical: $path"
    rm -f "$tmp"
  else
    mv "$tmp" "$path"
    chmod 644 "$path"
    echo "  written: $path"
  fi
}

echo
echo "[1] Installing the tool"
replace_file "$TOOL_DIR/audit_discovery.py" <<'REWIRE_FILE_END'
#!/usr/bin/env python3
"""REWIRE raw-source traceability audit — discovery, recomputation and reporting.

WHAT THIS DOES
    Takes the three audit files of 22 November 2026 as the register of claims
    (999 rows: narrative numbers, Results table cells, Supplementary Table
    11-12 cells), finds on this machine the saved files each number was
    actually computed from, fingerprints them, recomputes the number from the
    earliest records it can reach, and reports VERIFIED, MISMATCH or NOT FOUND
    for every row.

HOW IT READS THE PRIMARY RECORDS
    Through the project's own loaders, analyse.videos_frame and
    analyse.score_matrix, with config.load for the configuration. The frozen
    sample's schema is the project's, and mapping a reference label is the
    project's decision, not this tool's: if those loaders cannot be imported,
    this audit recomputes nothing and says so rather than guessing a schema.
    Every statistic here is then computed from the records they return, with
    this tool's own arithmetic, and checked against the project's own
    by_stratum as a second opinion.

WHAT IT CHANGES
    Nothing outside its own output folder. It opens every project file
    read-only, writes only under --out (which must sit inside an "audit"
    folder), never reruns a classification, never touches config/, code/,
    artifacts/, tables/, results/ or the freeze record, and imports no stage
    that can send a request to a model provider.

WHAT IT REFUSES TO TOUCH
    cookies.txt, .env and anything whose name looks like a credential are
    recorded by name, size and timestamp only: never opened, never hashed,
    never printed. The old project folder "youtube-screener beta" is excluded
    from the walk. Video text (transcripts, titles, descriptions, tags) is
    never printed or copied: text columns are dropped the moment a table is
    loaded, and the report carries numbers, paths and hashes only.

SAFE TO RE-RUN
    Yes. Each run writes into --out, overwriting its own previous outputs.
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as _dt
import hashlib
import io
import json
import math
import os
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

VERSION = "audit_discovery 3.0 (2026-11-22)"

# --------------------------------------------------------------------------
# SECTION 1 -- safety
# --------------------------------------------------------------------------

# Never opened, never hashed, never printed. Matched case-insensitively on the
# file name alone, so a copy under any folder is caught too.
SENSITIVE_NAMES = (
    "cookies.txt",
    "cookie.txt",
    ".env",
    ".env.openai.backup",
)
SENSITIVE_PATTERNS = (
    r"cookie",
    r"(^|[^a-z])env($|\.)",
    r"secret",
    r"token",
    r"credential",
    r"password",
    r"api[_-]?key",
    r"\.pem$",
    r"\.key$",
    r"id_rsa",
)

# Directories never walked. The old project is out of bounds; the rest are
# bulk or machine-generated trees that hold no claim evidence.
EXCLUDED_DIR_NAMES = (
    "youtube-screener beta",
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ipynb_checkpoints",
    "site-packages",
)

# Walked and listed, but not hashed unless --hash-all: bulk media and audio.
BULK_DIR_NAMES = ("audio", "media", "video", "wav", "mp3", "downloads")

# Column names whose contents are video text or anything else that must not
# leave the machine. Dropped immediately after a table is loaded.
TEXT_COLUMNS = (
    "transcript", "transcript_text", "text", "title", "description", "tags",
    "caption", "captions", "segments", "raw", "response", "output",
    "completion", "message", "prompt_text", "cue", "cue_text", "url",
    "video_url", "channel_title", "channel_name", "author", "uploader",
)

HASH_CAP_BYTES = 512 * 1024 * 1024


def looks_sensitive(name: str) -> bool:
    low = name.lower()
    if low in SENSITIVE_NAMES:
        return True
    return any(re.search(p, low) for p in SENSITIVE_PATTERNS)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def drop_text_columns(frame):
    """Remove every column that could carry video text, in place of a copy."""
    keep = [c for c in frame.columns
            if str(c).strip().lower() not in TEXT_COLUMNS]
    dropped = [str(c) for c in frame.columns if c not in keep]
    return frame[keep], dropped


class Log:
    """Writes everything to a file and only what is asked to the terminal."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = open(path, "w", encoding="utf-8")
        self.started = _dt.datetime.now(_dt.timezone.utc)

    def write(self, line: str = "") -> None:
        self.fh.write(line + "\n")
        self.fh.flush()

    def say(self, line: str = "") -> None:
        print(line, flush=True)
        self.write(line)

    def close(self) -> None:
        self.write(f"# finished {_dt.datetime.now(_dt.timezone.utc).isoformat()}")
        self.fh.close()


# --------------------------------------------------------------------------
# SECTION 2 -- xlsx read and write with the standard library only
# --------------------------------------------------------------------------

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_RELNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _col_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch.upper()) - 64)
    return n - 1


def read_xlsx(path: Path) -> "dict[str, list[list[str]]]":
    """Every sheet as a list of rows of strings. Formulas give cached values."""
    out: "dict[str, list[list[str]]]" = {}
    with zipfile.ZipFile(path) as zf:
        shared: "list[str]" = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{_NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        target = {r.get("Id"): r.get("Target") for r in rels}
        for sheet in wb.find(f"{_NS}sheets"):
            name = sheet.get("name")
            rid = sheet.get(f"{_RELNS}id")
            part = target.get(rid, "")
            if part.startswith("/"):
                part = part[1:]
            elif not part.startswith("xl/"):
                part = "xl/" + part
            if part not in zf.namelist():
                out[name] = []
                continue
            rows: "list[list[str]]" = []
            sroot = ET.fromstring(zf.read(part))
            data = sroot.find(f"{_NS}sheetData")
            if data is None:
                out[name] = []
                continue
            for row in data.findall(f"{_NS}row"):
                cells: "list[str]" = []
                for cell in row.findall(f"{_NS}c"):
                    idx = _col_index(cell.get("r", "A1"))
                    while len(cells) <= idx:
                        cells.append("")
                    kind = cell.get("t")
                    if kind == "inlineStr":
                        is_el = cell.find(f"{_NS}is")
                        value = "".join(t.text or "" for t in is_el.iter(f"{_NS}t")) if is_el is not None else ""
                    else:
                        v = cell.find(f"{_NS}v")
                        value = v.text if (v is not None and v.text is not None) else ""
                        if kind == "s" and value != "":
                            try:
                                value = shared[int(value)]
                            except (ValueError, IndexError):
                                value = ""
                    cells[idx] = value
                rows.append(cells)
            out[name] = rows
    return out


def _esc(text: str) -> str:
    out = (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
           .replace('"', "&quot;"))
    return "".join(ch for ch in out
                   if ch >= " " or ch in "\t\n" or ord(ch) > 0x7F)


def write_xlsx(path: Path, sheets: "dict[str, list[list[str]]]") -> None:
    """Minimal but valid xlsx: one sheet per key, every cell an inline string."""
    safe_names, seen = [], set()
    for name in sheets:
        clean = re.sub(r"[\[\]\*/\\\?:]", "-", str(name))[:31] or "Sheet"
        base, n = clean, 2
        while clean.lower() in seen:
            clean = f"{base[:28]}_{n}"
            n += 1
        seen.add(clean.lower())
        safe_names.append(clean)

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            + "".join(
                f'<Override PartName="/xl/worksheets/sheet{i+1}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                for i in range(len(safe_names)))
            + "</Types>")
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>')
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            + "".join(f'<sheet name="{_esc(n)}" sheetId="{i+1}" r:id="rId{i+1}"/>'
                      for i, n in enumerate(safe_names))
            + "</sheets></workbook>")
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(
                f'<Relationship Id="rId{i+1}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                f'Target="worksheets/sheet{i+1}.xml"/>' for i in range(len(safe_names)))
            + "</Relationships>")
        for i, name in enumerate(safe_names):
            rows = sheets[list(sheets.keys())[i]]
            body = io.StringIO()
            body.write('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                       '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                       "<sheetData>")
            for r, row in enumerate(rows, start=1):
                body.write(f'<row r="{r}">')
                for c, value in enumerate(row):
                    if value is None or value == "":
                        continue
                    ref = ""
                    n = c + 1
                    while n:
                        n, rem = divmod(n - 1, 26)
                        ref = chr(65 + rem) + ref
                    body.write(f'<c r="{ref}{r}" t="inlineStr"><is><t xml:space="preserve">'
                               f"{_esc(str(value))}</t></is></c>")
                body.write("</row>")
            body.write("</sheetData></worksheet>")
            zf.writestr(f"xl/worksheets/sheet{i+1}.xml", body.getvalue())


# --------------------------------------------------------------------------
# SECTION 3 -- numbers as printed
# --------------------------------------------------------------------------

MINUS = "−"
NUMBER_RE = re.compile(r"[+\-−]?\d[\d,]*(?:\.\d+)?")


def parse_number(text):
    """One printed number as a float, or None. Keeps the printed precision."""
    if text is None:
        return None
    s = str(text).strip().replace(MINUS, "-").replace(",", "").replace("%", "")
    s = s.strip("()[]  ")
    if s in ("", "-", "+", "nan", "None", "NA", "n/a"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def decimals_of(text) -> int:
    s = str(text).replace(MINUS, "-")
    m = re.search(r"\.(\d+)", s)
    return len(m.group(1)) if m else 0


def numbers_in(text):
    if text is None:
        return []
    return [n for n in (parse_number(t) for t in NUMBER_RE.findall(str(text)))
            if n is not None]


def same_number(printed, recomputed, printed_text=None) -> bool:
    """Equal at the precision the manuscript printed, with a rounding margin."""
    if printed is None or recomputed is None:
        return False
    dp = decimals_of(printed_text if printed_text is not None else printed)
    tol = 0.5 * (10 ** -dp) + 1e-12
    return abs(float(printed) - float(recomputed)) <= tol


# Words that may stand between two numbers of one printed quantity. Anything
# else alphabetic means the cell holds a label, not a measurement.
JOINING_WORDS = {"", "against", "to", "of", "per", "and", "vs", "versus", "x",
                 "by", "out", "in", "from", "or", "each", "about", "around"}

DATE_SPAN = re.compile(
    r"\b(\d{1,2})(?:\s*(?:and|to|–|-)\s*(\d{1,2}))?\s+"
    r"(January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+((?:19|20)\d{2})\b", re.I)
MONTH_FIRST = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b", re.I)
ISO_DATE = re.compile(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b")


def date_tokens(sentence: str) -> "set[str]":
    """Every number that is part of a date in this sentence."""
    out: "set[str]" = set()
    text = sentence or ""
    for rx in (DATE_SPAN, MONTH_FIRST, ISO_DATE):
        for m in rx.finditer(text):
            for g in m.groups():
                if g and re.fullmatch(r"\d+", str(g)):
                    out.add(str(int(g)))
    return out


def classify_printed(text) -> "tuple[str, list[float]]":
    """What kind of thing a printed cell or token is, and its numbers.

    "none"    no number at all
    "label"   a name or a word, such as a classifier name or "not held"
    "single"  one number
    "pair"    two numbers joined by a word this project uses, or a ratio
    "interval" a bracketed pair
    "multi"   three or more numbers of one quantity
    """
    s = ("" if text is None else str(text)).strip()
    if not s:
        return "none", []
    values = numbers_in(s)
    if not values:
        return "none", []
    residue = NUMBER_RE.sub(" ", s.replace(MINUS, "-"))
    residue = re.sub(r"[\[\]\(\),;:/%±×–—\-\+\. ]", " ", residue)
    words = [w.lower() for w in residue.split()]
    if any(w not in JOINING_WORDS for w in words):
        return "label", values
    if len(values) == 1:
        return "single", values
    if s.startswith(("[", "(")) and len(values) == 2:
        return "interval", values
    if len(values) == 2:
        return "pair", values
    return "multi", values


def fmt(value, dp=4) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    return f"{value:.{dp}f}"

# --------------------------------------------------------------------------
# SECTION 4 -- discovery: where the files are, and what they are
# --------------------------------------------------------------------------

class Index:
    """Every candidate evidence file found, with its fingerprint."""

    def __init__(self, log: Log, hash_all: bool = False):
        self.log = log
        self.hash_all = hash_all
        self.records: "dict[str, dict]" = {}
        self.dirs_searched: "list[str]" = []
        self.dirs_skipped: "list[tuple[str, str]]" = []
        self.sensitive: "list[dict]" = []

    def walk(self, root: Path) -> None:
        root = root.resolve()
        if not root.exists():
            self.dirs_skipped.append((str(root), "does not exist on this machine"))
            return
        if not root.is_dir():
            self.consider(root)
            return
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            here = Path(dirpath)
            pruned = []
            for d in list(dirnames):
                if d in EXCLUDED_DIR_NAMES or d.startswith(".") and d not in (".github",):
                    pruned.append(d)
            for d in pruned:
                dirnames.remove(d)
                self.dirs_skipped.append((str(here / d), "excluded directory"))
            self.dirs_searched.append(str(here))
            bulk = here.name.lower() in BULK_DIR_NAMES
            for name in filenames:
                self.consider(here / name, bulk=bulk)

    def consider(self, path: Path, bulk: bool = False) -> None:
        key = str(path)
        if key in self.records:
            return
        name = path.name
        try:
            stat = path.stat()
        except OSError as exc:
            self.dirs_skipped.append((key, f"cannot stat: {exc.__class__.__name__}"))
            return
        if looks_sensitive(name):
            entry = {"path": key, "name": name, "bytes": stat.st_size,
                     "mtime": _dt.datetime.fromtimestamp(
                         stat.st_mtime, _dt.timezone.utc).isoformat(),
                     "sha256": "", "hashed": "no",
                     "note": "EXCLUDED BY POLICY: not opened, not hashed"}
            self.sensitive.append(entry)
            self.records[key] = entry
            return
        digest, hashed, note = "", "no", ""
        if self.hash_all or (not bulk and stat.st_size <= HASH_CAP_BYTES):
            try:
                digest, hashed = sha256_of(path), "yes"
            except OSError as exc:
                note = f"cannot read: {exc.__class__.__name__}"
        else:
            note = ("bulk folder, not hashed (use --hash-all)" if bulk
                    else f"larger than {HASH_CAP_BYTES} bytes, not hashed (use --hash-all)")
        self.records[key] = {
            "path": key, "name": name, "bytes": stat.st_size,
            "mtime": _dt.datetime.fromtimestamp(stat.st_mtime,
                                                _dt.timezone.utc).isoformat(),
            "sha256": digest, "hashed": hashed, "note": note}

    def find(self, pattern: str, prefer: "list[str]" = ()) -> "list[dict]":
        rx = re.compile(pattern, re.IGNORECASE)
        hits = [r for r in self.records.values()
                if rx.search(r["name"]) and not r["note"].startswith("EXCLUDED")]

        def rank(rec):
            p = rec["path"]
            score = 0
            for i, pref in enumerate(prefer):
                if pref and pref in p:
                    score -= (len(prefer) - i) * 10
            if re.search(r"(archive|backup|old|copy|\bbak\b|20\d{6})", p, re.I):
                score += 5
            score += p.count(os.sep) * 0.01
            return (score, p)

        return sorted(hits, key=rank)


DATASETS = {
    # logical name            filename pattern
    "composition_strata":     r"^composition_strata\.csv$",
    "composition_contrast":   r"^composition_contrast\.csv$",
    "composition_language":   r"^composition_language\.csv$",
    "sample_characteristics": r"^sample_characteristics\.csv$",
    "operational":            r"^operational\.csv$",
    "operational_queue":      r"^operational_queue\.csv$",
    "selective":              r"^selective.*\.(csv|json)$",
    "recall_family":          r"^recall_family.*\.(csv|json)$",
    "analysis_json":          r"^analysis_.*\.json$",
    "composition_json":       r"^composition_.*\.json$",
    "operational_json":       r"^operational_.*\.json$",
    "scores":                 r"^scores_.*\.(parquet|csv)$",
    "calls":                  r"^calls_.*\.(jsonl|json)$",
    "analysis_config":        r"^analysis\.ya?ml$",
    "frame_config":           r"^frame\.ya?ml$",
    "paths_config":           r"^paths\.ya?ml$",
    "prompts_config":         r"^templates\.ya?ml$",
    "freeze":                 r"^(freeze|fingerprints).*\.(json|csv|txt)$",
    "amendments":             r"^(amendment|amendments).*\.(json|jsonl|csv|md)$",
}


def tiny_yaml(path: Path) -> dict:
    """Flat and one-level-nested "key: value" maps. Enough for config lookups.

    Used only when PyYAML is absent. Anything it cannot parse is reported
    rather than guessed.
    """
    out: dict = {}
    stack = [(0, out)]
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        line = raw.strip()
        if line.startswith("- "):
            continue
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip().strip("'\"")
        while stack and indent < stack[-1][0]:
            stack.pop()
        if not stack:
            stack = [(0, out)]
        parent = stack[-1][1]
        if value == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent + 2, child))
        else:
            if re.fullmatch(r"[+\-]?\d+", value):
                parent[key] = int(value)
            elif re.fullmatch(r"[+\-]?\d*\.\d+(e[+\-]?\d+)?", value, re.I):
                parent[key] = float(value)
            elif value.lower() in ("true", "false"):
                parent[key] = value.lower() == "true"
            else:
                parent[key] = value
    return out


def load_yaml(path: Path) -> dict:
    try:
        import yaml  # type: ignore
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return tiny_yaml(path)


# --------------------------------------------------------------------------
# SECTION 5 -- the primary records, and the numbers recomputed from them
# --------------------------------------------------------------------------

POSITIVE_WORDS = ("positive", "pos", "1", "true", "eligible", "yes")
NEGATIVE_WORDS = ("negative", "neg", "0", "false", "ineligible", "no")


class Primary:
    """The sample and the per-video scores, as saved on this machine.

    Nothing about the schema is assumed: every column is identified at
    runtime and what was found is reported. If a needed column cannot be
    identified the dataset is marked unusable and every claim that depends on
    it becomes NOT FOUND with the schema that was seen.
    """

    def __init__(self, log: Log, index: Index, prompts: "list[str]"):
        self.log = log
        self.index = index
        self.prompts = list(prompts)
        self.sample = None
        self.sample_path = None
        self.sample_schema: "list[str]" = []
        self.scores: "dict[str, object]" = {}
        self.score_paths: "dict[str, str]" = {}
        self.score_schema: "dict[str, list[str]]" = {}
        self.problems: "list[str]" = []
        self.cells = None          # per model, prompt, stratum
        self.pd = None
        self.project_api = {}
        self.paths_cfg: dict = {}
        self.settings: dict = {}
        self.frame_cfg: dict = {}
        self.study_cfg: dict = {}
        self.models: "list[str]" = []
        self.part = None
        self.mode = None
        self.sample_note = ""
        self.loaded_with_project_code = False
        self.cross_check = ""
        self.videos_full = None
        self.registered: "dict[tuple[str, str], dict]" = {}
        self.registered_note = "not run"

    # -- the project's own loaders ----------------------------------------
    def from_project(self, project: Path, models_wanted=()) -> bool:
        """Load the sample and the score matrices with the project's own code.

        This is the only correct way to read the frozen sample: its schema is
        the project's, not this tool's, and the score matrix has parts and
        modes that a file name does not reveal. Only the loaders are used --
        analyse.videos_frame and analyse.score_matrix -- plus config.load.
        No stage is executed, nothing that can reach a model provider is
        called, and every statistic in this audit is computed below from the
        records they return, not taken from the project's own statistics.
        """
        code = project / "code"
        if not (code / "rewire").is_dir():
            self.problems.append(f"no rewire package under {code}")
            return False
        if str(code) not in sys.path:
            sys.path.insert(0, str(code))
        try:
            from rewire import config as rconfig           # noqa: PLC0415
            from rewire.stages import analyse              # noqa: PLC0415
        except Exception as exc:
            self.problems.append(
                f"the project's loaders could not be imported ({exc.__class__.__name__}: "
                f"{exc}); nothing was recomputed from the per-video records")
            return False
        self.project_api = {"analyse": analyse, "config": rconfig}
        try:
            cfg_dir = project / "config"
            self.paths_cfg = rconfig.load("paths", cfg_dir)
            self.settings = rconfig.load("analysis", cfg_dir)
            self.frame_cfg = rconfig.load("frame", cfg_dir)
            try:
                self.study_cfg = rconfig.load("study", cfg_dir)
            except Exception:
                self.study_cfg = {}
            models = list(models_wanted) or list(
                rconfig.load("models", cfg_dir)["order"])
        except Exception as exc:
            self.problems.append(f"a configuration file could not be read "
                                 f"({exc.__class__.__name__}: {exc})")
            return False
        self.models = models
        try:
            videos, note = analyse.videos_frame(project, self.paths_cfg,
                                                self.frame_cfg, self.settings)
        except Exception as exc:
            self.problems.append(f"analyse.videos_frame failed "
                                 f"({exc.__class__.__name__}: {exc})")
            return False
        self.sample_schema = [str(c) for c in videos.columns]
        keep = [c for c in ("video_id", "stratum", "label", "channel_id", "country",
                            "language") if c in videos.columns]
        if "video_id" not in keep or "label" not in keep or "stratum" not in keep:
            self.problems.append("analyse.videos_frame returned no video_id, label or "
                                 "stratum column; columns: " + ", ".join(self.sample_schema))
            return False
        table = videos[keep].copy()
        table["is_positive"] = table["label"].map(
            lambda v: True if v in (1, True) else (False if v in (0, False)
                                                   else self._positive(v)))
        if table["is_positive"].isna().any():
            unknown = sorted({str(v) for v in
                              table.loc[table["is_positive"].isna(), "label"].unique()})[:5]
            self.problems.append("the label column holds values this audit cannot read as "
                                 "positive or negative: " + ", ".join(unknown))
            return False
        self.sample = table
        self.videos_full = videos
        self.sample_path = self._sample_path(project)
        self.sample_note = str(note) if note is not None else ""
        self.part = getattr(analyse, "MAIN_PART", None)
        self.mode = getattr(analyse, "MAIN_MODE", None)
        self.log.write(f"    videos_frame: rows={len(table)} columns={self.sample_schema}")
        self.log.write(f"    MAIN_PART={self.part!r} MAIN_MODE={self.mode!r}")
        for model in models:
            try:
                matrix, mnote = analyse.score_matrix(project, self.paths_cfg, model,
                                                     self.part, self.mode)
            except Exception as exc:
                self.problems.append(f"{model}: analyse.score_matrix failed "
                                     f"({exc.__class__.__name__}: {exc})")
                continue
            self.scores[model] = matrix
            self.score_schema[model] = [str(c) for c in matrix.columns]
            self.score_paths[model] = self._score_path(project, model, mnote)
            self.log.write(f"    score_matrix: {model} rows={len(matrix)} "
                           f"prompts={sorted(str(c) for c in matrix.columns)} "
                           f"note={str(mnote)[:120]}")
        if not self.scores:
            self.problems.append("no classifier's score matrix could be loaded")
            return False
        self.loaded_with_project_code = True
        return True

    def _sample_path(self, project: Path) -> str:
        """The file the project's own paths configuration points the sample at."""
        for key in ("sample", "final_sample", "sample_file", "videos"):
            value = (self.paths_cfg or {}).get(key)
            if isinstance(value, str) and value:
                candidate = (project / value) if not value.startswith("/") else Path(value)
                if candidate.is_file():
                    return str(candidate.resolve())
                if candidate.is_dir():
                    return str(candidate.resolve())
        hits = self.index.find(r"^(final_sample|sample)\.(csv|parquet)$",
                               prefer=[str(project)])
        return hits[0]["path"] if hits else ""

    def _score_path(self, project: Path, model: str, note) -> str:
        text = str(note) if note is not None else ""
        if text and ("/" in text) and Path(text.strip()).is_file():
            return str(Path(text.strip()).resolve())
        pattern = r"^scores_" + re.escape(model) + r"\b.*\.(parquet|csv)$"
        hits = self.index.find(pattern, prefer=[str(project)])
        if self.part:
            exact = [h for h in hits if str(self.part) in h["name"]]
            if exact:
                return exact[0]["path"]
        return hits[0]["path"] if hits else ""

    # -- loading ----------------------------------------------------------
    def _pandas(self):
        if self.pd is None:
            import pandas as pd  # noqa: PLC0415
            self.pd = pd
        return self.pd

    def _read_table(self, path: Path):
        pd = self._pandas()
        if path.suffix.lower() in (".parquet", ".pq"):
            return pd.read_parquet(path)
        if path.suffix.lower() in (".csv", ".tsv"):
            sep = "\t" if path.suffix.lower() == ".tsv" else ","
            return pd.read_csv(path, sep=sep)
        if path.suffix.lower() == ".json":
            return pd.read_json(path)
        raise ValueError(f"unsupported table type {path.suffix}")

    def _column(self, frame, candidates, required=True, what=""):
        lower = {str(c).strip().lower(): c for c in frame.columns}
        for cand in candidates:
            if cand in lower:
                return lower[cand]
        for cand in candidates:
            for low, orig in lower.items():
                if cand in low:
                    return orig
        if required:
            self.problems.append(
                f"no column for {what or candidates[0]}; columns seen: "
                + ", ".join(str(c) for c in frame.columns))
        return None

    @staticmethod
    def _positive(value):
        s = str(value).strip().lower()
        if s in POSITIVE_WORDS:
            return True
        if s in NEGATIVE_WORDS:
            return False
        return None

    # -- recomputation ----------------------------------------------------
    def build_cells(self) -> None:
        """recall and specificity per model, prompt and stratum, from scratch.

        Independent arithmetic, not a call into the project's own analysis
        code: recall is positives classified positive over positives that
        were answered; specificity is negatives not classified positive over
        negatives that were answered. A missing cell is a call that was not
        answered and is left out of its denominator.
        """
        if self.sample is None or not self.scores:
            return
        pd = self._pandas()
        rows = []
        sample = self.sample.set_index("video_id")
        for model, wide in self.scores.items():
            joined = sample.join(wide, how="left")
            for stratum, block in joined.groupby("stratum", sort=True):
                pos = block[block["is_positive"] == True]   # noqa: E712
                neg = block[block["is_positive"] == False]  # noqa: E712
                for prompt in wide.columns:
                    p, n = pos[prompt], neg[prompt]
                    ans_p, ans_n = int(p.notna().sum()), int(n.notna().sum())
                    tp = float(p.sum(skipna=True))
                    fp = float(n.sum(skipna=True))
                    rows.append({
                        "model": model, "prompt": str(prompt), "stratum": stratum,
                        "country": str(stratum).split(":")[0],
                        "language": ("English" if str(stratum).lower().endswith("english")
                                     else "local"),
                        "n_positives": int(len(pos)), "n_negatives": int(len(neg)),
                        "answered_positives": ans_p, "answered_negatives": ans_n,
                        "true_positives": tp, "false_positives": fp,
                        "recall": (tp / ans_p) if ans_p else float("nan"),
                        "specificity": ((ans_n - fp) / ans_n) if ans_n else float("nan"),
                    })
        self.cells = pd.DataFrame(rows)

    def spread(self, model: str, prompt: str) -> dict:
        """lowest, median, highest, range and population s.d. over the strata."""
        if self.cells is None or self.cells.empty:
            return {}
        block = self.cells[(self.cells["model"] == model)
                           & (self.cells["prompt"] == prompt)]
        values = block["recall"].dropna()
        if values.empty:
            return {}
        return {"strata": int(values.size), "lowest": float(values.min()),
                "median": float(values.median()), "highest": float(values.max()),
                "range": float(values.max() - values.min()),
                "s.d.": float(values.std(ddof=0))}

    def language_gap(self, model: str, prompt: str) -> dict:
        """local minus English, taken within a country then averaged."""
        if self.cells is None or self.cells.empty:
            return {}
        block = self.cells[(self.cells["model"] == model)
                           & (self.cells["prompt"] == prompt)]
        if block.empty:
            return {}
        wide = block.pivot_table(index="country", columns="language",
                                 values=["recall", "specificity"], aggfunc="mean")
        if ("recall", "English") not in wide or ("recall", "local") not in wide:
            return {}
        paired = wide.dropna()
        if paired.empty:
            return {}
        return {
            "countries": int(len(paired)),
            "recall gap": float((paired[("recall", "local")]
                                 - paired[("recall", "English")]).mean()),
            "specificity gap": float((paired[("specificity", "local")]
                                      - paired[("specificity", "English")]).mean()),
        }

    def contrast(self, model: str, arm: str, baseline: str) -> dict:
        """One contrast over the strata: medians and ranges of the changes."""
        if self.cells is None or self.cells.empty:
            return {}
        a = self.cells[(self.cells["model"] == model) & (self.cells["prompt"] == arm)]
        b = self.cells[(self.cells["model"] == model) & (self.cells["prompt"] == baseline)]
        if a.empty or b.empty:
            return {}
        merged = a.merge(b, on="stratum", suffixes=("_arm", "_base"))
        rec = merged["recall_arm"] - merged["recall_base"]
        spec = merged["specificity_arm"] - merged["specificity_base"]
        return {"strata": int(len(merged)),
                "recall change median": float(rec.median()),
                "recall change lowest": float(rec.min()),
                "recall change highest": float(rec.max()),
                "specificity change median": float(spec.median()),
                "specificity change lowest": float(spec.min()),
                "specificity change highest": float(spec.max())}

    def contrast_cells(self, arm: str, baseline: str, model: str = "") -> dict:
        """One contrast over every model-by-stratum cell, as Table 9 reports it.

        The share is each stratum's share of the reference positives that
        survive under a prompt, so a uniform loss leaves it unchanged.
        """
        if self.cells is None or self.cells.empty:
            return {}
        pd = self._pandas()
        frames = []
        models = [model] if model else sorted(self.cells["model"].unique())
        for m in models:
            a = self.cells[(self.cells["model"] == m) & (self.cells["prompt"] == arm)].copy()
            b = self.cells[(self.cells["model"] == m) & (self.cells["prompt"] == baseline)].copy()
            if a.empty or b.empty:
                continue
            for frame in (a, b):
                total = frame["true_positives"].sum()
                frame["share"] = (frame["true_positives"] / total) if total else float("nan")
            merged = a.merge(b, on="stratum", suffixes=("_arm", "_base"))
            merged["model"] = m
            frames.append(merged)
        if not frames:
            return {}
        merged = pd.concat(frames, ignore_index=True)
        rec = merged["recall_arm"] - merged["recall_base"]
        spec = merged["specificity_arm"] - merged["specificity_base"]
        share = merged["share_arm"] - merged["share_base"]
        return {
            "cells": int(len(merged)),
            "recall change median": float(rec.median()),
            "recall change lowest": float(rec.min()),
            "recall change highest": float(rec.max()),
            "recall change s.d.": float(rec.std(ddof=0)),
            "specificity change median": float(spec.median()),
            "specificity change lowest": float(spec.min()),
            "specificity change highest": float(spec.max()),
            "specificity change s.d.": float(spec.std(ddof=0)),
            "share change lowest": float(share.min()),
            "share change highest": float(share.max()),
            "share change s.d.": float(share.std(ddof=0)),
        }

    def pooled_difference(self, model: str, arm: str, baseline: str) -> dict:
        """Pooled recall and specificity differences for one classifier.

        Unweighted over the strata of this classifier: every answered call
        counts once. The registered estimate may weight by channel, so a
        difference here is reported as a cross-check, never as a refutation.
        """
        a, b = self.pooled(model, arm), self.pooled(model, baseline)
        if not a or not b:
            return {}
        return {"recall difference": a["recall"] - b["recall"],
                "specificity change": a["specificity"] - b["specificity"],
                "selected difference": a["selected"] - b["selected"],
                "true positives difference": a["true_positives"] - b["true_positives"],
                "false positives difference": a["false_positives"] - b["false_positives"]}

    def build_registered(self) -> None:
        """The registered estimator itself, called on the primary records.

        rewire.analysis.descriptives.class_frames builds the per-class frames
        the registered analysis uses, and
        rewire.analysis.discrimination.observed_rate is the estimator it reads
        a rate with. Calling them here is not the same as reading a saved
        statistic: the inputs are the sample and the score matrix, and the
        number comes out of the project's own estimator rather than out of a
        table it wrote earlier. Both are read-only and neither sends a call.
        """
        if not self.loaded_with_project_code or self.videos_full is None:
            self.registered_note = "not run: the primary records were not loaded"
            return
        try:
            from rewire.analysis.descriptives import (NEGATIVE, POSITIVE,   # noqa: PLC0415
                                                      class_frames)
            from rewire.analysis.discrimination import observed_rate       # noqa: PLC0415
        except Exception as exc:
            self.registered_note = (f"not run: {exc.__class__.__name__}: {exc}")
            return
        seed = (self.study_cfg or {}).get("seed")
        done = 0
        for model, matrix in self.scores.items():
            try:
                strata, per_class = class_frames(self.videos_full, matrix,
                                                 self.settings, seed)
                positives, negatives = per_class[POSITIVE], per_class[NEGATIVE]
                n_strata = len(strata)
            except Exception as exc:
                self.problems.append(f"{model}: class_frames failed "
                                     f"({exc.__class__.__name__}: {exc})")
                continue
            for prompt in matrix.columns:
                try:
                    hit = float(observed_rate(positives, str(prompt), n_strata))
                    false_alarm = float(observed_rate(negatives, str(prompt), n_strata))
                except Exception as exc:
                    self.problems.append(f"{model}/{prompt}: observed_rate failed "
                                         f"({exc.__class__.__name__}: {exc})")
                    continue
                self.registered[(model, str(prompt))] = {
                    "recall registered": hit,
                    "specificity registered": 1.0 - false_alarm,
                    "n_strata": n_strata,
                    "n_positives": int(positives["n"]),
                    "n_negatives": int(negatives["n"])}
                done += 1
        self.registered_note = (
            f"{done} model-by-prompt rates recomputed with the project's own "
            f"estimator (descriptives.class_frames, discrimination.observed_rate)"
            if done else "not run: no rate could be recomputed")

    def rates(self, model: str, prompt: str) -> dict:
        """Recall and specificity under both weightings the project uses.

        Pooled counts every answered call once. Equal stratum is the mean of
        the stratum rates, which is what the registered estimator uses
        (rewire.analysis.discrimination.observed_rate divides by the number of
        strata). Both are computed here from the per-video records, so neither
        is taken from the project's own statistics.
        """
        if self.cells is None or self.cells.empty:
            return {}
        block = self.cells[(self.cells["model"] == model)
                           & (self.cells["prompt"] == prompt)]
        if block.empty:
            return {}
        ap = float(block["answered_positives"].sum())
        an = float(block["answered_negatives"].sum())
        tp = float(block["true_positives"].sum())
        fp = float(block["false_positives"].sum())
        return {
            "strata": int(len(block)),
            "recall pooled": (tp / ap) if ap else float("nan"),
            "specificity pooled": ((an - fp) / an) if an else float("nan"),
            "recall equal stratum": float(block["recall"].mean(skipna=True)),
            "specificity equal stratum": float(block["specificity"].mean(skipna=True)),
            **{k: v for k, v in (self.registered.get((model, prompt)) or {}).items()
               if k.endswith("registered")},
            "answered_positives": ap, "answered_negatives": an,
            "true_positives": tp, "false_positives": fp,
        }

    def difference(self, model: str, arm: str, baseline: str) -> dict:
        """The arm-minus-baseline differences, under both weightings."""
        a, b = self.rates(model, arm), self.rates(model, baseline)
        if not a or not b:
            return {}
        out = {}
        for weight in ("registered", "equal stratum", "pooled"):
            if f"recall {weight}" not in a or f"recall {weight}" not in b:
                continue
            out[f"recall difference {weight}"] = (a[f"recall {weight}"]
                                                 - b[f"recall {weight}"])
            out[f"specificity change {weight}"] = (a[f"specificity {weight}"]
                                                  - b[f"specificity {weight}"])
        out["answered_positives"] = a["answered_positives"]
        out["answered_negatives"] = a["answered_negatives"]
        return out

    def operating(self, model: str, prompt: str, prevalence: float, per: int) -> dict:
        """What one arm does to a queue of `per` videos at this prevalence.

        The arithmetic of rewire.analysis.operational.operating_counts,
        written out here and fed with rates recomputed from the per-video
        records: positives = per x prevalence, found = positives x recall,
        false positives = per x (1 - prevalence) x (1 - specificity).
        """
        out = {}
        rates = self.rates(model, prompt)
        if not rates:
            return out
        for weight in ("registered", "equal stratum", "pooled"):
            if f"recall {weight}" not in rates:
                continue
            recall = rates[f"recall {weight}"]
            specificity = rates[f"specificity {weight}"]
            positives = per * prevalence
            found = positives * recall
            false_positives = per * (1.0 - prevalence) * (1.0 - specificity)
            reviewed = found + false_positives
            out[f"reviewed {weight}"] = reviewed
            out[f"found {weight}"] = found
            out[f"missed {weight}"] = positives - found
            out[f"false positives {weight}"] = false_positives
            out[f"precision {weight}"] = (found / reviewed) if reviewed > 0 else float("nan")
        return out

    def verify_against_project(self) -> str:
        """Check this audit's own per-stratum arithmetic against the module's.

        Not a substitute for the recomputation: a second opinion on it. If the
        two disagree the audit says so rather than reporting either as proven.
        """
        if not self.loaded_with_project_code or self.cells is None or self.cells.empty:
            return "not run"
        try:
            from rewire.analysis import composition as rcomp   # noqa: PLC0415
        except Exception as exc:
            return f"not run ({exc.__class__.__name__})"
        checked = differing = 0
        for model, matrix in self.scores.items():
            try:
                theirs = rcomp.by_stratum(self.sample, matrix,
                                          sorted(str(c) for c in matrix.columns))
            except Exception as exc:
                return f"not run ({exc.__class__.__name__}: {exc})"
            mine = self.cells[self.cells["model"] == model]
            merged = mine.merge(theirs, on=["stratum", "prompt"], suffixes=("_mine", "_theirs"))
            for column in ("recall", "specificity", "answered_positives",
                           "answered_negatives", "true_positives", "false_positives"):
                left, right = merged[f"{column}_mine"], merged[f"{column}_theirs"]
                both_nan = left.isna() & right.isna()
                close = (left - right).abs() <= 1e-9
                agree = (close | both_nan)
                checked += int(len(agree))
                differing += int((~agree).sum())
        return (f"{checked} values compared, {differing} differ"
                + (" -- this audit's arithmetic and the project's agree"
                   if differing == 0 else " -- THEY DISAGREE"))

    def pooled(self, model: str, prompt: str) -> dict:
        """Pooled recall and specificity over every stratum of a model."""
        if self.cells is None or self.cells.empty:
            return {}
        block = self.cells[(self.cells["model"] == model)
                           & (self.cells["prompt"] == prompt)]
        if block.empty:
            return {}
        ap = float(block["answered_positives"].sum())
        an = float(block["answered_negatives"].sum())
        tp = float(block["true_positives"].sum())
        fp = float(block["false_positives"].sum())
        return {"recall": tp / ap if ap else float("nan"),
                "specificity": (an - fp) / an if an else float("nan"),
                "true_positives": tp, "false_positives": fp,
                "answered_positives": ap, "answered_negatives": an,
                "selected": tp + fp}

# --------------------------------------------------------------------------
# SECTION 6 -- a pointer index over every saved output, so a printed number
#              can be traced to the exact record that holds it
# --------------------------------------------------------------------------

class ValueIndex:
    """Maps a printed number to every saved record that holds that value.

    A pointer is a path plus a locator inside the file: a JSON pointer, or a
    row selector and column for a table. The index is built from files that
    were found on this machine, each already fingerprinted.
    """

    PRECISIONS = (0, 1, 2, 3, 4, 5, 6)

    def __init__(self, log: Log):
        self.log = log
        self.by_value: "dict[tuple[int, str], list[dict]]" = defaultdict(list)
        self.flat: "list[tuple[float, dict]]" = []
        self.flat_values: "list[float]" = []
        self.files: "list[str]" = []
        self.values_indexed = 0

    def _add(self, value, pointer: dict) -> None:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        if math.isnan(v) or math.isinf(v):
            return
        for dp in self.PRECISIONS:
            self.by_value[(dp, f"{round(v, dp):.{dp}f}")].append(pointer)
        self.flat.append((v, pointer))
        self.values_indexed += 1

    def add_json(self, path: Path, digest: str) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except Exception as exc:
            self.log.write(f"    value index: {path} unreadable ({exc.__class__.__name__})")
            return
        self.files.append(str(path))

        def walk(node, pointer):
            if isinstance(node, dict):
                for k, v in node.items():
                    walk(v, f"{pointer}/{k}")
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    walk(v, f"{pointer}/{i}")
            elif isinstance(node, bool):
                return
            elif isinstance(node, (int, float)):
                self._add(node, {"path": str(path), "sha256": digest,
                                 "locator": pointer or "/", "kind": "json"})

        walk(data, "")

    def add_table(self, path: Path, digest: str, frame, key_columns) -> None:
        self.files.append(str(path))
        keys = [c for c in key_columns if c in frame.columns]
        for col in frame.columns:
            series = frame[col]
            if series.dtype == object:
                continue
            for pos, value in enumerate(series.tolist()):
                if keys:
                    sel = "; ".join(f"{k}={frame.iloc[pos][k]}" for k in keys)
                else:
                    sel = f"row {pos}"
                self._add(value, {"path": str(path), "sha256": digest,
                                  "locator": f"[{sel}] column {col}",
                                  "kind": "table"})

    def finalize(self) -> None:
        """Sort the flat list once so the nearest record can be found."""
        self.flat.sort(key=lambda pair: pair[0])
        self.flat_values = [pair[0] for pair in self.flat]

    def nearest(self, value) -> "tuple[dict, float]":
        """The indexed value closest to this one, and the difference.

        Not evidence on its own: it is what lets a row say whether a printed
        value is a rounding away from a record or nowhere near one.
        """
        if value is None or not self.flat_values:
            return {}, float("nan")
        import bisect
        i = bisect.bisect_left(self.flat_values, float(value))
        best, gap = {}, float("inf")
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(self.flat):
                candidate, pointer = self.flat[j]
                d = abs(candidate - float(value))
                if d < gap:
                    best, gap = {"value": candidate, **pointer}, d
        return best, gap

    def lookup_value(self, value, dp, percent=False) -> "tuple[list[dict], str]":
        if value is None:
            return [], ""
        dp = min(max(int(dp), 0), 6)
        attempts = [(value, dp, "as printed"),
                    (-value, dp, "sign reversed in the source "
                                 "(the manuscript prints the magnitude)")]
        if percent:
            attempts += [(value / 100.0, min(dp + 2, 6),
                          "the source holds the proportion, the manuscript a percentage")]
        for candidate, places, note in attempts:
            key = (places, f"{round(candidate, places):.{places}f}")
            hits = self.by_value.get(key, [])
            if hits:
                return hits, note
        # a value stored at full precision can sit exactly on the rounding
        # boundary of the printed one, so the last attempt uses the printed
        # tolerance rather than an exact key
        tol = 0.5 * (10 ** -dp) + 1e-12
        for candidate, _, note in attempts:
            near, gap = self.nearest(candidate)
            if near and gap <= tol:
                extra = " (the record sits on the printed rounding boundary)"
                return [{k: v for k, v in near.items() if k != "value"}], note + extra
        return [], ""

    def lookup(self, printed_text) -> "tuple[list[dict], str]":
        return self.lookup_value(parse_number(printed_text),
                                 decimals_of(printed_text),
                                 percent="%" in str(printed_text))

    def add_constants(self, pairs) -> None:
        """Counts taken straight off the sample, so a design number can verify."""
        for locator, value, path, digest in pairs:
            self._add(value, {"path": path, "sha256": digest, "locator": locator,
                              "kind": "recomputed"})


# --------------------------------------------------------------------------
# SECTION 7 -- the register of claims, read from the three audit files
# --------------------------------------------------------------------------

NOT_A_MEASUREMENT = re.compile(
    r"(byline|^\s*21 Nov 2026|^\s*@|Supplementary (Note|Methods|Table|Discussion)\s*\d|"
    r"Table\s*\d+\s*$|Figure\s*\d+\s*$|wording [AB]|^\s*\d{4}\s*$)", re.I)

DATE_TOKEN = re.compile(r"(19|20)\d{2}")


class Claim:
    __slots__ = ("cid", "kind", "printed", "printed_text", "location", "table",
                 "row_label", "column", "expected", "sentence", "fields",
                 "source_rows")

    def __init__(self, cid, kind, printed_text, location="", table="",
                 row_label="", column="", expected="", sentence=""):
        self.cid = cid
        self.kind = kind
        self.printed_text = "" if printed_text is None else str(printed_text).strip()
        self.printed = parse_number(self.printed_text)
        self.location = location or ""
        self.table = table or ""
        self.row_label = row_label or ""
        self.column = column or ""
        self.expected = expected or ""
        self.sentence = sentence or ""
        self.fields = {}
        self.source_rows = []


def _row_get(row, headers, name, default=""):
    try:
        i = headers.index(name)
    except ValueError:
        return default
    return row[i] if i < len(row) else default


def load_claims(sheets, ledger_rows, log: Log) -> "list[Claim]":
    claims: "list[Claim]" = []
    seen = set()

    def push(claim: Claim) -> None:
        if claim.cid in seen:
            return
        seen.add(claim.cid)
        claims.append(claim)

    # -- the ledger is the authoritative universe of 999 rows --------------
    if ledger_rows:
        head = ledger_rows[0]
        for row in ledger_rows[1:]:
            cid = _row_get(row, head, "ID")
            if not cid:
                continue
            kind = _row_get(row, head, "Claim type")
            push(Claim(cid, kind, _row_get(row, head, "Printed value"),
                       location=_row_get(row, head, "Exact cited location"),
                       expected=_row_get(row, head, "Expected Spark input (unverified)")))

    # -- the workbook sheets add the selectors the ledger does not carry ---
    index = {c.cid: c for c in claims}

    rows = sheets.get("SI 11-12 cells") or []
    if rows:
        head = rows[0]
        si_headers: "dict[tuple[str, int], str]" = {}
        for row in rows[1:]:
            cid = _row_get(row, head, "SI cell ID")
            table = _row_get(row, head, "SI table")
            try:
                r = int(float(_row_get(row, head, "DOCX row") or 0))
                c = int(float(_row_get(row, head, "DOCX col") or 0))
            except ValueError:
                continue
            text = _row_get(row, head, "Exact stored text")
            if r == 1:
                si_headers[(table, c)] = text
            claim = index.get(cid) or Claim(cid, "Supplement table cell", text)
            claim.table, claim.row_label, claim.column = table, f"row {r}", f"col {c}"
            claim.printed_text = str(text).strip()
            claim.printed = parse_number(claim.printed_text)
            claim.fields.update({"si_row": r, "si_col": c,
                                 "si_table": table,
                                 "expected": _row_get(row, head, "Spark source candidate"),
                                 "docx_location": _row_get(row, head, "Exact DOCX location")})
            push(claim)
        # the classifier and prompt of each data row, and the column headers
        by_rc = {(c.fields.get("si_table"), c.fields.get("si_row"),
                  c.fields.get("si_col")): c for c in claims if c.fields.get("si_row")}
        for claim in claims:
            r, t = claim.fields.get("si_row"), claim.fields.get("si_table")
            if not r or r == 1:
                continue
            classifier = by_rc.get((t, r, 1))
            prompt = by_rc.get((t, r, 2))
            claim.fields["classifier"] = classifier.printed_text if classifier else ""
            claim.fields["prompt"] = prompt.printed_text if prompt else ""
            claim.fields["quantity"] = si_headers.get((t, claim.fields.get("si_col")), "")
        log.write(f"    SI cells: {sum(1 for c in claims if c.fields.get('si_row'))} rows, "
                  f"headers {sorted(set(si_headers.values()))}")

    rows = sheets.get("Table cells") or []
    if rows:
        head = rows[0]
        for row in rows[1:]:
            cid = _row_get(row, head, "Cell claim ID")
            if not cid:
                continue
            claim = index.get(cid) or Claim(cid, "Result table cell",
                                            _row_get(row, head, "Exact manuscript value"))
            claim.table = _row_get(row, head, "Result table")
            claim.row_label = _row_get(row, head, "Row label")
            claim.column = _row_get(row, head, "Column")
            claim.printed_text = str(_row_get(row, head, "Exact manuscript value")).strip()
            claim.printed = parse_number(claim.printed_text)
            claim.location = claim.location or _row_get(row, head, "Manuscript source")
            claim.expected = claim.expected or _row_get(
                row, head, "Spark expected source UNVERIFIED")
            claim.fields["exhibit_reference"] = _row_get(row, head, "Processed exhibit reference")
            claim.fields["exhibit_value"] = _row_get(row, head, "Processed exhibit value")
            push(claim)

    rows = sheets.get("Number trace") or []
    if rows:
        head = rows[0]
        for row in rows[1:]:
            cid = _row_get(row, head, "Number ID")
            if not cid:
                continue
            claim = index.get(cid) or Claim(cid, "Narrative numeric",
                                            _row_get(row, head, "Number as printed"))
            claim.sentence = _row_get(row, head, "Verbatim containing sentence")
            claim.fields["section"] = _row_get(row, head, "Section")
            claim.fields["results_line"] = _row_get(row, head, "Results line")
            claim.printed_text = str(_row_get(row, head, "Number as printed")).strip()
            claim.printed = parse_number(claim.printed_text)
            claim.location = claim.location or _row_get(row, head, "Manuscript citation")
            push(claim)

    # -- field names for the Results table rows, where the prior trace has them
    rows = sheets.get("Prior row trace") or []
    if rows:
        head = rows[0]
        fields_by_table: "dict[tuple[str, str], dict]" = {}
        for row in rows[1:]:
            table = _row_get(row, head, "Item")
            displayed = _row_get(row, head, "Values as displayed (field=value)")
            if not displayed:
                continue
            pairs = {}
            for part in str(displayed).split("|"):
                if ":" not in part:
                    continue
                k, _, v = part.partition(":")
                pairs[k.strip()] = v.strip()
            label = next((v for k, v in pairs.items()
                          if k.lower() in ("classifier", "model", "component")), "")
            pairs["__machine_input__"] = _row_get(
                row, head, "Original machine input path (unverified)")
            pairs["__transformation__"] = _row_get(
                row, head, "Transformation and aggregation")
            fields_by_table.setdefault((table, label), []).append(pairs)
            fields_by_table.setdefault((table, _row_get(row, head, "Row ID")),
                                       []).append(pairs)
        for claim in claims:
            if claim.kind != "Result table cell":
                continue
            sets = fields_by_table.get((claim.table, claim.row_label))
            if not sets:
                continue
            # several rows of one table can carry the same label, so take the
            # field set that actually holds this cell's printed value
            pairs = next((candidate for candidate in sets
                          if any(str(v).strip() == claim.printed_text
                                 for k, v in candidate.items()
                                 if not k.startswith("__"))), sets[0])
            for field, value in pairs.items():
                if field.startswith("__"):
                    continue
                if str(value).strip() == claim.printed_text:
                    claim.fields["field_name"] = field
                    break
            claim.fields["row_fields"] = "; ".join(
                f"{k}={v}" for k, v in pairs.items() if not k.startswith("__"))
            claim.fields["machine_input"] = pairs.get("__machine_input__", "")
            claim.fields["transformation"] = pairs.get("__transformation__", "")

    return claims


# --------------------------------------------------------------------------
# SECTION 8 -- resolving one claim
# --------------------------------------------------------------------------

QUANTITY_KEYWORDS = (
    ("lowest", "lowest"), ("median", "median"), ("highest", "highest"),
    ("range", "range"), ("s.d", "s.d."), ("standard deviation", "s.d."),
    ("recall gap", "recall gap"), ("specificity gap", "specificity gap"),
    ("countries", "countries"),
)


def si_quantity(header_text: str) -> str:
    low = str(header_text).strip().lower()
    low = re.sub(r"\(.*?\)", "", low).strip()
    for needle, name in QUANTITY_KEYWORDS:
        if needle in low:
            return name
    return ""


ARM_WORDS = ("arm", "treatment", "intervention", "cue", "test_prompt", "prompt_a",
             "a_prompt", "first", "left")
BASE_WORDS = ("base", "baseline", "control", "reference", "comparison", "compare",
              "against", "prompt_b", "b_prompt", "second", "right")


def registered_contrasts(cfg, prompts) -> dict:
    """The two prompts of each registered test, read from the configuration.

    Nothing is assumed about which prompt a test compares: a test appears here
    only if the configuration names two prompt values under it. A test whose
    arms cannot be read from the configuration is left out, and the claims
    that depend on it say the contrast could not be established.
    """
    out: "dict[str, tuple[str, str]]" = {}
    by_lower = {str(p).strip().lower(): str(p) for p in prompts}
    if not isinstance(cfg, dict) or not by_lower:
        return out

    def walk(node, path):
        if isinstance(node, dict):
            found = [(str(k), by_lower[str(v).strip().lower()])
                     for k, v in node.items()
                     if isinstance(v, str) and str(v).strip().lower() in by_lower]
            test = next((str(p).upper() for p in reversed(path)
                         if re.fullmatch(r"t[1-8]", str(p), re.I)), "")
            if test and len(found) >= 2:
                arm = next((v for k, v in found
                            if any(w in k.lower() for w in ARM_WORDS)), "")
                base = next((v for k, v in found
                             if any(w in k.lower() for w in BASE_WORDS)), "")
                if not arm or not base or arm == base:
                    arm, base = found[0][1], found[1][1]
                if arm != base:
                    out.setdefault(test, (arm, base))
            for k, v in node.items():
                walk(v, path + [k])
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, path + [i])

    walk(cfg, [])
    return out


TEST_IN_LABEL = re.compile(r"\bT([1-8])\b")

BASE_QUANTITY = (
    ("recall difference", "recall difference"),
    ("recall change", "recall change"),
    ("recall cost", "recall change"),
    ("specificity change", "specificity change"),
    ("specificity gain", "specificity change"),
    ("share change", "share change"),
    ("share of surviving", "share change"),
)
STATISTIC = (
    ("median", "median"), ("standard deviation", "s.d."), ("s.d", "s.d."),
    ("lowest", "lowest"), ("highest", "highest"), ("range", "range"),
)


def quantity_in_field(field: str) -> str:
    """The quantity a cell holds, as "<base> <statistic>" where both are named."""
    low = str(field).lower()
    base = next((q for needle, q in BASE_QUANTITY if needle in low), "")
    if not base:
        return ""
    stat = next((s for needle, s in STATISTIC if needle in low), "")
    if base == "recall difference" and not stat:
        return base
    return f"{base} {stat}".strip() if stat else base


def barriers_from_source(path) -> dict:
    """{test: the words the composition module itself uses for it}.

    Read out of the module's own source with the parser, so a component name
    in a table row is mapped to a test by the project's definition rather
    than by an assumption made here.
    """
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(getattr(t, "id", "") == "BARRIERS" for t in node.targets):
            continue
        if not isinstance(node.value, ast.Dict):
            continue
        out = {}
        for key, value in zip(node.value.keys, node.value.values):
            try:
                k = ast.literal_eval(key)
                v = ast.literal_eval(value)
            except Exception:
                continue
            words = " ".join(str(x) for x in (v.values() if isinstance(v, dict) else [v]))
            out[str(k).upper()] = words.lower()
        return out
    return {}


def test_from_label(label: str, barriers: dict) -> str:
    """Which registered test a table row is about, or "" if it cannot be told."""
    text = (label or "").lower()
    m = TEST_IN_LABEL.search(label or "")
    if m:
        return "T" + m.group(1)
    for test, words in barriers.items():
        for token in ("structural or conceptual", "reasoning frame",
                      "cultural knowledge", "three components together",
                      "country framing", "cue content"):
            if token in words and token in text:
                return test
        marker = words.split(",")[0].strip()
        if 2 <= len(marker) <= 3 and marker in text:
            return test
    return ""


def normalise_model(name: str) -> str:
    low = str(name).strip().lower()
    low = low.replace(" ", "").replace("_", "-")
    aliases = {
        "gpt-4o-mini": "gpt-4o-mini", "gpt4o-mini": "gpt-4o-mini",
        "llama-3.3-70b": "llama-3.3-70b", "llama3.3-70b": "llama-3.3-70b",
        "llama-3.3-70b-instruct": "llama-3.3-70b",
        "deepseek-v4.1-flash": "deepseek-v4.1-flash",
        "deepseekv4.1-flash": "deepseek-v4.1-flash",
        "qwen3.5-35b-a3b": "qwen3.5-35b-a3b", "qwen3.5-35ba3b": "qwen3.5-35b-a3b",
    }
    for key, value in aliases.items():
        if low.startswith(key):
            return value
    return low


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def match_model(wanted: str, available) -> str:
    """The score table a row label refers to, or "" if it cannot be told."""
    target = normalise_model(wanted)
    for model in available:
        if normalise_model(model) == target:
            return model
    squashed = squash(wanted)
    if not squashed:
        return ""
    for model in available:
        if squash(model) and squash(model) in squashed:
            return model
    for model in available:
        head = squash(model)[:8]
        if head and head in squashed:
            return model
    return ""

# --------------------------------------------------------------------------
# SECTION 9 -- which code and configuration produced which dataset
# --------------------------------------------------------------------------

# Named only when the file is actually present on this machine; otherwise the
# row says the module was not found rather than naming a path that may not
# exist. Nothing here is inferred from a file name alone: each entry is
# checked against the index before it is written out.
PROVENANCE = {
    "composition_strata": {
        "script": "code/rewire/stages/composition.py",
        "function": "code/rewire/analysis/composition.py::by_stratum",
        "config": "config/analysis.yaml; config/paths.yaml",
        "upstream": ["scores", "sample", "analysis_config", "paths_config"]},
    "composition_contrast": {
        "script": "code/rewire/stages/composition.py",
        "function": "code/rewire/analysis/composition.py::contrast, annotate",
        "config": "config/analysis.yaml",
        "upstream": ["composition_strata", "scores", "sample"]},
    "composition_language": {
        "script": "code/rewire/stages/composition.py",
        "function": "code/rewire/analysis/composition.py::language_gap",
        "config": "config/analysis.yaml",
        "upstream": ["composition_strata", "scores", "sample"]},
    "sample_characteristics": {
        "script": "code/rewire/stages/composition.py",
        "function": "code/rewire/stages/composition.py::sample_characteristics",
        "config": "config/frame.yaml; config/paths.yaml",
        "upstream": ["sample", "frame_config"]},
    "operational": {
        "script": "code/rewire/stages/operational.py",
        "function": "code/rewire/analysis/operational.py::operating_counts, compare",
        "config": "config/analysis.yaml",
        "upstream": ["scores", "sample", "analysis_config"]},
    "operational_queue": {
        "script": "code/rewire/stages/operational.py",
        "function": "code/rewire/analysis/operational.py::queue, threshold_equivalent_recall",
        "config": "config/analysis.yaml",
        "upstream": ["scores", "sample", "analysis_config"]},
    "selective": {
        "script": "code/rewire/stages/selective.py",
        "function": "code/rewire/analysis/selective.py",
        "config": "config/analysis.yaml (across_models_minimum)",
        "upstream": ["analysis_json", "scores", "sample"]},
    "recall_family": {
        "script": "code/rewire/stages/recall_family.py",
        "function": "code/rewire/analysis/recall_family.py::recall_entries, ungated",
        "config": "config/analysis.yaml",
        "upstream": ["analysis_json"]},
    "analysis_json": {
        "script": "code/rewire/stages/analyse.py (registered analysis stage)",
        "function": "code/rewire/stats/* (bootstrap, multiplicity)",
        "config": "config/analysis.yaml",
        "upstream": ["scores", "sample", "analysis_config"]},
    "scores": {
        "script": "code/rewire/stages/* classification stage",
        "function": "per-video score table written by the run",
        "config": "config/models.yaml; prompts/templates.yaml",
        "upstream": ["calls", "sample"]},
}

SI_SOURCE = {"Supplementary Table 11": "composition_strata",
             "Supplementary Table 12": "composition_language"}


def independent_for(claim: Claim, primary: Primary, contrasts: dict,
                    barriers: dict) -> dict:
    """Recompute this cell from the per-video scores, where that is possible.

    Returns the quantity, the value, the estimator in words and the selector,
    or a note saying why no independent recomputation was attempted. Nothing
    is attempted unless both the test and the quantity can be established
    from the register and the project's own configuration.
    """
    if primary.cells is None or primary.cells.empty:
        return {"note": "no per-video score records to recompute from"}
    label = " ".join(str(x) for x in (claim.row_label, claim.table,
                                      claim.fields.get("row_fields", ""),
                                      claim.fields.get("machine_input", ""),
                                      claim.fields.get("transformation", "")))
    test = test_from_label(label, barriers)
    if not test:
        return {"note": "the contrast this cell belongs to is not named in the register, "
                        "so it was not recomputed rather than assumed"}
    arms = contrasts.get(test)
    if not arms:
        return {"note": f"{test} is named but its two prompts are not readable from "
                        "config/analysis.yaml, so it was not recomputed"}
    arm, baseline = arms
    field = " ".join(str(x) for x in (claim.fields.get("field_name", ""), claim.column,
                                      claim.fields.get("quantity", ""),
                                      claim.sentence[:120])).lower()
    quantity = quantity_in_field(field)
    if not quantity:
        return {"note": "the quantity in this cell is not named in the register, "
                        "so it was not recomputed rather than assumed"}

    model = match_model(label, primary.scores.keys())
    across = any(word in quantity for word in ("median", "s.d.", "lowest", "highest"))

    if model and quantity in ("recall difference", "specificity change"):
        computed = primary.difference(model, arm, baseline)
        candidates = [(weight, computed.get(f"{quantity} {weight}"))
                      for weight in ("registered", "equal stratum", "pooled")
                      if computed.get(f"{quantity} {weight}") is not None]
        if not candidates:
            return {"note": f"{arm} or {baseline} is absent from the score matrix for {model}"}
        return {"quantity": quantity, "value": candidates[0][1], "test": test,
                "candidates": candidates,
                "selector": (f"model={model}; {arm} against {baseline}; "
                             f"{computed.get('answered_positives', 0):.0f} answered "
                             "positive calls"),
                "estimator": (f"{quantity} between {arm} and {baseline} in {model}, "
                              "recomputed from the per-video records under both "
                              "weightings the project uses: the mean of the stratum "
                              "rates, which is the registered estimator, and the "
                              "pooled rate")}
    if across:
        computed = primary.contrast_cells(arm, baseline, model=model)
        if computed.get(quantity) is None:
            return {"note": (f"{quantity} of {arm} against {baseline} is not a quantity "
                             "this audit recomputes, so it was not recomputed rather "
                             "than approximated")}
        return {"quantity": quantity, "value": computed.get(quantity), "test": test,
                "selector": (f"{arm} against {baseline}; "
                             f"{computed.get('cells', 0)} "
                             + ("stratum cells for " + model if model
                                else "classifier-by-stratum cells")),
                "estimator": (f"{quantity} of {arm} against {baseline} over every "
                              + ("stratum of " + model if model
                                 else "classifier-by-stratum cell")
                              + ", computed from the per-video scores and the sample")}
    return {"note": ("the register does not say which classifier this cell is about, "
                     "and the quantity is not one taken across cells, so it was not "
                     "recomputed rather than assumed")}


def resolve(claim: Claim, primary: Primary, values: ValueIndex,
            resolved: dict, present: dict, contrasts: dict = None,
            barriers: dict = None, tuple_bank: dict = None) -> dict:
    """One master-CSV row, with what it would take to prove it recorded."""
    row = _resolve(claim, primary, values, resolved, present, contrasts, barriers,
                   tuple_bank)
    shape, _ = classify_printed(claim.printed_text)
    row["recomputability"] = classify_recomputability(row, claim, shape)
    return row


def _resolve(claim: Claim, primary: Primary, values: ValueIndex,
             resolved: dict, present: dict, contrasts: dict = None,
             barriers: dict = None, tuple_bank: dict = None) -> dict:
    row = {
        "claim_id": claim.cid,
        "claim_kind": claim.kind,
        "results_sentence": claim.sentence,
        "results_table": claim.table,
        "cell_identifier": " ".join(x for x in (claim.row_label, claim.column) if x),
        "reported_number": claim.printed_text,
        "audit_expected_source": claim.expected or claim.fields.get("expected", ""),
        "manuscript_location": claim.location,
        "dataset": "", "source_filename": "", "source_absolute_path": "",
        "source_mtime_utc": "", "source_sha256": "", "record_selector": "",
        "source_column": "", "partition_or_range": "",
        "analysis_script": "", "analysis_function": "", "config_responsible": "",
        "calculation": "", "recomputed_value": "", "independent_value": "",
        "independent_agrees": "", "upstream_dependencies": "",
        "evidence_level": "documented", "raw_verified": "no",
        "unmatched_values": "", "nearest_record": "", "recomputability": "",
        "status": "NOT FOUND", "reason": "",
    }

    kind, printed_numbers = classify_printed(claim.printed_text)
    tokens = NUMBER_RE.findall(str(claim.printed_text).replace(MINUS, "-"))
    row["partition_or_range"] = ""

    # ---- things that are not measurements -------------------------------
    label_cell = (claim.fields.get("si_row") == 1
                  or claim.fields.get("si_col") in (1, 2))
    if label_cell:
        row.update(status="NOT APPLICABLE", claim_kind="table label",
                   reason="row or column label, not a measured quantity")
        return row
    if kind == "none":
        row.update(status="NOT APPLICABLE",
                   reason="no numeric value in this entry")
        return row
    if kind == "label":
        row.update(status="NOT APPLICABLE", claim_kind="table label",
                   reason="a name or a decision word, not a measured quantity")
        return row
    if claim.kind == "Narrative numeric":
        sentence = claim.sentence or ""
        token = re.sub(r"[^\d]", "", claim.printed_text)
        if NOT_A_MEASUREMENT.search(sentence.strip()[:40]) or (
                token and token.lstrip("0") in date_tokens(sentence)) or (
                DATE_TOKEN.fullmatch(claim.printed_text.strip()) and re.search(
                    r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", sentence)):
            row.update(status="NOT APPLICABLE",
                       reason="part of a date, a byline or a label, not a measured quantity")
            return row

    # ---- a closed-form recipe for the Supplementary Table 11-12 cells ----
    quantity = si_quantity(claim.fields.get("quantity", ""))
    si_table = claim.fields.get("si_table", "")
    if quantity and si_table in SI_SOURCE:
        dataset = SI_SOURCE[si_table]
        row["dataset"] = dataset
        wanted_model = claim.fields.get("classifier", "")
        prompt = claim.fields.get("prompt", "")
        row["record_selector"] = f"classifier={wanted_model}; prompt={prompt}"
        row["source_column"] = quantity
        prov = PROVENANCE.get(dataset, {})
        row["analysis_script"] = prov.get("script", "")
        row["analysis_function"] = prov.get("function", "")
        row["config_responsible"] = prov.get("config", "")
        row["upstream_dependencies"] = "; ".join(
            f"{name}={present.get(name, 'NOT FOUND')}" for name in prov.get("upstream", ()))

        model = match_model(wanted_model, primary.scores.keys())
        if model and primary.cells is not None and not primary.cells.empty:
            if si_table == "Supplementary Table 11":
                computed = primary.spread(model, prompt)
                row["calculation"] = (
                    "recall per stratum = positives classified positive / positives "
                    "answered, over the strata of this classifier and prompt; then "
                    f"{quantity} of those stratum recalls (s.d. unweighted, ddof=0)")
            else:
                computed = primary.language_gap(model, prompt)
                row["calculation"] = (
                    "within each country holding both an English and a local-language "
                    "stratum, local minus English, then the mean over those countries")
            value = computed.get(quantity)
            row["partition_or_range"] = (
                f"{computed.get('strata', computed.get('countries', ''))} strata or countries")
            row["source_absolute_path"] = primary.score_paths.get(model, "")
            row["source_filename"] = Path(row["source_absolute_path"]).name if row["source_absolute_path"] else ""
            rec = resolved.get("scores_records", {}).get(row["source_absolute_path"], {})
            row["source_sha256"] = rec.get("sha256", "")
            row["source_mtime_utc"] = rec.get("mtime", "")
            row["recomputed_value"] = fmt(value, max(decimals_of(claim.printed_text), 4))
            row["independent_value"] = row["recomputed_value"]
            if value is None:
                row.update(status="NOT FOUND",
                           reason="classifier and prompt not present in the score table")
                return row
            agrees = same_number(claim.printed, value, claim.printed_text)
            row["independent_agrees"] = "yes" if agrees else "no"
            row["evidence_level"] = "raw verified" if agrees else "raw recomputed, disagrees"
            row["raw_verified"] = "yes" if agrees else "no"
            row["status"] = "VERIFIED" if agrees else "MISMATCH"
            if not agrees:
                row["reason"] = ("recomputed from the per-video scores and the sample; "
                                 "differs from the printed value")
            return row

        # no primary records: fall back to the module's own saved table
        path = resolved.get(dataset, {}).get("path")
        if path:
            try:
                import pandas as pd
                frame = pd.read_csv(path)
                frame, _ = drop_text_columns(frame)
                mcol = next((c for c in frame.columns if str(c).lower() == "model"), None)
                pcol = next((c for c in frame.columns if str(c).lower() == "prompt"), None)
                if si_table == "Supplementary Table 11" and mcol and pcol:
                    block = frame[(frame[mcol].astype(str).map(normalise_model)
                                   == normalise_model(wanted_model))
                                  & (frame[pcol].astype(str) == prompt)]
                    series = block["recall"].dropna() if "recall" in block else None
                    computed = {} if series is None or series.empty else {
                        "lowest": float(series.min()), "median": float(series.median()),
                        "highest": float(series.max()),
                        "range": float(series.max() - series.min()),
                        "s.d.": float(series.std(ddof=0)), "strata": int(series.size)}
                else:
                    computed = {}
                    if mcol and pcol:
                        block = frame[(frame[mcol].astype(str).map(normalise_model)
                                       == normalise_model(wanted_model))
                                      & (frame[pcol].astype(str) == prompt)]
                        if not block.empty:
                            pick = {"recall gap": "recall_gap_local_minus_english",
                                    "specificity gap": "specificity_gap_local_minus_english",
                                    "countries": "countries_with_both"}.get(quantity)
                            if pick and pick in block:
                                computed = {quantity: float(block.iloc[0][pick])}
                value = computed.get(quantity)
                rec = resolved.get(dataset, {})
                row["source_absolute_path"] = str(path)
                row["source_filename"] = Path(path).name
                row["source_sha256"] = rec.get("sha256", "")
                row["source_mtime_utc"] = rec.get("mtime", "")
                row["recomputed_value"] = fmt(value, max(decimals_of(claim.printed_text), 4))
                if value is not None and same_number(claim.printed, value, claim.printed_text):
                    row.update(status="VERIFIED", evidence_level="aggregate cross matched",
                               raw_verified="no", independent_agrees="not run",
                               reason="matches the module's own saved table; the per-video "
                                      "score records needed for a raw recomputation were not found")
                elif value is not None:
                    row.update(status="MISMATCH", evidence_level="aggregate cross matched",
                               reason="differs from the module's own saved table")
                else:
                    row.update(status="NOT FOUND",
                               reason="classifier and prompt not present in the saved table")
                return row
            except Exception as exc:
                row.update(status="NOT FOUND",
                           reason=f"saved table unreadable ({exc.__class__.__name__})")
                return row
        row.update(status="NOT FOUND",
                   reason=f"neither the per-video scores nor {dataset}.csv was found")
        return row

    # ---- everything else: find the exact record that holds the value ----
    # ---- everything else: identify the quantity, then find its record ----
    percent = "%" in str(claim.printed_text)
    wanted = printed_numbers

    # a cell holding two or three numbers of one quantity: search every
    # quantity this audit recomputes for a tuple that reproduces all of them.
    # A unique match identifies the quantity; it is never assumed, and an
    # ambiguous match is reported as ambiguous rather than accepted.
    if tuple_bank and len(wanted) in tuple_bank:
        hits = []
        for label, candidate in tuple_bank[len(wanted)]:
            if all(same_number(wanted[i], candidate[i],
                               tokens[i] if i < len(tokens) else claim.printed_text)
                   for i in range(len(wanted))):
                hits.append((label, candidate))
            if len(hits) > 1:
                break
        if len(hits) == 1:
            label, candidate = hits[0]
            dp = max(decimals_of(claim.printed_text), 4)
            row.update(
                status="VERIFIED", raw_verified="yes", evidence_level="raw verified",
                independent_agrees="yes (every printed value)",
                dataset="scores",
                independent_value=" | ".join(fmt(v, dp) for v in candidate),
                recomputed_value=" | ".join(fmt(v, dp) for v in candidate),
                record_selector=label,
                calculation=("recomputed from the sample and the per-video score "
                             "matrices; the quantity was identified by a unique match "
                             "of every printed value over every contrast, quantity and "
                             "weighting this audit recomputes, not assumed from the "
                             "column"),
                source_absolute_path=" | ".join(sorted(primary.score_paths.values())),
                source_filename=" | ".join(sorted(Path(x).name for x in
                                                  primary.score_paths.values())),
                reason="")
            row["unmatched_values"] = ""
            row["nearest_record"] = ""
            return row
        if len(hits) > 1:
            row["reason"] = ("more than one recomputed quantity reproduces these "
                             "values, so none is claimed")

    percent = "%" in str(claim.printed_text)
    wanted = printed_numbers
    pointers_all, notes = [], []
    for i, value in enumerate(wanted):
        dp = decimals_of(tokens[i]) if i < len(tokens) else decimals_of(claim.printed_text)
        hits, note = values.lookup_value(value, dp, percent=percent)
        pointers_all.append(hits[0] if hits else None)
        if hits:
            notes.append(note)

    found = [p for p in pointers_all if p]
    if len(found) != len(wanted):
        gaps = []
        for i, pointer in enumerate(pointers_all):
            if pointer:
                continue
            near, gap = values.nearest(wanted[i])
            if near:
                gaps.append(f"{tokens[i] if i < len(tokens) else fmt(wanted[i])} -> "
                            f"{near['value']:.6g} (differs by {gap:.6g}) at "
                            f"{Path(near['path']).name} [{near['locator'][:110]}]")
        row["nearest_record"] = " || ".join(gaps)

    # an independent recomputation, where the register names enough to run one
    indep = independent_for(claim, primary, contrasts or {}, barriers or {}) \
        if claim.kind in ("Result table cell", "Narrative numeric") else {}
    triple = indep.get("triple")
    if triple and len(wanted) == 3:
        names = ("median", "lowest", "highest")
        agree = []
        for i, (name, value) in enumerate(zip(names, triple)):
            agree.append(value is not None and same_number(
                wanted[i], value, tokens[i] if i < len(tokens) else claim.printed_text))
        dp = max(decimals_of(claim.printed_text), 4)
        row["independent_value"] = " | ".join(
            f"{n}: {fmt(v, dp)}" for n, v in zip(names, triple))
        row["calculation"] = indep.get("estimator", "")
        row["record_selector"] = row["record_selector"] or indep.get("selector", "")
        if all(agree):
            row.update(status="VERIFIED", raw_verified="yes",
                       evidence_level="raw verified",
                       independent_agrees="yes (median, lowest and highest)")
            row["dataset"] = "scores"
            row["source_absolute_path"] = " | ".join(sorted(primary.score_paths.values()))
            row["source_filename"] = " | ".join(
                sorted(Path(x).name for x in primary.score_paths.values()))
            row["reason"] = ("every printed value recomputed from the per-video records; "
                             "the estimate and both ends of the printed range")
            return row
        row["independent_agrees"] = "no"
        row["unmatched_values"] = ", ".join(
            (tokens[i] if i < len(tokens) else fmt(wanted[i]))
            for i, ok in enumerate(agree) if not ok)
        if not found:
            row.update(status="MISMATCH", dataset="scores",
                       recomputed_value=row["independent_value"],
                       reason="recomputed from the per-video records; "
                              + row["unmatched_values"] + " does not agree")
            return row

    indep_value = indep.get("value")
    candidates = indep.get("candidates") or (
        [("", indep_value)] if indep_value is not None else [])
    candidates = [(name, v) for name, v in candidates
                  if v is not None and not (isinstance(v, float) and math.isnan(v))]
    agreeing = [(name, v) for name, v in candidates
                if any(same_number(p, v, tokens[i] if i < len(tokens) else
                                   claim.printed_text)
                       for i, p in enumerate(wanted))]
    if agreeing:
        indep_value = agreeing[0][1]
    elif candidates:
        indep_value = candidates[0][1]
    if candidates:
        dp = max(decimals_of(claim.printed_text), 4)
        row["independent_value"] = " | ".join(
            (f"{name}: " if name else "") + fmt(v, dp) for name, v in candidates)
        agrees = bool(agreeing)
        row["independent_agrees"] = "yes" if agrees else "no"
        if agrees and agreeing[0][0]:
            row["independent_agrees"] = f"yes ({agreeing[0][0]} weighting)"
        row["calculation"] = indep.get("estimator", "")
        if not row["record_selector"]:
            row["record_selector"] = indep.get("selector", "")
        row["partition_or_range"] = (row["partition_or_range"] + "; " if
                                     row["partition_or_range"] else "") + \
            indep.get("selector", "")
        if agrees:
            row["raw_verified"] = "yes"
            row["evidence_level"] = "raw verified"
            row["status"] = "VERIFIED"
            if not found:
                row["source_absolute_path"] = " | ".join(
                    sorted(primary.score_paths.values()))
                row["source_filename"] = " | ".join(
                    sorted(Path(p).name for p in primary.score_paths.values()))
                row["source_sha256"] = " | ".join(sorted(
                    resolved.get("by_path", {}).get(p, {}).get("sha256", "")
                    for p in primary.score_paths.values()))
                row["dataset"] = "scores"
                row["reason"] = ("recomputed from the per-video scores and the sample; "
                                 "the printed value is not held literally in any saved "
                                 "table, which is expected for a figure computed for "
                                 "the manuscript")
                return row
        else:
            row["reason"] = ("the independent recomputation from the per-video scores "
                             "differs from the printed value: " + indep.get("estimator", ""))
            if not found:
                row["status"] = "MISMATCH"
                row["dataset"] = "scores"
                row["source_absolute_path"] = " | ".join(
                    sorted(primary.score_paths.values()))
                row["recomputed_value"] = row["independent_value"]
                return row
    elif indep.get("note"):
        row["independent_agrees"] = "not run"
        row["reason"] = indep["note"]

    if found:
        first = found[0]
        row["source_absolute_path"] = first["path"]
        row["source_filename"] = Path(first["path"]).name
        row["source_sha256"] = first.get("sha256", "")
        row["source_mtime_utc"] = resolved.get("by_path", {}).get(
            first["path"], {}).get("mtime", "")
        row["record_selector"] = first["locator"]
        row["dataset"] = next((name for name, rec in resolved.items()
                               if isinstance(rec, dict) and rec.get("path") == first["path"]),
                              "")
        prov = PROVENANCE.get(row["dataset"], {})
        row["analysis_script"] = prov.get("script", "")
        row["analysis_function"] = prov.get("function", "")
        row["config_responsible"] = prov.get("config", "")
        row["upstream_dependencies"] = "; ".join(
            f"{name}={present.get(name, 'NOT FOUND')}" for name in prov.get("upstream", ()))
        read_note = ("value read at this locator in the saved record written by "
                     "the run; see analysis_function for the computation")
        row["calculation"] = (row["calculation"] + " || " + read_note
                              if row["calculation"] else read_note)
        row["recomputed_value"] = claim.printed_text
        if len(found) == len(wanted):
            row["status"] = "VERIFIED"
            all_recomputed = all(p.get("kind") == "recomputed" for p in found)
            if row["raw_verified"] != "yes":
                row["evidence_level"] = ("raw verified" if all_recomputed
                                         else "saved run record matched")
                row["raw_verified"] = "yes" if all_recomputed else "no"
            if not all_recomputed and any(p.get("kind") == "recomputed" for p in found):
                row["evidence_level"] = ("part recomputed here, part read from a saved "
                                         "run record")
        else:
            row["status"] = "MISMATCH"
            row["reason"] = (f"{len(found)} of {len(wanted)} printed values have a matching "
                             "record; the rest do not")
        if any(n for n in notes if n and n != "as printed"):
            row["reason"] = (row["reason"] + "; " if row["reason"] else "") + \
                next(n for n in notes if n and n != "as printed")
        if row["independent_agrees"] == "no" and row["status"] == "VERIFIED":
            row["evidence_level"] = ("saved run record matched; independent "
                                     "recomputation differs")
        if len(found) != len(wanted):
            row["unmatched_values"] = ", ".join(
                tokens[i] if i < len(tokens) else fmt(wanted[i])
                for i, pointer in enumerate(pointers_all) if not pointer)
        if len(wanted) > 1:
            row["partition_or_range"] = f"{len(found)} of {len(wanted)} printed values located"
            row["record_selector"] = " | ".join(
                p["locator"] if p else "NOT FOUND" for p in pointers_all)
            row["source_absolute_path"] = " | ".join(
                sorted({p["path"] for p in found}))
            row["source_filename"] = " | ".join(
                sorted({Path(p["path"]).name for p in found}))
            row["source_sha256"] = " | ".join(sorted({p.get("sha256", "") for p in found}))
        return row

    tail = ("no saved record on this machine holds this value at the printed precision; "
            "the directories searched are listed in the coverage file")
    row["status"] = "NOT FOUND"
    row["unmatched_values"] = ", ".join(tokens) if tokens else claim.printed_text
    row["reason"] = (row["reason"] + "; " + tail) if row["reason"] else tail
    row["upstream_dependencies"] = claim.expected
    return row

# --------------------------------------------------------------------------
# SECTION 9b -- every tuple of recomputed quantities a printed cell could be
# --------------------------------------------------------------------------

def build_tuple_bank(primary: Primary, contrasts: dict, log: Log) -> dict:
    """Pairs and triples of quantities recomputed from the per-video records.

    Built once per run. A printed cell holding two or three numbers is checked
    against every one of these, and is credited only where exactly one
    reproduces all of its values. That is how a cell whose column the register
    does not name is identified: by a unique match, with the quantity,
    contrast and weighting written into the row.
    """
    bank: "dict[int, list]" = {2: [], 3: []}
    if primary.cells is None or primary.cells.empty or not contrasts:
        return bank
    prevalences = list((primary.settings or {}).get("tradeoff_prevalences") or [])
    per = (primary.settings or {}).get("tradeoff_per")
    weightings = ("registered", "equal stratum", "pooled")
    models = sorted(primary.scores)

    rates_cache: dict = {}

    def rates(model, prompt):
        key = (model, prompt)
        if key not in rates_cache:
            rates_cache[key] = primary.rates(model, prompt)
        return rates_cache[key]

    operating_cache: dict = {}

    def operating(model, prompt, prevalence):
        key = (model, prompt, prevalence)
        if key not in operating_cache:
            operating_cache[key] = primary.operating(model, prompt, prevalence, int(per))
        return operating_cache[key]

    for model in models:
        for test, (arm, baseline) in sorted(contrasts.items()):
            a, b = rates(model, arm), rates(model, baseline)
            if not a or not b:
                continue
            for weight in weightings:
                for field in ("recall", "specificity"):
                    key = f"{field} {weight}"
                    if key in a and key in b:
                        bank[2].append((
                            f"{field} under the {weight} estimator, {arm} against "
                            f"{baseline} ({test}) in {model}; "
                            f"{a['answered_positives']:.0f} answered positive and "
                            f"{a['answered_negatives']:.0f} answered negative calls",
                            (a[key], b[key])))
            if per and prevalences:
                for prevalence in prevalences:
                    oa = operating(model, arm, float(prevalence))
                    ob = operating(model, baseline, float(prevalence))
                    for key in oa:
                        if key in ob:
                            bank[2].append((
                                f"{key} per {per:,} videos screened at prevalence "
                                f"{prevalence:.4g}, {arm} against {baseline} ({test}) "
                                f"in {model}", (oa[key], ob[key])))

    for test, (arm, baseline) in sorted(contrasts.items()):
        for model in [""] + models:
            cells = primary.contrast_cells(arm, baseline, model=model)
            if not cells:
                continue
            where = (f"over {cells.get('cells', 0)} stratum cells of {model}" if model
                     else f"over {cells.get('cells', 0)} classifier-by-stratum cells")
            for base in ("recall change", "specificity change", "share change"):
                triple = (cells.get(f"{base} median"), cells.get(f"{base} lowest"),
                          cells.get(f"{base} highest"))
                if all(v is not None for v in triple):
                    bank[3].append((
                        f"{base}: median, lowest and highest {where}, {arm} against "
                        f"{baseline} ({test})", triple))
            for base in ("recall change", "specificity change"):
                pair = (cells.get(f"{base} lowest"), cells.get(f"{base} highest"))
                if all(v is not None for v in pair):
                    bank[2].append((f"{base}: lowest and highest {where}, {arm} "
                                    f"against {baseline} ({test})", pair))

    log.say(f"    tuples of recomputed quantities available for matching: "
            f"{len(bank[2])} pairs, {len(bank[3])} triples")
    return bank


# --------------------------------------------------------------------------
# SECTION 9c -- what would be needed to verify a row that is not yet proven
# --------------------------------------------------------------------------

STATISTICAL_WORDS = (
    "interval", "p_value", "p value", "holm", "threshold", "d_prime", "d'",
    "shortfall", "replicate", "bootstrap", "low", "high", "bound", "alpha",
    "noninferiority", "equivalent", "power", "seed", "clopper", "spearman",
    "pearson", "correlation", "slope",
)


def classify_recomputability(row: dict, claim: Claim, shape: str) -> str:
    """Why a row is not raw verified, in terms of what evidence it needs.

    Four values: a measurement recomputed here; a measurement that could be
    recomputed from the primary records but was not matched; a measurement
    that rests on a saved statistical output this audit does not reproduce,
    such as a bootstrap interval; and an entry that is not a measurement.
    """
    if row["status"] == "NOT APPLICABLE":
        return "not a measurement"
    if row["raw_verified"] == "yes":
        return "raw verified: recomputed from the sample and the score matrices"
    haystack = " ".join(str(row.get(key, "")) for key in
                        ("record_selector", "results_sentence", "cell_identifier",
                         "results_table", "audit_expected_source")).lower()
    haystack += " " + str(claim.fields.get("field_name", "")).lower()
    if shape == "interval" or any(word in haystack for word in STATISTICAL_WORDS):
        return ("requires a saved statistical output: an interval, a P value or another "
                "quantity from the registered bootstrap, which this audit reads rather "
                "than reproduces")
    return ("recomputable from the primary records in principle, but no recomputed "
            "quantity reproduces it and the register does not say which it is")

# --------------------------------------------------------------------------
# SECTION 10 -- the run
# --------------------------------------------------------------------------

def probe_mounts(log: Log) -> "list[Path]":
    """Mounted volumes that hold a folder whose name looks like this project.

    Only a shallow look, two levels deep, so a mounted archive disk is found
    without walking every volume on the machine.
    """
    roots: "list[Path]" = []
    bases = [Path("/mnt"), Path("/media"), Path("/run/media"), Path("/Volumes"),
             Path("/srv"), Path("/data")]
    for base in bases:
        if not base.is_dir():
            continue
        try:
            first = list(base.iterdir())
        except OSError:
            continue
        for entry in first:
            if not entry.is_dir():
                continue
            if re.search(r"rewire", entry.name, re.I):
                roots.append(entry)
                continue
            try:
                for sub in entry.iterdir():
                    if sub.is_dir() and re.search(r"rewire", sub.name, re.I):
                        roots.append(sub)
            except OSError:
                continue
    for r in roots:
        log.write(f"    mounted candidate: {r}")
    return roots


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="REWIRE raw-source traceability audit (read-only).")
    ap.add_argument("--project", default=str(Path.home() / "Documents" / "REWIRE"),
                    help="project root to search")
    ap.add_argument("--audit-dir", default="",
                    help="folder holding the three audit files of 22 Nov 2026")
    ap.add_argument("--out", default="",
                    help="output folder; must sit inside a folder named audit")
    ap.add_argument("--also", action="append", default=[],
                    help="further root to search (archives, dated run folders); repeatable")
    ap.add_argument("--no-mounts", action="store_true",
                    help="do not probe mounted volumes")
    ap.add_argument("--hash-all", action="store_true",
                    help="hash bulk and very large files too")
    ap.add_argument("--selftest", action="store_true",
                    help="check this tool's own rules and arithmetic, then stop")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()

    if not args.audit_dir:
        print("--audit-dir is required (the folder holding the three audit files)",
              file=sys.stderr)
        return 2
    project = Path(args.project).expanduser()
    out = Path(args.out).expanduser() if args.out else project / "audit" / "raw_source_audit_20261122"
    parts = [p.lower() for p in out.parts]
    if not (any(p == "audit" for p in parts)
            or out.name.lower().startswith(("audit", "raw_source_audit",
                                            "rewire_audit"))):
        print("refusing to write outside an audit folder: " + str(out), file=sys.stderr)
        return 2
    if {"config", "code", "artifacts", "tables", "results", "prompts",
            "data"} & set(parts):
        print("refusing to write inside a project data or code folder: " + str(out),
              file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "execution.log")
    log.write(f"# {VERSION}")
    log.write(f"# started {log.started.isoformat()}")
    log.write(f"# project={project}")
    log.write(f"# out={out}")
    log.write("# this run opens project files read-only and writes only inside --out")

    log.say("=" * 78)
    log.say("REWIRE raw-source traceability audit | READ-ONLY | "
            + log.started.strftime("%Y-%m-%d %H:%M UTC"))
    log.say("=" * 78)

    # -- [1] the three audit files ---------------------------------------
    audit_dir = Path(args.audit_dir).expanduser()
    sheets: "dict[str, list[list[str]]]" = {}
    ledger_rows: "list[list[str]]" = []
    unverified_rows: "list[list[str]]" = []
    audit_files: "list[dict]" = []
    for path in sorted(audit_dir.glob("*")):
        if not path.is_file():
            continue
        try:
            digest = sha256_of(path)
        except OSError:
            digest = ""
        audit_files.append({"path": str(path), "name": path.name,
                            "bytes": path.stat().st_size, "sha256": digest})
        low = path.name.lower()
        if low.endswith(".xlsx") and "audit" in low:
            try:
                sheets = read_xlsx(path)
                log.write(f"    workbook: {path} sheets={list(sheets)}")
            except Exception as exc:
                log.say(f"  ! cannot read the audit workbook ({exc.__class__.__name__}): {path}")
        elif low.endswith(".csv"):
            with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
                rows = [r for r in csv.reader(fh)]
            if rows and "ID" in rows[0] and "Printed value" in rows[0]:
                ledger_rows = rows
                log.write(f"    ledger: {path} rows={len(rows)-1}")
            elif rows and "Priority" in rows[0]:
                unverified_rows = rows
                log.write(f"    unverified list: {path} rows={len(rows)-1}")

    log.say(f"[1] Audit inputs: {len(audit_files)} file(s) read, "
            f"{len(ledger_rows)-1 if ledger_rows else 0} ledger rows, "
            f"{len(sheets)} workbook sheet(s), "
            f"{len(unverified_rows)-1 if unverified_rows else 0} unresolved issues")
    if not ledger_rows and not sheets:
        log.say("  ! no audit register found in --audit-dir; nothing to trace")
        log.close()
        return 2

    # -- [2] discovery ----------------------------------------------------
    index = Index(log, hash_all=args.hash_all)
    roots = [project] + [Path(p).expanduser() for p in args.also]
    if not args.no_mounts:
        roots += probe_mounts(log)
    for root in roots:
        log.write(f"# walking {root}")
        index.walk(root)
    log.say(f"[2] Discovery: {len(index.records)} file(s) indexed under "
            f"{len(roots)} root(s), {len(index.dirs_searched)} directory(ies) searched, "
            f"{len(index.sensitive)} excluded by policy (never opened or hashed)")
    for root in roots:
        log.say(f"    root: {root}" + ("" if root.exists() else "  [NOT PRESENT]"))

    # -- [3] resolving the logical datasets -------------------------------
    prefer = [str(project)]
    resolved: "dict[str, dict]" = {"by_path": {r["path"]: r for r in index.records.values()}}
    present: "dict[str, str]" = {}
    for name, pattern in DATASETS.items():
        hits = index.find(pattern, prefer=prefer)
        if hits:
            resolved[name] = hits[0]
            resolved[name + "_all"] = hits
            present[name] = hits[0]["path"]
        else:
            present[name] = "NOT FOUND"
    # the project's own configuration may point at a folder outside the project:
    # those are searched too, and nothing else is.
    added: "list[Path]" = []
    if resolved.get("paths_config"):
        cfg_data = load_yaml(Path(resolved["paths_config"]["path"]))
        flat = json.dumps(cfg_data)
        for match in re.finditer(r'"((?:/|~|\.\./)[^"]{2,200})"', flat):
            raw = match.group(1)
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = (project / raw).resolve()
            target = candidate if candidate.is_dir() else candidate.parent
            if not target.is_dir():
                continue
            if any(str(target).startswith(str(Path(r).resolve())) for r in roots):
                continue
            if looks_sensitive(target.name):
                log.say(f"    configured location refused by policy: {target}")
                continue
            added.append(target)
    for extra in added:
        log.say(f"[2b] Also searching a location the project's configuration names: {extra}")
        index.walk(extra)
        roots.append(extra)
    if added:
        log.say(f"    index now holds {len(index.records)} file(s)")
        resolved["by_path"] = {r["path"]: r for r in index.records.values()}
        for name, pattern in DATASETS.items():
            hits = index.find(pattern, prefer=prefer)
            if hits:
                resolved[name] = hits[0]
                resolved[name + "_all"] = hits
                present[name] = hits[0]["path"]

    log.say("[3] Datasets found on disk (the first candidate is shown; for the "
            "score matrices the project's own loader chooses the part)")
    for name in DATASETS:
        where = present[name]
        count = len(resolved.get(name + "_all", []) or [])
        log.say(f"    {name:<22} " + ("NOT FOUND" if where == "NOT FOUND"
                                      else f"{where}  ({count} candidate(s))"))

    # -- [4] prompts, then the primary records ----------------------------
    prompts: "list[str]" = []
    cfg = resolved.get("prompts_config") or resolved.get("analysis_config")
    if cfg:
        data = load_yaml(Path(cfg["path"]))
        prompts = [k for k in data.keys()] if isinstance(data, dict) else []
    si_prompts = set()
    for row in (sheets.get("SI 11-12 cells") or [])[1:]:
        if len(row) > 4 and str(_row_get(row, (sheets["SI 11-12 cells"][0]), "DOCX col")) == "2":
            si_prompts.add(str(_row_get(row, sheets["SI 11-12 cells"][0], "Exact stored text")).strip())
    si_prompts.discard("Prompt")
    si_prompts.discard("")
    if si_prompts:
        prompts = sorted(si_prompts)
    log.say(f"[4] Prompt names in use: {', '.join(prompts) if prompts else 'none identified'}")

    primary = Primary(log, index, prompts)
    log.say("    loading the sample and the score matrices with the project's own "
            "loaders (analyse.videos_frame, analyse.score_matrix)")
    if not primary.from_project(project):
        log.say("    ! the sample and the score matrices could not be read through the "
                "project's own loaders, so nothing is recomputed from the per-video "
                "records in this run. This audit does not guess the frozen schema: "
                "mapping a reference label is the project's decision, not this tool's.")
        for problem in primary.problems:
            log.say(f"      {problem}")
    primary.build_cells()
    primary.build_registered()
    primary.cross_check = primary.verify_against_project()
    resolved["scores_records"] = {r["path"]: r for r in (resolved.get("scores_all") or [])}
    usable = primary.cells is not None and not primary.cells.empty
    log.say(f"    loaded with the project's own code: "
            f"{'yes' if primary.loaded_with_project_code else 'no'}")
    log.say(f"    sample: {primary.sample_path or 'NOT IDENTIFIED'}"
            + (f"  ({len(primary.sample)} videos)" if primary.sample is not None else ""))
    log.say(f"    score matrices: {len(primary.scores)}"
            + (f"  part={primary.part!r} mode={primary.mode!r}" if primary.part else ""))
    for model, path in primary.score_paths.items():
        log.say(f"      {model:<22}{path or 'path not resolved'}")
    log.say(f"    per stratum cells recomputed: "
            f"{0 if not usable else len(primary.cells)}")
    log.say(f"    cross-check against the project's own by_stratum: {primary.cross_check}")
    log.say(f"    the project's own estimator, recomputed here: {primary.registered_note}")
    for problem in primary.problems:
        log.say(f"    ! {problem}")

    contrasts: dict = {}
    if primary.settings:
        contrasts = registered_contrasts(primary.settings, prompts)
    if not contrasts and resolved.get("analysis_config"):
        contrasts = registered_contrasts(
            load_yaml(Path(resolved["analysis_config"]["path"])), prompts)
    barriers: dict = {}
    comp = index.find(r"^composition\.py$", prefer=[str(project / "code")])
    if comp:
        barriers = barriers_from_source(comp[0]["path"])
    log.say("[4b] Contrasts read from the configuration: "
            + (", ".join(f"{t}={a} vs {b}" for t, (a, b) in sorted(contrasts.items()))
               or "none readable"))
    log.say(f"    component names read from the composition module: "
            + (", ".join(sorted(barriers)) or "none readable"))


    # -- [5] the pointer index over saved outputs -------------------------
    values = ValueIndex(log)
    for name in ("analysis_json", "composition_json", "operational_json",
                 "selective", "recall_family", "amendments"):
        for rec in resolved.get(name + "_all", []) or []:
            p = Path(rec["path"])
            if p.suffix.lower() == ".json":
                values.add_json(p, rec.get("sha256", ""))
    try:
        import pandas as pd
        for name in ("composition_strata", "composition_contrast", "composition_language",
                     "sample_characteristics", "operational", "operational_queue",
                     "selective", "recall_family"):
            for rec in resolved.get(name + "_all", []) or []:
                p = Path(rec["path"])
                if p.suffix.lower() != ".csv":
                    continue
                try:
                    frame = pd.read_csv(p)
                except Exception as exc:
                    log.write(f"    value index: {p} unreadable ({exc.__class__.__name__})")
                    continue
                frame, _ = drop_text_columns(frame)
                values.add_table(p, rec.get("sha256", ""), frame,
                                 ["model", "prompt", "stratum", "test", "contrast",
                                  "country", "language"])
    except ImportError:
        log.say("    ! pandas is not importable, so saved tables were not indexed")

    # counts taken straight off the sample, so a design number can be checked
    if primary.sample is not None:
        rec = resolved.get("by_path", {}).get(primary.sample_path, {})
        digest, spath = rec.get("sha256", ""), primary.sample_path or ""
        s = primary.sample
        pos = int((s["is_positive"] == True).sum())   # noqa: E712
        neg = int((s["is_positive"] == False).sum())  # noqa: E712
        pairs = [
            ("count of rows in the sample table", len(s), spath, digest),
            ("count of distinct strata in the sample table", s["stratum"].nunique(),
             spath, digest),
            ("count of positive reference labels", pos, spath, digest),
            ("count of negative reference labels", neg, spath, digest),
            ("positives as a share of the sample", pos / len(s) if len(s) else 0,
             spath, digest),
            ("positives as a percentage of the sample",
             100.0 * pos / len(s) if len(s) else 0, spath, digest),
        ]
        if "country" in s.columns:
            pairs.append(("count of distinct countries in the sample table",
                          s["country"].nunique(), spath, digest))
        if "channel_id" in s.columns:
            pairs.append(("count of distinct channels in the sample table",
                          s["channel_id"].nunique(), spath, digest))
        for model, wide in primary.scores.items():
            p = primary.score_paths.get(model, "")
            d = resolved.get("by_path", {}).get(p, {}).get("sha256", "")
            pairs.append((f"count of prompt columns in the score table for {model}",
                          len(wide.columns), p, d))
            pairs.append((f"count of answered cells in the score table for {model}",
                          int(wide.notna().to_numpy().sum()), p, d))
        frame_rows = ((primary.frame_cfg or {}).get("table_1b") or {}).get("rows") or []
        if frame_rows:
            fpath = resolved.get("frame_config", {}).get("path", "")
            fdig = resolved.get("frame_config", {}).get("sha256", "")
            pos = sum(float(r[2]) for r in frame_rows if len(r) > 3)
            neg = sum(float(r[3]) for r in frame_rows if len(r) > 3)
            pairs += [
                ("count of strata in config/frame.yaml table_1b", len(frame_rows),
                 fpath, fdig),
                ("count of distinct countries in config/frame.yaml table_1b",
                 len({str(r[0]) for r in frame_rows}), fpath, fdig),
                ("positives in the retrieval frame, summed over config/frame.yaml "
                 "table_1b", pos, fpath, fdig),
                ("negatives in the retrieval frame, summed over config/frame.yaml "
                 "table_1b", neg, fpath, fdig),
                ("videos in the retrieval frame, summed over config/frame.yaml table_1b",
                 pos + neg, fpath, fdig),
                ("prevalence in the retrieval frame as a share",
                 pos / (pos + neg) if (pos + neg) else 0, fpath, fdig),
                ("prevalence in the retrieval frame as a percentage",
                 100.0 * pos / (pos + neg) if (pos + neg) else 0, fpath, fdig),
            ]
        values.add_constants(pairs)
        log.write(f"    constants indexed: {len(pairs)}")

    # every quantity this audit recomputes from the per-video records, each
    # with the formula, the selector and the denominators in its locator
    if primary.cells is not None and not primary.cells.empty:
        pairs = []

        def source_of(model):
            path = primary.score_paths.get(model, "")
            digest = resolved.get("by_path", {}).get(path, {}).get("sha256", "")
            return path, digest

        for model in sorted(primary.scores):
            path, digest = source_of(model)
            block = primary.cells[primary.cells["model"] == model]
            for _, cell in block.iterrows():
                for field, formula in (
                        ("recall", "true positives / answered positives"),
                        ("specificity", "(answered negatives - false positives) "
                                        "/ answered negatives")):
                    pairs.append((
                        f"recomputed {field} of {model} under {cell['prompt']} in "
                        f"{cell['stratum']} = {formula}; "
                        f"{cell['true_positives']:.0f} of {cell['answered_positives']} "
                        f"answered positives, {cell['false_positives']:.0f} of "
                        f"{cell['answered_negatives']} answered negatives",
                        cell[field], path, digest))
            for prompt in sorted({str(c) for c in primary.scores[model].columns}):
                rates = primary.rates(model, prompt)
                for key, value in rates.items():
                    if key in ("strata",):
                        continue
                    pairs.append((f"recomputed {key} of {model} under {prompt}, over "
                                  f"{rates['strata']} strata", value, path, digest))
                spread = primary.spread(model, prompt)
                for key, value in spread.items():
                    if key == "strata":
                        continue
                    pairs.append((f"recomputed {key} of stratum recall for {model} under "
                                  f"{prompt}, over {spread['strata']} strata",
                                  value, path, digest))
                gap = primary.language_gap(model, prompt)
                for key, value in gap.items():
                    if key == "countries":
                        continue
                    pairs.append((f"recomputed {key} (local minus English, within country "
                                  f"then averaged) for {model} under {prompt}, over "
                                  f"{gap.get('countries', 0)} countries",
                                  value, path, digest))
            for test, (arm, baseline) in sorted(contrasts.items()):
                diff = primary.difference(model, arm, baseline)
                for key, value in diff.items():
                    if key.startswith("answered"):
                        continue
                    pairs.append((f"recomputed {key} for {test} ({arm} against "
                                  f"{baseline}) in {model}", value, path, digest))
            prevalences = (primary.settings or {}).get("tradeoff_prevalences") or []
            per = (primary.settings or {}).get("tradeoff_per")
            if per and prevalences:
                for prompt in sorted({str(c) for c in primary.scores[model].columns}):
                    for prevalence in prevalences:
                        counts = primary.operating(model, prompt, float(prevalence),
                                                   int(per))
                        for key, value in counts.items():
                            pairs.append((
                                f"recomputed {key} per {per} videos screened at "
                                f"prevalence {prevalence:.4g} for {model} under {prompt}",
                                value, path, digest))
        for test, (arm, baseline) in sorted(contrasts.items()):
            across = primary.contrast_cells(arm, baseline)
            for key, value in across.items():
                if key == "cells":
                    continue
                pairs.append((f"recomputed {key} for {test} ({arm} against {baseline}) "
                              f"over {across.get('cells', 0)} classifier-by-stratum cells",
                              value, " | ".join(sorted(primary.score_paths.values())), ""))
        values.add_constants(pairs)
        log.say(f"    quantities recomputed from the per-video records and indexed: "
                f"{len(pairs)}")

    values.finalize()
    tuple_bank = build_tuple_bank(primary, contrasts, log)
    log.say(f"[5] Pointer index: {values.values_indexed} value(s) from "
            f"{len(values.files)} saved file(s) and the sample's own counts")

    # -- [6] the claims ---------------------------------------------------
    claims = load_claims(sheets, ledger_rows, log)
    log.say(f"[6] Claims in the register: {len(claims)}")

    rows = [resolve(c, primary, values, resolved, present, contrasts, barriers,
                    tuple_bank) for c in claims]

    # -- [7] outputs ------------------------------------------------------
    columns = list(rows[0].keys()) if rows else []
    master = out / "rewire_raw_source_master_map.csv"
    with open(master, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

    exceptions = [r for r in rows
                  if r["status"] in ("MISMATCH", "NOT FOUND") or r["raw_verified"] != "yes"]
    exc_path = out / "rewire_raw_source_exceptions.csv"
    with open(exc_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(exceptions)

    coverage = [["Kind", "Detail", "Note"]]
    for d in index.dirs_searched:
        coverage.append(["directory searched", d, ""])
    for d, why in index.dirs_skipped:
        coverage.append(["directory not searched", d, why])
    for name in DATASETS:
        coverage.append(["dataset", name, present[name]])
    for rec in index.sensitive:
        coverage.append(["excluded by policy", rec["path"],
                         f"{rec['bytes']} bytes, {rec['mtime']}, never opened or hashed"])
    for problem in primary.problems:
        coverage.append(["primary record problem", problem, ""])
    cov_path = out / "rewire_search_coverage.csv"
    with open(cov_path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(coverage)

    manifest_rows = [["path", "name", "bytes", "mtime_utc", "sha256", "hashed", "note"]]
    for rec in sorted(index.records.values(), key=lambda r: r["path"]):
        manifest_rows.append([rec["path"], rec["name"], rec["bytes"], rec["mtime"],
                              rec["sha256"], rec["hashed"], rec["note"]])
    man_path = out / "rewire_source_manifest.csv"
    with open(man_path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(manifest_rows)

    # updated workbook: originals preserved, new sheets appended
    new_sheets: "dict[str, list[list[str]]]" = {k: v for k, v in sheets.items()}
    header_rows = [
        ["Field", "Value"],
        ["Primary records", "sample and per-video score matrices, loaded with "
         "analyse.videos_frame and analyse.score_matrix"],
        ["Registered estimator", primary.registered_note],
        ["Cross-check against the project's own by_stratum", primary.cross_check],
        ["Audit run", VERSION],
        ["Run started (UTC)", log.started.isoformat()],
        ["Project root", str(project)],
        ["Roots searched", "; ".join(str(r) for r in roots)],
        ["Files indexed", str(len(index.records))],
        ["Sample table", primary.sample_path or "NOT IDENTIFIED"],
        ["Score tables", "; ".join(f"{m}={p}" for m, p in primary.score_paths.items())
         or "NOT IDENTIFIED"],
        ["Claims examined", str(len(rows))],
        ["Original audit entries", "preserved unchanged in the sheets above"],
        ["Changes recorded in", "Raw source map; Raw exceptions; Search coverage"],
    ]
    new_sheets["Run header 2026-11-22"] = header_rows
    new_sheets["Raw source map"] = [columns] + [[str(r[c]) for c in columns] for r in rows]
    new_sheets["Raw exceptions"] = [columns] + [[str(r[c]) for c in columns] for r in exceptions]
    new_sheets["Search coverage"] = coverage[:50000]
    open_items = [r for r in rows
                  if r["status"] in ("MISMATCH", "NOT FOUND")
                  or r["recomputability"].startswith("recomputable")]
    open_path = out / "rewire_open_items.csv"
    with open(open_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(open_items)
    new_sheets["Open items"] = [columns] + [[str(r[c]) for c in columns]
                                            for r in open_items]
    needs_stats = [r for r in rows if r["recomputability"].startswith("requires")]
    new_sheets["Needs saved statistics"] = [columns] + [
        [str(r[c]) for c in columns] for r in needs_stats]
    wb_path = out / "REWIRE_final_results_raw_source_audit_UPDATED.xlsx"
    write_xlsx(wb_path, new_sheets)

    outputs = [master, exc_path, open_path, cov_path, man_path, wb_path, log.path,
               Path(__file__).resolve()]
    sha_path = out / "SHA256SUMS.txt"
    with open(sha_path, "w", encoding="utf-8") as fh:
        for p in outputs:
            if p.exists() and p != sha_path:
                fh.write(f"{sha256_of(p)}  {p.name}\n")

    # -- [8] the terminal report ------------------------------------------
    counts: "dict[str, int]" = defaultdict(int)
    by_kind: "dict[tuple[str, str], int]" = defaultdict(int)
    for r in rows:
        counts[r["status"]] += 1
        by_kind[(r["claim_kind"], r["status"])] += 1
    raw_yes = sum(1 for r in rows if r["raw_verified"] == "yes")

    log.say("")
    log.say("[7] Verification outcome")
    for status in ("VERIFIED", "MISMATCH", "NOT FOUND", "NOT APPLICABLE"):
        log.say(f"    {status:<16}{counts.get(status, 0):>6}")
    log.say(f"    {'raw verified':<16}{raw_yes:>6}  (recomputed from the per-video "
            "scores and the sample)")
    log.say(f"    {'how it was read':<16}"
            + "  the sample and the per-video score matrices, loaded with the "
            + ("project's own loaders" if primary.loaded_with_project_code
               else "files read directly"))
    log.say(f"    {'cross-check':<16}  {primary.cross_check}")
    log.say("")
    log.say("    by claim type")
    raw_by_kind: "dict[str, int]" = defaultdict(int)
    for r in rows:
        if r["raw_verified"] == "yes":
            raw_by_kind[r["claim_kind"]] += 1
    for (kind, status), n in sorted(by_kind.items()):
        extra = (f"   of which raw verified: {raw_by_kind.get(kind, 0)}"
                 if status == "VERIFIED" and raw_by_kind.get(kind) else "")
        log.say(f"      {kind:<24}{status:<16}{n:>6}{extra}")

    log.say("")
    log.say("[7b] What each claim would take to prove, by evidence it needs")
    kinds: "dict[str, int]" = defaultdict(int)
    for r in rows:
        kinds[r["recomputability"].split(":")[0]] += 1
    for kind, n in sorted(kinds.items(), key=lambda kv: -kv[1]):
        log.say(f"    {n:>5}  {kind}")

    mismatches = [r for r in rows if r["status"] == "MISMATCH"]
    if mismatches:
        log.say("")
        log.say(f"[8] Mismatches ({len(mismatches)}), first 25")
        for r in mismatches[:25]:
            log.say(f"    {r['claim_id']:<14}{r['reported_number'][:26]:>26}  "
                    f"{r['results_table']} {r['cell_identifier']}")
            log.say(f"      printed value with no record : "
                    f"{r['unmatched_values'] or '(none)'}")
            log.say(f"      recomputed here             : "
                    f"{r['independent_value'] or '(not recomputed)'}")
            log.say(f"      why                         : {r['reason'][:100]}")

    missing = [r for r in rows if r["status"] == "NOT FOUND"]
    if missing:
        reasons: "dict[str, int]" = defaultdict(int)
        for r in missing:
            reasons[r["reason"][:90]] += 1
        log.say("")
        log.say(f"[9] Evidence still missing ({len(missing)} claim(s)), by reason")
        for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
            log.say(f"    {n:>5}  {reason}")

    log.say("")
    log.say("[10] Written")
    for p in outputs + [sha_path]:
        log.say(f"    {p}")
    log.say("")
    log.say("Nothing in the project was modified; no classification was rerun; "
            "no registered decision was touched.")
    log.say("RESULT: COMPLETE" if not mismatches else "RESULT: COMPLETE WITH MISMATCHES")
    log.close()
    return 0


# --------------------------------------------------------------------------
# SECTION 11 -- self-test: proves the machinery on this machine, reads nothing
# --------------------------------------------------------------------------

def selftest() -> int:
    """Checks every rule this audit depends on, on synthetic values only."""
    import tempfile
    failures = []

    def check(name, ok, detail=""):
        print(("  PASS  " if ok else "  FAIL  ") + name
              + (f"   {detail}" if detail and not ok else ""))
        if not ok:
            failures.append(name)

    print("[selftest] printed values")
    check("a plain number parses", parse_number("0.2640") == 0.2640)
    check("a unicode minus parses", parse_number("−0.1502") == -0.1502)
    check("a signed number parses", parse_number("+0.0092") == 0.0092)
    check("a thousands separator parses", parse_number("18,808") == 18808)
    check("printed precision is honoured",
          same_number(0.264, 0.26438, "0.2640") is False
          and same_number(0.2644, 0.26438, "0.2644") is True)
    check("a classifier name is a label, not a measurement",
          classify_printed("GPT-4o-mini")[0] == "label")
    check("a decision word holds no number", classify_printed("not held")[0] == "none")
    check("an interval is two numbers",
          classify_printed("[−0.1639, −0.1369]")[0] == "interval")
    check("a pair joined by a word is two numbers",
          classify_printed("43.5 against 63.6")[0] == "pair")
    check("a sum of test names is a label",
          classify_printed("T7 + T8")[0] == "label")
    check("a date in a sentence is recognised",
          date_tokens("specified on 21 November 2026, after the results")
          == {"21", "2026"})
    check("a date range in a sentence is recognised",
          "20" in date_tokens("administered on 20 and 21 November 2026"))

    print("[selftest] files this audit must never open")
    for name in ("cookies.txt", ".env", ".env.openai.backup", "openai_api_key.json",
                 "id_rsa", "service.pem"):
        check(f"{name} is excluded", looks_sensitive(name))
    for name in ("composition_strata.csv", "scores_gpt-4o-mini.parquet",
                 "analysis.yaml", "environment.yml"):
        check(f"{name} is not excluded", not looks_sensitive(name))

    print("[selftest] the spreadsheet writer and reader")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t.xlsx"
        original = {"Sheet A": [["h1", "h2"], ["−0.1502", "a & b < c"], ["", "x"]],
                    "Sheet B": [["only"]]}
        write_xlsx(path, original)
        back = read_xlsx(path)
        check("both sheets come back", sorted(back) == ["Sheet A", "Sheet B"])
        check("a unicode minus survives", back["Sheet A"][1][0] == "−0.1502")
        check("markup characters survive", back["Sheet A"][1][1] == "a & b < c")

    print("[selftest] the arithmetic")
    try:
        import pandas as pd
    except ImportError:
        print("  SKIP  pandas is not importable, so the arithmetic was not checked")
        pd = None
    if pd is not None:
        log = Log(Path(tempfile.mkdtemp()) / "selftest.log")
        primary = Primary(log, Index(log), ["plain", "definition"])
        primary.sample = pd.DataFrame([
            {"video_id": "a", "stratum": "x:english", "country": "x",
             "language": "English", "label": "positive", "is_positive": True},
            {"video_id": "b", "stratum": "x:english", "country": "x",
             "language": "English", "label": "positive", "is_positive": True},
            {"video_id": "c", "stratum": "x:english", "country": "x",
             "language": "English", "label": "negative", "is_positive": False},
            {"video_id": "d", "stratum": "x:local", "country": "x",
             "language": "local", "label": "positive", "is_positive": True},
            {"video_id": "e", "stratum": "x:local", "country": "x",
             "language": "local", "label": "negative", "is_positive": False},
            {"video_id": "f", "stratum": "y:local", "country": "y",
             "language": "local", "label": "positive", "is_positive": True},
        ])
        primary.scores = {"m": pd.DataFrame(
            {"plain": [1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
             "definition": [1.0, 0.0, 0.0, float("nan"), 0.0, 1.0]},
            index=pd.Index(["a", "b", "c", "d", "e", "f"], name="video_id"))}
        primary.score_paths = {"m": "/synthetic"}
        primary.build_cells()
        cells = primary.cells.set_index(["prompt", "stratum"])
        check("recall is the answered positives classified positive",
              abs(cells.loc[("definition", "x:english"), "recall"] - 0.5) < 1e-12)
        check("an unanswered call leaves its denominator",
              math.isnan(cells.loc[("definition", "x:local"), "recall"]))
        check("specificity is the answered negatives not selected",
              abs(cells.loc[("plain", "x:english"), "specificity"] - 0.0) < 1e-12
              and abs(cells.loc[("definition", "x:local"), "specificity"] - 1.0) < 1e-12)
        spread = primary.spread("m", "definition")
        check("the spread covers only the strata with a value", spread["strata"] == 2)
        check("the spread is the population standard deviation",
              abs(spread["s.d."] - 0.25) < 1e-12, str(spread))
        check("the range is the highest less the lowest",
              abs(spread["range"] - 0.5) < 1e-12)
        gap = primary.language_gap("m", "plain")
        check("the language gap is local minus English, within country",
              gap["countries"] == 1 and abs(gap["recall gap"] - 0.0) < 1e-12, str(gap))
        contrast = primary.contrast_cells("definition", "plain", model="m")
        check("a contrast covers every stratum of the classifier",
              contrast["cells"] == 3, str(contrast.get("cells")))
        check("the contrast's recall change is negative here",
              contrast["recall change median"] < 0)
        pooled = primary.pooled_difference("m", "definition", "plain")
        check("the pooled difference is a difference of pooled rates",
              abs(pooled["recall difference"] - (2 / 3 - 1.0)) < 1e-12,
              str(pooled.get("recall difference")))
        log.close()

    print("[selftest] reading the project's own definitions")
    contrasts = registered_contrasts(
        {"tests": {"T1": {"arm": "full_rewire", "baseline": "generic_guidance"},
                   "T2": {"arm": "definition", "baseline": "plain"}}},
        ["full_rewire", "generic_guidance", "definition", "plain"])
    check("the two prompts of a test are read from the configuration",
          contrasts.get("T1") == ("full_rewire", "generic_guidance")
          and contrasts.get("T2") == ("definition", "plain"), str(contrasts))
    check("a test with no prompts in the configuration is left out",
          registered_contrasts({"tests": {"T5": {"note": "see the plan"}}},
                               ["plain"]) == {})
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "composition.py"
        src.write_text('BARRIERS = {"T2": {"barrier": "B, structural or conceptual",\n'
                       '                   "changes": "the definition"}}\n')
        barriers = barriers_from_source(src)
        check("a component name is read from the composition module",
              test_from_label("B, structural or conceptual: the definition",
                              barriers) == "T2", str(barriers))
    check("a row that names no test is not attributed to one",
          test_from_label("GPT-4o-mini", {}) == "")

    print("[selftest] identifying a quantity without assuming it")
    if pd is not None:
        log2 = Log(Path(tempfile.mkdtemp()) / "selftest2.log")
        bank = {2: [("quantity A", (1.0, 2.0)), ("quantity B", (1.0, 3.0)),
                    ("quantity C", (1.0, 2.0))],
                3: [("quantity D", (0.5, 0.1, 0.9))]}
        uniq = [label for label, tup in bank[2]
                if same_number(1.0, tup[0], "1.000") and same_number(3.0, tup[1], "3.000")]
        check("a pair that one quantity alone reproduces is identified",
              uniq == ["quantity B"])
        ambiguous = [label for label, tup in bank[2]
                     if same_number(1.0, tup[0], "1.000")
                     and same_number(2.0, tup[1], "2.000")]
        check("a pair that two quantities reproduce is left ambiguous",
              len(ambiguous) == 2)
        values2 = ValueIndex(log2)
        values2.add_constants([("recomputed thing", 0.13835, "/synthetic", "")])
        values2.finalize()
        hits, note = values2.lookup_value(0.5, 4)
        check("a value that is not there is not matched", not hits)
        hits, note = values2.lookup_value(-0.1384, 4)
        check("a match on the opposite sign is labelled as one",
              bool(hits) and "sign reversed" in note, note)
        hits, note = values2.lookup_value(0.1383, 4)
        check("a record on the printed rounding boundary is matched",
              bool(hits) and "rounding boundary" in note, note)
        near, gap = values2.nearest(0.2)
        check("the nearest record is reported with its distance",
              near and abs(gap - abs(0.2 - 0.13835)) < 1e-12)
        log2.close()

    print("[selftest] what a row would need to be proven")
    checks = (
        ({"status": "VERIFIED", "raw_verified": "yes"}, "single", "raw verified"),
        ({"status": "VERIFIED", "raw_verified": "no",
          "record_selector": "/experimental/T4/specificity/interval/low"},
         "interval", "requires a saved statistical output"),
        ({"status": "NOT FOUND", "raw_verified": "no"}, "single",
         "recomputable from the primary records"),
        ({"status": "NOT APPLICABLE", "raw_verified": "no"}, "none",
         "not a measurement"),
    )
    for row, shape, expected in checks:
        claim = Claim("x", "Narrative numeric", "0.1")
        got = classify_recomputability(dict({"results_sentence": "", "cell_identifier": "",
                                             "results_table": "",
                                             "audit_expected_source": "",
                                             "record_selector": ""}, **row), claim, shape)
        check(f"a row needing {expected[:28]} says so", got.startswith(expected), got)

    print("[selftest] the write guard")
    import contextlib
    with contextlib.redirect_stderr(io.StringIO()) as captured:
        rc = main(["--project", "/nonexistent", "--audit-dir", "/nonexistent",
                   "--out", "/tmp/rewire_selftest_outputs"])
    check("the refusal says why", "refusing to write" in captured.getvalue())
    check("writing outside an audit folder is refused", rc == 2
          and not Path("/tmp/rewire_selftest_outputs").exists())

    print()
    print("SELFTEST: PASSED" if not failures
          else f"SELFTEST: {len(failures)} FAILED -> {failures}")
    return 0 if not failures else 1

if __name__ == "__main__":
    raise SystemExit(main())
REWIRE_FILE_END

echo
echo "[2] Proving the tool on this machine (reads nothing)"
if ! "$PY" -I "$TOOL_DIR/audit_discovery.py" --selftest; then
  echo "  ! the self-test failed; nothing was audited and nothing was written"
  exit 1
fi

echo
echo "[3] Checking the audit register is here"
missing=0
for f in "REWIRE_final_results_raw_source_audit_20261122.xlsx" \
         "REWIRE_raw_proof_ledger_20261122.csv" \
         "REWIRE_unverified_raw_sources_20261122.csv"; do
  if [ -f "$AUDIT_INPUTS/$f" ]; then
    echo "  found: $f"
  else
    echo "  MISSING: $f"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo
  echo "  Copy the three audit files into $AUDIT_INPUTS and run this again:"
  echo "    mkdir -p $AUDIT_INPUTS"
  echo "    cp /path/to/REWIRE_final_results_raw_source_audit_20261122.xlsx \\"
  echo "       /path/to/REWIRE_raw_proof_ledger_20261122.csv \\"
  echo "       /path/to/REWIRE_unverified_raw_sources_20261122.csv \\"
  echo "       $AUDIT_INPUTS/"
  echo "  The ledger alone is enough to run, but the workbook carries the"
  echo "  selectors for the Supplementary Table 11 and 12 cells."
  exit 2
fi

echo
echo "[4] Running the audit"
ARGS=(--project "$PROJECT" --audit-dir "$AUDIT_INPUTS" --out "$TOOL_DIR")
for root in $EXTRA_ROOTS; do ARGS+=(--also "$root"); done
if [ -n "$HASH_ALL" ]; then ARGS+=(--hash-all); fi
"$PY" -I "$TOOL_DIR/audit_discovery.py" "${ARGS[@]}"
status=$?

echo
echo "[5] Outputs"
ls -l "$TOOL_DIR" | sed 's/^/    /'
echo
echo "    To hand them back, paste the terminal output above and attach:"
echo "      $TOOL_DIR/rewire_raw_source_master_map.csv"
echo "      $TOOL_DIR/rewire_open_items.csv"
echo "      $TOOL_DIR/rewire_raw_source_exceptions.csv"
echo "      $TOOL_DIR/REWIRE_final_results_raw_source_audit_UPDATED.xlsx"
echo "      $TOOL_DIR/SHA256SUMS.txt"
echo "    The source manifest and the coverage file are large; attach them if"
echo "    a row needs chasing."
exit $status
