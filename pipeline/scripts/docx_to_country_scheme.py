# scripts/docx_to_country_scheme.py
# Parse tables into countries/notes/_countries.json (country + variants)

import json, re
from pathlib import Path
from typing import List, Dict, Iterator, Union
from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table

ROOT = Path(__file__).resolve().parents[1]
IN_DOC = ROOT / "Comprehensive YouTube Scraping Plan.docx"
OUT_DIR = ROOT / "countries" / "notes"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "_countries.json"

COUNTRY_HEADER_RE = re.compile(r"^\s*\d+\.\s*(.+?)\s*$")  # e.g., "1. Afghanistan"

def slugify(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^\w\-]+", "", s)
    return s

def is_country_heading(text: str) -> str | None:
    m = COUNTRY_HEADER_RE.match(text or "")
    return m.group(1).strip() if m else None

def iter_block_items(parent) -> Iterator[Union[Paragraph, Table]]:
    """
    Yield paragraphs and tables in document order.
    From python-docx cookbook pattern.
    """
    from docx.oxml.text.paragraph import CT_P
    from docx.oxml.table import CT_Tbl
    for child in parent.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)

def table_looks_like_region(tbl: Table) -> bool:
    try:
        if not tbl.rows:
            return False
        hdr = [c.text.strip().lower() for c in tbl.rows[0].cells]
        # must include Region and Language somewhere in header row
        has_region   = any("region" in h for h in hdr)
        has_language = any("language" in h for h in hdr)
        return has_region and has_language
    except Exception:
        return False

def extract_variants_from_table(tbl: Table) -> List[Dict]:
    """
    Expect columns like: Region | Language | Search Query (others OK).
    Build variants as 'Region — Language' with slug 'region_language'.
    """
    variants = []
    if not tbl.rows or len(tbl.rows) < 2:
        return variants

    # Build a simple column-name index map using header row
    header = [c.text.strip().lower() for c in tbl.rows[0].cells]
    # find best column matches
    def find_col(name: str) -> int | None:
        for i, h in enumerate(header):
            if name in h:
                return i
        return None

    col_region   = find_col("region")
    col_language = find_col("language")

    if col_region is None and col_language is None:
        return variants

    for row in tbl.rows[1:]:
        cells = [c.text.strip() for c in row.cells]
        # guard against ragged rows
        r = cells[col_region] if (col_region is not None and col_region < len(cells)) else ""
        l = cells[col_language] if (col_language is not None and col_language < len(cells)) else ""
        if not r and not l:
            continue
        name = r if not l else f"{r} — {l}"
        vslug = slugify(f"{r} {l}".strip())
        if name and vslug:
            variants.append({"name": name, "slug": vslug})

    # de-dupe
    seen = set()
    uniq = []
    for v in variants:
        key = (v["name"].lower(), v["slug"])
        if key not in seen:
            uniq.append(v)
            seen.add(key)
    return uniq

def parse_docx_to_countries(doc: Document) -> List[Dict]:
    countries: List[Dict] = []
    current = None

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = (block.text or "").strip()
            name = is_country_heading(text)
            if name:
                # start a new country
                current = {"name": name, "slug": slugify(name), "variants": []}
                countries.append(current)
        elif isinstance(block, Table):
            if current is None:
                continue  # tables before first heading → ignore
            if table_looks_like_region(block):
                variants = extract_variants_from_table(block)
                if variants:
                    current["variants"].extend(variants)

    # add global fallback for your app
    countries.append({"name": "Global", "slug": "global", "variants": []})

    # final clean-up: de-dupe variants per country
    for c in countries:
        seen = set()
        cleaned = []
        for v in c["variants"]:
            key = (v["name"].lower(), v["slug"])
            if key not in seen:
                cleaned.append(v)
                seen.add(key)
        c["variants"] = cleaned

    return countries

def main():
    if not IN_DOC.exists():
        raise SystemExit(f"❌ Missing: {IN_DOC}")

    doc = Document(IN_DOC)
    countries = parse_docx_to_countries(doc)

    OUT_JSON.write_text(json.dumps(countries, ensure_ascii=False, indent=2), encoding="utf-8")

    total_variants = sum(len(c["variants"]) for c in countries)
    print(f"[ok] wrote {OUT_JSON} with {len(countries)} countries and {total_variants} variants")
    for c in countries[:5]:
        print(f" - {c['name']} ({len(c['variants'])} variants)")

if __name__ == "__main__":
    main()
