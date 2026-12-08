"""Cue files: loading and checks (A17, B02; Supplementary Methods 6).

The generated files (cues/generated/<country>.json) were written by the
generation script in October 2025 and are read-only. The reviewed files
(cues/reviewed/), the change log and the fingerprints of 20 October come from
the project PC; until they are in place, only the generated files can be
checked, and the freeze refuses to run. The classification prompts use the
reviewed files.
"""
from __future__ import annotations

import json
from pathlib import Path

CUES_PER_COUNTRY = 10


def load_folder(folder: Path, countries: list[str]) -> dict[str, list[str]]:
    """Cue lists by country (lowercase), checked for shape."""
    if not folder.is_dir():
        raise ValueError(f"cue folder missing: {folder}")
    cues: dict[str, list[str]] = {}
    for country in countries:
        path = folder / f"{country.lower()}.json"
        if not path.is_file():
            raise ValueError(f"no cue file for {country} in {folder.name}")
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        items = data.get("cues")
        if not isinstance(items, list) or len(items) != CUES_PER_COUNTRY:
            raise ValueError(f"{path.name}: expected {CUES_PER_COUNTRY} cues, "
                             f"found {len(items) if isinstance(items, list) else type(items).__name__}")
        if any(not isinstance(cue, str) or not cue.strip() for cue in items):
            raise ValueError(f"{path.name}: a cue is empty or not text")
        cues[country.lower()] = [cue.strip() for cue in items]
    return cues


def compare(generated: dict[str, list[str]], reviewed: dict[str, list[str]]) -> dict:
    """How the reviewed files differ from the generated ones (A17).

    The review replaced exactly 24 cues in 15 countries and changed nothing
    else; the caller checks these totals against the review record.
    """
    differing, by_country = 0, {}
    for country in sorted(generated):
        changed = sum(1 for old, new in zip(generated[country], reviewed[country]) if old != new)
        if changed:
            by_country[country] = changed
            differing += changed
    return {"cues_differing": differing, "countries_changed": len(by_country), "by_country": by_country}
