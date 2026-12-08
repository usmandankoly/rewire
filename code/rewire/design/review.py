"""Rebuild and check the reviewed cue files (A17; Supplementary Methods 6, Table 3).

The reviewed files are the generated files with the 24 corrections of
Supplementary Table 3 applied, and nothing else changed. The checks are the
figures the Supplementary Information states: 24 corrections in 15 countries,
Estonia and Egypt unflagged, 14 inaccurate and 12 stereotyping flags (2 both),
and the length of each correction relative to the cue it replaces, from 0.62
(France 8) to 1.42 (India 8). The last check depends on the original cues, so
it fails if a cue number or an original were wrong.
"""
from __future__ import annotations

import csv
from pathlib import Path


def load_corrections(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["cue"] = int(row["cue"])
    return rows


def apply(generated: dict[str, list[str]], corrections: list[dict]) -> dict[str, list[str]]:
    """The reviewed cue lists: each correction replaces one cue."""
    reviewed = {country: list(cues) for country, cues in generated.items()}
    for row in corrections:
        country, index = row["country"], row["cue"]
        if country not in reviewed:
            raise ValueError(f"correction for unknown country {country}")
        if not 1 <= index <= len(reviewed[country]):
            raise ValueError(f"{country}: no cue {index}")
        if reviewed[country][index - 1] == row["corrected"]:
            raise ValueError(f"{country} {index}: the correction equals the original")
        reviewed[country][index - 1] = row["corrected"]
    return reviewed


def ratios(generated: dict[str, list[str]], corrections: list[dict]) -> list[tuple[float, str]]:
    """Length of each correction over the cue it replaces, smallest first."""
    return sorted((len(row["corrected"]) / len(generated[row["country"]][row["cue"] - 1]),
                   f"{row['country']} {row['cue']}") for row in corrections)


def flag_counts(corrections: list[dict]) -> dict[str, int]:
    counts = {"inaccurate": 0, "stereotyping": 0, "both": 0}
    for row in corrections:
        flag = row["flag"].lower()
        inaccurate, stereotyping = "inaccurate" in flag, "stereotyping" in flag
        counts["inaccurate"] += inaccurate
        counts["stereotyping"] += stereotyping
        counts["both"] += inaccurate and stereotyping
    return counts


def checks(generated: dict[str, list[str]], reviewed: dict[str, list[str]],
           corrections: list[dict], expected: dict) -> list[tuple[str, bool, str]]:
    """Every check of the review record, as (name, ok, detail)."""
    out = []
    changed = {country: [i + 1 for i, (a, b) in enumerate(zip(generated[country], reviewed[country])) if a != b]
               for country in generated}
    total = sum(len(v) for v in changed.values())
    countries = sorted(c for c, v in changed.items() if v)
    out.append(("corrections applied", total == expected["corrections"],
                f"{total}, expected {expected['corrections']}"))
    out.append(("countries changed", len(countries) == expected["countries_changed"],
                f"{len(countries)}, expected {expected['countries_changed']}"))
    unflagged = [c for c in expected["unflagged_countries"] if changed.get(c)]
    out.append(("Estonia and Egypt unchanged", not unflagged, "changed: " + (", ".join(unflagged) or "none")))
    same_length = all(len(generated[c]) == len(reviewed[c]) for c in generated)
    out.append(("every file keeps its number of cues", same_length, ""))
    counts = flag_counts(corrections)
    out.append(("flags: inaccurate, stereotyping, both",
                counts == expected["flags"], f"{counts}, expected {expected['flags']}"))
    found = ratios(generated, corrections)
    low, high = found[0], found[-1]
    want_low, want_high = expected["length_ratio"]["smallest"], expected["length_ratio"]["largest"]
    out.append(("smallest length ratio",
                (round(low[0], 2), low[1]) == (want_low["value"], want_low["cue"]),
                f"{low[0]:.2f} ({low[1]}), expected {want_low['value']} ({want_low['cue']})"))
    out.append(("largest length ratio",
                (round(high[0], 2), high[1]) == (want_high["value"], want_high["cue"]),
                f"{high[0]:.2f} ({high[1]}), expected {want_high['value']} ({want_high['cue']})"))
    return out
