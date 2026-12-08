"""Length matching of guidance and filler to each country's cue file (B04-B05;
Supplementary Table 4).

Supplementary Methods 5, Length matching: length is measured in o200k tokens
on the complete added block, header included. For each country, the guidance
block and the filler block each use the first k items of their list, where k
gives the length closest to that of the country's cue-file block and within
10% of it. Ties favour fewer items. A country with no qualifying k uses the
closest length, reported as a deviation.

The knowledge header has two wordings; k is chosen on wording A, and the
lengths under both wordings are reported.
"""
from __future__ import annotations

from rewire.design import prompts


def block_tokens(encoding, header: str, items: list[str]) -> int:
    return len(encoding.encode(prompts.added_block(header, items), disallowed_special=()))


def choose_k(encoding, header: str, items: list[str], target: int, tolerance: float) -> tuple[int, int, bool]:
    """(k, block length, within tolerance) for the list cut at k items."""
    best = None
    for k in range(1, len(items) + 1):
        length = block_tokens(encoding, header, items[:k])
        candidate = (abs(length - target), k, length)
        if best is None or candidate < best:
            best = candidate
    _, k, length = best
    return k, length, abs(length - target) <= tolerance * target


def match_all(encoding, templates: dict, cues: dict[str, list[str]], guidance: list[str],
              filler: list[str], tolerance: float, display_names: dict[str, str]) -> list[dict]:
    """One row per country (Supplementary Table 4)."""
    rows = []
    for country in sorted(cues):
        name = display_names.get(country, country)
        header_a = templates["knowledge_header"]["A"].format(country=name)
        header_b = templates["knowledge_header"]["B"].format(country=name)
        cue_a = block_tokens(encoding, header_a, cues[country])
        cue_b = block_tokens(encoding, header_b, cues[country])
        k_g, len_g, ok_g = choose_k(encoding, templates["guidance_header"], guidance, cue_a, tolerance)
        k_f, len_f, ok_f = choose_k(encoding, templates["filler_header"], filler, cue_a, tolerance)
        rows.append({"country": country, "cue_block_tokens_A": cue_a, "cue_block_tokens_B": cue_b,
                     "guidance_k": k_g, "guidance_block_tokens": len_g,
                     "filler_k": k_f, "filler_block_tokens": len_f,
                     "both_within_tolerance": bool(ok_g and ok_f)})
    return rows
