"""Guidance and filler lists (matrix rows B04-B05, DS04).

Loads the lists of Supplementary Methods 5 and reproduces the figures of the
guidance check: items kept, items removed, agreement and Cohen's kappa.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


def load_items(path: Path) -> list[str]:
    """One item per line; blank lines are not allowed."""
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"{path} must hold one item per line with no blank line")
    return lines


@dataclass(frozen=True)
class GuidanceCheck:
    """The figures of the guidance check (Supplementary Methods 5)."""
    n_candidates: int
    n_kept: int
    n_removed: int
    n_agreed: int
    agreement: float
    kappa: float
    kept_items: tuple[str, ...]


def guidance_check(path: Path) -> GuidanceCheck:
    """Read the check table and compute its figures.

    An item is kept only if neither reviewer judged that it added a rule the
    definition does not state, so kept means both reviewers answered yes.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    answers = [(row["reviewer_1"] == "Yes", row["reviewer_2"] == "Yes") for row in rows]
    for row, (first, second) in zip(rows, answers):
        if (row["kept"] == "Yes") != (first and second):
            raise ValueError(f"item {row['no']}: kept does not follow from the reviewers' answers")
    n = len(rows)
    agreed = sum(first == second for first, second in answers)
    observed = agreed / n
    yes_1 = sum(first for first, _ in answers) / n
    yes_2 = sum(second for _, second in answers) / n
    expected = yes_1 * yes_2 + (1 - yes_1) * (1 - yes_2)
    kept = tuple(row["item"] for row in rows if row["kept"] == "Yes")
    return GuidanceCheck(
        n_candidates=n, n_kept=len(kept), n_removed=n - len(kept), n_agreed=agreed,
        agreement=observed, kappa=(observed - expected) / (1 - expected), kept_items=kept,
    )


def check_kept_list(check: GuidanceCheck, guidance_path: Path) -> None:
    """The guidance list must be exactly the kept items, in the order shown."""
    if tuple(load_items(guidance_path)) != check.kept_items:
        raise ValueError("generic_guidance.txt does not match the kept items of guidance_check.csv")
