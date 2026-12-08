"""Wording and alternative-country assignment (B03, B06; Supplementary Table 5).

Methods, Prompts; Supplementary Methods 5. Drawn once from named random
streams of the study seed, fixed across runs and models, and shared by the
mismatched-cue-file and wrong-country prompts:

* wording: within each stratum and reference label, each wording is assigned
  to half the videos, with an odd video allocated at random;
* alternative country: one of the other 16 countries; within each stratum and
  label each alternative is used the same number of times, with the remainder
  allocated at random.

Videos are ordered by video_id inside a group before any draw, so the
assignment depends only on the seed and the group's membership.
"""
from __future__ import annotations

import pandas as pd

from rewire import rng

WORDINGS = ("A", "B")


def _group_assignments(video_ids: list[str], own_country: str, countries: list[str],
                       stratum: str, label_name: str, seed: int) -> list[dict]:
    ordered = sorted(video_ids)
    n = len(ordered)

    wording_stream = rng.stream(f"assign.wording.{stratum}.{label_name}", seed)
    half = n // 2
    wording_labels = [WORDINGS[0]] * half + [WORDINGS[1]] * half
    if n % 2:
        wording_labels.append(WORDINGS[int(wording_stream.integers(len(WORDINGS)))])
    wording_labels = [wording_labels[i] for i in wording_stream.permutation(n)]

    alternatives = sorted(c for c in countries if c != own_country)
    alt_stream = rng.stream(f"assign.alt_country.{stratum}.{label_name}", seed)
    base, remainder = divmod(n, len(alternatives))
    pool = [alt for alt in alternatives for _ in range(base)]
    pool += [alternatives[i] for i in sorted(alt_stream.choice(len(alternatives), remainder, replace=False))]
    pool = [pool[i] for i in alt_stream.permutation(n)]

    return [{"video_id": video_id, "stratum": stratum, "label": label_name,
             "wording": wording, "alt_country": alt}
            for video_id, wording, alt in zip(ordered, wording_labels, pool)]


def draw(sample: pd.DataFrame, countries: list[str], seed: int) -> pd.DataFrame:
    """One assignment per sampled video, the secondary cell included."""
    rows = []
    for (stratum, decision), videos in sample.groupby(["stratum", "decision"]):
        own_country = videos["country"].iloc[0]
        label_name = "positive" if decision == "INCLUDE" else "negative"
        rows.extend(_group_assignments(list(videos["video_id"]), own_country, countries,
                                       stratum, label_name, seed))
    table = pd.DataFrame(rows).sort_values(["stratum", "label", "video_id"]).reset_index(drop=True)
    verify(table, sample, countries)
    return table


def verify(assignments: pd.DataFrame, sample: pd.DataFrame, countries: list[str]) -> None:
    """The invariants of the Methods; raises on any violation."""
    if len(assignments) != len(sample) or assignments["video_id"].duplicated().any():
        raise ValueError("assignments must cover every sampled video exactly once")
    own = sample.set_index("video_id")["country"]
    joined = assignments.set_index("video_id")
    if (joined["alt_country"] == own.loc[joined.index]).any():
        raise ValueError("a video was assigned its own country")
    if not joined["alt_country"].isin(countries).all():
        raise ValueError("an alternative country is not a study country")
    for (stratum, label), group in assignments.groupby(["stratum", "label"]):
        wording_counts = group["wording"].value_counts()
        if abs(int(wording_counts.get("A", 0)) - int(wording_counts.get("B", 0))) > 1:
            raise ValueError(f"{stratum}/{label}: wordings are not split evenly")
        alt_counts = group["alt_country"].value_counts()
        if len(group) >= len(countries) - 1 and int(alt_counts.max()) - int(alt_counts.min()) > 1:
            raise ValueError(f"{stratum}/{label}: alternative-country counts differ by more than one")


def summary_table(assignments: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Table 5: one row per stratum and label."""
    rows = []
    for (stratum, label), group in assignments.groupby(["stratum", "label"]):
        alt_counts = group["alt_country"].value_counts()
        rows.append({
            "stratum": stratum, "label": label, "videos": len(group),
            "alt_use_min": int(alt_counts.min()), "alt_use_max": int(alt_counts.max()),
            "alternatives_used": int(alt_counts.size),
            "wording_A": int((group["wording"] == "A").sum()),
            "wording_B": int((group["wording"] == "B").sum()),
        })
    return pd.DataFrame(rows)
