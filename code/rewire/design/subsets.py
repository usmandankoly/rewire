"""Seeded choice of the preflight and manipulation-check videos (Supplementary
Methods 4, Preflight and Manipulation check).

Preflight: 50 videos outside the sample, drawn by seed: 25 transcribed
negatives beyond the ranks used, and 25 frame positives outside the 27 strata
and the secondary cell that have a transcript. The eight prompts are used in
rotation. Manipulation check: 100 sampled videos, three or four drawn by seed
from each of the 27 strata without regard to label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rewire import rng
from rewire.design.prompts import PROMPT_NAMES


def manipulation_videos(sample: pd.DataFrame, n_total: int, seed: int) -> list[str]:
    """Three or four per primary stratum, the strata with four chosen by seed."""
    primary = sample[sample["tier"] == "primary"]
    strata = sorted(primary["stratum"].unique())
    base, extra = divmod(n_total, len(strata))
    stream = rng.stream("subset.manipulation", seed)
    with_extra = set(np.array(strata)[stream.choice(len(strata), extra, replace=False)])
    chosen = []
    for stratum in strata:
        ids = sorted(primary[primary["stratum"] == stratum]["video_id"])
        k = base + (1 if stratum in with_extra else 0)
        chosen.extend(np.array(ids)[stream.choice(len(ids), k, replace=False)].tolist())
    return chosen


def preflight_videos(negative_candidates: list[str], positive_candidates: list[str], n_each: int,
                     seed: int) -> list[tuple[str, str]]:
    """(video_id, prompt) pairs: n_each of each class, prompts in rotation."""
    stream = rng.stream("subset.preflight", seed)
    negatives = np.array(sorted(negative_candidates))[stream.choice(len(negative_candidates), n_each, replace=False)]
    positives = np.array(sorted(positive_candidates))[stream.choice(len(positive_candidates), n_each, replace=False)]
    order = [v for pair in zip(negatives, positives) for v in pair]
    return [(video_id, PROMPT_NAMES[i % len(PROMPT_NAMES)]) for i, video_id in enumerate(order)]
