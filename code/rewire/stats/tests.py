"""The experimental tests (matrix rows T1-T6).

Each test compares two prompts on the same videos (Methods, Statistical
analysis, Tests; Supplementary Methods 9):

* a recall test: null hypothesis, recall difference <= 0;
* the cue-file test (T1): the recall test, and specificity may fall by no
  more than the margin (null hypothesis, specificity difference <= -margin).
  Both must hold, so its P value is the larger of the two.

It also holds the levels those differences are taken between -- a recall or a
specificity on its own, with no null hypothesis and no P value (Methods,
Measures).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import bootstrap, estimand


@dataclass(frozen=True)
class PairedResult:
    """One paired comparison with its bootstrap interval and P value."""
    estimate: float
    low: float
    high: float
    p_value: float
    null_value: float
    n_videos: int
    n_channels: int
    n_strata: int
    reduced_replicates: int


def paired_comparison(score_a: np.ndarray, score_b: np.ndarray, stratum: np.ndarray,
                      channel: np.ndarray, weights: np.ndarray, n_strata: int, *,
                      null_value: float, level: float, chunk: int,
                      sign: float = 1.0) -> PairedResult:
    """Compare prompt a with prompt b on one class of videos.

    `sign` is +1 for a difference in score (recall, among positives) and -1
    for a difference in specificity (among negatives), because specificity is
    one minus the mean score. The P value is one-sided: it counts replicates
    at or below `null_value`.
    """
    difference = sign * estimand.paired_difference(score_a, score_b)
    estimate, _, counts = estimand.equal_stratum_mean(difference, stratum, n_strata)
    sums, cell_counts = bootstrap.channel_sums(difference, stratum, channel, weights.shape[1], n_strata)
    replicates, reduced = bootstrap.replicate_estimates(weights, sums, cell_counts, chunk)
    low, high = bootstrap.percentile_interval(replicates, level)
    present = ~np.isnan(difference)
    return PairedResult(
        estimate=estimate, low=low, high=high,
        p_value=bootstrap.p_at_or_below(replicates, null_value), null_value=null_value,
        n_videos=int(present.sum()), n_channels=int(np.unique(channel[present]).size),
        n_strata=int((counts > 0).sum()), reduced_replicates=reduced,
    )


def cue_file_p_value(recall: PairedResult, specificity: PairedResult) -> float:
    """P value of the cue-file test: the larger of its two conditions."""
    return max(recall.p_value, specificity.p_value)


@dataclass(frozen=True)
class LevelResult:
    """One level -- a recall or a specificity, not a difference.

    A level has no null hypothesis and so no P value: the tests are all
    differences, and these are the quantities the differences are differences
    of (Methods, Measures). The interval is the same channel bootstrap.
    """
    estimate: float
    low: float
    high: float
    n_videos: int
    n_channels: int
    n_strata: int
    reduced_replicates: int


def level(values: np.ndarray, stratum: np.ndarray, channel: np.ndarray, weights: np.ndarray,
          n_strata: int, *, interval_level: float, chunk: int) -> LevelResult:
    """One class of videos under one prompt, averaged over strata equally.

    `values` is already in the direction being reported: the score itself for
    a recall, one minus the score for a specificity. Nothing here subtracts
    one from the other, so this function never implies a comparison.
    """
    estimate, _, counts = estimand.equal_stratum_mean(values, stratum, n_strata)
    sums, cell_counts = bootstrap.channel_sums(values, stratum, channel, weights.shape[1], n_strata)
    replicates, reduced = bootstrap.replicate_estimates(weights, sums, cell_counts, chunk)
    low, high = bootstrap.percentile_interval(replicates, interval_level)
    present = ~np.isnan(values)
    return LevelResult(
        estimate=estimate, low=low, high=high,
        n_videos=int(present.sum()), n_channels=int(np.unique(channel[present]).size),
        n_strata=int((counts > 0).sum()), reduced_replicates=reduced,
    )


def stratum_rates(values: np.ndarray, stratum: np.ndarray, n_strata: int) -> np.ndarray:
    """The per-stratum means behind a level, with NaN where a stratum has none.

    The frame-weighted positive-call rate needs each stratum's own recall and
    false-alarm rate before they are combined (Methods, Measures), so the
    stratum means are returned rather than only their average.
    """
    _, means, counts = estimand.equal_stratum_mean(values, stratum, n_strata)
    out = np.asarray(means, dtype=float).copy()
    out[np.asarray(counts) == 0] = np.nan
    return out
