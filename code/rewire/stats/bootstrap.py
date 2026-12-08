"""Channel bootstrap.

Implements Methods, Statistical analysis (Uncertainty) and Supplementary
Methods 9 (Channel bootstrap):

1. each channel has a home stratum, the stratum holding most of its sampled
   videos, ties broken by a seeded draw;
2. in each replicate, channels are drawn with replacement within their home
   stratum, and a drawn channel brings all its videos in every stratum;
3. intervals are percentile intervals, and a one-sided P value is
   (1 + n) / (replicates + 1), n being the replicates on the null side.

One set of weights is drawn once and reused for every statistic and model, so
differences between models and the missing-output bounds use matching
replicates.

Matrix rows: every row that reports an interval or a bootstrap P value.
"""
from __future__ import annotations

import numpy as np


def home_strata(channel: np.ndarray, stratum: np.ndarray, n_channels: int, n_strata: int,
                rng: np.random.Generator) -> np.ndarray:
    """Home stratum of each channel: the stratum with most of its videos."""
    counts = np.zeros((n_channels, n_strata), dtype=np.int64)
    np.add.at(counts, (channel, stratum), 1)
    if (counts.sum(axis=1) == 0).any():
        raise ValueError("a channel has no video")
    tied = counts == counts.max(axis=1, keepdims=True)
    # Among tied strata, the one with the largest random number wins.
    draw = rng.random((n_channels, n_strata))
    return np.where(tied, draw, -1.0).argmax(axis=1)


def draw_weights(home: np.ndarray, n_strata: int, n_replicates: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Number of times each channel is drawn in each replicate.

    Within each home stratum holding k channels, k channels are drawn with
    replacement. The result has one row per replicate and one column per
    channel.
    """
    weights = np.zeros((n_replicates, home.size), dtype=np.uint16)
    for h in range(n_strata):
        members = np.flatnonzero(home == h)
        k = members.size
        if k == 0:
            continue
        weights[:, members] = rng.multinomial(k, np.full(k, 1.0 / k), size=n_replicates)
    return weights


def channel_sums(values: np.ndarray, stratum: np.ndarray, channel: np.ndarray,
                 n_channels: int, n_strata: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum and count of the non-missing values of each channel in each stratum."""
    values = np.asarray(values, dtype=float)
    present = ~np.isnan(values)
    sums = np.zeros((n_channels, n_strata))
    counts = np.zeros((n_channels, n_strata))
    np.add.at(sums, (channel[present], stratum[present]), values[present])
    np.add.at(counts, (channel[present], stratum[present]), 1.0)
    return sums, counts


def replicate_stratum_means(weights: np.ndarray, sums: np.ndarray, counts: np.ndarray,
                            chunk: int) -> np.ndarray:
    """Stratum means in every replicate (missing where a stratum drew no video)."""
    n_replicates = weights.shape[0]
    out = np.empty((n_replicates, sums.shape[1]))
    for start in range(0, n_replicates, chunk):
        block = weights[start:start + chunk].astype(float)
        numerator = block @ sums
        denominator = block @ counts
        with np.errstate(invalid="ignore", divide="ignore"):
            out[start:start + chunk] = np.where(denominator > 0, numerator / denominator, np.nan)
    return out


def replicate_estimates(weights: np.ndarray, sums: np.ndarray, counts: np.ndarray,
                        chunk: int) -> tuple[np.ndarray, int]:
    """Equal-stratum mean in every replicate.

    A stratum with no video in a replicate is left out of that replicate's
    average. Returns the replicate estimates and the number of replicates that
    used fewer strata than the full data (Supplementary Methods 9).
    """
    means = replicate_stratum_means(weights, sums, counts, chunk)
    used = ~np.isnan(means)
    n_used = used.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        estimates = np.where(n_used > 0, np.nansum(means, axis=1) / n_used, np.nan)
    strata_in_data = int((counts.sum(axis=0) > 0).sum())
    return estimates, int((n_used < strata_in_data).sum())


def percentile_interval(replicates: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval at the given level."""
    tail = (1.0 - level) / 2.0
    low, high = np.nanquantile(replicates, [tail, 1.0 - tail])
    return float(low), float(high)


def p_at_or_below(replicates: np.ndarray, null_value: float) -> float:
    """One-sided P value: (1 + n) / (replicates + 1).

    n counts the replicates at or below the null value. A replicate that could
    not be computed is counted on the null side, which is conservative.
    """
    on_null_side = int(np.sum(~(replicates > null_value)))
    return (1 + on_null_side) / (replicates.size + 1)
