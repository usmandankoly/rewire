"""Discrimination and threshold (matrix rows E03 and D01).

Supplementary Methods 9: with H the recall and F one minus the specificity,
d' = z(H) - z(F) and c = -[z(H) + z(F)] / 2, where z is the standard normal
quantile. A rate of exactly 0 or 1 is moved by half an observation before the
transformation; the count is the number of videos behind the rate.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def adjust_rate(rate: float, n: int, half_observation: float) -> float:
    """Move a rate of exactly 0 or 1 by half an observation."""
    if n <= 0:
        raise ValueError("a rate needs at least one observation")
    if rate <= 0.0:
        return half_observation / n
    if rate >= 1.0:
        return 1.0 - half_observation / n
    return rate


def dprime_and_c(hit_rate: float, false_alarm_rate: float, n_positives: int, n_negatives: int,
                 half_observation: float) -> tuple[float, float]:
    """Sensitivity d' and criterion c."""
    z_hit = norm.ppf(adjust_rate(hit_rate, n_positives, half_observation))
    z_false = norm.ppf(adjust_rate(false_alarm_rate, n_negatives, half_observation))
    return float(z_hit - z_false), float(-(z_hit + z_false) / 2)


# ---------------------------------------------------------- the same, over arrays
#
# Added for the bootstrap of a PAIRED difference in d' and c, which needs the
# measures in all 10,000 replicates rather than once. The two functions above
# are unchanged and still compute every point estimate the study reports, so
# no existing number can move; these must agree with them element by element,
# and a test holds that over a grid of rates.

def adjust_rates(rates: np.ndarray, n: int, half_observation: float) -> np.ndarray:
    """adjust_rate over an array. A NaN replicate stays NaN.

    A comparison against NaN is false, so a NaN rate falls through both bounds
    untouched rather than being read as a 0 or a 1.
    """
    if n <= 0:
        raise ValueError("a rate needs at least one observation")
    rates = np.asarray(rates, dtype=float)
    floor, ceiling = half_observation / n, 1.0 - half_observation / n
    out = np.where(rates <= 0.0, floor, rates)
    return np.where(rates >= 1.0, ceiling, out)


def dprime_and_c_arrays(hit_rate: np.ndarray, false_alarm_rate: np.ndarray, n_positives: int,
                        n_negatives: int,
                        half_observation: float) -> tuple[np.ndarray, np.ndarray]:
    """Sensitivity d' and criterion c over arrays of rates."""
    z_hit = norm.ppf(adjust_rates(hit_rate, n_positives, half_observation))
    z_false = norm.ppf(adjust_rates(false_alarm_rate, n_negatives, half_observation))
    return z_hit - z_false, -(z_hit + z_false) / 2.0
