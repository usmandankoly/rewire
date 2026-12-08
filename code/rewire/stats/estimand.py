"""Stratum-weighted estimands.

Implements the estimand of Methods, Statistical analysis (Estimands) and
Supplementary Methods 9 (Scores and estimands): a within-video difference is
averaged within each stratum and the strata are then averaged equally.

Matrix rows: T1-T6, E01, and every row that reuses them.
"""
from __future__ import annotations

import numpy as np


def stratum_means(values: np.ndarray, stratum: np.ndarray, n_strata: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the non-missing values in each stratum.

    Returns the means (missing for a stratum with no value) and the number of
    values per stratum.
    """
    values = np.asarray(values, dtype=float)
    present = ~np.isnan(values)
    totals = np.bincount(stratum[present], weights=values[present], minlength=n_strata)
    counts = np.bincount(stratum[present], minlength=n_strata)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(counts > 0, totals / counts, np.nan)
    return means, counts


def equal_stratum_mean(values: np.ndarray, stratum: np.ndarray, n_strata: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Average the stratum means with equal weight.

    A stratum with no value is left out of the average and the caller reports
    how many strata were used (Supplementary Methods 9, robustness analyses on
    a subset). Returns the estimate, the stratum means and the stratum counts.
    """
    means, counts = stratum_means(values, stratum, n_strata)
    used = counts > 0
    estimate = float(means[used].mean()) if used.any() else float("nan")
    return estimate, means, counts


def paired_difference(score_a: np.ndarray, score_b: np.ndarray) -> np.ndarray:
    """Within-video difference, prompt a minus prompt b.

    The difference is missing for a video without a score under either prompt,
    so a test uses only the videos scored under both.
    """
    return np.asarray(score_a, dtype=float) - np.asarray(score_b, dtype=float)
