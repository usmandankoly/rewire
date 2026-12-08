"""The two observational tests (matrix rows T7 and T8).

Methods, Statistical analysis (Tests); Supplementary Methods 9:

* cultural-distance test: least-squares slope of stratum recall on cultural
  distance across the English strata, tested one-sided (lower recall at
  greater distance) against permutations of the distance values;
* language-gap test: mean of local-language minus English recall across
  countries, tested one-sided by exact sign-flipping.
"""
from __future__ import annotations

import itertools

import numpy as np


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of y on x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    centred = x - x.mean()
    return float(centred @ (y - y.mean()) / (centred @ centred))


def n_distinct(x: np.ndarray) -> int:
    """Number of distinct values, used for the three-values requirement."""
    return int(np.unique(np.asarray(x, dtype=float)).size)


def slope_permutation_p(x: np.ndarray, y: np.ndarray, n_permutations: int,
                        rng: np.random.Generator) -> tuple[float, float]:
    """Observed slope and its one-sided permutation P value.

    The distance values are permuted across strata. The P value is
    (1 + number of permuted slopes at or below the observed) / (permutations + 1).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    observed = ols_slope(x, y)
    centred_x = x - x.mean()
    centred_y = y - y.mean()
    scale = centred_x @ centred_x
    permuted = rng.permuted(np.tile(centred_x, (n_permutations, 1)), axis=1)
    slopes = permuted @ centred_y / scale
    # A permutation that only exchanges equal distance values has the observed
    # slope and must count as a tie. The sums are taken in a different order,
    # so ties are recognised within the rounding bound of a sum of n products.
    tolerance = np.finfo(float).eps * x.size * (np.abs(centred_x) @ np.abs(centred_y)) / scale
    at_or_below = int(np.sum(slopes <= observed + tolerance))
    return observed, (1 + at_or_below) / (n_permutations + 1)


def sign_flip_p(differences: np.ndarray) -> tuple[float, float, int]:
    """Mean difference, exact one-sided sign-flip P value, and non-zero count.

    Every assignment of signs to the differences is enumerated. The P value is
    the share of assignments whose mean is at or below the observed mean, so
    its smallest attainable value is 2 ** -n.
    """
    d = np.asarray(differences, dtype=float)
    observed = float(d.mean())
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=d.size)))
    means = signs @ d / d.size
    tolerance = np.finfo(float).eps * max(1.0, float(np.abs(d).sum()))
    p_value = float(np.mean(means <= observed + tolerance))
    return observed, p_value, int(np.count_nonzero(d))
