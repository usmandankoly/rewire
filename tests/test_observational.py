"""Cultural-distance and language-gap tests against scipy (matrix rows T7, T8)."""
import itertools

import numpy as np
from scipy import stats
from rewire import config, rng
from rewire.stats import observational

CFG = config.load("analysis")
SEED = config.load("study")["seed"]


def test_slope_equals_scipy():
    g = np.random.default_rng(2)
    x, y = g.random(14), g.random(14)
    assert np.isclose(observational.ols_slope(x, y), stats.linregress(x, y).slope)


def test_permutation_p_is_small_for_a_strong_negative_slope_and_repeatable():
    x = np.linspace(0.03, 0.28, 14)
    y = 0.8 - 1.5 * x + np.random.default_rng(4).normal(0, 0.01, 14)
    slope, p = observational.slope_permutation_p(x, y, CFG["permutations"], rng.stream("perm.cfst", SEED))
    _, p_again = observational.slope_permutation_p(x, y, CFG["permutations"], rng.stream("perm.cfst", SEED))
    assert slope < 0 and p <= 5 / (CFG["permutations"] + 1) and p == p_again


def test_permutation_p_is_near_one_for_a_positive_slope():
    x = np.linspace(0.03, 0.28, 14)
    _, p = observational.slope_permutation_p(x, 0.2 + x, CFG["permutations"], rng.stream("perm.cfst", SEED))
    assert p > 0.99


def test_permutation_p_counts_ties_from_equal_distance_values():
    # Recall falls strictly with distance, so only the permutations that exchange
    # equal distance values reach the observed slope: 2 x 2 x 2 of the 720.
    x = np.array([0.05, 0.05, 0.12, 0.12, 0.21, 0.21])
    y = np.array([0.93, 0.71, 0.64, 0.47, 0.33, 0.18])
    exact = sum(observational.ols_slope(np.array(order), y) <= observational.ols_slope(x, y) + 1e-12
                for order in itertools.permutations(x)) / 720
    assert np.isclose(exact, 8 / 720)
    n = CFG["permutations"]
    _, p = observational.slope_permutation_p(x, y, n, rng.stream("perm.cfst", SEED))
    standard_error = (exact * (1 - exact) / n) ** 0.5
    assert abs(p - exact) < 3 * standard_error + 1 / n


def test_sign_flip_equals_scipy_exact_test():
    g = np.random.default_rng(5)
    for _ in range(5):
        d = g.normal(-0.05, 0.08, size=8)
        observed, p, nonzero = observational.sign_flip_p(d)
        reference = stats.permutation_test((d,), np.mean, permutation_type="samples",
                                           alternative="less", n_resamples=np.inf)
        assert np.isclose(observed, d.mean()) and nonzero == 8
        assert np.isclose(p, reference.pvalue)


def test_smallest_sign_flip_p_is_two_to_the_minus_n():
    observed, p, nonzero = observational.sign_flip_p(-np.arange(1.0, 11.0))
    assert p == 2.0 ** -10 and nonzero == 10
    # with six non-zero differences the smallest P value exceeds the first Holm threshold
    _, p6, n6 = observational.sign_flip_p(-np.arange(1.0, 7.0))
    assert n6 < CFG["min_nonzero_language_gap"] and p6 > CFG["alpha_one_sided"] / 2


def test_distinct_values():
    assert observational.n_distinct(np.array([0.1, 0.1, 0.2])) == 2 < CFG["min_distinct_distance_values"]
