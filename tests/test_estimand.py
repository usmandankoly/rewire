"""Equal-stratum estimand, worked by hand (matrix rows T1-T6, E01)."""
import numpy as np
from rewire.stats import estimand


def test_three_strata_by_hand():
    stratum = np.array([0, 0, 1, 1, 1, 2])
    a = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1 / 3])
    b = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    diff = estimand.paired_difference(a, b)
    estimate, means, counts = estimand.equal_stratum_mean(diff, stratum, 3)
    # stratum means: 0.5, 1/3, 1/3 -> equal average
    assert np.allclose(means, [0.5, 1 / 3, 1 / 3])
    assert list(counts) == [2, 3, 1]
    assert np.isclose(estimate, (0.5 + 1 / 3 + 1 / 3) / 3)


def test_video_missing_under_one_prompt_is_left_out():
    stratum = np.array([0, 0, 1])
    a = np.array([1.0, np.nan, 1.0])
    b = np.array([0.0, 0.0, 1.0])
    estimate, means, counts = estimand.equal_stratum_mean(estimand.paired_difference(a, b), stratum, 2)
    assert list(counts) == [1, 1]
    assert np.isclose(estimate, 0.5)


def test_stratum_without_videos_is_left_out_and_visible():
    stratum = np.array([0, 0])
    estimate, means, counts = estimand.equal_stratum_mean(np.array([0.2, 0.4]), stratum, 3)
    assert np.isclose(estimate, 0.3)
    assert (counts > 0).sum() == 1 and np.isnan(means[1]) and np.isnan(means[2])


def test_a_prompt_against_itself_is_exactly_zero():
    rng = np.random.default_rng(1)
    scores = rng.choice([0, 1 / 3, 2 / 3, 1], size=200)
    stratum = rng.integers(0, 5, size=200)
    estimate, _, _ = estimand.equal_stratum_mean(estimand.paired_difference(scores, scores), stratum, 5)
    assert estimate == 0.0
