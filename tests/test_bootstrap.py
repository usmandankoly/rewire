"""Channel bootstrap: structure, and agreement with a plain loop."""
import numpy as np
from rewire import config, rng
from rewire.stats import bootstrap, estimand

SEED = config.load("study")["seed"]


def small_data():
    g = np.random.default_rng(7)
    n, n_strata, n_channels = 300, 4, 40
    channel = g.integers(0, n_channels, size=n)
    # most of a channel's videos sit in one stratum, a few elsewhere
    base = g.integers(0, n_strata, size=n_channels)
    stratum = np.where(g.random(n) < 0.85, base[channel], g.integers(0, n_strata, size=n))
    # make sure every channel has a video
    channel[:n_channels] = np.arange(n_channels)
    values = g.normal(0.05, 0.3, size=n)
    values[g.random(n) < 0.05] = np.nan
    return values, stratum, channel, n_strata, n_channels


def test_home_stratum_holds_most_videos_and_ties_are_seeded():
    channel = np.array([0, 0, 0, 1, 1, 2])
    stratum = np.array([0, 0, 1, 0, 1, 2])
    home_a = bootstrap.home_strata(channel, stratum, 3, 3, rng.stream("bootstrap.home", SEED))
    home_b = bootstrap.home_strata(channel, stratum, 3, 3, rng.stream("bootstrap.home", SEED))
    assert home_a[0] == 0 and home_a[2] == 2
    assert home_a[1] in (0, 1)
    assert np.array_equal(home_a, home_b)


def test_weights_draw_as_many_channels_as_each_home_stratum_holds():
    home = np.array([0, 0, 0, 1, 1, 2])
    weights = bootstrap.draw_weights(home, 3, 200, rng.stream("bootstrap.weights", SEED))
    assert weights.shape == (200, 6)
    assert (weights[:, :3].sum(axis=1) == 3).all()
    assert (weights[:, 3:5].sum(axis=1) == 2).all()
    assert (weights[:, 5] == 1).all()


def test_vectorised_bootstrap_equals_plain_loop():
    values, stratum, channel, n_strata, n_channels = small_data()
    home = bootstrap.home_strata(channel, stratum, n_channels, n_strata, rng.stream("bootstrap.home", SEED))
    weights = bootstrap.draw_weights(home, n_strata, 50, rng.stream("bootstrap.weights", SEED))
    sums, counts = bootstrap.channel_sums(values, stratum, channel, n_channels, n_strata)
    fast, _ = bootstrap.replicate_estimates(weights, sums, counts, chunk=7)
    slow = []
    for row in weights:
        # a drawn channel brings all its videos, in every stratum, once per draw
        index = np.concatenate([np.repeat(np.flatnonzero(channel == c), row[c]) for c in range(n_channels)])
        estimate, _, _ = estimand.equal_stratum_mean(values[index], stratum[index], n_strata)
        slow.append(estimate)
    assert np.allclose(fast, slow)


def test_replicates_with_an_empty_stratum_are_counted():
    # stratum 1 has a single channel whose home is stratum 0, so it can vanish
    channel = np.array([0, 0, 0, 1, 1, 2, 2])
    stratum = np.array([0, 0, 1, 0, 0, 0, 0])
    values = np.array([0.1, 0.2, 0.9, 0.0, 0.1, 0.3, 0.2])
    home = bootstrap.home_strata(channel, stratum, 3, 2, rng.stream("bootstrap.home", SEED))
    weights = bootstrap.draw_weights(home, 2, 500, rng.stream("bootstrap.weights", SEED))
    sums, counts = bootstrap.channel_sums(values, stratum, channel, 3, 2)
    estimates, reduced = bootstrap.replicate_estimates(weights, sums, counts, chunk=100)
    assert reduced == int((weights[:, 0] == 0).sum()) > 0
    assert not np.isnan(estimates).any()


def test_p_value_formula():
    replicates = np.array([-0.1, 0.0, 0.2, 0.3])
    assert bootstrap.p_at_or_below(replicates, 0.0) == (1 + 2) / 5
    assert bootstrap.p_at_or_below(np.array([0.1, np.nan]), 0.0) == (1 + 1) / 3


def test_percentile_interval():
    low, high = bootstrap.percentile_interval(np.arange(101.0), 0.95)
    assert np.isclose(low, 2.5) and np.isclose(high, 97.5)
