"""Experimental tests on planted effects (matrix rows T1-T6)."""
import numpy as np
from rewire import config, rng
from rewire.stats import bootstrap, tests

CFG = config.load("analysis")
SEED = config.load("study")["seed"]
RUN_SCORES = np.array([0, 1 / 3, 2 / 3, 1])


def planted(gain_positive, shift_negative, n_strata=6, per_stratum=400, seed=3):
    """Synthetic videos in channels; prompt a differs from prompt b by planted amounts."""
    g = np.random.default_rng(seed)
    n = n_strata * per_stratum
    stratum = np.repeat(np.arange(n_strata), per_stratum)
    channel = stratum * 1000 + g.integers(0, 150, size=n)          # channels nested in strata
    _, channel = np.unique(channel, return_inverse=True)
    positive = g.random(n) < 0.5
    p_b = np.where(positive, 0.50, 0.10)
    p_a = np.clip(p_b + np.where(positive, gain_positive, shift_negative), 0, 1)
    u = g.random((n, 3))                                           # shared draws -> paired runs
    score_a = (u < p_a[:, None]).mean(axis=1)
    score_b = (u < p_b[:, None]).mean(axis=1)
    home = bootstrap.home_strata(channel, stratum, channel.max() + 1, n_strata, rng.stream("bootstrap.home", SEED))
    weights = bootstrap.draw_weights(home, n_strata, 2000, rng.stream("bootstrap.weights", SEED))
    return score_a, score_b, stratum, channel, positive, weights, n_strata


def compare(score_a, score_b, stratum, channel, keep, weights, n_strata, null_value, sign=1.0):
    a = np.where(keep, score_a, np.nan)
    b = np.where(keep, score_b, np.nan)
    return tests.paired_comparison(a, b, stratum, channel, weights, n_strata, null_value=null_value,
                                   level=CFG["interval_level"], chunk=CFG["bootstrap_chunk"], sign=sign)


def test_planted_recall_gain_is_recovered_and_test_holds():
    a, b, stratum, channel, positive, weights, s = planted(0.10, 0.0)
    recall = compare(a, b, stratum, channel, positive, weights, s, 0.0)
    assert abs(recall.estimate - 0.10) < 0.03
    assert recall.low < 0.10 < recall.high
    assert recall.p_value <= CFG["alpha_one_sided"]
    assert recall.n_strata == s and recall.n_videos == positive.sum()


def test_cue_file_test_fails_when_specificity_falls_beyond_the_margin():
    a, b, stratum, channel, positive, weights, s = planted(0.10, 0.03)   # 3 points more false positives
    recall = compare(a, b, stratum, channel, positive, weights, s, 0.0)
    specificity = compare(a, b, stratum, channel, ~positive, weights, s, -CFG["specificity_margin"], sign=-1.0)
    assert specificity.estimate < -CFG["specificity_margin"]
    assert recall.p_value <= CFG["alpha_one_sided"]
    assert tests.cue_file_p_value(recall, specificity) == specificity.p_value > CFG["alpha_one_sided"]


def test_cue_file_test_holds_when_specificity_is_unchanged():
    a, b, stratum, channel, positive, weights, s = planted(0.10, 0.0, per_stratum=1500)
    recall = compare(a, b, stratum, channel, positive, weights, s, 0.0)
    specificity = compare(a, b, stratum, channel, ~positive, weights, s, -CFG["specificity_margin"], sign=-1.0)
    assert tests.cue_file_p_value(recall, specificity) <= CFG["alpha_one_sided"]


def test_identical_prompts_give_zero_and_cannot_reject():
    a, b, stratum, channel, positive, weights, s = planted(0.0, 0.0)
    same = compare(b, b, stratum, channel, positive, weights, s, 0.0)
    assert same.estimate == 0.0 and same.p_value == 1.0
