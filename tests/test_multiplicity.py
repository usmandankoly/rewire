"""Gatekeeping and Holm's procedure (matrix rows T1-T8)."""
import numpy as np
import pytest
from rewire import config
from rewire.stats import multiplicity

ALPHA = config.load("analysis")["alpha_one_sided"]


def test_holm_thresholds_match_the_methods():
    decisions = multiplicity.holm({"T2": 0.001, "T3": 0.002, "T4": 0.003, "T5": 0.004, "T6": 0.005}, ALPHA)
    thresholds = sorted(d.threshold for d in decisions.values())
    assert np.allclose(thresholds, [0.005, 0.00625, ALPHA / 3, 0.0125, 0.025])
    assert all(d.holds for d in decisions.values())


def test_holm_stops_at_the_first_failure():
    decisions = multiplicity.holm({"a": 0.001, "b": 0.004, "c": 0.03, "d": 0.02, "e": 0.5}, ALPHA)
    assert [decisions[k].holds for k in "abcde"] == [True, True, False, False, False]


def test_other_tests_are_not_performed_when_the_primary_fails():
    decisions = multiplicity.experimental_family(("T1", 0.04), {"T2": 0.0001, "T3": 0.0001}, ALPHA)
    assert not decisions["T1"].holds
    assert not decisions["T2"].tested and not decisions["T2"].holds and decisions["T2"].threshold is None


def test_primary_is_tested_at_alpha_then_holm():
    decisions = multiplicity.experimental_family(
        ("T1", 0.02), {"T2": 0.004, "T3": 0.006, "T4": 0.2, "T5": 0.001, "T6": 0.3}, ALPHA)
    assert decisions["T1"].holds and decisions["T1"].threshold == ALPHA
    assert decisions["T5"].holds and decisions["T2"].holds and decisions["T3"].holds
    assert not decisions["T4"].holds and not decisions["T6"].holds


def test_a_test_that_cannot_be_estimated_keeps_its_place_with_p_one():
    decisions = multiplicity.holm({"a": None, "b": float("nan"), "c": 0.001}, ALPHA)
    assert decisions["a"].p_value == 1.0 and decisions["b"].p_value == 1.0
    assert decisions["c"].threshold == ALPHA / 3 and decisions["c"].holds


def test_observational_family():
    both = multiplicity.observational_family(("T7", 0.02), ("T8", 0.01), False, ALPHA)
    assert both["T8"].threshold == ALPHA / 2 and both["T8"].holds and both["T7"].holds
    alone = multiplicity.observational_family(("T7", 0.02), ("T8", 0.01), True, ALPHA)
    assert alone["T7"].threshold == ALPHA and alone["T7"].holds and not alone["T8"].tested


def test_holm_agrees_with_statsmodels():
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    g = np.random.default_rng(0)
    for _ in range(50):
        p = g.random(5) * 0.03
        ours = multiplicity.holm({str(i): float(v) for i, v in enumerate(p)}, ALPHA)
        theirs = multitest.multipletests(p, alpha=ALPHA, method="holm")[0]
        assert [ours[str(i)].holds for i in range(5)] == list(theirs)
