"""The specificity-first reading: it must add nothing to the registration and lie about nothing."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from rewire.analysis import operational
from rewire.stats import sdt

HALF, NP, NN = 0.5, 2000, 5000


def recall_for(d_prime, false_alarm):
    return float(norm.cdf(norm.ppf(false_alarm) + d_prime))


def test_an_arm_with_the_same_discrimination_gives_up_nothing():
    """If the richer arm only moved its threshold, it lost exactly what it had to."""
    d = 1.5
    false_alarm_a = 0.02
    equivalent = operational.threshold_equivalent_recall(false_alarm_a, d, HALF, NN, NP)
    assert float(equivalent) == pytest.approx(recall_for(d, false_alarm_a), abs=1e-9)


def test_a_fall_in_discrimination_shows_up_as_recall_given_up():
    false_alarm_a = 0.02
    better, worse = 1.5, 1.2
    equivalent = float(operational.threshold_equivalent_recall(false_alarm_a, better, HALF, NN, NP))
    achieved = recall_for(worse, false_alarm_a)
    assert equivalent - achieved > 0.05


def test_a_rise_in_discrimination_shows_up_as_negative_given_up():
    false_alarm_a = 0.02
    equivalent = float(operational.threshold_equivalent_recall(false_alarm_a, 1.2, HALF, NN, NP))
    assert equivalent - recall_for(1.5, false_alarm_a) < 0


def test_the_equivalent_recall_is_vectorised_over_replicates():
    out = operational.threshold_equivalent_recall(np.array([0.01, 0.02, 0.05]),
                                                  np.array([1.0, 1.5, 2.0]), HALF, NN, NP)
    assert out.shape == (3,)
    assert np.all((out > 0) & (out < 1))


def test_a_rate_of_zero_is_moved_by_half_an_observation_not_left_infinite():
    out = operational.threshold_equivalent_recall(0.0, 2.0, HALF, NN, NP)
    assert np.isfinite(out) and 0.0 < float(out) < 1.0


def test_operating_counts_add_up():
    counts = operational.operating_counts(0.50, 0.95, 0.10, 1000)
    assert counts["found"] + counts["missed"] == pytest.approx(100.0)
    assert counts["false_positives"] == pytest.approx(900 * 0.05)
    assert counts["reviewed"] == pytest.approx(counts["found"] + counts["false_positives"])
    assert counts["precision"] == pytest.approx(counts["found"] / counts["reviewed"])


def test_perfect_specificity_makes_precision_one():
    counts = operational.operating_counts(0.4, 1.0, 0.1, 1000)
    assert counts["precision"] == pytest.approx(1.0)


def test_an_empty_queue_gives_no_precision_rather_than_a_division_error():
    counts = operational.operating_counts(0.0, 1.0, 0.1, 1000)
    assert counts["reviewed"] == 0 and np.isnan(counts["precision"])


def test_the_queue_reports_one_row_per_prevalence_and_signs_the_changes():
    row = {"recall_a": 0.33, "specificity_a": 0.98, "recall_b": 0.48, "specificity_b": 0.97}
    rows = operational.queue(row, [0.01, 0.05, 0.078], 1000)
    assert [r["prevalence"] for r in rows] == [0.01, 0.05, 0.078]
    for r in rows:
        assert r["found_change"] < 0            # the richer arm finds fewer
        assert r["false_positives_change"] < 0  # and raises fewer false alarms
        assert r["reviewed_change"] < 0         # so the queue is shorter


def test_the_module_labels_itself_a_revised_analysis_everywhere():
    assert "not registered" in operational.BASIS
    assert "revised" in operational.BASIS.lower()
    assert operational.REVISED_ON == "2026-11-21"


def test_the_docstring_states_the_model_dependence_rather_than_hiding_it():
    text = " ".join(operational.__doc__.split())      # the docstring wraps; the words matter
    assert "equal-variance Gaussian" in text
    assert "model-based" in text
    assert "decides nothing" in text


def test_adjust_rates_is_the_study_s_own_correction_not_a_second_one():
    rates = np.array([0.0, 0.5, 1.0])
    assert np.allclose(operational.threshold_equivalent_recall(rates, 0.0, HALF, NN, NP),
                       sdt.adjust_rates(norm.cdf(norm.ppf(sdt.adjust_rates(rates, NN, HALF))),
                                        NP, HALF))


def test_the_docstring_does_not_call_conservatism_free():
    """Raising a threshold costs recall. Calling it free was wrong and must not come back."""
    text = " ".join(operational.__doc__.split())
    assert "harder to please is free" not in text
    assert "NOT costless" in text
    assert "exchange of recall for specificity" in text


def test_the_docstring_says_the_alternative_operating_points_were_never_observed():
    text = " ".join(operational.__doc__.split())
    assert "never observed" in text
    assert "never tested whether the comparison arm can in fact be driven to them" in text
