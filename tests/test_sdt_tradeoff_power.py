"""d' and c, the practical trade-off, and the power table of the Methods."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import norm
from rewire import config
from rewire.stats import power, sdt, tradeoff

CFG = config.load("analysis")
HALF = CFG["sdt"]["half_observation"]
FIXTURES = Path(__file__).parent / "fixtures"


def test_dprime_and_c_by_hand():
    d, c = sdt.dprime_and_c(0.8, 0.1, 100, 100, HALF)
    assert np.isclose(d, norm.ppf(0.8) - norm.ppf(0.1))
    assert np.isclose(c, -(norm.ppf(0.8) + norm.ppf(0.1)) / 2)


def test_always_positive_classifier_has_no_discrimination():
    d, c = sdt.dprime_and_c(1.0, 1.0, 50, 50, HALF)
    assert np.isclose(d, 0.0) and c < 0


def test_rates_of_zero_and_one_move_by_half_an_observation():
    assert sdt.adjust_rate(0.0, 50, HALF) == 0.5 / 50
    assert sdt.adjust_rate(1.0, 50, HALF) == 1 - 0.5 / 50
    assert sdt.adjust_rate(0.3, 50, HALF) == 0.3


def test_tradeoff_example_of_the_methods():
    # Methods: at 5% prevalence a 1-point specificity loss adds 9.5 false positives
    # and a 5-point recall gain adds 2.5 true positives per 1,000 videos.
    tp, fp = tradeoff.per_screened(0.05, -0.01, 0.05, CFG["tradeoff_per"])
    assert np.isclose(tp, 2.5) and np.isclose(fp, 9.5)


def positives():
    with open(FIXTURES / "sampled_positives.csv", encoding="utf-8") as handle:
        return [int(row["sampled_positives"]) for row in csv.DictReader(handle)]


def test_effective_numbers_of_the_methods():
    n = positives()
    assert len(n) == 27 and sum(n) == 5308
    assert round(power.effective_n_equal_strata(n)) == 3382
    rows = power.power_table(CFG["power"], n, 27, CFG["alpha_one_sided"], CFG["specificity_margin"])
    assert round(rows[0]["effective_negatives"]) == 8514
    assert round(rows[0]["effective_positives"]) == 2611


def test_power_table_of_the_methods():
    rows = power.power_table(CFG["power"], positives(), 27, CFG["alpha_one_sided"], CFG["specificity_margin"])
    printed = [  # specificity, recall (None = "over 99%"), both; in per cent, as printed
        (90, None, 90), (87, None, 86), (83, None, 83), (90, 99, 90), (69, None, 68), (90, 80, 72)]
    for row, (specificity, recall, both) in zip(rows, printed, strict=True):
        assert round(100 * row["power_specificity"]) == specificity, row["scenario"]
        assert round(100 * row["power_cue_file_test"]) == both, row["scenario"]
        if recall is None:
            assert row["power_recall"] > 0.99, row["scenario"]
        else:
            assert round(100 * row["power_recall"]) == recall, row["scenario"]


def test_other_tests_and_equivalence_power_of_the_methods():
    settings = CFG["power"]
    n = power.effective_n_equal_strata(positives()) / power.design_effect(
        settings["within_channel_correlation"], settings["channel_term_positives"])
    q = settings["discordance_positives"]
    assert round(100 * power.paired_power(0.05, 0.0, q, n, settings["first_holm_threshold"])) == 98
    assert round(100 * power.paired_power(0.03, 0.0, q, n, settings["first_holm_threshold"])) == 59
    assert round(100 * power.equivalence_power(settings["equivalence_margin"], q, n, CFG["alpha_one_sided"])) == 60
