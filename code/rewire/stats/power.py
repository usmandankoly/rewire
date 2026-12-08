"""Closed-form power calculation (matrix row A15).

Methods, Sample size; Supplementary Methods 10. Each condition of the cue-file
test compares paired proportions on the same videos. To first order, following
the score methods of Nam (1997) and Tango (1998):

    power = Phi((d + m) / SE - z),   SE = sqrt((q - d^2) / n_eff)

d is the true difference, m the margin, q the discordance, z the normal
quantile for the one-sided level, and n_eff the effective number of videos
after equal stratum weighting and clustering by channel.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from scipy.stats import norm


def effective_n_equal_strata(n_per_stratum: Sequence[int]) -> float:
    """Effective number of videos when strata are weighted equally: K^2 / sum(1/n)."""
    k = len(n_per_stratum)
    return k * k / sum(1.0 / n for n in n_per_stratum)


def design_effect(within_channel_correlation: float, channel_term: float) -> float:
    """1 + rho x (sum m^2 / sum m - 1), the term measured on the sample."""
    return 1.0 + within_channel_correlation * channel_term


def paired_power(difference: float, margin: float, discordance: float, n_effective: float,
                 alpha: float) -> float:
    """Power of a one-sided paired test of `difference` against `-margin`."""
    standard_error = math.sqrt((discordance - difference * difference) / n_effective)
    return float(norm.cdf((difference + margin) / standard_error - norm.ppf(1.0 - alpha)))


def equivalence_power(margin: float, discordance: float, n_effective: float, alpha: float) -> float:
    """Power of two one-sided tests within +/- margin when there is no true difference."""
    standard_error = math.sqrt(discordance / n_effective)
    return float(2 * norm.cdf(margin / standard_error - norm.ppf(1.0 - alpha)) - 1)


def power_table(settings: dict, positives_per_stratum: Sequence[int], n_strata: int,
                alpha: float, margin: float) -> list[dict]:
    """The power table of the Methods: one row per scenario.

    `settings` is the `power` section of config/analysis.yaml. Each scenario
    overrides the planning values it names.
    """
    negatives = [settings["negatives_per_stratum"]] * n_strata
    rows = []
    for scenario in settings["scenarios"]:
        values = {**settings, **scenario}
        rho = values["within_channel_correlation"]
        n_negatives = effective_n_equal_strata(negatives) / design_effect(rho, values["channel_term_negatives"])
        n_positives = effective_n_equal_strata(positives_per_stratum) / design_effect(rho, values["channel_term_positives"])
        specificity = paired_power(values["specificity_change"], margin, values["discordance_negatives"], n_negatives, alpha)
        recall = paired_power(values["recall_gain"], 0.0, values["discordance_positives"], n_positives, alpha)
        rows.append({
            "scenario": scenario["name"],
            "effective_negatives": n_negatives,
            "effective_positives": n_positives,
            "power_specificity": specificity,
            "power_recall": recall,
            "power_cue_file_test": specificity * recall,
        })
    return rows
