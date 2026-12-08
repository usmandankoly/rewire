"""Practical trade-off (matrix row D09).

Methods, Measures (Practical trade-off); Supplementary Methods 9: for a recall
gain and a specificity change at a given prevalence, screening N videos gains
N x prevalence x recall gain true positives and adds
N x (1 - prevalence) x (-specificity change) false positives.
"""
from __future__ import annotations


def per_screened(recall_gain: float, specificity_change: float, prevalence: float,
                 n_screened: int) -> tuple[float, float]:
    """True positives gained and false positives added per `n_screened` videos."""
    true_positives = n_screened * prevalence * recall_gain
    false_positives = n_screened * (1 - prevalence) * (-specificity_change)
    return true_positives, false_positives
