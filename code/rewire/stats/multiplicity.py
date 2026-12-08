"""Control of multiplicity within each model (matrix rows T1-T8, D02).

Methods, Statistical analysis (Multiplicity); Supplementary Methods 9:

* experimental family: the cue-file test is performed first at alpha; only if
  it holds are the other five tests performed, with Holm's procedure;
* observational family: Holm's procedure over the two tests; if the
  language-gap test is descriptive, the cultural-distance test is performed
  alone at alpha;
* a test that cannot be estimated keeps its place with P = 1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    """Outcome of one test within its family."""
    p_value: float
    threshold: float | None   # None when the test was not performed
    tested: bool
    holds: bool


def _p(value: float | None) -> float:
    """A test that cannot be estimated keeps its place with P = 1."""
    return 1.0 if value is None or math.isnan(value) else float(value)


def holm(p_values: dict[str, float | None], alpha: float) -> dict[str, Decision]:
    """Holm's step-down procedure.

    Tests are ordered by P value. The i-th smallest (i from 0) is compared
    with alpha / (k - i); the first that fails stops the procedure, and every
    later test fails too.
    """
    cleaned = {name: _p(p) for name, p in p_values.items()}
    ordered = sorted(cleaned, key=lambda name: (cleaned[name], name))
    k = len(ordered)
    decisions: dict[str, Decision] = {}
    still_rejecting = True
    for i, name in enumerate(ordered):
        threshold = alpha / (k - i)
        holds = still_rejecting and cleaned[name] <= threshold
        still_rejecting = holds
        decisions[name] = Decision(cleaned[name], threshold, True, holds)
    return decisions


def experimental_family(primary: tuple[str, float | None], others: dict[str, float | None],
                        alpha: float) -> dict[str, Decision]:
    """Gatekeeping: the primary test first; the others by Holm only if it holds."""
    name, p_value = primary
    p_primary = _p(p_value)
    decisions = {name: Decision(p_primary, alpha, True, p_primary <= alpha)}
    if decisions[name].holds:
        decisions.update(holm(others, alpha))
    else:
        decisions.update({other: Decision(_p(p), None, False, False) for other, p in others.items()})
    return decisions


def observational_family(distance: tuple[str, float | None], gap: tuple[str, float | None],
                         gap_is_descriptive: bool, alpha: float) -> dict[str, Decision]:
    """Holm over the two observational tests, or the distance test alone."""
    if gap_is_descriptive:
        p_distance = _p(distance[1])
        return {
            distance[0]: Decision(p_distance, alpha, True, p_distance <= alpha),
            gap[0]: Decision(_p(gap[1]), None, False, False),
        }
    return holm({distance[0]: distance[1], gap[0]: gap[1]}, alpha)
