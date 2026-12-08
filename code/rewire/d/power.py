"""Power from the main run's OWN intervals, not from planning assumptions.

The main study planned on a discordance of 0.08 for the negatives with a design
effect of 1.586. The run then produced 10,000-replicate channel-bootstrap
intervals on every difference it estimated, and those intervals are a direct
measurement of the standard error at a known sample size, carrying whatever the
real discordance and the real clustering are. This module reads them and scales
by sqrt(n_measured / n), which is exact under any fixed discordance structure.

Both figures are reported: what the planning assumptions imply and what the run
measured. Where they disagree, the measured one is the one designed against, and
the disagreement is printed rather than quietly resolved.
"""
from __future__ import annotations

import json
import statistics
from math import erf, sqrt
from pathlib import Path

Z = {0.025: 1.959963985, 0.05: 1.644853627}


def _phi(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def standard_errors(root: Path, results_dir: str, models: list[str],
                    level_z: float = 1.959963985) -> tuple[dict, list[str]]:
    """Median SE of a paired recall and of a paired specificity difference, as measured."""
    recall, specificity, notes, read = [], [], [], []
    for model in models:
        for stem, section in ((f"analysis_{model}.json", "experimental"),
                              (f"exploratory_{model}.json", "contrasts")):
            path = root / results_dir / stem
            if not path.is_file():
                notes.append(f"{stem} is not there, so its intervals add nothing")
                continue
            with open(path, encoding="utf-8") as handle:
                body = json.load(handle)
            read.append(stem)
            for entry in (body.get(section) or {}).values():
                for key, into in (("recall", recall), ("specificity", specificity)):
                    block = entry.get(key) or {}
                    if "low" in block and "high" in block:
                        into.append((block["high"] - block["low"]) / 2.0 / level_z)
    if not recall:
        raise ValueError("no interval was found in any results file, so no standard error can "
                         "be measured; run the analyse and explore stages first")
    out = {"recall": statistics.median(recall), "recall_n": len(recall),
           "files_read": read}
    if specificity:
        out["specificity"] = statistics.median(specificity)
        out["specificity_n"] = len(specificity)
    else:
        notes.append("no specificity interval was found; the specificity half cannot be powered "
                     "from the run and is reported as unavailable")
    return out, notes


def at(se_measured: float, n_measured: int, n: int) -> float:
    if n <= 0 or n_measured <= 0:
        raise ValueError("a standard error needs a positive sample size")
    return se_measured * sqrt(n_measured / n)


def superiority(effect: float, se: float, alpha: float = 0.025) -> float:
    return _phi(effect / se - Z[alpha])


def noninferiority(margin: float, true_difference: float, se: float,
                   alpha: float = 0.025) -> float:
    """Power to show the difference is no worse than -margin, when the truth is
    true_difference (zero or a small degradation)."""
    return _phi((margin + true_difference) / se - Z[alpha])


def margin_for(power: float, se: float, alpha: float = 0.025) -> float:
    """The smallest margin that reaches this power when the true difference is zero."""
    beta = {0.80: 0.841621234, 0.90: 1.281551566, 0.95: 1.644853627}
    if power not in beta:
        raise ValueError(f"power must be one of {sorted(beta)}, not {power}")
    return (Z[alpha] + beta[power]) * se


def planned_se(power_cfg: dict, n: int, which: str) -> float:
    """What the main study's PLANNING assumptions imply, for comparison only."""
    discordance = power_cfg[f"discordance_{which}"]
    effect = power_cfg["design_effect"]
    return sqrt(discordance / (n / effect))
