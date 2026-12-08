"""One score per video, model, prompt and input mode (E01; Supplementary Methods 9).

A video's score under a prompt and model is the share of its valid runs
classified positive; with no valid run the score is missing. The number of
runs is config/study.yaml's runs_per_cell, one from 15 November 2026, which
makes the score 0 or 1; it is never written into the code. The first valid
run's justification is kept for the assertion analysis.
"""
from __future__ import annotations

import pandas as pd

from rewire.run.runner import VALID


def from_attempts(attempts: dict[str, list[dict]], positive_label: str) -> pd.DataFrame:
    """Scores from a model's attempt log (as loaded by runner.load_log)."""
    cells: dict[tuple, dict] = {}
    for records in attempts.values():
        final = records[-1]
        cell = (final["part"], final["video_id"], final["prompt"], final["input_mode"])
        entry = cells.setdefault(cell, {"valid_runs": 0, "positive_runs": 0, "runs": set(),
                                        "missing_runs": 0, "first_justification": None,
                                        "returned_models": set()})
        entry["runs"].add(final["run"])
        if final["status"] == VALID:
            entry["valid_runs"] += 1
            entry["positive_runs"] += int(final["label"] == positive_label)
            if entry["first_justification"] is None:
                entry["first_justification"] = final["justification"]
            if final.get("returned_model"):
                entry["returned_models"].add(final["returned_model"])
        else:
            entry["missing_runs"] += 1
    rows = []
    for (part, video_id, prompt, mode), entry in sorted(cells.items()):
        rows.append({"part": part, "video_id": video_id, "prompt": prompt, "input_mode": mode,
                     "runs": len(entry["runs"]), "valid_runs": entry["valid_runs"],
                     "missing_runs": entry["missing_runs"],
                     "score": (entry["positive_runs"] / entry["valid_runs"]) if entry["valid_runs"] else float("nan"),
                     "first_justification": entry["first_justification"],
                     "returned_models": ";".join(sorted(entry["returned_models"]))})
    return pd.DataFrame(rows)


def matrix(scores: pd.DataFrame, part: str, input_mode: str) -> pd.DataFrame:
    """Videos x prompts table of scores for one part and input mode."""
    subset = scores[(scores["part"] == part) & (scores["input_mode"] == input_mode)]
    return subset.pivot(index="video_id", columns="prompt", values="score")
