"""The three REWIRE-D arms, built by the frozen prompt builder. READ ONLY on the main study.

There is no new prompt assembly here and there could not safely be any: the
registered builder in design/prompts.py is frozen and byte-checked, so instead
of writing a second one this module FEEDS it the new material. Given the new cue
files and the new matched lists, build_all's own full_rewire, generic_guidance
and neutral_filler outputs ARE the three arms, so the arms differ from the main
study's prompts in their content and in nothing else.

Reads artifacts/inputs.parquet, artifacts/assignments.csv and
prompts/templates.yaml without writing to any of them.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rewire.data import inputs as inputs_module
from rewire.design import lists, prompts

ARMS = ("rewire_d", "guidance_d", "filler_d")
FROM_BUILDER = {"rewire_d": "full_rewire", "guidance_d": "generic_guidance",
                "filler_d": "neutral_filler"}
PART = "rewire_d"
BLOCKS = "rewire_d_blocks.json"


class Arms:
    def __init__(self, root: Path, paths: dict, templates: dict, display: dict[str, str],
                 cues_d: dict[str, list[str]]):
        artifacts = root / paths["artifacts"]
        self.templates = templates
        self.display = display
        self.inputs = pd.read_parquet(artifacts / "inputs.parquet").set_index("video_id")
        self.assignments = pd.read_csv(artifacts / "assignments.csv").set_index("video_id")
        self.cues = {display.get(c, c): items for c, items in cues_d.items()}
        with open(artifacts / BLOCKS, encoding="utf-8") as handle:
            self.blocks = json.load(handle)
        self.guidance = lists.load_items(root / paths["lists"] / "generic_guidance.txt")
        self.filler = lists.load_items(root / paths["lists"] / "neutral_filler.txt")

    def build(self, video_id: str) -> dict[str, str]:
        row = self.inputs.loc[video_id]
        assignment = self.assignments.loc[video_id]
        country = str(row["country"]).lower()
        if country not in self.blocks:
            raise ValueError(f"{country!r} has no matched block; run the build step first")
        k = self.blocks[country]
        video = prompts.VideoForPrompt(
            video_id=video_id, country=self.display[country],
            alt_country=self.display[str(assignment["alt_country"]).lower()],
            wording=assignment["wording"],
            input_text=inputs_module.assemble(row["title"], row["description"], row["tags"],
                                              row["transcript"]))
        every = prompts.build_all(video, self.templates, self.cues,
                                  self.guidance[:k["guidance_k"]], self.filler[:k["filler_k"]])
        return {arm: every[FROM_BUILDER[arm]] for arm in ARMS}


def scores(log_path: Path, labels: tuple[str, str]) -> pd.DataFrame:
    """Videos x arms, 1 positive, 0 negative, NaN for a call that never returned one.

    Built from REWIRE-D's own attempt log so that no score table of the main
    study is read or written. The last valid attempt of a call decides it, which
    is the rule the main study's scores use.
    """
    if not log_path.is_file():
        raise ValueError(f"{log_path.name} is not there; run the classify step first")
    final: dict[tuple[str, str], str] = {}
    with open(log_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("part") != PART or record.get("status") != "valid":
                continue
            if record.get("label") in labels:
                final[(record["video_id"], record["prompt"])] = record["label"]
    rows: dict[str, dict[str, float]] = {}
    for (video_id, arm), label in final.items():
        rows.setdefault(video_id, {})[arm] = 1.0 if label == labels[0] else 0.0
    matrix = pd.DataFrame.from_dict(rows, orient="index")
    for arm in ARMS:
        if arm not in matrix.columns:
            matrix[arm] = float("nan")
    return matrix[list(ARMS)].sort_index()
