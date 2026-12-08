"""Builds the real prompts from the stored inputs (the prompt path of the run).

Takes the inputs table, the assignments, the reviewed cue files, the lists
cut to each country's matched length and the templates, and returns the
eight prompts of a video in either input mode. The reference label, the
stratum class and the channel never enter: the builder receives a
VideoForPrompt only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rewire.data import inputs as inputs_module
from rewire.run import grid
from rewire.design import cues, lists, prompts


class PromptSource:
    def __init__(self, root: Path, paths: dict, templates: dict, display_names: dict[str, str],
                 inputs_name: str = "inputs.parquet", assignments_name: str = "assignments.csv"):
        """`inputs_name` and `assignments_name` name the tables to read, so the
        preflight can use its own out-of-sample pool without touching the
        study's stored inputs."""
        self.templates = templates
        self.display = display_names
        self.inputs = pd.read_parquet(root / paths["artifacts"] / inputs_name).set_index("video_id")
        self.assignments = pd.read_csv(root / paths["artifacts"] / assignments_name).set_index("video_id")
        countries = sorted(self.display)                  # every study country: alternatives need their cues too
        self.cues = {self.display[c]: items for c, items in
                     cues.load_folder(root / paths["cues_reviewed"], countries).items()}
        with open(root / paths["artifacts"] / "blocks.json", encoding="utf-8") as handle:
            self.blocks = json.load(handle)
        self.guidance = lists.load_items(root / paths["lists"] / "generic_guidance.txt")
        self.filler = lists.load_items(root / paths["lists"] / "neutral_filler.txt")

    def video(self, video_id: str, input_mode: str) -> prompts.VideoForPrompt:
        row = self.inputs.loc[video_id]
        assignment = self.assignments.loc[video_id]
        transcript = row["transcript"] if input_mode == "with_transcript" else ""
        text = inputs_module.assemble(row["title"], row["description"], row["tags"], transcript)
        return prompts.VideoForPrompt(video_id=video_id, country=self.display[row["country"].lower()],
                                      alt_country=self.display[assignment["alt_country"].lower()],
                                      wording=assignment["wording"], input_text=text)

    def build(self, video_id: str, input_mode: str, part: str = "main") -> dict[str, str]:
        """The video's eight prompts for one part of the grid.

        Every part but the manipulation check uses the registered output
        instruction. The manipulation part uses the registered one with its
        extra question and matching JSON key (Supplementary Methods 4), which
        is the only way any part differs. Until module 43 this method took no
        part at all, so a manipulation call sent the main prompt and the
        registered check was never asked.
        """
        video = self.video(video_id, input_mode)
        country = self.inputs.loc[video_id, "country"].lower()
        k = self.blocks[country]
        instruction = (prompts.manipulation_output_instruction(self.templates)
                       if part == grid.MANIPULATION else None)
        return prompts.build_all(video, self.templates, self.cues,
                                 self.guidance[:k["guidance_k"]], self.filler[:k["filler_k"]],
                                 output_instruction=instruction)
