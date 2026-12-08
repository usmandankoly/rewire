"""The call grid: every call of each part, in the classification order (A08).

Supplementary Methods 4, Calls and Order. Per model: the main grid (primary
videos x 8 prompts x runs_per_cell), the transcript-removed part (full REWIRE
and generic guidance x runs_per_cell on the primary videos), the secondary
cell (541 videos x 8 prompts x runs_per_cell, transcript removed), the
manipulation check (100 videos x 8 prompts x 1 run) and the preflight (50
calls). runs_per_cell is config/study.yaml's, one from 15 November 2026; the
number is never written into the code. Videos are processed in a seeded random
order; within a video its prompts and runs run consecutively in random order.
"""
from __future__ import annotations

from dataclasses import dataclass

from rewire import rng
from rewire.design.prompts import PROMPT_NAMES

TRANSCRIPT_REMOVED_PROMPTS = ("full_rewire", "generic_guidance")


@dataclass(frozen=True)
class Call:
    part: str          # main / transcript_removed / secondary / manipulation / preflight
    video_id: str
    prompt: str
    run: int
    input_mode: str    # with_transcript / without_transcript

    @property
    def key(self) -> str:
        return f"{self.part}|{self.video_id}|{self.prompt}|{self.run}|{self.input_mode}"


def part_calls(part: str, video_ids: list[str], prompt_names: tuple[str, ...], runs: int,
               input_mode: str) -> list[Call]:
    return [Call(part, video_id, prompt, run, input_mode)
            for video_id in video_ids for prompt in prompt_names for run in range(runs)]


def ordered(calls: list[Call], model: str, part: str, seed: int) -> list[Call]:
    """Videos in random order; within a video, prompts and runs in random order."""
    by_video: dict[str, list[Call]] = {}
    for call in calls:
        by_video.setdefault(call.video_id, []).append(call)
    stream = rng.stream(f"order.{model}.{part}", seed)
    videos = sorted(by_video)
    out: list[Call] = []
    for index in stream.permutation(len(videos)):
        group = by_video[videos[index]]
        for position in stream.permutation(len(group)):
            out.append(group[position])
    return out


MANIPULATION = "manipulation"   # the one part whose prompts ask the extra question


def build(model: str, primary_ids: list[str], secondary_ids: list[str], manipulation_ids: list[str],
          preflight: list[tuple[str, str]], runs: int, seed: int) -> dict[str, list[Call]]:
    """All parts for one model, each already in its classification order.

    `preflight` lists (video_id, prompt) pairs, the eight prompts in rotation.
    """
    parts = {
        "main": part_calls("main", primary_ids, PROMPT_NAMES, runs, "with_transcript"),
        "transcript_removed": part_calls("transcript_removed", primary_ids, TRANSCRIPT_REMOVED_PROMPTS,
                                         runs, "without_transcript"),
        "secondary": part_calls("secondary", secondary_ids, PROMPT_NAMES, runs, "without_transcript"),
        "manipulation": part_calls("manipulation", manipulation_ids, PROMPT_NAMES, 1, "with_transcript"),
        "preflight": [Call("preflight", video_id, prompt, 0, "with_transcript") for video_id, prompt in preflight],
    }
    return {part: (ordered(calls, model, part, seed) if part != "preflight" else calls)
            for part, calls in parts.items()}


def expected_counts(n_primary: int, n_secondary: int, n_manipulation: int, n_preflight: int,
                    runs: int) -> dict[str, int]:
    return {"main": n_primary * len(PROMPT_NAMES) * runs,
            "transcript_removed": n_primary * len(TRANSCRIPT_REMOVED_PROMPTS) * runs,
            "secondary": n_secondary * len(PROMPT_NAMES) * runs,
            "manipulation": n_manipulation * len(PROMPT_NAMES),
            "preflight": n_preflight}
