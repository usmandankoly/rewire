"""A mock model for tests and the smoke test (Plan, Section 5 and Smoke test).

The mock plays the world, not the pipeline: it knows each synthetic video's
true class and answers with planted recall and false-positive rates, planted
transient failures and a planted set of videos whose output is never valid.
Everything it does is drawn from named random streams, so a smoke run is
repeatable to the byte. It is never used on a sampled video.

The planted rates live in config/smoke.yaml, not in the code.
"""
from __future__ import annotations

import json
import zlib

from .. import rng


class MockModel:
    """One mock classifier.

    `settings` is the `mock` section of config/smoke.yaml:
      recall: rate of positive answers on true positives, per prompt;
      false_positive: rate of positive answers on true negatives;
      false_positive_loss: per-prompt overrides of false_positive, used to
        plant a specificity loss;
      transient_failure: rate of a failed first attempt (later attempts of
        the same call succeed);
      always_invalid_share: share of videos whose every output is invalid.
    """

    def __init__(self, name: str, settings: dict, truth: dict[str, int], seed: int):
        self.name = name
        self.settings = settings
        self.truth = truth
        self.seed = seed

    def _draw(self, purpose: str, video_id: str, prompt: str, run: int, attempt: int = 0) -> float:
        stream = rng.stream(f"mock.{self.name}.{purpose}.{video_id}.{prompt}.{run}.{attempt}", self.seed)
        return float(stream.random())

    def _always_invalid(self, video_id: str) -> bool:
        share = float(self.settings["always_invalid_share"])
        scale = 2 ** 32
        return zlib.crc32(f"invalid.{video_id}".encode()) < share * scale

    def answer(self, video_id: str, prompt: str, run: int, attempt: int,
               labels: tuple[str, str]) -> str:
        """The raw text of one attempt."""
        if self._always_invalid(video_id):
            return '{"label": "daily_life_vlog" "justification": missing commas}'
        if attempt == 0 and self._draw("fail", video_id, prompt, run) < float(self.settings["transient_failure"]):
            kind = self._draw("failkind", video_id, prompt, run)
            if kind < 1 / 3:
                return '{"label": "' + labels[0] + '", "justification": "cut off mid-'
            if kind < 2 / 3:
                return "I cannot classify this video."
            return ""
        positive_rate = (self.settings["recall"][prompt] if self.truth[video_id]
                         else self.settings.get("false_positive_loss", {}).get(prompt, self.settings["false_positive"]))
        positive = self._draw("decide", video_id, prompt, run) < float(positive_rate)
        label = labels[0] if positive else labels[1]
        return json.dumps({"label": label,
                           "justification": f"Synthetic justification for video {video_id} under a masked prompt."})
