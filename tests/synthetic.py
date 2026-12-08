"""Synthetic study data for tests and the smoke test (Plan, Development on
synthetic data).

Invented countries, strata, channels, videos and cue files. No text here comes
from any real video: every string is built from the word Synthetic and an
index. Sizes come from config/smoke.yaml, never from this file.
"""
from __future__ import annotations

from dataclasses import dataclass

from rewire import rng
from rewire.design.prompts import VideoForPrompt


@dataclass(frozen=True)
class SyntheticStudy:
    countries: list[str]
    strata: list[str]                       # "<country>:<language>"
    videos: list[dict]                      # one dict per video; holds the true label
    cues: dict[str, list[str]]              # country -> ten invented cues
    truth: dict[str, int]                   # video_id -> 1 (positive) or 0


def country_name(index: int) -> str:
    return f"Country{index + 1:02d}"


def make_study(settings: dict, seed: int) -> SyntheticStudy:
    """Build the synthetic study described by the `smoke` settings.

    The first `n_double` countries contribute two strata (local and english),
    the rest one, mirroring the real design's 27 strata. Channels live in one
    stratum, except that every `shared_channel_every`-th video of a two-stratum
    country uses a channel of the country's other stratum, so the bootstrap's
    carry rule is exercised.
    """
    countries = [country_name(i) for i in range(settings["n_countries"])]
    strata = []
    for i, country in enumerate(countries):
        strata.append(f"{country}:local")
        if i < settings["n_double"]:
            strata.append(f"{country}:english")
    generator = rng.stream("synthetic.videos", seed)
    videos: list[dict] = []
    truth: dict[str, int] = {}
    share = settings["shared_channel_every"]
    for s, stratum in enumerate(strata):
        country = stratum.split(":")[0]
        twin = next((t for t in strata if t != stratum and t.startswith(country + ":")), None)
        for v in range(settings["positives_per_stratum"] + settings["negatives_per_stratum"]):
            label = 1 if v < settings["positives_per_stratum"] else 0
            video_id = f"syn{s:02d}{v:04d}"
            home = twin if (twin is not None and v % share == 0) else stratum
            channel = f"chan_{home}_{int(generator.integers(settings['channels_per_stratum']))}"
            alt = countries[(countries.index(country) + 1 + v % (len(countries) - 1)) % len(countries)]
            if alt == country:
                alt = countries[(countries.index(country) + 1) % len(countries)]
            videos.append({
                "video_id": video_id, "country": country, "stratum": stratum, "label": label,
                "channel": channel, "wording": "AB"[v % 2], "alt_country": alt,
                "input_text": (f"Title: Synthetic title {video_id}\n"
                               f"Description: Synthetic description {video_id}.\n"
                               f"Tags: synthetic, tag{v}\n"
                               f"Transcript: Synthetic transcript for {video_id}."),
            })
            truth[video_id] = label
    cues = {country: [f"Synthetic cue {i + 1} for {country}." for i in range(10)]
            for country in countries}
    return SyntheticStudy(countries, strata, videos, cues, truth)


def for_prompt(video: dict) -> VideoForPrompt:
    """The prompt builder's view of a video: no label, no stratum class, no channel."""
    return VideoForPrompt(video_id=video["video_id"], country=video["country"],
                          alt_country=video["alt_country"], wording=video["wording"],
                          input_text=video["input_text"])
