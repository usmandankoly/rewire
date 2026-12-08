"""Write the bundled SYNTHETIC sample: python -B examples/make_sample.py

Every value here is invented. Countries are Country01-Country04, videos are
vid_0001 onwards, channels are chan_..., and every text field is built from the
word "Synthetic" and an index. Nothing comes from any real video. The draws use
the study's named random streams with a fixed seed, so the files are the same
on every run.

Writes, next to this script:
  videos.csv               the audit input (see the README, "Input format")
  assignments_example.csv  wording and alternative country per video, drawn by
                           the study's own rewire.design.assignments.draw, with
                           the real assignment file's exact columns
  cues/<country>.json      one cue file per synthetic country, in the study's format
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rewire import rng
from rewire.design import assignments

SEED = 20261105
HERE = Path(__file__).resolve().parent
COUNTRIES = ["country01", "country02", "country03", "country04"]
TWO_STRATA = {"country01", "country02"}       # these get a local and an english stratum
POSITIVES, NEGATIVES, CHANNELS = 30, 60, 8     # per stratum


def main() -> None:
    draws = rng.stream("examples.synthetic", SEED)
    rows, n = [], 0
    for country in COUNTRIES:
        for language in (["local", "english"] if country in TWO_STRATA else ["local"]):
            stratum = f"{country}:{language}"
            for i in range(POSITIVES + NEGATIVES):
                n += 1
                video_id = f"vid_{n:04d}"
                rows.append({
                    "video_id": video_id, "country": country, "stratum": stratum,
                    "label": 1 if i < POSITIVES else 0,
                    "channel_id": f"chan_{stratum.replace(':', '_')}_{int(draws.integers(CHANNELS))}",
                    "input_text": (f"Title: Synthetic title {video_id}\n"
                                   f"Description: Synthetic description {video_id}.\n"
                                   f"Tags: synthetic, tag{i}\n"
                                   f"Transcript: Synthetic transcript for {video_id}."),
                })
    videos = pd.DataFrame(rows)
    videos.to_csv(HERE / "videos.csv", index=False)

    sample = videos.assign(decision=videos["label"].map({1: "INCLUDE", 0: "EXCLUDE"}))
    assignments.draw(sample, COUNTRIES, SEED).to_csv(HERE / "assignments_example.csv", index=False)

    (HERE / "cues").mkdir(exist_ok=True)
    for country in COUNTRIES:
        cues = [f"Synthetic cue {k} for {country.title()}: an invented note on how ordinary days appear."
                for k in range(1, 11)]
        with open(HERE / "cues" / f"{country}.json", "w", encoding="utf-8") as handle:
            json.dump({"region": country, "variant": None, "cues": cues, "source": "synthetic"}, handle, indent=2)
            handle.write("\n")
    print(f"wrote {len(videos)} synthetic videos, {videos['stratum'].nunique()} strata, "
          f"{len(COUNTRIES)} cue files to {HERE}")


if __name__ == "__main__":
    main()
