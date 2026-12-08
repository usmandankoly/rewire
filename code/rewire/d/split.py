"""The development/evaluation split and the evaluation draw. READS only; the stage writes.

Why a channel split and not a video split: a channel's videos share a creator, a
format and often a location, so a cue written against one of its videos would be
tested on its siblings. Splitting on the channel makes the development and
evaluation sides share no video AND no channel.

Why the hardness rule: a negative that the main run already called positive is a
negative the task finds hard. Counting how many of the 32 (classifier, prompt)
cells called it positive ranks every negative at no call cost, and taking the
top of that ranking per stratum gives a stress set strictly harder than a random
draw. It is descriptive only: putting it in the specificity test would make
specificity mean something other than it means in the main study.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

DEV, EVAL = "development", "evaluation"
CHANNEL_NAMES = ("channel", "channel_id")   # the sample calls it channel_id; analyse.py keeps that
POSITIVE, NEGATIVE, HARD = "positive", "negative", "hard_negative"
CELLS = 32                      # 4 classifiers x 8 prompts


def with_channel(videos: pd.DataFrame) -> pd.DataFrame:
    """The frame with a 'channel' column, whatever the sample calls it.

    analyse.videos_frame hands back channel_id, because that is the master
    file's name for it. Renaming here rather than reaching into that stage keeps
    this package from depending on a column name it does not own.
    """
    for name in CHANNEL_NAMES:
        if name in videos.columns:
            return videos if name == "channel" else videos.rename(columns={name: "channel"})
    raise ValueError(f"the videos frame names no channel column; it has {sorted(videos.columns)} "
                     f"and one of {list(CHANNEL_NAMES)} is needed")


def _unit_interval(seed_key: str, value: str) -> float:
    """A stable number in [0, 1) for one channel: never Python's salted hash()."""
    digest = hashlib.blake2b(f"{seed_key}|{value}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def channel_side(channel_ids, dev_fraction: float, seed_key: str) -> pd.Series:
    """Which side each channel falls on. Deterministic across machines and runs."""
    if not 0.0 < dev_fraction < 1.0:
        raise ValueError(f"dev_fraction must be strictly between 0 and 1, not {dev_fraction}")
    unique = pd.Index(pd.unique(pd.Series(list(channel_ids))))
    draws = np.array([_unit_interval(seed_key, str(c)) for c in unique])
    return pd.Series(np.where(draws < dev_fraction, DEV, EVAL), index=unique, name="side")


def hardness(matrices: dict[str, pd.DataFrame]) -> pd.Series:
    """Per video, how many (classifier, prompt) cells of the main run called it positive.

    A missing call is missing: it is not read as a negative call, so a video with
    missing cells is never made to look easier than one that answered.
    """
    if not matrices:
        raise ValueError("no score matrices were given, so hardness cannot be counted")
    total, counted = None, 0
    for matrix in matrices.values():
        positives = (matrix == 1).sum(axis=1)
        counted += int(matrix.shape[1])
        total = positives if total is None else total.add(positives, fill_value=0)
    out = total.astype(int)
    out.attrs["cells"] = counted
    return out


def _take(frame: pd.DataFrame, n: int, rng: np.random.Generator) -> list[str]:
    ids = list(frame["video_id"])
    if len(ids) <= n:
        return ids
    return list(rng.choice(ids, size=n, replace=False))


def draw(videos: pd.DataFrame, hard: pd.Series, sizes: dict, seed: int,
         side: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """The evaluation sample, stratum by stratum, with every shortfall reported.

    Hard negatives are taken first, by hardness, so that the random negatives are
    drawn from what is left and the two sets never overlap. Ties in hardness are
    broken by the seeded generator, not by row order.
    """
    for column in ("video_id", "stratum", "channel", "label"):
        if column not in videos.columns:
            raise ValueError(f"the videos frame has no {column!r} column; it has "
                             f"{sorted(videos.columns)}")
    pool = videos[videos["channel"].map(side).eq(EVAL)].copy()
    rng = np.random.default_rng(seed)
    pool["hardness"] = pool["video_id"].map(hard).fillna(0).astype(int)
    pool["tiebreak"] = rng.random(len(pool))

    rows, notes = [], []
    for stratum, block in pool.groupby("stratum", sort=True):
        positives = block[block["label"] == 1]
        negatives = block[block["label"] == 0]
        want_p, want_n = sizes["positives_per_stratum"], sizes["negatives_per_stratum"]
        want_h = sizes["hard_negatives_per_stratum"]

        hardest = negatives.sort_values(["hardness", "tiebreak"], ascending=[False, True])
        taken_hard = list(hardest["video_id"].head(want_h))
        rest = negatives[~negatives["video_id"].isin(taken_hard)]
        taken_pos = _take(positives, want_p, rng)
        taken_neg = _take(rest, want_n, rng)

        for role, taken, want in ((POSITIVE, taken_pos, want_p), (NEGATIVE, taken_neg, want_n),
                                  (HARD, taken_hard, want_h)):
            if len(taken) < want:
                notes.append(f"{stratum}: wanted {want} {role}(s), drew {len(taken)}")
            rows.extend({"video_id": v, "stratum": stratum, "role": role} for v in taken)

    drawn = pd.DataFrame(rows, columns=["video_id", "stratum", "role"])
    if drawn["video_id"].duplicated().any():
        raise ValueError("a video was drawn twice; the roles must be disjoint")
    return drawn, notes


def overlap(drawn: pd.DataFrame, videos: pd.DataFrame, side: pd.Series) -> list[str]:
    """Proof that the two sides share nothing. Empty means they do not."""
    channels = videos.set_index("video_id")["channel"]
    drawn_channels = set(drawn["video_id"].map(channels))
    dev_channels = set(side[side == DEV].index)
    shared = sorted(drawn_channels & dev_channels)
    if shared:
        return [f"{len(shared)} channel(s) are on both sides, first: {shared[:5]}"]
    return []
