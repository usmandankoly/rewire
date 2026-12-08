"""Corpus-to-sample counts, strata, channels and frame by country (A01-A04).

Methods, Table 1a, Table 1b, Dependence; Supplementary Table 8. Every figure
is recomputed from the master file and the sample; the frame stage compares
the recomputed figures with the frozen ones in config/frame.yaml and stops on
any difference.
"""
from __future__ import annotations

import pandas as pd

TRUE_VALUES = (True, 1, "True", "true", "TRUE", "1", 1.0)


def stratum_key(country: str, language: str) -> str:
    return f"{country.lower()}:{'english' if language == 'English' else 'local'}"


def is_duplicate(master: pd.DataFrame) -> pd.Series:
    """Whether a record's video was retrieved for more than one country."""
    return master["dup_across_countries"].isin(TRUE_VALUES)


def flow_counts(master: pd.DataFrame, sample: pd.DataFrame) -> dict:
    """Table 1a, recomputed. Frame counts within strata come from N_h, the
    stratum frame size that the draw recorded on every sampled video."""
    duplicate = is_duplicate(master)
    frame = master[~duplicate]
    primary = sample[sample["tier"] == "primary"]
    secondary = sample[sample["tier"] == "secondary"]
    frame_sizes = n_h_by_stratum(primary)
    return {
        "corpus_videos": int(master["video_id"].nunique()),
        "frame": {"videos": int(len(frame)),
                  "positives": int((frame["decision"] == "INCLUDE").sum()),
                  "negatives": int((frame["decision"] == "EXCLUDE").sum())},
        "in_strata": {"videos": int(frame_sizes["frame_positives"].sum() + frame_sizes["frame_negatives"].sum()),
                      "positives": int(frame_sizes["frame_positives"].sum()),
                      "negatives": int(frame_sizes["frame_negatives"].sum())},
        "sample": {"videos": int(len(primary)),
                   "positives": int((primary["decision"] == "INCLUDE").sum()),
                   "negatives": int((primary["decision"] == "EXCLUDE").sum())},
        "secondary": {"videos": int(len(secondary)),
                      "positives": int((secondary["decision"] == "INCLUDE").sum()),
                      "negatives": int((secondary["decision"] == "EXCLUDE").sum())},
    }


def n_h_by_stratum(primary: pd.DataFrame) -> pd.DataFrame:
    """Frame positives and negatives per stratum, from N_h (one value per class)."""
    rows = []
    for stratum, videos in primary.groupby("stratum"):
        positives = videos[videos["decision"] == "INCLUDE"]["N_h"].unique()
        negatives = videos[videos["decision"] == "EXCLUDE"]["N_h"].unique()
        if len(positives) != 1 or len(negatives) != 1:
            raise ValueError(f"{stratum}: N_h is not constant within a class")
        rows.append({"stratum": stratum, "frame_positives": int(positives[0]),
                     "frame_negatives": int(negatives[0])})
    return pd.DataFrame(rows).set_index("stratum")


def table_1b(sample: pd.DataFrame, finalise: pd.DataFrame, frozen_rows: list) -> pd.DataFrame:
    """Table 1b recomputed, one row per stratum in the frozen order."""
    primary = sample[sample["tier"] == "primary"]
    frame_sizes = n_h_by_stratum(primary)
    replaced = negatives_replaced(finalise)
    rows = []
    for country, language, *_ in frozen_rows:
        stratum = stratum_key(country, language)
        videos = primary[primary["stratum"] == stratum]
        negatives = videos[videos["decision"] == "EXCLUDE"]
        rows.append({
            "country": country, "language": language, "stratum": stratum,
            "frame_positives": frame_sizes.loc[stratum, "frame_positives"],
            "frame_negatives": frame_sizes.loc[stratum, "frame_negatives"],
            "sampled_positives": int((videos["decision"] == "INCLUDE").sum()),
            "negatives_replaced": int(replaced[stratum]),
            "ranks_used": int(negatives["rank"].max()),
        })
    return pd.DataFrame(rows)


def negatives_replaced(finalise: pd.DataFrame) -> pd.Series:
    """Negatives replaced per stratum, from the draw's finalise record."""
    arm = finalise["arm"].astype(str).str.lower()
    negatives = finalise[arm.str.startswith("neg") & (finalise["tier"] == "primary")]
    if negatives["stratum"].duplicated().any():
        raise ValueError("more than one negative finalise row for a stratum")
    return negatives.set_index("stratum")["replaced_unavailable"]


def channel_class(sample: pd.DataFrame, master: pd.DataFrame, decision: str) -> pd.DataFrame:
    primary = sample[(sample["tier"] == "primary") & (sample["decision"] == decision)]
    primary = primary.drop(columns=["channel_id"], errors="ignore")
    channels = master.set_index(["video_id", "country"])["channel_id"]
    joined = primary.join(channels, on=["video_id", "country"])
    if joined["channel_id"].isna().any():
        raise ValueError("a sampled video has no channel")
    return joined


def channel_structure(sample: pd.DataFrame, master: pd.DataFrame) -> dict:
    """The Dependence figures and the channel term of the power calculation."""
    out = {}
    for name, decision in (("positives", "INCLUDE"), ("negatives", "EXCLUDE")):
        videos = channel_class(sample, master, decision)
        sizes = videos.groupby("channel_id").size()
        repeated = int(sizes[sizes > 1].sum())
        per_cell = videos.groupby(["stratum", "channel_id"]).size().sort_values(ascending=False)
        out[name] = {
            "videos": int(sizes.sum()),
            "channels": int(sizes.size),
            "videos_in_repeated_channels": repeated,
            "share_repeated_pct": round(float(100 * repeated / sizes.sum()), 1),
            "channel_term": round(float((sizes ** 2).sum() / sizes.sum() - 1), 3),
            "largest_single_channel": {"stratum": per_cell.index[0][0], "videos": int(per_cell.iloc[0])},
            "top_cells": [{"stratum": stratum, "videos": int(count)}
                          for (stratum, _), count in per_cell.head(2 + 1).items()],
        }
    return out


def as_drawn_sample(ranked_positives: pd.DataFrame, ranked_negatives: pd.DataFrame,
                    negatives_per_stratum: int) -> pd.DataFrame:
    """The sample as first drawn: all primary frame positives, and the primary
    negatives at ranks 1..negatives_per_stratum, before any replacement."""
    positives = ranked_positives[ranked_positives["tier"] == "primary"]
    negatives = ranked_negatives[(ranked_negatives["tier"] == "primary")
                                 & (ranked_negatives["rank"] <= negatives_per_stratum)]
    return pd.concat([positives, negatives], ignore_index=True)


def channels_by_stratum(sample: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """For the published Table 1: channels per stratum and channels shared."""
    primary = sample[sample["tier"] == "primary"].drop(columns=["channel_id"], errors="ignore")
    channels = master.set_index(["video_id", "country"])["channel_id"]
    joined = primary.join(channels, on=["video_id", "country"])
    strata_per_channel = joined.groupby("channel_id")["stratum"].nunique()
    rows = []
    for stratum, videos in joined.groupby("stratum"):
        own = videos["channel_id"].unique()
        rows.append({"stratum": stratum, "channels": len(own),
                     "channels_shared_with_other_strata": int((strata_per_channel.loc[own] > 1).sum()),
                     "largest_channel_videos": int(videos.groupby("channel_id").size().max())})
    return pd.DataFrame(rows)


def frame_by_country(master: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Table 8: records, exclusions and frame counts by country."""
    duplicate = is_duplicate(master)
    rows = []
    for country, records in master.groupby("country"):
        in_frame = records[~duplicate.loc[records.index]]
        rows.append({
            "country": country, "records": len(records),
            "multi_country_records": int(duplicate.loc[records.index].sum()),
            "frame_videos": len(in_frame),
            "frame_positives": int((in_frame["decision"] == "INCLUDE").sum()),
            "frame_negatives": int((in_frame["decision"] == "EXCLUDE").sum()),
        })
    return pd.DataFrame(rows)
