"""Loads the master file and the sample; asserts the run specification.

Methods, Data and run specification for the experiment code. The checks are
returned as a list so the check stage can report them all; every other stage
calls `require`, which raises on the first failure, so no stage runs on data
that does not match the specification.

The master file's decision column is the reference label (INCLUDE positive,
EXCLUDE negative), made by human annotators.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""


def load_master(root: Path, paths: dict) -> pd.DataFrame:
    return pd.read_parquet(root / paths["master"])


def load_sample(root: Path, paths: dict) -> pd.DataFrame:
    return pd.read_csv(root / paths["sample"])


def _count_check(name: str, observed, wanted) -> Check:
    return Check(name, observed == wanted, f"observed {observed}, specification {wanted}")


def specification_checks(master: pd.DataFrame, sample: pd.DataFrame, expected: dict) -> list[Check]:
    """Every check of the run specification, in a fixed order."""
    checks: list[Check] = []
    say = checks.append

    say(_count_check("master records", len(master), expected["master_records"]))
    say(_count_check("master columns", master.shape[1], expected["master_columns"]))
    say(_count_check("sample rows", len(sample), expected["sample_rows"]))

    needed = ["video_id", "country", "stratum", "tier", "decision", "asr_status", "N_h", "rank"]
    missing = [column for column in needed if column not in sample.columns]
    say(Check("sample holds the needed columns", not missing, f"missing: {missing or 'none'}"))
    if missing:
        return checks
    for column in ("video_id", "country", "channel_id", "decision"):
        if column not in master.columns:
            say(Check(f"master holds {column}", False, "column absent"))
            return checks

    primary = sample[sample["tier"] == "primary"]
    secondary = sample[sample["tier"] == "secondary"]
    say(_count_check("tier values", set(sample["tier"]), {"primary", "secondary"}))
    say(_count_check("primary videos", len(primary), expected["primary_videos"]))
    say(_count_check("decision values", set(sample["decision"]), {"INCLUDE", "EXCLUDE"}))
    say(_count_check("primary positives", int((primary["decision"] == "INCLUDE").sum()),
                     expected["primary_positives"]))
    say(_count_check("primary negatives", int((primary["decision"] == "EXCLUDE").sum()),
                     expected["primary_negatives"]))
    say(_count_check("secondary positives", int((secondary["decision"] == "INCLUDE").sum()),
                     expected["secondary_positives"]))
    say(_count_check("secondary negatives", int((secondary["decision"] == "EXCLUDE").sum()),
                     expected["secondary_negatives"]))

    strata = sorted(set(primary["stratum"]))
    say(_count_check("primary strata", len(strata), expected["strata"]))
    say(Check("stratum names are country:english or country:local",
              all(s.count(":") == 1 and s.split(":")[1] in ("english", "local") for s in strata),
              "; ".join(s for s in strata if s.count(":") != 1 or s.split(":")[1] not in ("english", "local")) or "all"))
    negatives_per_stratum = primary[primary["decision"] == "EXCLUDE"].groupby("stratum").size()
    off = negatives_per_stratum[negatives_per_stratum != expected["negatives_per_stratum"]]
    say(Check(f"{expected['negatives_per_stratum']} negatives in each primary stratum", off.empty,
              "all" if off.empty else "; ".join(f"{k}: {v}" for k, v in off.items())))
    positives_per_stratum = primary[primary["decision"] == "INCLUDE"].groupby("stratum").size()
    floor = expected["minimum_positives_per_stratum"]
    say(Check(f"every primary stratum has at least {floor} positives",
              bool((positives_per_stratum >= floor).all()),
              f"smallest {int(positives_per_stratum.min())}"))
    say(_count_check("countries in the primary tier", primary["country"].nunique(), expected["countries"]))

    say(Check("video_id unique in the sample", not sample["video_id"].duplicated().any(),
              f"{int(sample['video_id'].duplicated().sum())} duplicated"))
    sampled_in_master = master[master["video_id"].isin(set(sample["video_id"]))]
    per_id = sampled_in_master.groupby("video_id").size()
    say(Check("each sampled video has exactly one master record", bool((per_id == 1).all()),
              f"{int((per_id != 1).sum())} with another count; {len(per_id)} found"))
    say(Check("every sampled video is in the master file", len(per_id) == sample["video_id"].nunique(),
              f"{sample['video_id'].nunique() - len(per_id)} missing"))
    say(Check("channel_id never missing for sampled videos",
              bool(not sampled_in_master["channel_id"].isna().any()
                   and (sampled_in_master["channel_id"].astype(str).str.len() > 0).all()),
              f"{int(sampled_in_master['channel_id'].isna().sum())} missing"))

    joined = sample.merge(master[["video_id", "country", "decision"]], on=["video_id", "country"],
                          how="left", suffixes=("", "_master"))
    say(Check("every sample row joins the master on video_id and country",
              not joined["decision_master"].isna().any(),
              f"{int(joined['decision_master'].isna().sum())} unmatched"))
    agree = joined["decision"] == joined["decision_master"]
    say(Check("the sample's decision equals the master's (the human reference label)",
              bool(agree[joined["decision_master"].notna()].all()),
              f"{int((~agree & joined['decision_master'].notna()).sum())} differ"))

    for tier_name, class_name, decision, wanted_ok, wanted_none in (
            ("primary", "negatives", "EXCLUDE", expected["negatives_with_transcript"],
             expected["negatives_without_transcript"]),
            ("primary", "positives", "INCLUDE", expected["positives_with_transcript"],
             expected["positives_without_transcript"])):
        rows = primary[primary["decision"] == decision]
        counts = rows["asr_status"].value_counts().to_dict()
        say(_count_check(f"{tier_name} {class_name} with asr_status ok", counts.get("ok", 0), wanted_ok))
        say(_count_check(f"{tier_name} {class_name} with asr_status none", counts.get("none", 0), wanted_none))
    return checks


def expected_from_config(study: dict) -> dict:
    """The specification, from config/study.yaml plus the fixed master shape."""
    counts = dict(study["expected_counts"])
    counts["master_records"] = study["master_shape"]["records"]
    counts["master_columns"] = study["master_shape"]["columns"]
    counts["sample_rows"] = (counts["primary_videos"] + counts["secondary_positives"]
                             + counts["secondary_negatives"])
    counts["minimum_positives_per_stratum"] = study["minimum_per_stratum"]["positives"]
    counts["countries"] = study["countries"]
    return counts


def require(master: pd.DataFrame, sample: pd.DataFrame, expected: dict) -> None:
    """Raise if any specification check fails. Every stage but check uses this."""
    failed = [check for check in specification_checks(master, sample, expected) if not check.ok]
    if failed:
        raise AssertionError("the data do not match the run specification: "
                             + "; ".join(f"{check.name} ({check.detail})" for check in failed))
