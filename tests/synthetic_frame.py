"""A synthetic master file and sample for testing the check and frame stages.

Builds a REWIRE-shaped folder in a temporary directory: config/, a master
parquet, a sample CSV, the draw's finalise record and an empty cue folder.
Every value is invented; the sizes come from config/smoke.yaml through the
caller, and the frame stage's frozen figures are derived from the same
construction so the stage must reproduce them.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

import synthetic

NONE_POSITIVES_PER_STRATUM = 2      # per stratum, this many positives have asr_status none
NONE_NEGATIVES_PER_STRATUM = 5
SECONDARY_POSITIVES = 3
SECONDARY_NEGATIVES = 5
EXTRA_MASTER_RECORDS = 7            # unsampled records; one video of them retrieved twice
FRAME_EXTRA_POSITIVES = 3           # frame size beyond the sampled count, per stratum
FRAME_EXTRA_NEGATIVES = 10


def build_frames(settings: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The synthetic master and sample, and the matching expected counts."""
    study = synthetic.make_study(settings, seed)
    strata = sorted(stratum.lower() for stratum in study.strata)
    rows = []
    for video in study.videos:
        label = video["label"]
        stratum = video["stratum"].lower()
        stratum_rows = [v for v in study.videos if v["stratum"] == video["stratum"] and v["label"] == label]
        position = stratum_rows.index(video)
        none_cut = NONE_POSITIVES_PER_STRATUM if label else NONE_NEGATIVES_PER_STRATUM
        extra = FRAME_EXTRA_POSITIVES if label else FRAME_EXTRA_NEGATIVES + strata.index(stratum)
        rows.append({
            "video_id": video["video_id"], "country": video["country"].lower(), "stratum": stratum,
            "tier": "primary", "bucket": stratum.split(":")[1], "decision": "INCLUDE" if label else "EXCLUDE",
            "decision_source": "screened", "in_target": True, "rank": position + 1,
            "N_h": len(stratum_rows) + extra, "asr_status": "none" if position < none_cut else "ok",
            "lid_lang": "xx", "duration_s": 60 + position, "url": f"https://example.invalid/{video['video_id']}",
            "channel_id": video["channel"],
        })
    for index in range(SECONDARY_POSITIVES + SECONDARY_NEGATIVES):
        positive = index < SECONDARY_POSITIVES
        rows.append({
            "video_id": f"sec{index:04d}", "country": "countrysec", "stratum": "countrysec:english",
            "tier": "secondary", "bucket": "english", "decision": "INCLUDE" if positive else "EXCLUDE",
            "decision_source": "screened", "in_target": True, "rank": index + 1,
            "N_h": SECONDARY_POSITIVES if positive else SECONDARY_NEGATIVES, "asr_status": "not_run",
            "lid_lang": "xx", "duration_s": 60, "url": f"https://example.invalid/sec{index:04d}",
            "channel_id": f"chan_secondary_{index % 2}",
        })
    sample = pd.DataFrame(rows)

    master = sample[["video_id", "country", "channel_id", "decision"]].copy()
    master["dup_across_countries"] = False
    extras = pd.DataFrame({
        "video_id": [f"extra{i:04d}" for i in range(EXTRA_MASTER_RECORDS)] + ["extra0000"],
        "country": [synthetic.country_name(i % settings["n_countries"]).lower()
                    for i in range(EXTRA_MASTER_RECORDS)] + [synthetic.country_name(1).lower()],
        "channel_id": ["chan_extra"] * (EXTRA_MASTER_RECORDS + 1),
        "decision": ["EXCLUDE"] * (EXTRA_MASTER_RECORDS + 1),
        "dup_across_countries": [True] + [False] * (EXTRA_MASTER_RECORDS - 1) + [True],
    })
    master = pd.concat([master, extras], ignore_index=True)
    master["title"] = "Synthetic title " + master["video_id"]
    master["description"] = "Synthetic description of " + master["video_id"] + "."
    master["tags"] = '["synthetic", "syntag"]'

    n_strata = len(study.strata)
    expected_counts = {
        "primary_videos": n_strata * (settings["positives_per_stratum"] + settings["negatives_per_stratum"]),
        "primary_positives": n_strata * settings["positives_per_stratum"],
        "primary_negatives": n_strata * settings["negatives_per_stratum"],
        "strata": n_strata,
        "negatives_per_stratum": settings["negatives_per_stratum"],
        "secondary_positives": SECONDARY_POSITIVES,
        "secondary_negatives": SECONDARY_NEGATIVES,
        "negatives_with_transcript": n_strata * (settings["negatives_per_stratum"] - NONE_NEGATIVES_PER_STRATUM),
        "negatives_without_transcript": n_strata * NONE_NEGATIVES_PER_STRATUM,
        "positives_with_transcript": n_strata * (settings["positives_per_stratum"] - NONE_POSITIVES_PER_STRATUM),
        "positives_without_transcript": n_strata * NONE_POSITIVES_PER_STRATUM,
    }
    study_config = {
        "expected_counts": expected_counts,
        "master_shape": {"records": len(master), "columns": master.shape[1]},
        "countries": settings["n_countries"],
        "minimum_per_stratum": {"positives": 1, "negatives": 1},
    }
    return master, sample, study_config


def build_finalise(sample: pd.DataFrame) -> pd.DataFrame:
    """The draw's finalise record: one row per stratum and arm."""
    rows = []
    strata = sorted(set(sample["stratum"]))
    for stratum in strata:
        videos = sample[sample["stratum"] == stratum]
        tier = videos["tier"].iloc[0]
        for arm, decision in (("positive", "INCLUDE"), ("negative", "EXCLUDE")):
            selected = int((videos["decision"] == decision).sum())
            rows.append({"arm": arm, "stratum": stratum, "tier": tier, "target": selected,
                         "selected": selected,
                         "replaced_unavailable": strata.index(stratum) % 4 if arm == "negative" and tier == "primary" else 0,
                         "shortfall": 0, "phase2_asr": 0, "phase2_unrun_before_cut": 0})
    return pd.DataFrame(rows)


def build_frozen(master: pd.DataFrame, sample: pd.DataFrame, finalise: pd.DataFrame) -> tuple[dict, dict]:
    """config/frame.yaml and the power section of config/analysis.yaml for the
    synthetic folder, derived from the same construction the builder used."""
    from rewire.data import frame_tables

    flow = frame_tables.flow_counts(master, sample)
    primary = sample[sample["tier"] == "primary"]
    frozen_rows = []
    for stratum in sorted(set(primary["stratum"])):
        country, bucket = stratum.split(":")
        language = "English" if bucket == "english" else "Locallang" + country[-2:]
        videos = primary[primary["stratum"] == stratum]
        frozen_rows.append([country.capitalize(), language,
                            int(videos[videos["decision"] == "INCLUDE"]["N_h"].iloc[0]),
                            int(videos[videos["decision"] == "EXCLUDE"]["N_h"].iloc[0]),
                            int((videos["decision"] == "INCLUDE").sum()),
                            int(frame_tables.negatives_replaced(finalise)[stratum])])
    structure = frame_tables.channel_structure(sample, master)
    outside = flow["frame"]["positives"] - flow["in_strata"]["positives"]
    frame_config = {
        "table_1a": {"corpus_videos": flow["corpus_videos"], "frame": flow["frame"],
                     "in_strata": flow["in_strata"], "sample": flow["sample"],
                     "secondary": flow["secondary"]},
        "positives_outside_strata": {"code_mixed_or_other_language": outside,
                                     "below_threshold_cells": 0, "secondary_cell": 0},
        "channels": {
            "negatives": {"channels": structure["negatives"]["channels"],
                          "share_repeated_pct": structure["negatives"]["share_repeated_pct"]},
            "positives": {"channels": structure["positives"]["channels"],
                          "share_repeated_pct": structure["positives"]["share_repeated_pct"]},
            "largest_single_channel": {**structure["negatives"]["largest_single_channel"],
                                       "class": "negatives"},
            "term_negatives": structure["negatives"]["channel_term"],
            "term_positives": structure["positives"]["channel_term"],
        },
        "channels_as_drawn": None,        # filled below: the synthetic draw has no replacements
        "table_1b": {"rows": frozen_rows,
                     "total": [sum(r[2] for r in frozen_rows), sum(r[3] for r in frozen_rows),
                               sum(r[4] for r in frozen_rows), sum(r[5] for r in frozen_rows)]},
    }
    frame_config["channels_as_drawn"] = frame_config["channels"]
    analysis_config = {"power": {"channel_term_negatives": structure["negatives"]["channel_term"],
                                 "channel_term_positives": structure["positives"]["channel_term"]}}
    return frame_config, analysis_config


def write_transcripts(folder: Path, sample: pd.DataFrame) -> None:
    """Transcript files and manifests matching the sample's asr_status pattern.

    Among a stratum's `none` videos (the first positions of each class), the
    first is recorded as no speech in the manifest, the second has no file and
    no row (unrecorded, positives) or an empty file with a reason (negatives),
    and later ones carry a manifest reason. `ok` videos get a file with text;
    the third positive of each stratum gets a short text (quality: empty).
    """
    primary = sample[sample["tier"] == "primary"]
    for decision, class_name in (("INCLUDE", "positives"), ("EXCLUDE", "negatives")):
        manifests: dict = {}
        for (stratum, country), videos in primary[primary["decision"] == decision].groupby(["stratum", "country"]):
            class_dir = folder / "data" / "raw" / "transcripts" / class_name / country.upper()
            class_dir.mkdir(parents=True, exist_ok=True)
            manifest_rows = manifests.setdefault(class_dir, [])
            for position, video in enumerate(videos.to_dict("records")):
                video_id = video["video_id"]
                if video["asr_status"] == "ok":
                    words = 7 if (class_name == "positives" and position == 2) else 60
                    text = " ".join(f"synthword{position}n{i}" for i in range(words))
                    (class_dir / f"{video_id}.json").write_text(json.dumps(
                        {"video_id": video_id, "text": text, "language_code": "en",
                         "source": "synthetic"}), encoding="utf-8")
                    manifest_rows.append({"video_id": video_id, "status": "ok"})
                elif position == 0 and class_name == "positives":
                    # recorded as no speech only in the sample; file and manifest say ok
                    (class_dir / f"{video_id}.json").write_text(json.dumps(
                        {"video_id": video_id, "text": "music transcribed to invented words",
                         "language_code": "en", "source": "synthetic"}), encoding="utf-8")
                    manifest_rows.append({"video_id": video_id, "status": "pending"})
                    manifest_rows.append({"video_id": video_id, "status": "ok"})
                elif position == 0:
                    manifest_rows.append({"video_id": video_id, "status": "pending"})
                    manifest_rows.append({"video_id": video_id, "status": "no_speech"})
                elif class_name == "positives":
                    manifest_rows.append({"video_id": video_id, "status": "none"})   # no recorded reason
                elif position in (1, 2):
                    (class_dir / f"{video_id}.json").write_text(json.dumps(
                        {"video_id": video_id, "text": "", "language_code": "en",
                         "reason": "transcription returned no text"}), encoding="utf-8")
                else:
                    manifest_rows.append({"video_id": video_id, "status": "failed", "reason": "age_restricted"})
        for class_dir, manifest_rows in manifests.items():
            pd.DataFrame(manifest_rows).to_csv(class_dir / "_asr_manifest.csv", index=False)


def transcript_expectations(settings: dict) -> dict:
    """The frozen transcript counts implied by write_transcripts."""
    n_strata = settings["n_countries"] + settings["n_double"]
    return {
        "negatives_without": n_strata * NONE_NEGATIVES_PER_STRATUM,
        "positives_without": n_strata * NONE_POSITIVES_PER_STRATUM,
        "positives_no_speech": n_strata,
        "positives_unrecorded": n_strata * (NONE_POSITIVES_PER_STRATUM - 1),
    }


def write_root(folder: Path, master: pd.DataFrame, sample: pd.DataFrame, study_config: dict,
               repo_root: Path, with_frame: bool = False) -> Path:
    """Lay the frames out as a REWIRE-shaped folder and return its root."""
    (folder / "config").mkdir(parents=True)
    shutil.copy(repo_root / "config" / "paths.yaml", folder / "config" / "paths.yaml")
    with open(repo_root / "config" / "study.yaml", encoding="utf-8") as handle:
        real_study = yaml.safe_load(handle)
    for key in ("transcript_quality", "length_classes", "transcript_token_cut",
                "transcript_token_limit_encoding", "seed"):
        study_config.setdefault(key, real_study[key])
    with open(folder / "config" / "study.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(study_config, handle)
    (folder / "data" / "raw" / "master").mkdir(parents=True)
    master.to_parquet(folder / "data" / "raw" / "master" / "master.parquet")
    (folder / "sample").mkdir()
    sample.to_csv(folder / "sample" / "final_sample.csv", index=False)
    (folder / "cues" / "generated").mkdir(parents=True)
    (folder / "cues" / "generated" / "_catalog.json").write_text("{}\n", encoding="utf-8")
    if with_frame:
        for country in sorted(sample[sample["tier"] == "primary"]["country"].unique()):
            (folder / "cues" / "generated" / f"{country}.json").write_text(json.dumps(
                {"region": country, "variant": "", "version": 1, "source": "llm", "updated_utc": "",
                 "cues": [f"Synthetic cue {i + 1} for {country}." for i in range(10)]}), encoding="utf-8")
        finalise = build_finalise(sample)
        finalise.to_csv(folder / "sample" / "finalise_by_stratum.csv", index=False)
        primary = sample[sample["tier"] == "primary"]
        primary[primary["decision"] == "INCLUDE"].to_csv(folder / "sample" / "ranked_positives.csv", index=False)
        primary[primary["decision"] == "EXCLUDE"].to_csv(folder / "sample" / "ranked_negatives.csv", index=False)
        frame_config, analysis_config = build_frozen(master, sample, finalise)
        analysis_config = {**yaml.safe_load((repo_root / "config" / "analysis.yaml").read_text()),
                           "power": {**yaml.safe_load((repo_root / "config" / "analysis.yaml").read_text())["power"],
                                     **analysis_config["power"]}}
        frame_config["transcripts"] = transcript_expectations(
            {"n_countries": sample[sample["tier"] == "primary"]["country"].nunique(),
             "n_double": sample[sample["tier"] == "primary"]["stratum"].nunique()
             - sample[sample["tier"] == "primary"]["country"].nunique()})
        write_transcripts(folder, sample)
        with open(folder / "config" / "frame.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(frame_config, handle)
        with open(folder / "config" / "analysis.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(analysis_config, handle)
    return folder
