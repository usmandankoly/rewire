"""The frame stage and its tables (A01-A04), on synthetic frames."""
from pathlib import Path

import pandas as pd
import pytest
import yaml
from rewire import cli, config
from rewire.data import frame_tables

import synthetic_frame

SMOKE = config.load("smoke")
SEED = config.load("study")["seed"]
REPO = Path(__file__).resolve().parents[1]


def test_channel_structure_by_hand():
    # Negatives: channel a has 3 videos, channel b has 1. Term = (9+1)/4 - 1 = 1.5;
    # 3 of 4 videos (75%) sit in a channel sampled more than once.
    sample = pd.DataFrame({
        "video_id": list("vwxyz"), "country": ["c"] * 5,
        "stratum": ["c:local"] * 4 + ["c:english"],
        "tier": ["primary"] * 5,
        "decision": ["EXCLUDE"] * 4 + ["INCLUDE"],
    })
    master = pd.DataFrame({"video_id": list("vwxyz"), "country": ["c"] * 5,
                           "channel_id": ["a", "a", "a", "b", "p"]})
    structure = frame_tables.channel_structure(sample, master)
    negatives = structure["negatives"]
    assert negatives["channels"] == 2 and negatives["channel_term"] == 1.5
    assert negatives["share_repeated_pct"] == 75.0 and negatives["videos_in_repeated_channels"] == 3
    assert negatives["largest_single_channel"] == {"stratum": "c:local", "videos": 3}
    assert negatives["top_cells"][0] == {"stratum": "c:local", "videos": 3}
    assert structure["positives"] == {"videos": 1, "channels": 1, "videos_in_repeated_channels": 0,
                                      "share_repeated_pct": 0.0, "channel_term": 0.0,
                                      "largest_single_channel": {"stratum": "c:english", "videos": 1},
                                      "top_cells": [{"stratum": "c:english", "videos": 1}]}


def test_stratum_key():
    assert frame_tables.stratum_key("Australia", "English") == "australia:english"
    assert frame_tables.stratum_key("Canada", "French") == "canada:local"


def test_flow_counts_follow_the_construction():
    master, sample, _ = synthetic_frame.build_frames(SMOKE, SEED)
    flow = frame_tables.flow_counts(master, sample)
    assert flow["corpus_videos"] == len(sample) + synthetic_frame.EXTRA_MASTER_RECORDS
    assert flow["frame"]["videos"] == len(sample) + synthetic_frame.EXTRA_MASTER_RECORDS - 1
    assert flow["sample"]["positives"] == 27 * SMOKE["positives_per_stratum"]
    assert flow["in_strata"]["positives"] == 27 * (SMOKE["positives_per_stratum"]
                                                   + synthetic_frame.FRAME_EXTRA_POSITIVES)
    assert flow["secondary"] == {"videos": 8, "positives": 3, "negatives": 5}


def test_negatives_replaced_reads_the_finalise_record():
    _, sample, _ = synthetic_frame.build_frames(SMOKE, SEED)
    finalise = synthetic_frame.build_finalise(sample)
    replaced = frame_tables.negatives_replaced(finalise)
    strata = sorted(set(sample[sample["tier"] == "primary"]["stratum"]))
    assert len(replaced) == 27
    assert all(replaced[stratum] == strata.index(stratum) % 4 for stratum in strata)
    shouting = finalise.assign(arm=finalise["arm"].str.upper())
    assert frame_tables.negatives_replaced(shouting).equals(replaced)


def test_frame_stage_passes_and_writes_its_tables(tmp_path, capsys):
    master, sample, study_config = synthetic_frame.build_frames(SMOKE, SEED)
    root = synthetic_frame.write_root(tmp_path / "REWIRE", master, sample, study_config,
                                      REPO, with_frame=True)
    status = cli.main(["frame", "--root", str(root)])
    printed = capsys.readouterr().out
    assert status == 0 and "RESULT: PASSED" in printed and "DIFFERS" not in printed
    for name in ("table1a_flow.csv", "table1b_strata.csv", "table1_channels.csv",
                 "supp_table8_frame_by_country.csv"):
        assert (root / "tables" / name).is_file()
        assert (root / "tables" / (name + ".provenance.json")).is_file()
    strata = pd.read_csv(root / "tables" / "table1b_strata.csv")
    assert len(strata) == 27 and (strata["ranks_used"] >= SMOKE["negatives_per_stratum"]).all()
    channels = pd.read_csv(root / "tables" / "table1_channels.csv")
    assert len(channels) == 27 and (channels["channels_shared_with_other_strata"] > 0).any()


def test_frame_stage_fails_on_a_changed_frozen_figure(tmp_path, capsys):
    master, sample, study_config = synthetic_frame.build_frames(SMOKE, SEED)
    root = synthetic_frame.write_root(tmp_path / "REWIRE", master, sample, study_config,
                                      REPO, with_frame=True)
    frozen = yaml.safe_load((root / "config" / "frame.yaml").read_text())
    frozen["table_1b"]["rows"][0][4] += 1
    (root / "config" / "frame.yaml").write_text(yaml.safe_dump(frozen))
    status = cli.main(["frame", "--root", str(root)])
    printed = capsys.readouterr().out
    assert status == 1 and "RESULT: FAILED" in printed and "DIFFERS" in printed


def test_n_h_must_be_constant_within_a_class():
    _, sample, _ = synthetic_frame.build_frames(SMOKE, SEED)
    broken = sample.copy()
    first_primary = broken[broken["tier"] == "primary"].index[0]
    broken.loc[first_primary, "N_h"] += 1
    with pytest.raises(ValueError, match="N_h"):
        frame_tables.n_h_by_stratum(broken[broken["tier"] == "primary"])
