"""The check stage and the loader's specification checks, on synthetic frames."""
import json
from pathlib import Path

import pytest
from rewire import cli, config
from rewire.data import load

import synthetic_frame

SMOKE = config.load("smoke")
SEED = config.load("study")["seed"]
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def frames():
    return synthetic_frame.build_frames(SMOKE, SEED)


def expected_of(study_config):
    return load.expected_from_config(study_config)


def test_a_conforming_folder_passes(frames, tmp_path, capsys):
    master, sample, study_config = frames
    root = synthetic_frame.write_root(tmp_path / "REWIRE", master, sample, study_config, REPO)
    status = cli.main(["check", "--root", str(root)])
    printed = capsys.readouterr().out
    assert status == 0 and "RESULT: PASSED" in printed
    assert "[FAIL]" not in printed
    report = json.loads((root / "results" / "check_report.json").read_text())
    assert report["failures"] == []
    record = json.loads((root / "results" / "check_report.json.provenance.json").read_text())
    assert record["stage"] == "check" and len(record["inputs"]) == 2
    assert record["inputs"][0]["sha256"] and record["output_sha256"]


def test_every_break_is_caught(frames):
    master, sample, study_config = frames
    expected = expected_of(study_config)

    broken = sample.copy()                                    # a decision flipped
    broken.loc[broken.index[0], "decision"] = "EXCLUDE"
    names = [c.name for c in load.specification_checks(master, broken, expected) if not c.ok]
    assert any("primary positives" in n for n in names)
    assert any("equals the master" in n for n in names)

    broken = sample.drop(index=sample[sample["decision"] == "EXCLUDE"].index[:1])   # a negative dropped
    names = [c.name for c in load.specification_checks(master, broken, expected) if not c.ok]
    assert any("negatives in each primary stratum" in n for n in names)

    broken = sample.copy()                                    # a duplicated video
    broken.loc[broken.index[1], "video_id"] = broken.loc[broken.index[0], "video_id"]
    names = [c.name for c in load.specification_checks(master, broken, expected) if not c.ok]
    assert any("unique in the sample" in n for n in names)

    broken_master = master.copy()                             # a channel lost
    sampled = broken_master["video_id"].isin(set(sample["video_id"]))
    broken_master.loc[broken_master[sampled].index[0], "channel_id"] = None
    names = [c.name for c in load.specification_checks(broken_master, sample, expected) if not c.ok]
    assert any("channel_id never missing" in n for n in names)

    broken = sample.copy()                                    # a transcript status flipped
    flip = broken[(broken["tier"] == "primary") & (broken["asr_status"] == "ok")].index[0]
    broken.loc[flip, "asr_status"] = "none"
    names = [c.name for c in load.specification_checks(master, broken, expected) if not c.ok]
    assert any("asr_status" in n for n in names)

    broken_master = master.drop(index=master.index[:1])       # a sampled video gone from the master
    names = [c.name for c in load.specification_checks(broken_master, sample, expected) if not c.ok]
    assert any("is in the master file" in n for n in names) or any("master records" in n for n in names)


def test_require_raises_on_a_failure(frames):
    master, sample, study_config = frames
    expected = expected_of(study_config)
    load.require(master, sample, expected)                    # conforming: no error
    with pytest.raises(AssertionError, match="run specification"):
        load.require(master, sample.iloc[:-1], expected)


def test_cli_dispatch(capsys):
    assert cli.main([]) == 2
    assert "check" in capsys.readouterr().out
    assert cli.main(["nosuchstage"]) == 2
    assert "nosuchstage" in capsys.readouterr().out


def test_missing_column_is_reported_not_crashed(frames):
    master, sample, study_config = frames
    checks = load.specification_checks(master, sample.drop(columns=["asr_status"]),
                                       expected_of(study_config))
    named = {c.name: c for c in checks}
    assert not named["sample holds the needed columns"].ok
