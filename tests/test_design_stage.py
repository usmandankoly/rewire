"""The assignment draw, the cue loader and the design stage (B02-B03, B06, A15)."""
from pathlib import Path

import pandas as pd
import pytest
from rewire import cli, config
from rewire.design import assignments, cues

import synthetic_frame

SMOKE = config.load("smoke")
SEED = config.load("study")["seed"]
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def frames():
    master, sample, study_config = synthetic_frame.build_frames(SMOKE, SEED)
    countries = sorted(sample[sample["tier"] == "primary"]["country"].unique())
    return master, sample, study_config, countries


def test_draw_is_repeatable_and_balanced(frames):
    _, sample, _, countries = frames
    table = assignments.draw(sample, countries, SEED)
    assert table.equals(assignments.draw(sample, countries, SEED))
    assert len(table) == len(sample) and not table["video_id"].duplicated().any()
    own = sample.set_index("video_id")["country"]
    joined = table.set_index("video_id")
    assert (joined["alt_country"] != own.loc[joined.index]).all()
    for (stratum, label), group in table.groupby(["stratum", "label"]):
        counts = group["wording"].value_counts()
        assert abs(int(counts.get("A", 0)) - int(counts.get("B", 0))) <= 1, (stratum, label)
        alt_counts = group["alt_country"].value_counts()
        assert int(alt_counts.max()) - int(alt_counts.min()) <= 1, (stratum, label)


def test_draw_changes_with_the_seed_and_covers_the_secondary_cell(frames):
    _, sample, _, countries = frames
    table = assignments.draw(sample, countries, SEED)
    other = assignments.draw(sample, countries, SEED + 1)
    assert not table.equals(other)
    secondary_ids = set(sample[sample["tier"] == "secondary"]["video_id"])
    assert secondary_ids <= set(table["video_id"])


def test_verify_catches_a_violation(frames):
    _, sample, _, countries = frames
    table = assignments.draw(sample, countries, SEED)
    broken = table.copy()
    video = broken.index[0]
    broken.loc[video, "alt_country"] = sample.set_index("video_id")["country"][broken.loc[video, "video_id"]]
    with pytest.raises(ValueError, match="own country"):
        assignments.verify(broken, sample, countries)


def test_cue_loader_checks_shape(tmp_path, frames):
    import json
    (tmp_path / "a.json").write_text(json.dumps({"cues": [f"cue {i}" for i in range(10)]}))
    loaded = cues.load_folder(tmp_path, ["A"])
    assert loaded["a"] == [f"cue {i}" for i in range(10)]
    (tmp_path / "b.json").write_text(json.dumps({"cues": ["only one"]}))
    with pytest.raises(ValueError, match="expected 10"):
        cues.load_folder(tmp_path, ["A", "B"])
    generated = {"x": ["a", "b"], "y": ["c", "d"]}
    reviewed = {"x": ["a", "B2"], "y": ["c", "d"]}
    result = cues.compare(generated, reviewed)
    assert result == {"cues_differing": 1, "countries_changed": 1, "by_country": {"x": 1}}


def test_design_stage_end_to_end(tmp_path, frames, capsys):
    master, sample, study_config, countries = frames
    root = synthetic_frame.write_root(tmp_path / "REWIRE", master, sample, study_config,
                                      REPO, with_frame=True)
    status = cli.main(["design", "--root", str(root)])
    printed = capsys.readouterr().out
    assert status == 0, printed
    assert "PASSED" in printed and "redraw identical: yes" in printed
    table = pd.read_csv(root / "artifacts" / "assignments.csv")
    assert len(table) == len(sample)
    assert (root / "tables" / "supp_table5_assignments.csv").is_file()
    assert (root / "tables" / "power.csv").is_file()
    assert (root / "results" / "design_report.json").is_file()

    # a second run keeps the identical assignment
    status = cli.main(["design", "--root", str(root)])
    assert status == 0 and "already exists and is identical" in capsys.readouterr().out

    # a tampered assignments file is never overwritten
    table.loc[0, "wording"] = "B" if table.loc[0, "wording"] == "A" else "A"
    table.to_csv(root / "artifacts" / "assignments.csv", index=False)
    status = cli.main(["design", "--root", str(root)])
    printed = capsys.readouterr().out
    assert status == 1 and "nothing overwritten" in printed
