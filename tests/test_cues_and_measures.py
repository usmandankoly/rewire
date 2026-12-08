"""The rebuild of the reviewed cue files and the country-measure checks."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from rewire import cli, config
from rewire.design import review
from rewire.stages import measures

import synthetic_frame

REPO = Path(__file__).resolve().parents[1]
SMOKE = config.load("smoke")
SEED = config.load("study")["seed"]
EXPECTED_CUES = config.load("cues")
EXPECTED_MEASURES = config.load("measures")
CORRECTIONS = review.load_corrections(REPO / "cues" / "table3_corrections.csv")
FRAME = config.load("frame")
COUNTRIES = sorted({row[0].lower() for row in FRAME["table_1b"]["rows"]})


def generated_with_ratios(ratios: dict[str, float]) -> dict[str, list[str]]:
    """Invented originals whose lengths give the wanted ratio for each correction."""
    generated = {c: [f"invented original cue {i + 1} for {c}" for i in range(10)] for c in COUNTRIES}
    for row in CORRECTIONS:
        key = f"{row['country']} {row['cue']}"
        length = round(len(row["corrected"]) / ratios.get(key, 1.0))
        generated[row["country"]][row["cue"] - 1] = ("o" * length)
    return generated


GOOD = generated_with_ratios({"france 8": 0.62, "india 8": 1.42})


def test_table_3_has_the_records_shape():
    assert len(CORRECTIONS) == 24
    assert len({row["country"] for row in CORRECTIONS}) == 15
    assert review.flag_counts(CORRECTIONS) == EXPECTED_CUES["flags"]
    assert not {"estonia", "egypt"} & {row["country"] for row in CORRECTIONS}


def test_rebuild_passes_every_check_when_the_originals_fit():
    reviewed = review.apply(GOOD, CORRECTIONS)
    results = review.checks(GOOD, reviewed, CORRECTIONS, EXPECTED_CUES)
    assert all(ok for _, ok, _ in results), [r for r in results if not r[1]]
    assert reviewed["estonia"] == GOOD["estonia"]


def test_a_wrong_cue_number_is_caught():
    shifted = [dict(row) for row in CORRECTIONS]
    for row in shifted:
        if (row["country"], row["cue"]) == ("france", 8):
            row["cue"] = 7
    reviewed = review.apply(GOOD, shifted)
    failed = [name for name, ok, _ in review.checks(GOOD, reviewed, shifted, EXPECTED_CUES) if not ok]
    assert "smallest length ratio" in failed


def test_a_correction_equal_to_its_original_is_refused():
    same = {c: list(v) for c, v in GOOD.items()}
    row = CORRECTIONS[0]
    same[row["country"]][row["cue"] - 1] = row["corrected"]
    with pytest.raises(ValueError, match="equals the original"):
        review.apply(same, CORRECTIONS)


def test_measures_reproduce_the_run_record():
    folder = REPO / "measures"
    english = sorted(r[0].lower() for r in FRAME["table_1b"]["rows"] if r[1] == "English")
    local = sorted(r[0].lower() for r in FRAME["table_1b"]["rows"] if r[1] != "English")
    results = measures.checks(pd.read_csv(folder / "cfst.csv"), pd.read_csv(folder / "language_resource.csv"),
                              pd.read_csv(folder / "local_languages.csv"), COUNTRIES, english, local,
                              EXPECTED_MEASURES)
    assert all(ok for _, ok, _ in results), [r for r in results if not r[1]]
    assert len(english) == 14 and len(local) == 13


def test_a_mistyped_value_is_caught():
    folder = REPO / "measures"
    cfst = pd.read_csv(folder / "cfst.csv")
    cfst.loc[cfst["country"] == "japan", "cfst"] = 0.2003
    english = sorted(r[0].lower() for r in FRAME["table_1b"]["rows"] if r[1] == "English")
    local = sorted(r[0].lower() for r in FRAME["table_1b"]["rows"] if r[1] != "English")
    results = measures.checks(cfst, pd.read_csv(folder / "language_resource.csv"),
                              pd.read_csv(folder / "local_languages.csv"), COUNTRIES, english, local,
                              EXPECTED_MEASURES)
    assert not all(ok for _, ok, _ in results)


def real_country_root(tmp_path: Path, generated: dict[str, list[str]]) -> Path:
    """The synthetic frame with its 17 countries renamed to the study's."""
    master, sample, study_config = synthetic_frame.build_frames(SMOKE, SEED)
    synthetic_names = sorted(sample[sample["tier"] == "primary"]["country"].unique())
    rename = dict(zip(synthetic_names, COUNTRIES))
    for table in (master, sample):
        table["country"] = table["country"].map(lambda c: rename.get(c, c))
    sample["stratum"] = sample["stratum"].map(
        lambda s: f"{rename.get(s.split(':')[0], s.split(':')[0])}:{s.split(':')[1]}")
    root = synthetic_frame.write_root(tmp_path / "REWIRE", master, sample, study_config, REPO)
    for country, cues in generated.items():
        (root / "cues" / "generated" / f"{country}.json").write_text(
            json.dumps({"region": country, "cues": cues}, ensure_ascii=False), encoding="utf-8")
    shutil.copy(REPO / "cues" / "table3_corrections.csv", root / "cues" / "table3_corrections.csv")
    shutil.copy(REPO / "config" / "cues.yaml", root / "config" / "cues.yaml")
    return root


def test_cues_stage_end_to_end(tmp_path, capsys):
    root = real_country_root(tmp_path, GOOD)
    status = cli.main(["cues", "--root", str(root)])
    printed = capsys.readouterr().out
    assert status == 0, printed
    reviewed = json.loads((root / "cues" / "reviewed" / "japan.json").read_text(encoding="utf-8"))
    assert reviewed["cues"][4] == next(r["corrected"] for r in CORRECTIONS if (r["country"], r["cue"]) == ("japan", 5))
    assert reviewed["review"]["corrected_cues"] == [1, 5, 7]
    log = pd.read_csv(root / "cues" / "cue_change_log.csv")
    assert len(log) == 24
    assert (root / "tables" / "supp_table3_cue_review.csv").is_file()
    assert cli.main(["cues", "--root", str(root)]) == 0                 # re-run keeps identical files
    assert "already there and identical 17" in capsys.readouterr().out


def test_cues_stage_writes_nothing_when_a_check_fails(tmp_path, capsys):
    root = real_country_root(tmp_path, generated_with_ratios({}))      # ratios all 1.0
    status = cli.main(["cues", "--root", str(root)])
    printed = capsys.readouterr().out
    assert status == 1 and "nothing written" in printed
    assert not (root / "cues" / "reviewed").exists() or not any((root / "cues" / "reviewed").iterdir())
