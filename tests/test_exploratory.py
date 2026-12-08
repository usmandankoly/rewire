"""The post hoc contrasts and the ungated family (not registered).

What is tested here: that the stage refuses to invent a plan, that the
registered record is read and never recomputed, that the registered decisions
survive untouched, and that the ungated Holm reproduces by hand. main() is
exercised directly.
"""
import json

import pandas as pd
import pytest

from rewire import config
from rewire.analysis import exploratory
from rewire.stages import explore
from rewire.stats import multiplicity

from test_analyse_stage import (_master_for, _sample_rows, _write_config, _write_distances,
                                _write_scores, _write_study)
from test_descriptives import _tiny_study_for_describe

ANALYSIS = config.load("analysis")


# ------------------------------------------------------------------ the plan

def test_the_recorded_plan_is_complete_and_dated():
    spec = exploratory.plan(ANALYSIS)
    assert spec["specified_on"] == "2026-11-19"
    assert isinstance(spec["specified_on"], str), \
        "an unquoted date becomes a date object and no JSON record of the plan can be written"
    assert spec["motivated_by"] == "gpt-4o-mini", "the record must say what motivated it"
    assert set(spec["contrasts"]) == {"X1", "X2", "X3"}
    assert spec["ungated_family"] == ["T1", "T2", "T3", "T4", "T5", "T6"]
    for name, contrast in spec["contrasts"].items():
        assert contrast["a"] != contrast["b"], name
        assert contrast["question"].strip(), f"{name} must say what it asks"


def test_the_plan_is_json_serialisable():
    """The stage writes the plan into its record; a date object would refuse."""
    json.dumps(exploratory.plan(ANALYSIS))


def test_x1_holds_the_cue_text_constant_and_varies_only_the_named_country():
    spec = exploratory.plan(ANALYSIS)
    assert spec["contrasts"]["X1"]["a"] == "mismatched_cue"
    assert spec["contrasts"]["X1"]["b"] == "wrong_country", \
        "both arms carry the alternative country's cues; only the named country differs"


def test_a_missing_plan_is_refused_rather_than_invented():
    with pytest.raises(ValueError, match="no exploratory block"):
        exploratory.plan({"interval_level": 0.95})
    with pytest.raises(ValueError, match="missing 'motivated_by'"):
        exploratory.plan({"exploratory": {"specified_on": "2026-11-19", "alpha_one_sided": 0.025,
                                          "contrasts": {}, "ungated_family": []}})


# -------------------------------------------------------------- the ungated family

def _registered_record(p_values: dict, tested: bool = False) -> dict:
    return {"experimental": {
        name: {"p_value": p,
               "recall": {"estimate": 0.1, "low": 0.0, "high": 0.2},
               "specificity": {"estimate": 0.01},
               "decision": {"tested": name == "T1" or tested, "holds": False, "threshold": None}}
        for name, p in p_values.items()}}


def test_the_ungated_family_reproduces_holm_by_hand():
    """GPT-4o-mini's own recorded P values: T6 alone survives."""
    p_values = {"T1": 1.0, "T2": 1.0, "T3": 0.0765923407659234, "T4": 1.0,
                "T5": 0.9991000899910009, "T6": 9.999000099990002e-05}
    result = exploratory.ungated(_registered_record(p_values), ANALYSIS)
    held = sorted(name for name, row in result.items() if row["ungated"].holds)
    assert held == ["T6"]
    by_hand = multiplicity.holm(p_values, ANALYSIS["exploratory"]["alpha_one_sided"])
    for name in p_values:
        assert result[name]["ungated"].threshold == by_hand[name].threshold
        assert result[name]["ungated"].holds == by_hand[name].holds
    assert result["T6"]["ungated"].threshold == pytest.approx(0.025 / 6)


def test_the_ungated_family_uses_the_recorded_p_values_and_recomputes_nothing():
    p_values = {f"T{i}": 0.5 for i in range(1, 7)}
    result = exploratory.ungated(_registered_record(p_values), ANALYSIS)
    assert all(row["p_value"] == 0.5 for row in result.values())


def test_the_registered_status_travels_with_the_ungated_row():
    p_values = {"T1": 1.0, "T2": 1.0, "T3": 0.5, "T4": 1.0, "T5": 1.0, "T6": 1e-06}
    result = exploratory.ungated(_registered_record(p_values), ANALYSIS)
    assert result["T6"]["ungated"].holds is True
    assert result["T6"]["registered_tested"] is False, \
        "a test that survives without the gate was still never performed under the registered plan"
    assert result["T1"]["registered_tested"] is True


def test_a_record_missing_a_test_is_refused():
    with pytest.raises(ValueError, match="holds no result"):
        exploratory.ungated(_registered_record({"T1": 0.5}), ANALYSIS)


# ------------------------------------------------------------ the stage's main()

def _study_with_an_analysis_record(tmp_path):
    sample = _tiny_study_for_describe(tmp_path)
    record = tmp_path / "results" / "analysis_mock.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    p_values = {"T1": 1.0, "T2": 1.0, "T3": 0.0766, "T4": 1.0, "T5": 0.999, "T6": 1e-04}
    record.write_text(json.dumps(_registered_record(p_values)), encoding="utf-8")
    from rewire import provenance
    provenance.record(record, "analyse",
                      [tmp_path / "artifacts" / "scores_mock.parquet"], tmp_path)
    return sample


def test_main_runs_both_families_and_says_it_is_not_registered(tmp_path, capsys):
    _study_with_an_analysis_record(tmp_path)
    explore.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert text.splitlines()[0].startswith("NOT REGISTERED"), \
        "the first line a reader sees must say what this is"
    for name in ("X1", "X2", "X3"):
        assert f"    {name} " in text
    assert "survives without the gate: T6" in text
    assert "The registered decisions are unchanged" in text
    payload = json.loads((tmp_path / "results" / "exploratory_mock.json").read_text())
    assert payload["registered"] is False
    assert payload["plan"]["specified_on"] == "2026-11-19"
    assert set(payload["contrasts"]) == {"X1", "X2", "X3"}
    assert (tmp_path / "tables" / "exploratory.csv").is_file()


def test_main_leaves_the_registered_record_byte_identical(tmp_path, capsys):
    _study_with_an_analysis_record(tmp_path)
    record = tmp_path / "results" / "analysis_mock.json"
    before = record.read_bytes()
    explore.main(["--root", str(tmp_path), "--models", "mock"])
    capsys.readouterr()
    assert record.read_bytes() == before, "the registered analysis is never rewritten"


def test_main_refuses_the_ungated_family_when_the_record_is_stale(tmp_path, capsys):
    sample = _study_with_an_analysis_record(tmp_path)
    _write_scores(tmp_path, sample, "mock", cue_and_control_agree=False)
    explore.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert "[NO UNGATED FAMILY]" in text and "different" in text
    assert "    X1 " in text, "the planned contrasts are still reported"


def test_main_reports_a_contrast_with_both_endpoints(tmp_path, capsys):
    _study_with_an_analysis_record(tmp_path)
    explore.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert "recall" in text and "specificity" in text
    rows = pd.read_csv(tmp_path / "tables" / "exploratory.csv")
    contrasts = rows[rows["family"] == "contrast"]
    assert len(contrasts) == 3
    for column in ("recall_difference", "recall_low", "recall_high",
                   "specificity_difference", "specificity_low", "specificity_high"):
        assert contrasts[column].notna().all(), f"{column} is not reported"
    assert (contrasts["registered"] == False).all()                      # noqa: E712


def test_a_contrast_whose_prompt_is_absent_does_not_cost_the_others(tmp_path, capsys):
    """One missing prompt must not take the whole model down with it."""
    strata = ["alpha:english", "beta:local"]
    _write_config(tmp_path, strata, positives=4, negatives=3)
    sample = _sample_rows(strata, 2, 3)
    _write_study(tmp_path, sample, _master_for(sample))
    _write_distances(tmp_path, strata)
    import test_analyse_stage as fixtures
    keep = fixtures.ALL_PROMPTS
    try:
        fixtures.ALL_PROMPTS = [p for p in keep if p != "neutral_filler"]
        _write_scores(tmp_path, sample, "mock")
    finally:
        fixtures.ALL_PROMPTS = keep
    import yaml
    path = tmp_path / "config" / "frame.yaml"
    frame = yaml.safe_load(path.read_text(encoding="utf-8"))
    frame["table_1b"]["rows"] = [["Alpha", "English", 100, 900, 2, 0],
                                 ["Beta", "Other", 50, 950, 2, 0]]
    path.write_text(yaml.safe_dump(frame, sort_keys=False), encoding="utf-8")

    explore.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert "X2 full_rewire - neutral_filler: NOT RUN" in text
    assert "Holm over 2: X1, X3" in text, \
        "the correction must say which contrasts it covered, because the family shrank"
    rows = pd.read_csv(tmp_path / "tables" / "exploratory.csv")
    assert sorted(rows[rows["family"] == "contrast"]["id"]) == ["X1", "X3"]
