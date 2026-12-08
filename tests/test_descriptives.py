"""Levels, reference rows, d', c and the trade-off (matrix row D01, Measures).

What is tested here is the arithmetic that the printed descriptives rest on,
and the two refusals that keep them honest: a frame prevalence that the
registered frame does not carry, and a trade-off computed from an analysis
record that does not match the scores on disk.

main() is exercised directly. Every defect this project has shipped sat in a
main() that no test called.
"""
import json

import numpy as np
import pandas as pd
import pytest

from rewire import config, provenance
from rewire.analysis import descriptives
from rewire.stages import describe
from rewire.stats import tests as stats_tests

from test_analyse_stage import (_master_for, _sample_rows, _tiny_frame_config, _write_config,
                               _write_distances, _write_scores, _write_study, ALL_PROMPTS)

REPO = config.REPO_ROOT
FRAME = config.load("frame")
ANALYSIS = config.load("analysis")


# ------------------------------------------------------------ the frame prevalence

def test_frame_prevalence_comes_from_the_registered_frame():
    strata = [f"{row[0].lower()}:" + ("english" if row[1] == "English" else "local")
              for row in FRAME["table_1b"]["rows"]]
    prevalence = descriptives.frame_prevalence(FRAME, strata)
    assert len(prevalence) == 27
    assert ((prevalence > 0) & (prevalence < 1)).all()
    row = FRAME["table_1b"]["rows"][0]
    expected = row[2] / (row[2] + row[3])
    assert prevalence[0] == pytest.approx(expected), \
        "the prevalence is frame positives over frame videos, not the sample's"


def test_a_stratum_the_frame_does_not_carry_stops_the_rate():
    with pytest.raises(ValueError, match="no frame counts"):
        descriptives.frame_prevalence(FRAME, ["atlantis:local"])


def test_the_rate_is_weighted_to_the_frame_not_the_sample():
    """A sample half positive, a frame 10% positive: the rate follows the frame."""
    hit = np.array([1.0, 1.0])
    false_alarm = np.array([0.0, 0.0])
    prevalence = np.array([0.1, 0.1])
    assert descriptives._call_rate(hit, false_alarm, prevalence) == pytest.approx(0.1)
    assert descriptives._call_rate(np.array([1.0, 1.0]), np.array([1.0, 1.0]),
                                   prevalence) == pytest.approx(1.0)
    assert descriptives._call_rate(np.array([np.nan, 1.0]), np.array([0.0, 0.0]),
                                   prevalence) == pytest.approx(0.1), \
        "a stratum with no value is left out, not counted as zero"


# --------------------------------------------------------------------- d' and c

def test_discrimination_follows_supplementary_methods_9():
    from scipy.stats import norm
    row = descriptives._discrimination(0.8, 0.9, 100, 100, 0.5)
    z_hit, z_false = norm.ppf(0.8), norm.ppf(0.1)
    assert row["d_prime"] == pytest.approx(z_hit - z_false)
    assert row["criterion"] == pytest.approx(-(z_hit + z_false) / 2)


def test_a_perfect_rate_is_moved_by_half_an_observation_not_left_infinite():
    row = descriptives._discrimination(1.0, 1.0, 50, 50, 0.5)
    assert np.isfinite(row["d_prime"]) and np.isfinite(row["criterion"])


def test_discrimination_is_none_when_a_level_could_not_be_formed():
    row = descriptives._discrimination(float("nan"), 0.9, 10, 10, 0.5)
    assert np.isnan(row["d_prime"]) and np.isnan(row["criterion"])


# ------------------------------------------------------------------- the levels

def test_a_level_is_not_a_difference():
    """tests.level averages one array; it never subtracts a second one."""
    values = np.array([1.0, 1.0, 0.0, 0.0])
    stratum = np.array([0, 0, 1, 1])
    channel = np.array([0, 1, 2, 3])
    weights = np.ones((2, 8), dtype=float)
    result = stats_tests.level(values, stratum, channel, weights, 2,
                               interval_level=0.95, chunk=4)
    assert result.estimate == pytest.approx(0.5)
    assert result.n_videos == 4 and result.n_strata == 2
    assert not hasattr(result, "p_value"), "a level has no null hypothesis and no P value"


def test_a_specificity_is_the_level_of_one_minus_the_score():
    score = np.array([0.0, 0.0, 1.0, 0.0])
    stratum = np.array([0, 0, 1, 1])
    channel = np.array([0, 1, 2, 3])
    weights = np.ones((2, 8), dtype=float)
    specificity = stats_tests.level(1.0 - score, stratum, channel, weights, 2,
                                    interval_level=0.95, chunk=4)
    assert specificity.estimate == pytest.approx(0.75)


def test_stratum_rates_keep_an_empty_stratum_missing():
    rates = stats_tests.stratum_rates(np.array([1.0, 0.0]), np.array([0, 0]), 3)
    assert rates[0] == pytest.approx(0.5)
    assert np.isnan(rates[1]) and np.isnan(rates[2])


# ----------------------------------------------------------------- the trade-off

def _record(recall_difference: float, specificity_difference: float, tested: bool = True) -> dict:
    return {"experimental": {"T1": {
        "recall": {"estimate": recall_difference},
        "specificity": {"estimate": specificity_difference},
        "decision": {"tested": tested, "holds": False}}}}


def test_the_trade_off_reproduces_the_worked_example_in_the_methods():
    """Methods, Measures: at 5% prevalence, a 1-point specificity loss adds 9.5
    false positives and a 5-point recall gain adds 2.5 true positives."""
    settings = {"tradeoff_per": 1000, "tradeoff_prevalences": [0.05]}
    row = descriptives.trade_off(_record(0.05, -0.01), settings)[0]
    assert row["true_positives_gained"] == pytest.approx(2.5)
    assert row["false_positives_added"] == pytest.approx(9.5)


def test_a_specificity_gain_prints_as_false_positives_avoided():
    settings = {"tradeoff_per": 1000, "tradeoff_prevalences": [0.05]}
    row = descriptives.trade_off(_record(-0.15, +0.01), settings)[0]
    assert row["false_positives_added"] == pytest.approx(-9.5), \
        "the sign is kept; a gain is not clamped to zero"
    assert row["true_positives_gained"] == pytest.approx(-7.5)


def test_an_untested_test_keeps_its_status_in_the_trade_off():
    settings = {"tradeoff_per": 1000, "tradeoff_prevalences": [0.01, 0.05]}
    rows = descriptives.trade_off(_record(0.05, -0.01, tested=False), settings)
    assert len(rows) == 2 and all(row["tested"] is False for row in rows)


# ------------------------------------------------------------ the stage's main()

def _tiny_study_for_describe(tmp_path):
    strata = ["alpha:english", "beta:local"]
    _write_config(tmp_path, strata, positives=4, negatives=3)
    sample = _sample_rows(strata, 2, 3)
    _write_study(tmp_path, sample, _master_for(sample))
    _write_scores(tmp_path, sample, "mock")
    _write_distances(tmp_path, strata)
    # the tiny frame config carries no frame counts, so give it some
    import yaml
    path = tmp_path / "config" / "frame.yaml"
    frame = yaml.safe_load(path.read_text(encoding="utf-8"))
    frame["table_1b"]["rows"] = [["Alpha", "English", 100, 900, 2, 0],
                                 ["Beta", "Other", 50, 950, 2, 0]]
    path.write_text(yaml.safe_dump(frame, sort_keys=False), encoding="utf-8")
    return sample


def test_main_reports_every_prompt_and_the_three_reference_rows(tmp_path, capsys):
    _tiny_study_for_describe(tmp_path)
    code = describe.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    for prompt in ALL_PROMPTS:
        assert f"    {prompt:<20}" in text, f"{prompt} has no level reported"
    for name in ("always_positive", "always_negative", "random_half"):
        assert f"[{name}]" in text
    assert "d'" in text and "call rate" in text
    assert code == 1 and "the freeze does not hold" in text, "this root has no freeze"
    assert (tmp_path / "tables" / "levels.csv").is_file()
    rows = pd.read_csv(tmp_path / "tables" / "levels.csv")
    assert len(rows) == len(ALL_PROMPTS) + 3


def test_the_reference_rows_are_what_they_claim_to_be(tmp_path, capsys):
    _tiny_study_for_describe(tmp_path)
    describe.main(["--root", str(tmp_path), "--models", "mock"])
    capsys.readouterr()
    payload = json.loads((tmp_path / "results" / "descriptives_mock.json").read_text())
    assert payload["references"]["always_positive"]["recall"] == pytest.approx(1.0)
    assert payload["references"]["always_positive"]["specificity"] == pytest.approx(0.0)
    assert payload["references"]["always_negative"]["recall"] == pytest.approx(0.0)
    assert payload["references"]["always_negative"]["specificity"] == pytest.approx(1.0)
    assert payload["rates_weighted"] == "equal_stratum", \
        "the record states which weighting formed the rates behind d'"


def test_the_random_reference_row_is_the_same_on_every_run(tmp_path, capsys):
    _tiny_study_for_describe(tmp_path)
    describe.main(["--root", str(tmp_path), "--models", "mock"])
    capsys.readouterr()
    first = json.loads((tmp_path / "results" / "descriptives_mock.json").read_text())
    describe.main(["--root", str(tmp_path), "--models", "mock"])
    capsys.readouterr()
    second = json.loads((tmp_path / "results" / "descriptives_mock.json").read_text())
    assert first["references"]["random_half"] == second["references"]["random_half"]


def test_no_trade_off_without_an_analysis_record(tmp_path, capsys):
    _tiny_study_for_describe(tmp_path)
    describe.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert "[NO TRADE-OFF]" in text and "run the analyse stage" in text
    assert not (tmp_path / "tables" / "tradeoff.csv").is_file()


def test_a_trade_off_is_refused_when_the_record_is_older_than_the_scores(tmp_path, capsys):
    sample = _tiny_study_for_describe(tmp_path)
    record = tmp_path / "results" / "analysis_mock.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(_record(0.05, -0.01)), encoding="utf-8")
    provenance.record(record, "analyse",
                      [tmp_path / "artifacts" / "scores_mock.parquet"], tmp_path)
    describe.main(["--root", str(tmp_path), "--models", "mock"])
    assert "T1:" in capsys.readouterr().out, "a matching record gives a trade-off"

    _write_scores(tmp_path, sample, "mock", cue_and_control_agree=False)   # the scores move on
    describe.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert "[NO TRADE-OFF]" in text and "different" in text, \
        "a trade-off must never be printed beside a test it was not computed from"
    assert "    plain" in text, "the levels are still reported when the trade-off is refused"
