"""The registered missing-output bounds (Methods, Decision rules).

  "each test is also bounded by resolving every missing call against, then in
   favour of, each prompt; a decision that does not survive the unfavourable
   bound is reported as dependent on successful outputs."

The stage computed no such bound until module 41, so a decision resting on
which calls happened to succeed could not be told from one that did not. These
tests fix the direction of each resolution, hold the observed estimates
unchanged, and prove the flag fires on a decision that only holds because some
calls went unanswered.
"""
import json

import numpy as np
import pandas as pd
import pytest

from rewire import config
from rewire.analysis import confirmatory
from rewire.stages import analyse

from test_analyse_stage import (ALL_PROMPTS, _master_for, _sample_rows, _write_config,
                                _write_distances, _write_study)


# ----------------------------------------------------------- the resolutions

def test_against_reads_every_unanswered_call_the_worst_way_for_the_arm_under_test():
    a = np.array([1.0, np.nan])
    b = np.array([0.0, np.nan])
    ra, rb = confirmatory._resolved(a, b, confirmatory.AGAINST, "recall")
    assert list(ra) == [1.0, 0.0], "a's unanswered call counts as a negative call"
    assert list(rb) == [0.0, 1.0], "b's counts as a positive one"
    ra, rb = confirmatory._resolved(a, b, confirmatory.AGAINST, "specificity")
    assert list(ra) == [1.0, 1.0], "on negatives, a's unanswered call counts as a false alarm"
    assert list(rb) == [0.0, 0.0]


def test_in_favour_is_the_mirror():
    a, b = np.array([np.nan]), np.array([np.nan])
    ra, rb = confirmatory._resolved(a, b, confirmatory.IN_FAVOUR, "recall")
    assert list(ra) == [1.0] and list(rb) == [0.0]
    ra, rb = confirmatory._resolved(a, b, confirmatory.IN_FAVOUR, "specificity")
    assert list(ra) == [0.0] and list(rb) == [1.0]


def test_observed_changes_nothing_and_does_not_copy_silently():
    a = np.array([1.0, np.nan])
    ra, rb = confirmatory._resolved(a, a, confirmatory.OBSERVED, "recall")
    assert np.isnan(ra[1]), "the observed reading leaves a missing score missing"


def test_a_resolution_never_alters_an_answered_call():
    a = np.array([1.0, 0.0, np.nan])
    for mode in (confirmatory.AGAINST, confirmatory.IN_FAVOUR):
        for kind in ("recall", "specificity"):
            ra, _ = confirmatory._resolved(a, a.copy(), mode, kind)
            assert ra[0] == 1.0 and ra[1] == 0.0, (mode, kind)


# ------------------------------------------------------------- the machinery

def _frame(positives: int, negatives: int):
    strata = ["alpha:english", "beta:local"]
    sample = _sample_rows(strata, positives, negatives)
    videos = sample.merge(_master_for(sample), on="video_id")
    videos["label"] = (videos["arm"] == "positive").astype(int)
    return videos[["video_id", "stratum", "channel_id", "label"]]


T7_PROMPT = config.load("analysis")["tests"]["T7"]["prompt"]


def _same(a, b):
    """Equality that treats two NaNs as equal, which `==` does not."""
    return (np.isnan(a) and np.isnan(b)) or a == b


def _matrix(videos, full=None, generic=None, t7=None):
    """Every prompt at zero, then full_rewire and generic_guidance overridden.

    A value of None leaves that cell out of the table entirely, which is how a
    call with no valid output reaches the analysis: as an absent row, read as a
    missing score.
    """
    rows = {}
    order = videos["video_id"].tolist()
    positives = videos[videos["label"] == 1]["video_id"].tolist()
    for prompt in ALL_PROMPTS:
        rows[prompt] = {v: 0.0 for v in order}
    for prompt, values in (("full_rewire", full), ("generic_guidance", generic),
                           (T7_PROMPT, t7)):
        if values is None:
            continue
        for video, score in zip(positives, values):
            if score is None:
                del rows[prompt][video]
            else:
                rows[prompt][video] = score
    return pd.DataFrame(rows).rename_axis("video_id")


def _settings(replicates=200):
    settings = dict(config.load("analysis"))
    settings["bootstrap_replicates"] = replicates
    settings["bootstrap_chunk"] = replicates // 2
    return settings


def test_no_missing_score_means_the_bounds_are_the_observed_estimates():
    videos = _frame(4, 4)
    matrix = _matrix(videos)
    settings = _settings()
    bounds = confirmatory.bounded_tests(videos, matrix, settings, 7)
    assert bounds["n_missing"] == 0
    for name, row in bounds["tests"].items():
        assert row["against"]["recall"] == row["in_favour"]["recall"] == row["observed_recall"], name
        assert row["same_decision"] is True, name


def test_the_bounds_do_not_disturb_the_observed_estimate():
    """The headline numbers must be exactly what they were before module 41."""
    videos = _frame(4, 4)
    matrix = _matrix(videos, full=[1.0, 1.0, None, None], generic=[0.0, 0.0, 0.0, 0.0])
    settings = _settings()
    observed = confirmatory.paired_tests(videos, matrix, settings, 7)
    bounds = confirmatory.bounded_tests(videos, matrix, settings, 7)
    for name in observed:
        assert bounds["tests"][name]["observed_recall"] == observed[name]["recall"].estimate, name
        assert bounds["tests"][name]["observed_holds"] == observed[name]["decision"].holds, name


def test_against_can_only_lower_the_recall_difference_and_in_favour_only_raise_it():
    videos = _frame(8, 8)
    matrix = _matrix(videos,
                     full=[1.0, 1.0, None, None, None, None, None, None],
                     generic=[0.0, 0.0, None, None, None, None, None, None])
    bounds = confirmatory.bounded_tests(videos, matrix, _settings(), 7)
    row = bounds["tests"]["T1"]
    assert row["against"]["recall"] <= row["observed_recall"] <= row["in_favour"]["recall"]


def test_a_decision_that_only_holds_because_calls_went_unanswered_is_flagged():
    """T1 holds as observed and fails once the unanswered calls are read against it."""
    videos = _frame(8, 8)
    matrix = _matrix(videos,
                     full=[1.0, 1.0, None, None, None, None, None, None],
                     generic=[0.0, 0.0, None, None, None, None, None, None])
    settings = _settings()
    observed = confirmatory.paired_tests(videos, matrix, settings, 7)
    assert observed["T1"]["decision"].holds is True, "the observed reading holds"
    bounds = confirmatory.bounded_tests(videos, matrix, settings, 7)
    row = bounds["tests"]["T1"]
    assert row["against"]["holds"] is False
    assert row["same_decision"] is False, \
        "a decision that does not survive the unfavourable bound must be flagged"


def test_missing_scores_counts_every_absent_cell():
    videos = _frame(4, 4)
    matrix = _matrix(videos, full=[1.0, None, None, 1.0])
    assert confirmatory.missing_scores(videos, matrix) == 2


# ------------------------------------------------------------ the stage's main()

def _study(tmp_path, full=None, generic=None, t7=None, positives=4, negatives=3):
    strata = ["alpha:english", "beta:local"]
    _write_config(tmp_path, strata, positives=positives * len(strata), negatives=negatives)
    sample = _sample_rows(strata, positives, negatives)
    _write_study(tmp_path, sample, _master_for(sample))
    _write_distances(tmp_path, strata)
    videos = sample.merge(_master_for(sample), on="video_id")
    videos["label"] = (videos["arm"] == "positive").astype(int)
    matrix = _matrix(videos[["video_id", "stratum", "channel_id", "label"]], full, generic, t7)
    rows = []
    for video in matrix.index:
        for prompt in matrix.columns:
            score = matrix.loc[video, prompt]
            if pd.isna(score):
                continue
            rows.append({"video_id": video, "part": "main", "input_mode": "with_transcript",
                         "prompt": prompt, "score": float(score)})
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(tmp_path / "artifacts" / "scores_mock.parquet", index=False)


def test_main_says_so_when_there_is_nothing_to_bound(tmp_path, capsys):
    _study(tmp_path)
    analyse.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert "bounds: no missing score" in text
    assert "leaves every estimate and every decision exactly as above" in text


def test_main_prints_a_bound_per_test_and_fails_when_a_decision_depends_on_them(tmp_path, capsys):
    _study(tmp_path, full=[1.0, 1.0, None, None], generic=[0.0, 0.0, None, None])
    code = analyse.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert "missing cell(s) resolved against, then in favour of, each prompt" in text
    assert "DECISION DEPENDS ON SUCCESSFUL OUTPUTS" in text
    assert "depend on successful outputs" in text and code == 1
    payload = json.loads((tmp_path / "results" / "analysis_mock.json").read_text(encoding="utf-8"))
    assert payload["bounds"]["n_missing"] == 4
    assert payload["bounds"]["tests"]["T1"]["same_decision"] is False


def test_the_recorded_bounds_are_json_and_hold_both_directions(tmp_path, capsys):
    _study(tmp_path, full=[1.0, 1.0, None, None], generic=[0.0, 0.0, 0.0, 0.0])
    analyse.main(["--root", str(tmp_path), "--models", "mock"])
    capsys.readouterr()
    payload = json.loads((tmp_path / "results" / "analysis_mock.json").read_text(encoding="utf-8"))
    row = payload["bounds"]["tests"]["T1"]
    for key in ("observed_recall", "observed_holds", "against", "in_favour", "same_decision"):
        assert key in row, key
    for mode in ("against", "in_favour"):
        for key in ("recall", "specificity", "p_value", "holds", "tested"):
            assert key in row[mode], (mode, key)


# ------------------------------------------------ the observational tests (T7, T8)
#
# Module 41 bounded six of the eight tests. T7 and T8 derive from per-stratum
# recall means under a single prompt, and pandas' mean skips NaN, so they were
# silently complete-case. They use one prompt and so have no comparison arm:
# "against the prompt" is a uniform reading of every unanswered call as a
# negative call, and "in favour" as a positive one.

def _distance(strata):
    countries = sorted({s.split(":")[0] for s in strata})
    return pd.Series({c: 0.1 * (i + 1) for i, c in enumerate(countries)})


def test_a_fill_changes_a_stratum_mean_in_the_direction_asked_for():
    videos = _frame(4, 4)
    matrix = _matrix(videos, t7=[1.0, 1.0, None, None])
    prompt = T7_PROMPT
    observed = confirmatory.stratum_recall(videos, matrix, prompt)
    low = confirmatory.stratum_recall(videos, matrix, prompt, 0.0)
    high = confirmatory.stratum_recall(videos, matrix, prompt, 1.0)
    for stratum in observed.index:
        assert low[stratum] <= observed[stratum] <= high[stratum], stratum
    assert not low.equals(high), "with unanswered calls the two bounds must differ"


def test_no_fill_leaves_an_unanswered_call_out_of_its_stratum_mean():
    videos = _frame(4, 4)
    matrix = _matrix(videos, t7=[1.0, None, None, None])
    observed = confirmatory.stratum_recall(videos, matrix, T7_PROMPT)
    assert observed.iloc[0] == 1.0, \
        "the observed reading averages the answered call alone, it does not count a miss as zero"


def test_unanswered_positives_counts_only_that_prompt_and_only_positives():
    videos = _frame(4, 4)
    matrix = _matrix(videos, full=[1.0, None, None, 1.0], generic=[None, None, None, None])
    assert confirmatory.unanswered_positives(videos, matrix, "full_rewire") == 2
    assert confirmatory.unanswered_positives(videos, matrix, "generic_guidance") == 4
    assert confirmatory.unanswered_positives(videos, matrix, "plain") == 0


def test_the_observational_bounds_are_the_observed_values_when_nothing_is_missing():
    videos = _frame(4, 4)
    matrix = _matrix(videos)
    settings = _settings()
    bounds = confirmatory.bounded_observational(videos, matrix, _distance(videos["stratum"].unique()),
                                                settings, 7)
    assert bounds["n_missing"] == 0
    for name, row in bounds["tests"].items():
        assert _same(row["against"]["estimate"], row["in_favour"]["estimate"]), name
        assert _same(row["against"]["estimate"], row["observed_estimate"]), name
        assert row["same_decision"] is True, name


def test_the_observational_bounds_name_the_prompt_they_bound():
    videos = _frame(4, 4)
    matrix = _matrix(videos, t7=[1.0, None, 1.0, None])
    bounds = confirmatory.bounded_observational(videos, matrix, _distance(videos["stratum"].unique()),
                                                _settings(), 7)
    assert bounds["prompt"] == T7_PROMPT
    assert bounds["n_missing"] == 2, "it counts the unanswered positives of that prompt alone"


def test_main_reports_the_observational_bounds(tmp_path, capsys):
    _study(tmp_path, t7=[1.0, 1.0, None, None])
    analyse.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert "T7 and T8" in text
    assert "T7: observed" in text and "T8: observed" in text
    payload = json.loads((tmp_path / "results" / "analysis_mock.json").read_text(encoding="utf-8"))
    assert "observational_bounds" in payload
    for name in ("T7", "T8"):
        row = payload["observational_bounds"]["tests"][name]
        for key in ("observed_estimate", "against", "in_favour", "same_decision"):
            assert key in row, (name, key)


def test_main_says_so_when_only_the_paired_tests_had_anything_to_bound(tmp_path, capsys):
    """The prompt T7 uses may be fully answered while another prompt is not."""
    _study(tmp_path, generic=[0.0, 0.0, None, None])
    analyse.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert "T7 and T8 have no unanswered call in the prompt they use" in text
