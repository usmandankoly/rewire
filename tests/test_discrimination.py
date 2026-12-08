"""The registered interval on d' and c (Methods, Decision rules; SM9).

The registered rule is:

  "a gain in the definition step, the framing step or the cue-file test counts
   as better recognition only if d' rises (95% interval excluding zero); if only
   c moves, it is reported as a shift towards positive calls"

The point estimates of d' and c already existed. The interval on the DIFFERENCE
did not, and the difference has to be PAIRED: both arms are computed on the same
videos and the same channels, so an interval built as though they were
independent describes something the rule is not about. The tests here hold that
pairing, and hold the point estimate against the one the describe stage already
reports, so the study cannot end up with two values for one quantity.

class_frames and prompt_levels had no direct test before this file; they were
reached only through a stage's main(). Every defect this project has shipped sat
in a main() no test called.
"""
import numpy as np
import pandas as pd
import pytest

from rewire import config
from rewire.analysis import descriptives, discrimination
from rewire.stats import sdt

ANALYSIS = config.load("analysis")
PROMPTS = ("plain", "definition", "definition_country", "full_rewire",
           "generic_guidance", "mismatched_cue", "wrong_country", "neutral_filler")
# Real strata, so prompt_levels can weight the call rate to the registered frame
# and the comparison below runs through exactly the pipeline the study reports.
STRATA = ("canada:english", "canada:local")


def _settings(replicates=400, chunk=200):
    """The real settings with a smaller bootstrap, so the tests stay quick."""
    settings = dict(ANALYSIS)
    settings["bootstrap_replicates"] = replicates
    settings["bootstrap_chunk"] = chunk
    return settings


def _data(seed=7, channels_per_stratum=12, per_channel=5, gap=0.25, channel_spread=0.25):
    """Two strata of channels, positives and negatives, with a channel effect.

    Every prompt's score on a video is driven by that video's channel, so the
    prompts move together across resampled channels. That covariance is the
    whole reason the difference must be paired, and without it the test below
    could not tell a paired interval from an unpaired one.

    `gap` shifts prompt_a's hit rate above prompt_b's by a fixed amount, so the
    true difference in d' is positive and known to be nonzero.
    """
    rng = np.random.default_rng(seed)
    rows, scores = [], []
    for stratum_index, stratum in enumerate(STRATA):
        for channel_index in range(channels_per_stratum):
            channel = f"c{stratum_index}_{channel_index}"
            effect = rng.normal(0.0, channel_spread)
            for label, base_b in ((descriptives.POSITIVE, 0.45),
                                  (descriptives.NEGATIVE, 0.20)):
                for item in range(per_channel):
                    video_id = f"{channel}_{label}_{item}"
                    rows.append({"video_id": video_id, "stratum": stratum,
                                 "channel_id": channel, "label": label,
                                 "country": stratum.split(":")[0]})
                    p_b = min(max(base_b + effect, 0.02), 0.98)
                    # The gap is applied to positives only, so recall rises
                    # while the false-alarm rate does not: d' must rise.
                    p_a = min(max(p_b + (gap if label == descriptives.POSITIVE else 0.0),
                                  0.02), 0.98)
                    draw_a = float(rng.random() < p_a)
                    draw_b = float(rng.random() < p_b)
                    cell = {prompt: draw_b for prompt in PROMPTS}
                    cell["full_rewire"] = draw_a
                    cell["definition"] = draw_a
                    cell["definition_country"] = draw_a
                    scores.append(cell)
    videos = pd.DataFrame(rows)
    matrix = pd.DataFrame(scores, index=videos["video_id"])
    matrix.index.name = "video_id"
    return videos, matrix


# --------------------------- the registered list cannot drift from the Methods

def test_the_registered_steps_are_exactly_the_three_the_methods_names():
    """The Methods name "the definition step, the framing step or the cue-file
    test" and no others. If config ever lists a fourth, or renames one, this
    fails rather than quietly widening a registered rule."""
    registered = ANALYSIS["recognition"]["registered_steps"]
    names = {ANALYSIS["tests"][key]["name"] for key in registered}
    assert names == {"Definition step", "Framing step", "Cue-file test"}
    assert len(registered) == 3


def test_the_extensions_are_marked_as_not_registered_and_dated():
    block = ANALYSIS["recognition"]
    assert block["extension_specified_on"] == "2026-11-20"
    assert isinstance(block["extension_specified_on"], str), \
        "an unquoted date becomes a date object and every JSON record refuses to write it"
    specs = discrimination.contrasts(ANALYSIS)
    assert [s["registered"] for s in specs[:3]] == [True, True, True]
    assert not any(s["registered"] for s in specs[3:])
    assert {s["key"] for s in specs if not s["registered"]} == {"T4", "T5", "T6",
                                                                "X1", "X2", "X3"}


def test_no_contrast_compares_a_prompt_with_itself():
    for spec in discrimination.contrasts(ANALYSIS):
        assert spec["a"] != spec["b"], spec["key"]


# ------------------------------- the vectorised measures match the scalar ones

@pytest.mark.parametrize("n_positives,n_negatives", [(500, 500), (97, 13541)])
def test_the_array_form_agrees_with_the_one_that_computes_every_point_estimate(
        n_positives, n_negatives):
    rates = np.linspace(0.0, 1.0, 21)
    half = ANALYSIS["sdt"]["half_observation"]
    for hit in rates:
        for false_alarm in rates:
            want = sdt.dprime_and_c(hit, false_alarm, n_positives, n_negatives, half)
            got_d, got_c = sdt.dprime_and_c_arrays(np.array([hit]), np.array([false_alarm]),
                                                   n_positives, n_negatives, half)
            assert got_d[0] == pytest.approx(want[0]), (hit, false_alarm)
            assert got_c[0] == pytest.approx(want[1]), (hit, false_alarm)


def test_a_replicate_that_could_not_be_formed_stays_missing():
    """A replicate where a stratum drew no video is NaN, and must not be read
    as a rate of zero, which would be a d' of its own."""
    half = ANALYSIS["sdt"]["half_observation"]
    d, c = sdt.dprime_and_c_arrays(np.array([np.nan, 0.5]), np.array([0.2, np.nan]),
                                   100, 100, half)
    assert np.isnan(d[0]) and np.isnan(c[0])
    assert np.isnan(d[1]) and np.isnan(c[1])


def test_the_half_observation_floor_uses_the_class_size():
    half = ANALYSIS["sdt"]["half_observation"]
    assert sdt.adjust_rates(np.array([0.0]), 500, half)[0] == pytest.approx(0.001)
    assert sdt.adjust_rates(np.array([1.0]), 500, half)[0] == pytest.approx(0.999)
    assert sdt.adjust_rates(np.array([0.4]), 500, half)[0] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="at least one observation"):
        sdt.adjust_rates(np.array([0.5]), 0, half)


# ------------- the point estimate is the one the describe stage already reports

def test_the_difference_is_exactly_the_difference_of_the_reported_d_primes():
    """Two numbers for one quantity would be a defect in itself. The paired
    estimate must equal what prompt_levels reports for each arm, differenced."""
    videos, matrix = _data()
    settings = _settings()
    levels = descriptives.prompt_levels(videos, matrix, config.load("frame"), settings, seed=11)
    strata, per_class = descriptives.class_frames(videos, matrix, settings, seed=11)
    row = discrimination.paired(per_class, len(strata), "full_rewire", "generic_guidance",
                                settings)
    assert row["d_prime_a"] == pytest.approx(levels["full_rewire"]["d_prime"])
    assert row["d_prime_b"] == pytest.approx(levels["generic_guidance"]["d_prime"])
    assert row["criterion_a"] == pytest.approx(levels["full_rewire"]["criterion"])
    assert row["delta_d_prime"] == pytest.approx(
        levels["full_rewire"]["d_prime"] - levels["generic_guidance"]["d_prime"])
    assert row["delta_criterion"] == pytest.approx(
        levels["full_rewire"]["criterion"] - levels["generic_guidance"]["criterion"])


def test_the_observed_rate_is_the_studys_own_equal_stratum_mean():
    videos, matrix = _data()
    settings = _settings()
    levels = descriptives.prompt_levels(videos, matrix, config.load("frame"), settings, seed=11)
    strata, per_class = descriptives.class_frames(videos, matrix, settings, seed=11)
    hit = discrimination.observed_rate(per_class[descriptives.POSITIVE], "full_rewire",
                                       len(strata))
    assert hit == pytest.approx(levels["full_rewire"]["recall"].estimate)


# ------------------------------------------------- the difference must be paired

def test_both_arms_are_read_off_the_same_resampled_channels():
    """The pairing rests on class_frames drawing the weights once per class.
    If a future change drew them per prompt, the difference would stop being
    paired silently, so the property is asserted rather than assumed."""
    videos, matrix = _data()
    settings = _settings()
    _, first = descriptives.class_frames(videos, matrix, settings, seed=11)
    _, second = descriptives.class_frames(videos, matrix, settings, seed=11)
    for label in (descriptives.POSITIVE, descriptives.NEGATIVE):
        assert np.array_equal(first[label]["weights"], second[label]["weights"]), \
            "the same seed must give the same channel draws"
    positives = first[descriptives.POSITIVE]
    a = discrimination.replicate_rates(positives, "full_rewire", 2, settings["bootstrap_chunk"])
    b = discrimination.replicate_rates(positives, "generic_guidance", 2,
                                       settings["bootstrap_chunk"])
    assert a.shape == b.shape == (settings["bootstrap_replicates"],)
    assert not np.allclose(a, b), "the two prompts differ in these data"


def test_the_paired_interval_is_narrower_than_an_unpaired_one():
    """This is what pairing buys, and the reason per-prompt intervals will not
    do. Breaking the pairing by shuffling one arm's replicates destroys the
    covariance between the arms and widens the interval on their difference."""
    videos, matrix = _data()
    settings = _settings(replicates=600, chunk=300)
    strata, per_class = descriptives.class_frames(videos, matrix, settings, seed=11)
    n_strata = len(strata)
    positives, negatives = per_class[descriptives.POSITIVE], per_class[descriptives.NEGATIVE]
    half = settings["sdt"]["half_observation"]
    chunk = settings["bootstrap_chunk"]

    def arms(prompt):
        hit = discrimination.replicate_rates(positives, prompt, n_strata, chunk)
        false_alarm = discrimination.replicate_rates(negatives, prompt, n_strata, chunk)
        return sdt.dprime_and_c_arrays(hit, false_alarm, positives["n"], negatives["n"], half)

    d_a, _ = arms("full_rewire")
    d_b, _ = arms("generic_guidance")
    paired_width = np.subtract(*np.percentile(d_a - d_b, [97.5, 2.5]))
    shuffled = np.random.default_rng(3).permutation(d_b)
    unpaired_width = np.subtract(*np.percentile(d_a - shuffled, [97.5, 2.5]))
    assert paired_width < unpaired_width, (paired_width, unpaired_width)


def test_the_interval_excludes_zero_when_the_gap_is_real():
    videos, matrix = _data(gap=0.25)
    settings = _settings()
    strata, per_class = descriptives.class_frames(videos, matrix, settings, seed=11)
    row = discrimination.paired(per_class, len(strata), "full_rewire", "generic_guidance",
                                settings)
    assert row["delta_d_prime"] > 0
    assert row["d_prime_low"] > 0, "a real gain in recall at a fixed false-alarm rate"
    assert row["d_prime_verdict"] == discrimination.RISES


def test_the_interval_includes_zero_when_the_two_arms_are_the_same_prompt_twice():
    """Two identical arms have a difference of exactly zero in every replicate,
    so the interval must contain zero and the verdict must not claim a rise."""
    videos, matrix = _data()
    settings = _settings()
    strata, per_class = descriptives.class_frames(videos, matrix, settings, seed=11)
    matrix = matrix.copy()
    matrix["copy_of_full_rewire"] = matrix["full_rewire"]
    strata, per_class = descriptives.class_frames(videos, matrix, settings, seed=11)
    row = discrimination.paired(per_class, len(strata), "full_rewire", "copy_of_full_rewire",
                                settings)
    assert row["delta_d_prime"] == pytest.approx(0.0)
    assert row["d_prime_low"] == pytest.approx(0.0) and row["d_prime_high"] == pytest.approx(0.0)
    assert row["d_prime_verdict"] == discrimination.UNCLEAR


# ------------------------------------------------- the registered rule's wording

def test_a_rule_about_a_gain_does_not_apply_where_there_is_no_gain():
    """T1, T2 and T3 are negative in every model analysed so far. Reporting
    "not better recognition" would imply the rule had been applied and failed;
    the rule's condition is a gain, and there is none."""
    row = {"d_prime_verdict": discrimination.FALLS, "criterion_moves": True}
    assert discrimination.recognition_verdict(row, -0.1502) == discrimination.NO_GAIN
    assert discrimination.recognition_verdict(row, 0.0) == discrimination.NO_GAIN


def test_a_gain_with_a_rising_d_prime_is_better_recognition():
    row = {"d_prime_verdict": discrimination.RISES, "criterion_moves": False}
    assert "better recognition" in discrimination.recognition_verdict(row, 0.05)


def test_a_gain_with_only_c_moving_is_a_shift_towards_positive_calls():
    row = {"d_prime_verdict": discrimination.UNCLEAR, "criterion_moves": True}
    assert "shift towards positive calls" in discrimination.recognition_verdict(row, 0.05)


def test_a_gain_with_neither_moving_says_so():
    row = {"d_prime_verdict": discrimination.UNCLEAR, "criterion_moves": False}
    verdict = discrimination.recognition_verdict(row, 0.05)
    assert "neither" in verdict


def test_an_unavailable_recall_difference_is_not_treated_as_no_gain():
    row = {"d_prime_verdict": discrimination.RISES, "criterion_moves": False}
    assert "cannot be applied" in discrimination.recognition_verdict(row, None)
    assert "cannot be applied" in discrimination.recognition_verdict(row, float("nan"))


# ------------------------------------------------------------------ rows() as a whole

def test_rows_covers_every_configured_contrast_and_carries_its_verdict():
    videos, matrix = _data()
    settings = _settings(replicates=200, chunk=200)
    rows = discrimination.rows(videos, matrix, settings, seed=11,
                               recall_differences={"T1": 0.04, "T2": -0.2, "T3": -0.03})
    assert [row["key"] for row in rows] == [spec["key"] for spec
                                            in discrimination.contrasts(settings)]
    by_key = {row["key"]: row for row in rows}
    assert by_key["T2"]["recognition"] == discrimination.NO_GAIN
    assert "better recognition" in by_key["T1"]["recognition"] \
        or "shift towards" in by_key["T1"]["recognition"] \
        or "neither" in by_key["T1"]["recognition"]
    assert by_key["X1"]["recall_difference"] is None
    assert "cannot be applied" in by_key["X1"]["recognition"]
    for row in rows:
        assert row["d_prime_low"] <= row["d_prime_high"]
        assert row["criterion_low"] <= row["criterion_high"]
        assert row["replicates"] == 200


def test_a_contrast_naming_a_prompt_the_matrix_has_not_got_is_refused():
    videos, matrix = _data()
    settings = _settings(replicates=50, chunk=50)
    with pytest.raises(ValueError, match="no column for"):
        discrimination.rows(videos, matrix.drop(columns=["wrong_country"]), settings, seed=11)


# ------------------------------------------------------------ the stage's main()
#
# Exercised directly, because every defect this project has shipped sat in a
# main() no test called -- including the glob in module 43b's own installer.

def _tiny_study(tmp_path):
    import yaml

    from test_analyse_stage import (_master_for, _sample_rows, _tiny_frame_config, _write_config,
                                    _write_distances, _write_scores, _write_study)
    strata = ["alpha:english", "beta:local"]
    _write_config(tmp_path, strata, positives=4, negatives=3)
    sample = _sample_rows(strata, 2, 3)
    _write_study(tmp_path, sample, _master_for(sample))
    _write_scores(tmp_path, sample, "mock")
    _write_distances(tmp_path, strata)
    path = tmp_path / "config" / "frame.yaml"
    frame = yaml.safe_load(path.read_text(encoding="utf-8"))
    frame["table_1b"]["rows"] = [["Alpha", "English", 100, 900, 2, 0],
                                 ["Beta", "Other", 50, 950, 2, 0]]
    path.write_text(yaml.safe_dump(frame, sort_keys=False), encoding="utf-8")
    # a smaller bootstrap, so the stage test is quick
    path = tmp_path / "config" / "analysis.yaml"
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings["bootstrap_replicates"] = 200
    settings["bootstrap_chunk"] = 200
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return sample


def test_main_reports_every_contrast_and_marks_the_registered_three(tmp_path, capsys):
    from rewire.stages import recognition
    _tiny_study(tmp_path)
    code = recognition.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert code == 0, text
    for key in ("T1", "T2", "T3", "T4", "T5", "T6", "X1", "X2", "X3"):
        assert f"    mock                  {key:<6}" in text, f"{key} has no row"
    assert "analysis_mock.json is not there" in text and "exploratory_mock.json is not there" in text, \
        "with neither result on disk the stage must say the gain cannot be established"
    assert "carries no P value" in text
    assert (tmp_path / "tables" / "recognition.csv").is_file()
    rows = pd.read_csv(tmp_path / "tables" / "recognition.csv")
    assert len(rows) == 9
    assert rows["registered"].sum() == 3


def test_main_applies_the_rule_to_the_registered_recall_difference(tmp_path, capsys):
    """The gain comes from results/analysis_<model>.json, not from a second
    computation of it, so the rule is applied to the registered number."""
    import json

    from rewire.stages import recognition
    _tiny_study(tmp_path)
    (tmp_path / "results").mkdir(exist_ok=True)
    with open(tmp_path / "results" / "analysis_mock.json", "w", encoding="utf-8") as handle:
        json.dump({"experimental": {
            "T1": {"recall": {"estimate": -0.1502}},
            "T2": {"recall": {"estimate": 0.0400}},
            "T3": {"recall": {"estimate": -0.0315}}}}, handle)
    code = recognition.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert code == 0, text
    assert "T1 Cue-file test: recall difference -0.1502 -> no gain to qualify" in text
    assert "T2 Definition step: recall difference +0.0400 -> " in text
    assert "T3 Framing step: recall difference -0.0315 -> no gain to qualify" in text
    body = json.load(open(tmp_path / "results" / "recognition_mock.json", encoding="utf-8"))
    assert body["registered_steps"] == ["T2", "T3", "T1"]
    assert body["extension_specified_on"] == "2026-11-20"
    by_key = {row["key"]: row for row in body["contrasts"]}
    assert by_key["T1"]["recall_difference"] == -0.1502
    assert by_key["T4"]["recall_difference"] is None


def test_main_fails_loudly_when_a_model_has_no_scores(tmp_path, capsys):
    from rewire.stages import recognition
    _tiny_study(tmp_path)
    code = recognition.main(["--root", str(tmp_path), "--models", "mock,absent"])
    text = capsys.readouterr().out
    assert code == 1
    assert "[SKIP] absent" in text and "FAILED" in text
    assert "    mock                  T1" in text, "the model that could be done still was"


def test_main_reads_the_exploratory_contrasts_recall_difference_too(tmp_path, capsys):
    """X1-X3 live in results/exploratory_<model>.json. Without reading it the
    rule would report "cannot be applied" for the contrast where a positive
    gain actually exists."""
    import json

    from rewire.stages import recognition
    _tiny_study(tmp_path)
    (tmp_path / "results").mkdir(exist_ok=True)
    with open(tmp_path / "results" / "analysis_mock.json", "w", encoding="utf-8") as handle:
        json.dump({"experimental": {"T1": {"recall": {"estimate": -0.1502}}}}, handle)
    with open(tmp_path / "results" / "exploratory_mock.json", "w", encoding="utf-8") as handle:
        json.dump({"contrasts": {"X1": {"recall": {"estimate": 0.3156}},
                                 "X2": {"recall": {"estimate": -0.1459}}}}, handle)
    code = recognition.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    assert code == 0, text
    body = json.load(open(tmp_path / "results" / "recognition_mock.json", encoding="utf-8"))
    by_key = {row["key"]: row for row in body["contrasts"]}
    assert by_key["X1"]["recall_difference"] == 0.3156
    assert "cannot be applied" not in by_key["X1"]["recognition"]
    assert by_key["X2"]["recognition"] == discrimination.NO_GAIN, \
        "X2 is negative in every model, so there is no gain to qualify"
    assert by_key["X3"]["recall_difference"] is None, "not in the file written above"
