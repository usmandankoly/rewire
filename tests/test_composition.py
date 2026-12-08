"""Composition by stratum: the measure must isolate who is lost from how many are lost."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rewire.analysis import composition


def corpus(per_stratum=20, strata=("a:english", "b:local", "c:english")):
    rows = []
    for s in strata:
        for i in range(per_stratum):
            rows.append({"video_id": f"{s}-{i}", "stratum": s, "channel_id": f"{s}-ch{i % 5}",
                         "label": 1 if i < per_stratum // 2 else 0})
    return pd.DataFrame(rows)


def scores(videos, keep_positive, arm="full_rewire", other="generic_guidance",
           keep_other=1.0, false_alarm=0.0, other_false_alarm=0.0):
    """keep_positive maps a stratum to the share of its positives the arm still selects."""
    rng = np.random.default_rng(0)
    a, b = [], []
    for _, row in videos.iterrows():
        if row["label"] == 1:
            share = keep_positive[row["stratum"]] if isinstance(keep_positive, dict) else keep_positive
            a.append(1.0 if rng.random() < share else 0.0)
            b.append(1.0 if rng.random() < keep_other else 0.0)
        else:
            a.append(1.0 if rng.random() < false_alarm else 0.0)
            b.append(1.0 if rng.random() < other_false_alarm else 0.0)
    return pd.DataFrame({arm: a, other: b}, index=videos["video_id"])


def test_rates_use_answered_calls_and_missing_is_counted_not_imputed():
    videos = pd.DataFrame({"video_id": ["p1", "p2", "n1"], "stratum": ["s:english"] * 3,
                           "channel_id": ["c"] * 3, "label": [1, 1, 0]})
    matrix = pd.DataFrame({"p": [1.0, np.nan, 0.0]}, index=["p1", "p2", "n1"])
    row = composition.by_stratum(videos, matrix, ["p"]).iloc[0]
    assert row["n_positives"] == 2 and row["answered_positives"] == 1
    assert row["missing_positives"] == 1
    assert row["recall"] == pytest.approx(1.0)        # 1 of 1 answered, not 1 of 2
    assert row["specificity"] == pytest.approx(1.0)


def test_a_stratum_with_no_answered_call_gives_no_rate_rather_than_zero():
    videos = pd.DataFrame({"video_id": ["p1"], "stratum": ["s:local"], "channel_id": ["c"],
                           "label": [1]})
    matrix = pd.DataFrame({"p": [np.nan]}, index=["p1"])
    row = composition.by_stratum(videos, matrix, ["p"]).iloc[0]
    assert np.isnan(row["recall"])


def test_language_and_country_are_read_off_the_stratum_name():
    videos = corpus()
    matrix = scores(videos, 1.0)
    table = composition.by_stratum(videos, matrix, ["full_rewire"])
    assert set(table["language"]) == {"English", "local"}
    assert set(table["country"]) == {"a", "b", "c"}


def test_a_uniform_loss_leaves_the_composition_unchanged():
    """The whole point: losing the same share everywhere must not move any stratum's share."""
    videos = corpus(per_stratum=200)
    matrix = scores(videos, 0.5, keep_other=1.0)
    out = composition.contrast(videos, matrix, "full_rewire", "generic_guidance")
    assert out["recall_change"].mean() < -0.3          # a real loss
    assert out["share_change"].abs().max() < 0.05      # but no shift in who survives


def test_a_loss_concentrated_in_one_stratum_moves_the_shares():
    videos = corpus(per_stratum=200)
    matrix = scores(videos, {"a:english": 1.0, "b:local": 0.1, "c:english": 1.0})
    out = composition.contrast(videos, matrix, "full_rewire", "generic_guidance")
    hit = out[out["stratum"] == "b:local"].iloc[0]
    assert hit["recall_change"] < -0.7
    assert hit["share_change"] < -0.2                  # it contributes far less of what survives
    assert out[out["stratum"] != "b:local"]["share_change"].min() > 0


def test_the_shares_sum_to_one_and_their_changes_to_zero():
    videos = corpus(per_stratum=100)
    matrix = scores(videos, {"a:english": 0.9, "b:local": 0.3, "c:english": 0.6})
    out = composition.contrast(videos, matrix, "full_rewire", "generic_guidance")
    assert out["share_a"].sum() == pytest.approx(1.0)
    assert out["share_b"].sum() == pytest.approx(1.0)
    assert out["share_change"].sum() == pytest.approx(0.0, abs=1e-12)


def test_a_difference_is_complete_case_and_reports_what_it_compared():
    videos = pd.DataFrame({"video_id": ["p1", "p2", "p3"], "stratum": ["s:english"] * 3,
                           "channel_id": ["c"] * 3, "label": [1, 1, 1]})
    matrix = pd.DataFrame({"x": [1.0, 0.0, np.nan], "y": [1.0, 1.0, 1.0]},
                          index=["p1", "p2", "p3"])
    row = composition.contrast(videos, matrix, "x", "y").iloc[0]
    assert row["positives_compared"] == 2              # p3 answered only one arm
    assert row["recall_a"] == pytest.approx(0.5) and row["recall_b"] == pytest.approx(1.0)
    assert row["recall_discordant_b_only"] == 1 and row["recall_discordant_a_only"] == 0
    assert row["recall_standard_error"] == pytest.approx(1.0 / 2)


def test_a_missing_arm_is_refused_rather_than_skipped():
    videos = corpus()
    matrix = scores(videos, 1.0)
    with pytest.raises(ValueError, match="no column for 'nope'"):
        composition.contrast(videos, matrix, "nope", "generic_guidance")


def test_spread_describes_dispersion_and_refuses_an_empty_set():
    s = composition.spread([0.2, 0.4, 0.9, float("nan")])
    assert s["strata"] == 3 and s["lowest"] == 0.2 and s["highest"] == 0.9
    assert s["range"] == pytest.approx(0.7) and s["median"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="undefined"):
        composition.spread([float("nan")])


def test_the_language_gap_uses_only_countries_with_both_strata():
    videos = corpus(strata=("a:english", "a:local", "b:english"))
    matrix = scores(videos, 1.0)
    table = composition.by_stratum(videos, matrix, ["full_rewire"])
    gap = composition.language_gap(table)
    assert len(gap) == 1
    assert gap.iloc[0]["countries_with_both"] == 1     # b has no local stratum


def test_the_module_states_the_label_and_country_limits():
    text = " ".join(composition.__doc__.split())
    assert "not independently validated cultural accuracy" in text
    assert "retrieval target, not a verified creator nationality" in text
    assert "Nothing here is tested" in text
    # the load-bearing clause: a stratum difference may belong to the labels, not the
    # classifier. Without this the limit reads as a disclaimer rather than a confound.
    assert "can as easily be a property of those judgements as of the classifier" in text


def test_the_barrier_mapping_covers_the_four_registered_components():
    assert set(composition.BARRIERS) == {"T1", "T2", "T3", "T4"}
    assert composition.BARRIERS["T2"]["barrier"].startswith("Bs")
    assert composition.BARRIERS["T3"]["barrier"].startswith("Bm")
    assert composition.BARRIERS["T1"]["barrier"].startswith("Bc")
    assert "together" in composition.BARRIERS["T4"]["barrier"]


def test_the_framing_contrast_carries_its_visual_evidence_caveat():
    """country_framing also instructs that text-described visual evidence counts, so T3
    is not country framing alone. Verified against the frozen template below."""
    caveat = composition.BARRIERS["T3"]["caveat"]
    assert "visual or non-verbal" in caveat
    assert "not country framing" in caveat
    assert "templates.yaml" in caveat


def test_the_framing_caveat_matches_the_frozen_prompt_template():
    import yaml
    from pathlib import Path as _P
    path = _P(__file__).resolve().parents[1] / "prompts" / "templates.yaml"
    if not path.is_file():
        pytest.skip("the frozen templates are not in this checkout")
    framing = yaml.safe_load(path.read_text(encoding="utf-8"))["country_framing"]
    for wording in ("A", "B"):
        assert "visual" in framing[wording] and "non-verbal" in framing[wording]


def test_the_mapping_does_not_claim_a_barrier_was_corrected():
    for entry in composition.BARRIERS.values():
        text = " ".join(entry.values()).lower()
        for word in ("corrects", "corrected", "removes", "eliminates", "reduces bias"):
            assert word not in text


def test_the_cue_contrast_says_it_holds_the_country_constant():
    caveat = composition.BARRIERS["T1"]["caveat"]
    assert "does not measure what" in caveat
    assert "naming a country is held constant" in caveat


def test_every_contrast_row_carries_the_whole_mapping_not_just_its_label():
    """The CSV is read on its own, so the caveat has to be in it, not only on screen."""
    videos = corpus(per_stratum=20)
    matrix = scores(videos, 0.5)
    out = composition.annotate(
        composition.contrast(videos, matrix, "full_rewire", "generic_guidance"), "T3")
    for field in composition.BARRIER_FIELDS:
        assert field in out.columns
        assert out[field].nunique() == 1 and out[field].iloc[0] == composition.BARRIERS["T3"][field]
    assert "visual or non-verbal" in out["caveat"].iloc[0]
    assert list(out.columns)[:4] == ["test", "barrier", "changes", "caveat"]


def test_annotate_refuses_a_contrast_it_has_no_mapping_for():
    videos = corpus(per_stratum=4)
    matrix = scores(videos, 1.0)
    frame = composition.contrast(videos, matrix, "full_rewire", "generic_guidance")
    with pytest.raises(ValueError, match="no barrier mapping"):
        composition.annotate(frame, "T7")


def test_a_contrast_without_a_caveat_still_gets_the_column():
    videos = corpus(per_stratum=4)
    matrix = scores(videos, 1.0)
    out = composition.annotate(
        composition.contrast(videos, matrix, "full_rewire", "generic_guidance"), "T2")
    assert "caveat" in out.columns and out["caveat"].iloc[0] == ""
