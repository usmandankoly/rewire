"""REWIRE-D: the split, the gate and the measured-SE power calculation."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from rewire.d import gate, power, split


# ------------------------------------------------------------------ the split
def videos(n_strata=3, per_stratum=40, channels_per_stratum=20):
    rows = []
    for s in range(n_strata):
        for i in range(per_stratum):
            rows.append({"video_id": f"v{s}_{i}", "stratum": f"S{s}",
                         "channel": f"c{s}_{i % channels_per_stratum}",
                         "label": 1 if i < per_stratum // 4 else 0})
    return pd.DataFrame(rows)


def test_channel_side_is_stable_across_calls():
    ids = [f"c{i}" for i in range(500)]
    first = split.channel_side(ids, 0.15, "k")
    second = split.channel_side(list(reversed(ids)), 0.15, "k")
    assert (first.sort_index() == second.sort_index()).all()


def test_channel_side_does_not_depend_on_python_hash_seed():
    # blake2b, not hash(): the same channel must land on the same side in every process
    assert split._unit_interval("k", "c1") == split._unit_interval("k", "c1")
    assert split._unit_interval("k", "c1") != split._unit_interval("j", "c1")


def test_channel_side_splits_near_the_requested_fraction():
    side = split.channel_side([f"c{i}" for i in range(4000)], 0.15, "k")
    assert 0.13 < (side == split.DEV).mean() < 0.17


def test_channel_side_refuses_a_degenerate_fraction():
    for bad in (0.0, 1.0, -0.1, 2.0):
        with pytest.raises(ValueError):
            split.channel_side(["c1"], bad, "k")


def test_hardness_counts_positive_cells_and_ignores_missing():
    a = pd.DataFrame({"p1": [1, 0, np.nan], "p2": [1, 1, np.nan]}, index=["v1", "v2", "v3"])
    b = pd.DataFrame({"p1": [0, 1, 1], "p2": [1, 0, np.nan]}, index=["v1", "v2", "v3"])
    counted = split.hardness({"a": a, "b": b})
    assert counted["v1"] == 3 and counted["v2"] == 2 and counted["v3"] == 1
    assert counted.attrs["cells"] == 4


def test_hardness_refuses_an_empty_set_of_matrices():
    with pytest.raises(ValueError):
        split.hardness({})


def sizes(p=5, n=10, h=3):
    return {"positives_per_stratum": p, "negatives_per_stratum": n, "hard_negatives_per_stratum": h}


def test_draw_takes_the_requested_counts_per_stratum():
    frame = videos()
    side = pd.Series(split.EVAL, index=frame["channel"].unique())
    hard = pd.Series(0, index=frame["video_id"])
    drawn, notes = split.draw(frame, hard, sizes(), 7, side)
    assert not notes
    for _, block in drawn.groupby("stratum"):
        counts = block["role"].value_counts()
        assert counts[split.POSITIVE] == 5
        assert counts[split.NEGATIVE] == 10
        assert counts[split.HARD] == 3


def test_draw_never_puts_a_video_in_two_roles():
    frame = videos()
    side = pd.Series(split.EVAL, index=frame["channel"].unique())
    hard = pd.Series(range(len(frame)), index=frame["video_id"])
    drawn, _ = split.draw(frame, hard, sizes(), 7, side)
    assert not drawn["video_id"].duplicated().any()


def test_draw_takes_the_hardest_negatives_first():
    frame = videos()
    negatives = frame[frame["label"] == 0]
    hard = pd.Series(0, index=frame["video_id"])
    chosen = negatives[negatives["stratum"] == "S0"]["video_id"].iloc[:3]
    hard[chosen] = 99
    drawn, _ = split.draw(frame, hard, sizes(), 7, pd.Series(split.EVAL, index=frame["channel"].unique()))
    taken = set(drawn[(drawn["stratum"] == "S0") & (drawn["role"] == split.HARD)]["video_id"])
    assert taken == set(chosen)


def test_draw_excludes_development_channels():
    frame = videos()
    side = split.channel_side(frame["channel"], 0.5, "k")
    drawn, _ = split.draw(frame, pd.Series(0, index=frame["video_id"]), sizes(2, 3, 1), 7, side)
    assert split.overlap(drawn, frame, side) == []


def test_draw_reports_a_shortfall_instead_of_inventing_videos():
    frame = videos(n_strata=1, per_stratum=8, channels_per_stratum=8)
    side = pd.Series(split.EVAL, index=frame["channel"].unique())
    drawn, notes = split.draw(frame, pd.Series(0, index=frame["video_id"]), sizes(50, 50, 50), 7, side)
    assert notes and len(drawn) == 8


def test_draw_refuses_a_frame_without_the_columns_it_needs():
    with pytest.raises(ValueError, match="channel"):
        split.draw(pd.DataFrame({"video_id": ["v"], "stratum": ["S"], "label": [1]}),
                   pd.Series(0, index=["v"]), sizes(), 7, pd.Series(split.EVAL, index=["c"]))


def test_draw_is_reproducible_for_one_seed():
    frame = videos()
    side = pd.Series(split.EVAL, index=frame["channel"].unique())
    hard = pd.Series(0, index=frame["video_id"])
    first, _ = split.draw(frame, hard, sizes(), 11, side)
    second, _ = split.draw(frame, hard, sizes(), 11, side)
    assert first.equals(second)


# ------------------------------------------------------------------- the gate
# the fixtures hold 2-item files, so the medians here are the config's thresholds scaled
# to that length; the config itself requires 5 and 8 of 10, checked separately below
REQUIRE = {"rule_a_median": 2, "rule_a_minimum_per_file": 2, "rule_b_median": 2,
           "visual_share_at_most": 0.10, "items_per_file": 2, "countries": 2}


def test_score_counts_a_local_term_and_a_quoted_term():
    scored = gate.score({"A": ["the word café at noon", "a 'tiffin' box"], "B": ["plain", "words"]})
    assert scored["A"]["rule_a"] == 2
    assert scored["B"]["rule_a"] == 0


def test_score_counts_a_word_unique_to_one_file():
    scored = gate.score({"A": ["matatu commute", "shared market"], "B": ["shared market", "bus"]})
    assert scored["A"]["rule_b"] == 1


def test_score_counts_a_visual_item():
    scored = gate.score({"A": ["blurred faces in public", "a meal"], "B": ["x", "y"]})
    assert scored["A"]["visual"] == 1


def test_judge_passes_files_that_clear_every_threshold():
    files = {"A": ["café matatu", "'tiffin' jeepney"], "B": ["éclair bodaboda", "'lassi' tuktuk"]}
    passed, failures, summary = gate.judge(gate.score(files), REQUIRE)
    assert passed and not failures
    assert summary["rule_a_median"] == 2 and summary["rule_b_median"] == 2
    assert summary["visual_share"] == 0.0


def test_judge_fails_a_file_below_the_rule_a_minimum():
    files = {"A": ["café matatu", "'tiffin' jeepney"], "B": ["plain words here", "more plain"]}
    passed, failures, _ = gate.judge(gate.score(files), REQUIRE)
    assert not passed
    assert any("rule-A" in f for f in failures)


def test_judge_fails_too_much_visual_content():
    require = {**REQUIRE, "rule_a_median": 0, "rule_b_median": 0, "rule_a_minimum_per_file": 0}
    files = {"A": ["blurred faces", "filming in public"], "B": ["camera setting", "a scene"]}
    passed, failures, _ = gate.judge(gate.score(files), require)
    assert not passed and any("visual" in f for f in failures)


def test_judge_fails_the_wrong_number_of_files():
    files = {"A": ["café matatu", "'tiffin' jeepney"]}
    passed, failures, _ = gate.judge(gate.score(files), REQUIRE)
    assert not passed and any("cue file" in f for f in failures)


def test_judge_fails_a_file_of_the_wrong_length():
    files = {"A": ["café matatu", "'tiffin' jeepney", "extra 'one'"],
             "B": ["éclair bodaboda", "'lassi' tuktuk"]}
    passed, failures, _ = gate.judge(gate.score(files), REQUIRE)
    assert not passed and any("items" in f for f in failures)


def test_score_refuses_an_empty_set():
    with pytest.raises(ValueError):
        gate.score({})


# ------------------------------------------------------------------ the power
def test_standard_error_scales_as_the_inverse_square_root():
    assert power.at(0.01, 4000, 1000) == pytest.approx(0.02)
    assert power.at(0.01, 1000, 4000) == pytest.approx(0.005)


def test_standard_error_refuses_a_nonpositive_sample():
    for bad in (0, -1):
        with pytest.raises(ValueError):
            power.at(0.01, 100, bad)


def test_superiority_power_rises_with_the_effect():
    se = 0.014
    values = [power.superiority(e, se) for e in (0.02, 0.03, 0.04, 0.05)]
    assert values == sorted(values)
    assert power.superiority(0.0, se) == pytest.approx(0.025, abs=1e-3)


def test_noninferiority_power_falls_as_the_truth_degrades():
    se = 0.0034
    values = [power.noninferiority(0.01, d, se) for d in (0.0, -0.002, -0.004)]
    assert values == sorted(values, reverse=True)


def test_margin_for_reaches_the_power_it_promises():
    se = 0.0034
    margin = power.margin_for(0.90, se)
    assert power.noninferiority(margin, 0.0, se) == pytest.approx(0.90, abs=1e-3)


def test_margin_for_refuses_a_power_it_has_no_quantile_for():
    with pytest.raises(ValueError):
        power.margin_for(0.873, 0.003)


def test_standard_errors_are_read_from_the_results_files(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    body = {"experimental": {"T1": {"recall": {"estimate": -0.1, "low": -0.12, "high": -0.08},
                                    "specificity": {"estimate": 0.01, "low": 0.008, "high": 0.012}}}}
    (results / "analysis_m.json").write_text(json.dumps(body), encoding="utf-8")
    measured, notes = power.standard_errors(tmp_path, "results", ["m"])
    assert measured["recall"] == pytest.approx(0.02 / 1.959963985)
    assert measured["specificity"] == pytest.approx(0.002 / 1.959963985)
    assert any("exploratory_m.json" in n for n in notes)


def test_standard_errors_refuse_to_invent_one_when_no_result_is_there(tmp_path):
    (tmp_path / "results").mkdir()
    with pytest.raises(ValueError, match="no interval"):
        power.standard_errors(tmp_path, "results", ["m"])


def test_the_shipped_thresholds_are_stricter_than_the_original_files_scored():
    """The gate must demand more than the original cue files delivered, or it gates nothing."""
    import yaml
    from pathlib import Path as _P
    cfg = yaml.safe_load((_P(__file__).resolve().parents[1] / "config" / "rewire_d.yaml")
                         .read_text(encoding="utf-8"))
    require, original = cfg["gate"]["require"], cfg["gate"]["original"]
    assert require["rule_a_median"] > original["rule_a_median"]
    assert require["rule_b_median"] > original["rule_b_median"]
    assert require["visual_share_at_most"] < original["visual_share"]
    assert require["rule_a_minimum_per_file"] >= 1      # the original had two files with none


def test_the_specification_refuses_the_validation_claim():
    import yaml
    from pathlib import Path as _P
    cfg = yaml.safe_load((_P(__file__).resolve().parents[1] / "config" / "rewire_d.yaml")
                         .read_text(encoding="utf-8"))
    assert "NOT culturally validated" in cfg["status"]
    assert "cultural accuracy" in cfg["claim_refused"]
    assert cfg["gate"]["run_before_evaluation"] is True
    assert cfg["endpoints"]["stress"]["D4"]["descriptive"] is True
    assert cfg["sample"]["hard_negatives_are_descriptive"] is True


# ------------------------------------------------------- the arms and the cue drafting
def test_the_three_arms_come_from_the_frozen_builder_not_a_second_one():
    from rewire.d import arms
    from rewire.design import prompts as frozen
    assert arms.ARMS == ("rewire_d", "guidance_d", "filler_d")
    for source in arms.FROM_BUILDER.values():
        assert source in frozen.PROMPT_NAMES
    assert set(arms.FROM_BUILDER) == set(arms.ARMS)


def test_scores_read_only_rewire_d_rows_and_take_the_last_valid_call(tmp_path):
    from rewire.d import arms
    log = tmp_path / "calls.jsonl"
    rows = [
        {"part": "main", "video_id": "v1", "prompt": "rewire_d", "status": "valid", "label": "YES"},
        {"part": "rewire_d", "video_id": "v1", "prompt": "rewire_d", "status": "valid", "label": "NO"},
        {"part": "rewire_d", "video_id": "v1", "prompt": "rewire_d", "status": "valid", "label": "YES"},
        {"part": "rewire_d", "video_id": "v1", "prompt": "guidance_d", "status": "failed", "label": None},
        {"part": "rewire_d", "video_id": "v2", "prompt": "filler_d", "status": "valid", "label": "NO"},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    matrix = arms.scores(log, ("YES", "NO"))
    assert list(matrix.columns) == list(arms.ARMS)
    assert matrix.loc["v1", "rewire_d"] == 1.0          # the later valid call wins
    assert pd.isna(matrix.loc["v1", "guidance_d"])      # a failed call stays missing
    assert matrix.loc["v2", "filler_d"] == 0.0


def test_scores_refuse_a_log_that_is_not_there(tmp_path):
    from rewire.d import arms
    with pytest.raises(ValueError, match="classify"):
        arms.scores(tmp_path / "nothing.jsonl", ("YES", "NO"))


def test_the_generation_prompt_states_every_checked_requirement():
    from rewire.d import generate
    text = generate.generation_prompt("Kenya", ["title: a day"], 10, 5, 1)
    assert "Kenya" in text and "exactly 10 items" in text
    assert "At least 5 of the 10" in text
    assert "single quotes" in text
    assert "JSON only" in text


def test_the_generation_prompt_refuses_to_draft_without_an_example():
    from rewire.d import generate
    with pytest.raises(ValueError, match="development example"):
        generate.generation_prompt("Kenya", [], 10, 5, 1)


def test_parse_items_takes_the_json_and_normalises_whitespace():
    from rewire.d import generate
    items = generate.parse_items('noise {"cues": ["a  b", " c "]} trailing', 2)
    assert items == ["a b", "c"]


@pytest.mark.parametrize("text, message", [
    (None, "returned nothing"), ("", "returned nothing"), ("no json here", "no JSON object"),
    ('{"cues": [1,2]}', "not 10"), ('{"nope": []}', "no 'cues' list"),
    ('{"cues": ["only one"]}', "not 10")])
def test_parse_items_never_returns_a_short_list_quietly(text, message):
    from rewire.d import generate
    with pytest.raises(ValueError, match=message):
        generate.parse_items(text, 10)


def test_a_drafted_file_is_marked_a_draft_and_never_validated():
    from rewire.d import generate
    body = generate.file_body("kenya", "Kenya", ["x"] * 10, "m", "2026-11-21")
    assert body["cues"] == ["x"] * 10 and body["region"] == "kenya"
    assert "draft" in body["status"] and "NOT culturally validated" in body["status"]
    assert body["review"]["date"] is None


def test_with_channel_accepts_the_name_the_sample_actually_uses():
    frame = pd.DataFrame({"video_id": ["v"], "stratum": ["S"], "channel_id": ["c"], "label": [1]})
    out = split.with_channel(frame)
    assert "channel" in out.columns and list(out["channel"]) == ["c"]
    assert "channel_id" not in out.columns


def test_with_channel_leaves_a_frame_that_already_has_the_column():
    frame = pd.DataFrame({"video_id": ["v"], "channel": ["c"]})
    assert split.with_channel(frame) is frame


def test_with_channel_names_the_columns_it_found_when_there_is_no_channel():
    with pytest.raises(ValueError, match="channel_id"):
        split.with_channel(pd.DataFrame({"video_id": ["v"], "stratum": ["S"]}))
