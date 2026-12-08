"""The recall family: read the registered numbers, correct them, claim nothing more."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rewire.analysis import recall_family


def record(p_values, with_interval=True):
    out = {}
    for name, p in p_values.items():
        recall = {"estimate": -0.1, "p_value": p}
        if with_interval:
            recall.update({"low": -0.15, "high": -0.05})
        out[name] = {"recall": recall, "p_value": p,
                     "decision": {"tested": False, "holds": False}}
    return out


FIVE = {"T2": 1.0, "T3": 0.5, "T4": 1.0, "T5": 0.02, "T6": 9.999e-05}


def test_the_entries_come_from_the_registered_record_unchanged():
    entries = recall_family.recall_entries(record(FIVE))
    assert set(entries) == set(recall_family.GATED_TESTS)
    for name, p in FIVE.items():
        assert entries[name]["p_value"] == p
        assert entries[name]["estimate"] == -0.1
        assert entries[name]["low"] == -0.15 and entries[name]["high"] == -0.05


def test_the_recall_p_value_is_preferred_to_the_test_level_one_when_both_are_there():
    body = record(FIVE)
    body["T2"]["p_value"] = 0.001           # a different, test-level value
    body["T2"]["recall"]["p_value"] = 0.9   # the recall half is what the family decides on
    assert recall_family.recall_entries(body)["T2"]["p_value"] == 0.9


def test_a_test_with_no_recall_p_value_is_refused_rather_than_guessed():
    body = record(FIVE)
    body["T4"]["recall"].pop("p_value")
    body["T4"].pop("p_value")
    with pytest.raises(ValueError, match="no recall P value"):
        recall_family.recall_entries(body)


def test_a_missing_test_is_refused():
    body = record(FIVE)
    body.pop("T5")
    with pytest.raises(ValueError, match="no T5"):
        recall_family.recall_entries(body)


def test_holm_is_applied_over_the_five_with_no_gate():
    decided = recall_family.ungated(recall_family.recall_entries(record(FIVE)), 0.025)
    # every test gets a threshold: there is no primary and nothing is left untested
    for name in recall_family.GATED_TESTS:
        assert decided[name]["holm_threshold"] is not None
    # smallest P first: 0.025/5 = 0.005, which 9.999e-05 clears
    assert decided["T6"]["holm_threshold"] == pytest.approx(0.005)
    assert decided["T6"]["additional_decision"] == "holds"
    # the next smallest is 0.02 against 0.025/4 = 0.00625, which it fails, so the rest fail
    assert decided["T5"]["additional_decision"] == "not held"
    assert decided["T3"]["additional_decision"] == "not held"


def test_a_step_down_failure_stops_every_later_test():
    decided = recall_family.ungated(
        recall_family.recall_entries(record({"T2": 0.9, "T3": 0.9, "T4": 0.9, "T5": 0.9,
                                             "T6": 0.9})), 0.025)
    assert all(decided[n]["additional_decision"] == "not held"
               for n in recall_family.GATED_TESTS)


def test_an_empty_family_is_refused():
    with pytest.raises(ValueError, match="no test was given"):
        recall_family.ungated({}, 0.025)


def test_every_row_carries_the_additional_label_and_its_limit():
    decided = recall_family.ungated(recall_family.recall_entries(record(FIVE)), 0.025)
    for name in recall_family.GATED_TESTS:
        assert "not confirmatory" in decided[name]["basis"]
        assert "no study-wide type I error guarantee" in decided[name]["limit"]


def test_the_module_says_holm_does_not_restore_confirmatory_status():
    text = " ".join(recall_family.__doc__.split())
    assert "not a confirmatory result" in text
    assert "no study-wide type I error guarantee" in text
    assert "WHAT IS RECOMPUTED: NOTHING" in text


def test_the_registered_record_is_required_rather_than_invented(tmp_path):
    (tmp_path / "results").mkdir()
    with pytest.raises(ValueError, match="analyse stage"):
        recall_family.read_registered(tmp_path, "results", "m")
    (tmp_path / "results" / "analysis_m.json").write_text(json.dumps({"experimental": {}}),
                                                          encoding="utf-8")
    with pytest.raises(ValueError, match="no experimental family"):
        recall_family.read_registered(tmp_path, "results", "m")


def test_the_registered_decision_travels_with_every_entry():
    entries = recall_family.recall_entries(record(FIVE))
    for name in recall_family.GATED_TESTS:
        assert entries[name]["registered_decision"] == {"tested": False, "holds": False}
