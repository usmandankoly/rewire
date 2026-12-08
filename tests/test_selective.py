"""The specificity-first family: it must test specificity, gate nothing, and claim nothing more."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from rewire.analysis import confirmatory, selective
from rewire.analysis.confirmatory import AGAINST, IN_FAVOUR, OBSERVED

SETTINGS = {"bootstrap_replicates": 300, "bootstrap_chunk": 150, "interval_level": 0.95,
            "alpha_one_sided": 0.025, "specificity_margin": 0.01,
            "min_distinct_distance_values": 3, "min_nonzero_language_gap": 7,
            "permutations": 200,
            "tests": {"X": {"name": "better", "a": "rich", "b": "lean", "family": "experimental",
                            "primary": True},
                      "Y": {"name": "worse", "a": "lean", "b": "rich", "family": "experimental"},
                      "T7": {"name": "cfst", "prompt": "lean", "family": "observational"}}}


def corpus(n_strata=6, per_stratum=40, rich_fa=0.05, lean_fa=0.30, rich_hit=0.55, lean_hit=0.85):
    rng = np.random.default_rng(1)
    rows, scores = [], []
    for s in range(n_strata):
        for i in range(per_stratum):
            label = 1 if i < per_stratum // 2 else 0
            vid = f"v{s}_{i}"
            rows.append({"video_id": vid, "stratum": f"{'ab'[s % 2]}{s}:english" if s % 2 == 0
                         else f"{'ab'[s % 2]}{s}:local", "channel_id": f"c{s}_{i % 10}",
                         "label": label})
            p_rich = rich_hit if label else rich_fa
            p_lean = lean_hit if label else lean_fa
            scores.append({"video_id": vid, "rich": float(rng.random() < p_rich),
                           "lean": float(rng.random() < p_lean)})
    videos = pd.DataFrame(rows)
    matrix = pd.DataFrame(scores).set_index("video_id")
    return videos, matrix


def built(**kwargs):
    videos, matrix = corpus(**kwargs)
    specs = {k: v for k, v in SETTINGS["tests"].items() if v["family"] == "experimental"}
    per_class = confirmatory._class_tables(videos, matrix, SETTINGS, 7)
    return videos, matrix, specs, per_class


def test_the_decision_follows_specificity_and_not_recall():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    # X is the arm with far better specificity and worse recall: it must hold.
    assert out["X"]["specificity"].estimate > 0.2
    assert out["X"]["recall"].estimate < 0
    assert out["X"]["decision"].holds
    # Y is the same comparison reversed: specificity falls, recall rises, so it must not.
    assert out["Y"]["specificity"].estimate < 0
    assert out["Y"]["recall"].estimate > 0
    assert not out["Y"]["decision"].holds


def test_the_p_value_reported_is_the_specificity_one():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    for name in specs:
        assert out[name]["p_value"] == out[name]["specificity"].p_value
        assert out[name]["p_value"] != out[name]["recall"].p_value or \
            out[name]["specificity"].p_value == out[name]["recall"].p_value


def test_the_null_is_superiority_at_zero_not_the_registered_margin():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    assert selective.SPECIFICITY_NULL == 0.0
    for name in specs:
        assert out[name]["specificity"].null_value == 0.0
        # the registered rule used -margin; the revised one must not
        assert out[name]["specificity"].null_value != -SETTINGS["specificity_margin"]


def test_the_registered_gate_is_applied_not_an_ungated_holm():
    """T1 first; the rest enter Holm only if it holds. The registration's own sequence."""
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    assert out["X"]["decision"].holds            # the primary holds on specificity
    assert out["Y"]["decision"].tested is True   # so the gate opened and Y was tested
    assert out["Y"]["decision"].threshold is not None


def test_a_failing_primary_shuts_the_gate_on_the_rest():
    # reverse the arms so the primary's specificity difference is negative
    specs = {"X": {"name": "primary", "a": "lean", "b": "rich", "family": "experimental",
                   "primary": True},
             "Y": {"name": "other", "a": "rich", "b": "lean", "family": "experimental"}}
    videos, matrix = corpus()
    per_class = confirmatory._class_tables(videos, matrix, SETTINGS, 7)
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    assert not out["X"]["decision"].holds
    assert out["Y"]["decision"].tested is False   # never formally tested
    assert not out["Y"]["decision"].holds


def test_a_family_with_no_primary_is_refused_rather_than_silently_ungated():
    specs = {"Y": {"name": "other", "a": "rich", "b": "lean", "family": "experimental"}}
    videos, matrix = corpus()
    per_class = confirmatory._class_tables(videos, matrix, SETTINGS, 7)
    with pytest.raises(ValueError, match="primary"):
        selective.family(per_class, specs, SETTINGS, OBSERVED)


def test_the_across_model_rule_is_the_registered_one():
    four = {"a": True, "b": True, "c": True, "d": True}
    assert selective.across_models(four, 3)["general"] is True
    assert selective.across_models({**four, "d": False}, 3)["general"] is False
    # holding everywhere but in too few classifiers is still not a general claim
    assert selective.across_models({"a": True, "b": True}, 3)["general"] is False
    assert "every confirmatory classifier" in selective.across_models(four, 3)["rule"]


def test_the_across_model_minimum_comes_from_config_and_not_from_the_code():
    import inspect
    import yaml
    from pathlib import Path as _P
    signature = inspect.signature(selective.across_models)
    assert signature.parameters["minimum"].default is inspect.Parameter.empty
    cfg = yaml.safe_load((_P(__file__).resolve().parents[1] / "config" / "analysis.yaml")
                         .read_text(encoding="utf-8"))
    assert cfg["across_models_minimum"] == 3


def test_the_across_model_rule_refuses_an_empty_set():
    with pytest.raises(ValueError, match="no classifier"):
        selective.across_models({}, 3)


def test_both_missing_output_bounds_are_computed():
    _, _, specs, per_class = built()
    bounds = selective.bounded(per_class, specs, SETTINGS)
    assert set(bounds) == {AGAINST, IN_FAVOUR}
    for mode in (AGAINST, IN_FAVOUR):
        assert set(bounds[mode]) == set(specs)


def test_every_result_carries_the_revised_label_and_its_limit():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    for name in specs:
        assert "not registered" in out[name]["basis"]
        assert "no recall margin is prespecified" in out[name]["limit"]


def test_stratum_specificity_reads_an_unanswered_call_the_opposite_way_from_recall():
    videos = pd.DataFrame({"video_id": ["a", "b"], "stratum": ["s", "s"],
                           "channel_id": ["c", "c"], "label": [0, 0]})
    matrix = pd.DataFrame({"p": [0.0, np.nan]}, index=["a", "b"])
    observed = selective.stratum_specificity(videos, matrix, "p", None)
    against = selective.stratum_specificity(videos, matrix, "p", 1.0)
    in_favour = selective.stratum_specificity(videos, matrix, "p", 0.0)
    assert observed["s"] == pytest.approx(1.0)
    assert against["s"] == pytest.approx(0.5)      # read as a false alarm: worse
    assert in_favour["s"] == pytest.approx(1.0)
    assert against["s"] < in_favour["s"]


def test_alongside_reports_the_cost_at_every_prevalence():
    _, _, specs, per_class = built()
    out = selective.family(per_class, specs, SETTINGS, OBSERVED)
    levels = {"rich": {"recall": 0.55, "specificity": 0.95},
              "lean": {"recall": 0.85, "specificity": 0.70}}
    extra = selective.alongside(out["X"], levels, specs["X"], [0.01, 0.078], 1000)
    assert extra["recall_difference"] < 0
    for key in ("reviewed_change@0.01", "found_change@0.01", "precision_change@0.01",
                "reviewed_change@0.078", "found_change@0.078", "precision_change@0.078"):
        assert key in extra
    assert extra["reviewed_change@0.078"] < 0      # a more selective arm shortens the queue
    assert extra["found_change@0.078"] < 0         # and finds fewer


def test_the_observational_specificity_pair_is_named_apart_from_the_registered_one():
    videos, matrix = corpus()
    countries = sorted({s.split(":")[0] for s in videos["stratum"]})
    distance = pd.Series(np.linspace(0.1, 0.9, len(countries)), index=countries)
    out = selective.observational_specificity(videos, matrix, distance, SETTINGS, 7)
    assert set(out) == {"T7s", "T8s"}
    assert "specificity" in out["T7s"]["name"].lower()
    assert "not registered" in out["T7s"]["basis"]


def test_the_module_states_that_it_cannot_establish_the_trade_is_worth_making():
    text = " ".join(selective.__doc__.split())
    assert "CANNOT establish that the trade" in text
    assert "no recall margin" in text.lower()
    assert "GATEKEEPING SEQUENCE" in text
    assert "only the endpoint" in text.lower()



def test_the_basis_label_does_not_contradict_the_gate_it_applies():
    """Module 48 was ungated and said so. This one is gated and must not keep that wording."""
    assert "not gated" not in selective.BASIS
    assert "T1 gate" in selective.BASIS
    assert "registered testing procedure is kept" in selective.BASIS
    assert "not registered" in selective.BASIS      # the endpoint still is not


def test_the_multiplicity_label_describes_the_gate_rather_than_a_flat_holm():
    text = selective.MULTIPLICITY.format(alpha=0.025, k=5)
    assert "no gate" not in text
    assert "decided first" in text and "only if it holds" in text
    assert "Holm over the remaining 5" in text


def test_the_stage_records_the_multiplicity_label_it_actually_used():
    from rewire.stages import selective as stage
    source = Path(stage.__file__).read_text(encoding="utf-8")
    assert "selective.MULTIPLICITY.format(" in source
    assert "no gate" not in source


def test_no_label_anywhere_in_the_module_still_says_ungated():
    for module in (selective, __import__("rewire.stages.selective", fromlist=["x"])):
        text = Path(module.__file__).read_text(encoding="utf-8")
        assert "NO GATE" not in text
        assert "no gate" not in text
