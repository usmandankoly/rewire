"""The analyse stage builds the frame the tests need, or refuses (T1-T8).

The statistics themselves are tested elsewhere. What is tested here is the
join: that the label really is the human screening decision, that the strata
really are the registered frame's, that a video without a channel stops the
run rather than quietly leaving the bootstrap's clustering, and that the
counts on disk are checked against config/frame.yaml instead of assumed.
"""
import dataclasses
import json

import pandas as pd
import pytest

from rewire import config
from rewire.stages import analyse

REPO = config.REPO_ROOT
FRAME = config.load("frame")
ANALYSIS = config.load("analysis")


# ------------------------------------------------- what the registered frame says

def test_the_registered_strata_are_spelled_as_the_sample_spells_them():
    names = analyse.registered_strata(FRAME)
    assert len(names) == len(FRAME["table_1b"]["rows"]) == 27
    assert all(n == n.lower() for n in names), "the sample spells them in lower case"
    english = [n for n in names if n.endswith(":english")]
    local = [n for n in names if n.endswith(":local")]
    assert len(english) == 14 and len(local) == 13
    assert "canada:english" in names and "canada:local" in names, (
        "Canada is sampled in English and in French; the second is the local stratum")
    assert len(set(names)) == len(names), "a country may hold only one local stratum"


def test_the_registered_counts_are_read_from_the_frame_not_assumed():
    counts = analyse.registered_counts(FRAME, ANALYSIS)
    assert counts["strata"] == 27
    assert counts["positives"] == sum(int(row[4]) for row in FRAME["table_1b"]["rows"])
    assert counts["negatives"] == 27 * int(ANALYSIS["power"]["negatives_per_stratum"])
    # The grid is sized from this number, so the two must agree: 18,808 primary videos.
    assert counts["videos"] == counts["positives"] + counts["negatives"] == 18_808


# ------------------------------------------------------------ building the frame

def _write_study(tmp_path, sample: pd.DataFrame, master: pd.DataFrame):
    (tmp_path / "sample").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "raw" / "master").mkdir(parents=True, exist_ok=True)
    sample.to_csv(tmp_path / "sample" / "final_sample.csv", index=False)
    master.to_parquet(tmp_path / "data" / "raw" / "master" / "master.parquet", index=False)
    return {"sample": "sample/final_sample.csv", "master": "data/raw/master/master.parquet"}


def _tiny_frame_config(strata: list[str], positives: int, negatives_per_stratum: int):
    rows = []
    for name in strata:
        country, suffix = name.split(":")
        language = "English" if suffix == "english" else "Other"
        rows.append([country.title(), language, 0, 0, positives // len(strata), 0])
    frame = {"table_1b": {"rows": rows}}
    analysis = {"power": {"negatives_per_stratum": negatives_per_stratum}}
    return frame, analysis


def _sample_rows(strata, per_stratum_positives, per_stratum_negatives, tier="primary"):
    rows = []
    for stratum in strata:
        country = stratum.split(":")[0]
        for index in range(per_stratum_positives):
            rows.append({"tier": tier, "stratum": stratum, "country": country,
                         "video_id": f"{stratum}-p{index}", "arm": "positive",
                         "decision": "INCLUDE"})
        for index in range(per_stratum_negatives):
            rows.append({"tier": tier, "stratum": stratum, "country": country,
                         "video_id": f"{stratum}-n{index}", "arm": "negative",
                         "decision": "EXCLUDE"})
    return pd.DataFrame(rows)


def _master_for(sample: pd.DataFrame, missing: set[str] = frozenset()):
    return pd.DataFrame({"video_id": [v for v in sample["video_id"] if v not in missing],
                         "channel_id": [f"ch{index % 3}" for index, v
                                        in enumerate(sample["video_id"]) if v not in missing]})


def test_the_frame_is_built_with_the_label_the_channel_and_nothing_else(tmp_path):
    strata = ["alpha:english", "beta:local"]
    frame, analysis = _tiny_frame_config(strata, positives=4, negatives_per_stratum=3)
    sample = _sample_rows(strata, 2, 3)
    paths = _write_study(tmp_path, sample, _master_for(sample))
    videos, notes = analyse.videos_frame(tmp_path, paths, frame, analysis)
    assert list(videos.columns) == ["video_id", "stratum", "channel_id", "label", "country"]
    assert len(videos) == 10 and int(videos["label"].sum()) == 4
    assert videos["channel_id"].notna().all()
    assert any("agree" in note for note in notes)


def test_the_secondary_tier_is_left_out(tmp_path):
    """The secondary cell is a 28th stratum in the sample and no part of T1-T8."""
    strata = ["alpha:english", "beta:local"]
    frame, analysis = _tiny_frame_config(strata, positives=4, negatives_per_stratum=3)
    sample = pd.concat([_sample_rows(strata, 2, 3),
                        _sample_rows(["gamma:english"], 1, 1, tier="secondary")])
    paths = _write_study(tmp_path, sample, _master_for(sample))
    videos, _notes = analyse.videos_frame(tmp_path, paths, frame, analysis)
    assert len(videos) == 10 and "gamma:english" not in set(videos["stratum"])


def test_a_label_that_contradicts_the_screening_decision_stops_the_run(tmp_path):
    strata = ["alpha:english"]
    frame, analysis = _tiny_frame_config(strata, positives=2, negatives_per_stratum=3)
    sample = _sample_rows(strata, 2, 3)
    sample.loc[0, "decision"] = "EXCLUDE"          # arm says positive, the screener said no
    paths = _write_study(tmp_path, sample, _master_for(sample))
    with pytest.raises(ValueError, match="arm and decision disagree"):
        analyse.videos_frame(tmp_path, paths, frame, analysis)


def test_strata_that_are_not_the_registered_frame_stop_the_run(tmp_path):
    strata = ["alpha:english", "beta:local"]
    frame, analysis = _tiny_frame_config(strata, positives=4, negatives_per_stratum=3)
    sample = _sample_rows(strata + ["delta:local"], 2, 3)
    paths = _write_study(tmp_path, sample, _master_for(sample))
    with pytest.raises(ValueError, match="not the registered frame"):
        analyse.videos_frame(tmp_path, paths, frame, analysis)


def test_a_video_without_a_channel_stops_the_run(tmp_path):
    """Silently dropping it would take the video out of the bootstrap's clustering."""
    strata = ["alpha:english"]
    frame, analysis = _tiny_frame_config(strata, positives=2, negatives_per_stratum=3)
    sample = _sample_rows(strata, 2, 3)
    paths = _write_study(tmp_path, sample, _master_for(sample, missing={"alpha:english-n0"}))
    with pytest.raises(ValueError, match="no channel_id"):
        analyse.videos_frame(tmp_path, paths, frame, analysis)


def test_a_count_that_does_not_match_the_registered_frame_stops_the_run(tmp_path):
    strata = ["alpha:english"]
    frame, analysis = _tiny_frame_config(strata, positives=2, negatives_per_stratum=3)
    sample = _sample_rows(strata, 2, 4)            # one negative too many
    paths = _write_study(tmp_path, sample, _master_for(sample))
    with pytest.raises(ValueError, match=r"holds 6 videos and config/frame\.yaml registers 5"):
        analyse.videos_frame(tmp_path, paths, frame, analysis)


# -------------------------------------------------------------- completeness

def test_completeness_names_what_is_missing():
    videos = pd.DataFrame({"video_id": ["a", "b"], "stratum": ["s", "s"],
                           "channel_id": ["c", "c"], "label": [1, 0], "country": ["x", "x"]})
    prompts = sorted({spec[key] for spec in ANALYSIS["tests"].values()
                      for key in ("a", "b", "prompt") if key in spec})
    whole = pd.DataFrame(0.0, index=["a", "b"], columns=prompts)
    assert analyse.completeness(whole, videos, ANALYSIS) == []
    short = whole.drop(index=["b"])
    assert "no row in the scores" in analyse.completeness(short, videos, ANALYSIS)[0]
    fewer = whole.drop(columns=[prompts[0]])
    assert "prompts the scores do not hold" in analyse.completeness(fewer, videos, ANALYSIS)[0]


def test_every_prompt_the_tests_name_is_one_the_grid_runs():
    """A test naming a prompt the classification never sent could never be run."""
    from rewire.design.prompts import PROMPT_NAMES
    named = {spec[key] for spec in ANALYSIS["tests"].values()
             for key in ("a", "b", "prompt") if key in spec}
    assert named <= set(PROMPT_NAMES), sorted(named - set(PROMPT_NAMES))
    assert len(PROMPT_NAMES) == 8


# ------------------------------------------------------------------ the record

def test_the_record_keeps_every_field_the_result_carries():
    from rewire.stats.multiplicity import Decision
    from rewire.stats.tests import PairedResult
    result = PairedResult(estimate=0.1, low=0.0, high=0.2, p_value=0.01, null_value=0.0,
                          n_videos=10, n_channels=3, n_strata=2, reduced_replicates=0)
    payload = analyse._as_json({"recall": result, "p_value": 0.01,
                                "decision": Decision(0.01, 0.025, True, True)})
    assert payload["recall"] == dataclasses.asdict(result)
    assert set(payload["recall"]) >= {"n_videos", "n_channels", "n_strata", "reduced_replicates"}
    assert payload["decision"]["holds"] is True
    json.dumps(payload)                            # it must survive being written out


# ------------------------------------------- the stage's own entry point (main)
#
# Written after the stage's first real run. Every test above calls a function
# inside the stage; none called main(), so the line that prints a decision was
# reached for the first time on the Spark machine, by GPT-4o-mini, and raised
#
#   TypeError: unsupported format string passed to NoneType.__format__
#
# Holm's gatekeeping gives a test that was never performed no threshold at all.
# The statistics had already finished: the crash was in the printing, after
# eighteen seconds of work and before anything was written. That is the third
# defect of this shape in this project (an unimported alias in the preflight, an
# unassigned name in classify), so main() gets tests of its own here.

ALL_PROMPTS = ["plain", "definition", "definition_country", "full_rewire",
               "generic_guidance", "mismatched_cue", "wrong_country", "neutral_filler"]


def _write_config(tmp_path, strata: list[str], positives: int, negatives: int):
    """A whole configuration directory, the real tests with cheap replicates."""
    import yaml
    frame, _ = _tiny_frame_config(strata, positives=positives, negatives_per_stratum=negatives)
    analysis = json.loads(json.dumps(ANALYSIS))          # a copy, not the study's own settings
    analysis["bootstrap_replicates"] = 50
    analysis["bootstrap_chunk"] = 25
    analysis["permutations"] = 50
    analysis["power"]["negatives_per_stratum"] = negatives
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    files = {
        "paths": {"master": "data/raw/master/master.parquet", "sample": "sample/final_sample.csv",
                  "artifacts": "artifacts", "results": "results", "tables": "tables"},
        "study": {"seed": 20261119},
        "models": {"order": ["mock"], "classifiers": {"mock": {"api": "mock"}}},
        "frame": frame,
        "analysis": analysis,
    }
    for name, body in files.items():
        with open(tmp_path / "config" / f"{name}.yaml", "w", encoding="utf-8") as handle:
            yaml.safe_dump(body, handle, sort_keys=False)


def _write_scores(tmp_path, sample: pd.DataFrame, model: str, cue_and_control_agree: bool = True):
    """One score per video per prompt, for the main part with the transcript.

    With the cue file and the generic control scoring alike, the primary test
    has nothing to find, so it does not hold and T2-T6 are never performed --
    the state that crashed the stage.
    """
    rows = []
    for index, video in enumerate(sample["video_id"]):
        for prompt in ALL_PROMPTS:
            score = float(index % 2)
            if prompt == "generic_guidance" and not cue_and_control_agree:
                score = 0.0
            rows.append({"video_id": video, "part": "main", "input_mode": "with_transcript",
                         "prompt": prompt, "score": score})
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(tmp_path / "artifacts" / f"scores_{model}.parquet", index=False)


def _write_distances(tmp_path, strata: list[str]):
    (tmp_path / "measures").mkdir(parents=True, exist_ok=True)
    countries = sorted({s.split(":")[0] for s in strata})
    pd.DataFrame({"country": countries,
                  "cfst": [0.1 * (index + 1) for index in range(len(countries))]}
                 ).to_csv(tmp_path / "measures" / "cfst.csv", index=False)


def _tiny_study(tmp_path, strata=("alpha:english", "beta:local")):
    strata = list(strata)
    _write_config(tmp_path, strata, positives=4, negatives=3)
    sample = _sample_rows(strata, 2, 3)
    _write_study(tmp_path, sample, _master_for(sample))
    _write_scores(tmp_path, sample, "mock")
    _write_distances(tmp_path, strata)
    return sample


def test_main_prints_every_test_even_when_the_gate_closes_them(tmp_path, capsys):
    _tiny_study(tmp_path)
    try:
        code = analyse.main(["--root", str(tmp_path), "--models", "mock"])
    except TypeError as error:                      # the bug this test exists to catch
        pytest.fail("the stage crashed while reporting a decision that carries no "
                    f"threshold, which is what Holm gives an untested test: {error}")
    text = capsys.readouterr().out
    assert "RESULT:" in text
    for name in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"):
        assert f"    {name} " in text, f"{name} was not reported at all"
    assert text.count("not tested (the gate before it did not hold)") == 5, \
        "the primary test did not hold, so T2-T6 were not performed and must say so"
    assert "T1 Cue-file test" in text and "not held at 0.025" in text
    assert code == 1 and "the freeze does not hold" in text, \
        "this root has no freeze, and that alone should fail the run"


def test_main_writes_the_record_and_the_table(tmp_path, capsys):
    _tiny_study(tmp_path)
    analyse.main(["--root", str(tmp_path), "--models", "mock"])
    capsys.readouterr()
    record = tmp_path / "results" / "analysis_mock.json"
    assert record.is_file(), "the per-model record is written even when a gate closes the family"
    payload = json.loads(record.read_text(encoding="utf-8"))
    assert payload["experimental"]["T2"]["decision"]["tested"] is False
    assert payload["experimental"]["T2"]["decision"]["threshold"] is None, \
        "the record keeps the absent threshold as None; it is the printing that must cope"
    assert (tmp_path / "tables" / "table2_tests.csv").is_file()
    assert (tmp_path / "results" / "analysis_report.json").is_file()


def test_main_says_so_when_a_test_could_not_be_estimated(tmp_path, capsys):
    """T7 needs three distinct distances; one English stratum cannot give them."""
    _tiny_study(tmp_path)
    analyse.main(["--root", str(tmp_path), "--models", "mock"])
    text = capsys.readouterr().out
    t7 = [line for line in text.splitlines() if line.strip().startswith("T7 ")][0]
    assert "estimate none" in t7 and "P none" in t7
    assert "not estimable" in t7, \
        "a test that could not be run must not read as a test that was run and failed"
    t8 = [line for line in text.splitlines() if line.strip().startswith("T8 ")][0]
    assert "descriptive only" in t8


def test_an_untested_decision_reads_as_untested():
    from rewire.stats.multiplicity import Decision
    assert analyse._verdict(Decision(0.4, None, False, False), 0.4) == \
        "not tested (the gate before it did not hold)"
    assert analyse._verdict(Decision(0.001, 0.025, True, True), 0.001) == "held at 0.025"
    assert analyse._verdict(Decision(0.9, 0.025, True, False), 0.9) == "not held at 0.025"
    assert "not estimable" in analyse._verdict(Decision(1.0, 0.025, True, False), None), \
        "P = 1 standing in for a test that could not be run must be said out loud"
    with pytest.raises(TypeError):
        analyse._verdict(Decision(0.9, 0.025, True, False))     # the P value is not optional


def test_a_figure_that_does_not_exist_prints_as_none():
    assert analyse._number(None) == "none"
    assert analyse._number(float("nan")) == "none"
    assert analyse._number(0.0) == "+0.0000"
    assert analyse._number(0.0123, ".4g") == "0.0123"
