"""The synthetic study and the mock model are repeatable and never real."""
import json

from rewire import config
from rewire.run import parse
from rewire.run.mock import MockModel

import synthetic

SMOKE = config.load("smoke")
SEED = config.load("study")["seed"]
LABELS = ("daily_life_vlog", "not_daily_life_vlog")


def test_sizes_follow_the_smoke_settings():
    study = synthetic.make_study(SMOKE, SEED)
    assert len(study.strata) == SMOKE["n_countries"] + SMOKE["n_double"] == 27
    per_stratum = SMOKE["positives_per_stratum"] + SMOKE["negatives_per_stratum"]
    assert len(study.videos) == len(study.strata) * per_stratum
    assert sum(study.truth.values()) == len(study.strata) * SMOKE["positives_per_stratum"]
    assert all(len(cues) == 10 for cues in study.cues.values())


def test_generation_is_repeatable_and_invented():
    first = synthetic.make_study(SMOKE, SEED)
    second = synthetic.make_study(SMOKE, SEED)
    assert first.videos == second.videos and first.cues == second.cues
    for video in first.videos:
        assert video["input_text"].startswith("Title: Synthetic")
        assert video["alt_country"] != video["country"]
    assert all(country.startswith("Country") for country in first.countries)


def test_some_channels_span_the_two_strata_of_a_country():
    study = synthetic.make_study(SMOKE, SEED)
    spanning = {video["channel"] for video in study.videos
                if not video["channel"].startswith(f"chan_{video['stratum']}_")}
    assert spanning, "the bootstrap's carry rule would go unexercised"


def test_mock_is_deterministic_and_parses():
    study = synthetic.make_study(SMOKE, SEED)
    model = MockModel("testmodel", SMOKE["mock"], study.truth, SEED)
    video = study.videos[0]["video_id"]
    first = model.answer(video, "plain", 0, 1, LABELS)
    assert first == model.answer(video, "plain", 0, 1, LABELS)
    assert parse.parse(first, LABELS).failure is None     # attempt 1 never fails transiently
    data = json.loads(first)
    assert data["label"] in LABELS and data["justification"]


def test_mock_plants_recall_and_false_positive_rates():
    study = synthetic.make_study(SMOKE, SEED)
    model = MockModel("testmodel", SMOKE["mock"], study.truth, SEED)
    positives = [v["video_id"] for v in study.videos if v["label"] == 1 and not model._always_invalid(v["video_id"])]
    negatives = [v["video_id"] for v in study.videos if v["label"] == 0 and not model._always_invalid(v["video_id"])]

    def rate(videos, prompt):
        answers = [json.loads(model.answer(video, prompt, 0, 1, LABELS))["label"] == LABELS[0]
                   for video in videos]
        return sum(answers) / len(answers)

    for prompt in ("full_rewire", "generic_guidance"):
        planted = SMOKE["mock"]["recall"][prompt]
        assert abs(rate(positives, prompt) - planted) < 0.05, prompt
    assert abs(rate(negatives, "full_rewire") - SMOKE["mock"]["false_positive"]) < 0.03


def test_mock_plants_failures():
    study = synthetic.make_study(SMOKE, SEED)
    model = MockModel("testmodel", SMOKE["mock"], study.truth, SEED)
    always_invalid = [v for v in study.videos if model._always_invalid(v["video_id"])]
    assert always_invalid, "no planted always-invalid video"
    for video in always_invalid[:3]:
        for attempt in range(SMOKE["attempts_cap"]):
            text = model.answer(video["video_id"], "plain", 0, attempt, LABELS)
            assert parse.parse(text, LABELS).failure is not None
    ordinary = [v["video_id"] for v in study.videos if not model._always_invalid(v["video_id"])]
    failures = [parse.parse(model.answer(video, "plain", 0, 0, LABELS), LABELS).failure
                for video in ordinary]
    share = sum(f is not None for f in failures) / len(failures)
    assert abs(share - SMOKE["mock"]["transient_failure"]) < 0.03
    kinds = {f for f in failures if f is not None}
    assert {"cut_off", "no_json", "empty"} <= kinds
