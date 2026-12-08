"""The prompt builder: parts, byte-identity, and stored examples (B01-B06, F03)."""
from pathlib import Path

import pytest
from rewire import config
from rewire.design import lists, prompts

import synthetic

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = prompts.load_templates(ROOT / "prompts" / "templates.yaml")
SMOKE = config.load("smoke")
SEED = config.load("study")["seed"]
STUDY = synthetic.make_study(SMOKE, SEED)
GUIDANCE = lists.load_items(ROOT / "lists" / "generic_guidance.txt")[:SMOKE["k_items"]]
FILLER = lists.load_items(ROOT / "lists" / "neutral_filler.txt")[:SMOKE["k_items"]]


def build(video):
    return prompts.build_all(synthetic.for_prompt(video), TEMPLATES, STUDY.cues, GUIDANCE, FILLER)


def test_templates_hold_the_two_labels_in_order():
    assert TEMPLATES["labels"]["positive"] == "daily_life_vlog"
    assert TEMPLATES["labels"]["negative"] == "not_daily_life_vlog"
    instruction = TEMPLATES["output_instruction"]
    assert instruction.index("daily_life_vlog") < instruction.index("not_daily_life_vlog")


def test_each_prompt_holds_exactly_its_parts():
    video = STUDY.videos[0]
    built = build(video)
    definition = TEMPLATES["definition"][video["wording"]]
    framing_own = TEMPLATES["country_framing"][video["wording"]].format(country=video["country"])
    own_cue, alt_cue = STUDY.cues[video["country"]][0], STUDY.cues[video["alt_country"]][0]
    expectations = {         # prompt -> (has definition, has own framing, own cues, alt cues, guidance, filler)
        "plain": (False, False, False, False, False, False),
        "definition": (True, False, False, False, False, False),
        "definition_country": (True, True, False, False, False, False),
        "full_rewire": (True, True, True, False, False, False),
        "generic_guidance": (True, True, False, False, True, False),
        "mismatched_cue": (True, True, False, True, False, False),
        "wrong_country": (True, False, False, True, False, False),
        "neutral_filler": (True, True, False, False, False, True),
    }
    for name, (has_def, has_own_framing, own, alt, guidance, filler) in expectations.items():
        text = built[name]
        assert (definition in text) == has_def, name
        assert (framing_own in text) == has_own_framing, name
        assert (own_cue in text) == own, name
        assert (alt_cue in text) == alt, name
        assert (GUIDANCE[0] in text) == guidance, name
        assert (FILLER[0] in text) == filler, name
        assert TEMPLATES["task_line"] in text and video["input_text"] in text, name


def test_shared_parts_are_byte_identical_across_the_eight_prompts():
    for video in STUDY.videos[:8]:
        built = build(video)
        task = TEMPLATES["task_line"]
        output = TEMPLATES["output_instruction"]
        video_part = "Video:\n" + video["input_text"]
        for text in built.values():
            assert text.startswith(task + "\n\n") and text.endswith("\n\n" + output)
            assert "\n\n" + video_part + "\n\n" in text


def test_wrong_country_names_the_alternative_in_framing_and_header():
    video = STUDY.videos[0]
    built = build(video)
    framing_alt = TEMPLATES["country_framing"][video["wording"]].format(country=video["alt_country"])
    header_alt = TEMPLATES["knowledge_header"][video["wording"]].format(country=video["alt_country"])
    assert framing_alt in built["wrong_country"] and header_alt in built["wrong_country"]
    assert video["country"] not in built["wrong_country"].replace(video["input_text"], "")
    header_own = TEMPLATES["knowledge_header"][video["wording"]].format(country=video["country"])
    assert header_own in built["mismatched_cue"]            # own header, the other country's cues


def test_builder_never_sees_label_stratum_class_or_channel():
    fields = set(prompts.VideoForPrompt.__dataclass_fields__)
    assert fields == {"video_id", "country", "alt_country", "wording", "input_text"}


def test_builder_refuses_bad_input():
    video = synthetic.for_prompt(STUDY.videos[0])
    with pytest.raises(ValueError):
        prompts.build_all(video.__class__(**{**video.__dict__, "wording": "C"}),
                          TEMPLATES, STUDY.cues, GUIDANCE, FILLER)
    with pytest.raises(ValueError):
        prompts.build_all(video.__class__(**{**video.__dict__, "alt_country": video.country}),
                          TEMPLATES, STUDY.cues, GUIDANCE, FILLER)
    with pytest.raises(ValueError):
        prompts.added_block("Header:", [])


def test_stored_examples_for_one_video_under_all_prompts_and_both_wordings():
    """The examples are stored in tests/fixtures/prompt_examples.txt for inspection."""
    video = dict(STUDY.videos[0])
    pieces = []
    for wording in prompts.WORDINGS:
        built = prompts.build_all(synthetic.for_prompt({**video, "wording": wording}),
                                  TEMPLATES, STUDY.cues, GUIDANCE, FILLER)
        for name in prompts.PROMPT_NAMES:
            pieces.append(f"==== wording {wording} | {name} ====\n{built[name]}\n")
    stored = (Path(__file__).parent / "fixtures" / "prompt_examples.txt").read_text(encoding="utf-8")
    assert stored == "".join(pieces)
