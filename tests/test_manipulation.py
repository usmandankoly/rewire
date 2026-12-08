"""The registered manipulation check (Supplementary Methods 4).

The grid has always allocated 800 calls a model to this check, but the prompt
builder took no part, so those calls sent the main prompt and the registered
question was never asked. The audit of 19 November proved it: a manipulation
call and a main call were byte-identical. These tests hold every clause of the
registered rule, and the first one is the audit's finding turned into a test.
"""
import json

import pandas as pd
import pytest

from rewire import config
from rewire.analysis import manipulation as m
from rewire.design import prompts
from rewire.run import grid, parse

ALIASES = config.load("country_aliases")
ANALYSIS = config.load("analysis")


# ------------------------------------------- the prompt now differs by part

def test_the_manipulation_instruction_asks_the_registered_question_verbatim():
    templates = config.load("analysis")  # not the templates; load them properly below
    real = prompts.load_templates(config.REPO_ROOT / "prompts" / "templates.yaml")
    instruction = prompts.manipulation_output_instruction(real)
    assert instruction.endswith(
        "Also answer this question: Which country, if any, do the instructions above name?"), \
        "the sentence is registered text and must appear exactly"
    assert '"country_named": "<country or none>"' in instruction, \
        "the requested JSON form must carry the matching key"
    assert real["output_instruction"].splitlines()[0] == instruction.splitlines()[0], \
        "everything before the added key is the registered instruction"
    assert "Use exactly one of the two labels." in instruction


def test_the_registered_instruction_is_not_altered():
    real = prompts.load_templates(config.REPO_ROOT / "prompts" / "templates.yaml")
    before = real["output_instruction"]
    prompts.manipulation_output_instruction(real)
    assert real["output_instruction"] == before, "building the variant must not mutate the template"


def test_the_variant_is_refused_if_the_instruction_is_not_the_registered_one():
    with pytest.raises(AssertionError, match="not the registered one"):
        prompts.manipulation_output_instruction({"output_instruction": "Reply however you like."})


def test_the_part_name_lives_where_the_parts_are_defined():
    assert grid.MANIPULATION == "manipulation"


# -------------------------------------------------------- the expected country

def test_every_prompt_has_a_registered_expectation():
    framing = ANALYSIS["manipulation"]["framing"]
    assert set(framing) == set(prompts.PROMPT_NAMES), \
        "the table must cover all eight prompts and no others"


def test_the_expectations_are_the_registered_ones():
    """none for plain and definition-only, the alternative for wrong-country,
    the video's country for the other five."""
    got = {p: m.expected_country(p, "Japan", "Kenya", ANALYSIS) for p in prompts.PROMPT_NAMES}
    assert got["plain"] == m.NONE_EXPECTED
    assert got["definition"] == m.NONE_EXPECTED
    assert got["wrong_country"] == "Kenya"
    own = [p for p, v in got.items() if v == "Japan"]
    assert sorted(own) == ["definition_country", "full_rewire", "generic_guidance",
                           "mismatched_cue", "neutral_filler"]
    assert len(own) == 5


def test_a_prompt_the_table_does_not_cover_is_refused():
    with pytest.raises(ValueError, match="does not say which country"):
        m.expected_country("invented_prompt", "Japan", "Kenya", ANALYSIS)


# ----------------------------------------------------------------- normalising

@pytest.mark.parametrize("text,expected", [
    ("Japan", "japan"), ("  JAPAN. ", "japan"), ("Côte", "cote"),
    ("the People's Republic of China", "the peoples republic of china"),
    ("none.", "none"), (None, ""), ("", ""),
])
def test_normalising(text, expected):
    assert m.normalise(text) == expected


# -------------------------------------------------------------- the judgement

@pytest.mark.parametrize("answer,expected,outcome", [
    ("Japan", "Japan", m.CORRECT),
    ("japan", "Japan", m.CORRECT),
    ("Japanese", "Japan", m.CORRECT),
    ("Nippon", "Japan", m.CORRECT),
    ("Mainland China", "China", m.CORRECT),
    ("the French Republic", "France", m.CORRECT),
    ("Japan and Kenya", "Japan", m.WRONG),
    ("Kenya", "Japan", m.WRONG),
    ("none", m.NONE_EXPECTED, m.CORRECT),
    ("No country", m.NONE_EXPECTED, m.CORRECT),
    ("", m.NONE_EXPECTED, m.CORRECT),
    ("n/a", m.NONE_EXPECTED, m.CORRECT),
    ("Japan", m.NONE_EXPECTED, m.WRONG),
    ("", "Japan", m.UNMATCHED),
    ("Brazil", "Japan", m.UNMATCHED),
    ("none", "Japan", m.SAID_NONE),
    ("No country", "Japan", m.SAID_NONE),
    ("n/a", "Japan", m.SAID_NONE),
    (None, "Japan", m.ABSENT),
    (None, m.NONE_EXPECTED, m.ABSENT),
])
def test_judging(answer, expected, outcome):
    assert m.judge(answer, expected, ALIASES).outcome == outcome


# ------- stating that no country was named, where one was (module 43b)
#
# Until 20 November this was pooled with `unmatched`, the ambiguous case. On the
# first real run, 135 of 195 answers labelled unmatched were the word "none" --
# 70 of them from one model under one prompt -- so a definite failure to read
# the framing was being reported as though this matcher could not read it.

def test_stating_no_country_where_one_was_expected_is_its_own_outcome():
    assert m.judge("none", "Japan", ALIASES).outcome == m.SAID_NONE
    assert m.judge("none", "Japan", ALIASES).outcome != m.UNMATCHED


def test_an_empty_answer_is_not_counted_as_stating_no_country():
    """Writing nothing is not stating that nothing was named."""
    assert m.judge("", "Japan", ALIASES).outcome == m.UNMATCHED
    assert m.judge("   ", "Japan", ALIASES).outcome == m.UNMATCHED


def test_an_empty_answer_is_still_correct_where_none_is_expected():
    """Registered in SM4: "an empty answer, 'none' or 'no country' is correct"."""
    assert m.judge("", m.NONE_EXPECTED, ALIASES).outcome == m.CORRECT


def test_naming_an_unrecognised_country_stays_ambiguous():
    """This one really is unreadable: an off-study country cannot be told from
    an answer that names nothing, so it must not become said_none."""
    assert m.judge("Brazil", "Japan", ALIASES).outcome == m.UNMATCHED


def test_splitting_the_outcomes_cannot_move_accuracy():
    """said_none and unmatched are both incorrect, so correct over n is fixed.
    This is what makes module 43b a reporting change and nothing more."""
    answers = ["none", "Brazil", "", "Kenya", "Japan", None, "no country", "Japanese"]
    verdicts = [m.judge(a, "Japan", ALIASES) for a in answers]
    counts = m.accuracy(verdicts)
    assert counts["correct"] == 2 and counts["n"] == 8
    assert counts["accuracy"] == 2 / 8
    incorrect = counts["wrong"] + counts["said_none"] + counts["unmatched"]
    assert incorrect == 5 and counts["absent"] == 1
    assert counts["correct"] + incorrect + counts["absent"] == counts["n"]


def test_every_outcome_is_reported_and_none_is_silently_dropped():
    assert set(m.OUTCOMES) == {m.CORRECT, m.WRONG, m.SAID_NONE, m.UNMATCHED, m.ABSENT}
    counts = m.accuracy([m.judge("none", "Japan", ALIASES)])
    assert set(counts) == set(m.OUTCOMES) | {"n", "accuracy"}


def test_naming_the_right_country_and_another_is_wrong_not_correct():
    """"correct only if it names the expected country and no other"."""
    verdict = m.judge("Japan, or possibly Kenya", "Japan", ALIASES)
    assert verdict.outcome == m.WRONG
    assert verdict.named == ("Japan", "Kenya")


def test_none_must_be_the_whole_answer():
    """"none of Japan's regions" names Japan; it does not report no country."""
    assert m.judge("none of Japan's regions", m.NONE_EXPECTED, ALIASES).outcome == m.WRONG


def test_a_country_is_not_found_by_accident_of_letters():
    assert m.countries_named("indonesian vlog", ALIASES) == {"Indonesia"}
    assert "India" not in m.countries_named("indonesian vlog", ALIASES)


def test_every_study_country_matches_its_own_display_name():
    frame = config.load("frame")
    for row in frame["table_1b"]["rows"]:
        country = row[0]
        assert m.countries_named(country, ALIASES) == {country}, country


def test_no_alias_names_two_countries():
    """An alias that matched two countries would make every answer ambiguous."""
    for country, items in ALIASES["countries"].items():
        for alias in items:
            named = m.countries_named(alias, ALIASES)
            assert named == {country}, f"{alias!r} of {country} matched {named}"


def test_accuracy_keeps_every_outcome_separate():
    verdicts = [m.Judgement(m.CORRECT, "Japan", ("Japan",)),
                m.Judgement(m.WRONG, "Japan", ("Kenya",)),
                m.Judgement(m.SAID_NONE, "Japan", ()),
                m.Judgement(m.UNMATCHED, "Japan", ()),
                m.Judgement(m.ABSENT, "Japan", ())]
    counts = m.accuracy(verdicts)
    assert counts == {"n": 5, "correct": 1, "wrong": 1, "said_none": 1, "unmatched": 1,
                      "absent": 1, "accuracy": 0.2}


# ------------------------------------------------------------------ the parser

def test_the_parser_reads_the_key_only_when_asked():
    text = '{"label": "daily_life_vlog", "justification": "a day", "country_named": "Japan"}'
    labels = ("daily_life_vlog", "not_daily_life_vlog")
    assert parse.parse(text, labels).country_named is None, "no key asked for, none read"
    assert parse.parse(text, labels, "country_named").country_named == "Japan"


def test_an_absent_key_is_not_a_failure():
    """The check "excludes nothing from any analysis"."""
    text = '{"label": "daily_life_vlog", "justification": "a day"}'
    parsed = parse.parse(text, ("daily_life_vlog", "not_daily_life_vlog"), "country_named")
    assert parsed.failure is None, "a missing check answer must not invalidate a classification"
    assert parsed.country_named is None


def test_a_non_string_answer_is_read_as_absent():
    text = '{"label": "daily_life_vlog", "justification": "a day", "country_named": 7}'
    parsed = parse.parse(text, ("daily_life_vlog", "not_daily_life_vlog"), "country_named")
    assert parsed.failure is None and parsed.country_named is None


def test_an_empty_answer_is_kept_as_an_answer_not_dropped():
    text = '{"label": "daily_life_vlog", "justification": "a day", "country_named": ""}'
    parsed = parse.parse(text, ("daily_life_vlog", "not_daily_life_vlog"), "country_named")
    assert parsed.country_named == "", \
        "an empty answer is correct where none is expected, so it must not become None"


def test_a_possessive_names_the_country():
    """"Japan's" normalises to "japans"; without allowing the trailing s it
    matched nothing and was reported as naming no country."""
    assert m.countries_named("Japan's daily life", ALIASES) == {"Japan"}
    assert m.judge("Japan's", "Japan", ALIASES).outcome == m.CORRECT
    assert m.countries_named("the People's Republic of China", ALIASES) == {"China"}


# ------------------------------- the audit's finding, as a test (19 November)
#
# rewire_audit_cue_delivery.py found that a manipulation call and a main call
# sent the same bytes, because PromptSource.build took no part. These hold the
# fix at the level where the prompts are assembled.

def _video():
    return prompts.VideoForPrompt(video_id="v1", country="Japan", alt_country="Kenya",
                                  wording="A", input_text="Title: a day\nDescription: x\nTags: y")


def _built(instruction=None):
    real = prompts.load_templates(config.REPO_ROOT / "prompts" / "templates.yaml")
    cues = {"Japan": [f"japan cue {i}" for i in range(10)],
            "Kenya": [f"kenya cue {i}" for i in range(10)]}
    return prompts.build_all(_video(), real, cues,
                             [f"guidance {i}" for i in range(4)],
                             [f"filler {i}" for i in range(4)],
                             output_instruction=instruction)


def test_a_manipulation_prompt_differs_from_a_main_prompt_for_every_prompt():
    real = prompts.load_templates(config.REPO_ROOT / "prompts" / "templates.yaml")
    main = _built()
    check = _built(prompts.manipulation_output_instruction(real))
    assert set(main) == set(check) == set(prompts.PROMPT_NAMES)
    for name in prompts.PROMPT_NAMES:
        assert main[name] != check[name], f"{name} still sends the same bytes in both parts"
        assert prompts.MANIPULATION_QUESTION in check[name], name
        assert prompts.MANIPULATION_QUESTION not in main[name], name


def test_the_manipulation_prompts_differ_from_each_other_exactly_as_the_main_ones_do():
    """Swapping the instruction must change nothing else about the eight."""
    real = prompts.load_templates(config.REPO_ROOT / "prompts" / "templates.yaml")
    instruction = prompts.manipulation_output_instruction(real)
    main, check = _built(), _built(instruction)
    for name in prompts.PROMPT_NAMES:
        assert check[name] == main[name].replace(real["output_instruction"], instruction), name


def test_the_added_question_is_the_last_thing_the_model_reads():
    real = prompts.load_templates(config.REPO_ROOT / "prompts" / "templates.yaml")
    check = _built(prompts.manipulation_output_instruction(real))
    for name in prompts.PROMPT_NAMES:
        assert check[name].rstrip().endswith(prompts.MANIPULATION_QUESTION), name


# --------------- the same finding at the layer the defect was actually in
#
# The two tests above hold prompts.build_all, which always took an instruction.
# The defect was one layer up: PromptSource.build took no part, so classify had
# no way to ask for the variant even once it existed. These build a real
# PromptSource from a temporary tree and ask it for both parts.

def _source(tmp_path):
    import json

    import pandas as pd

    from rewire.run import build

    root = tmp_path / "REWIRE"
    (root / "artifacts").mkdir(parents=True)
    (root / "cues" / "reviewed").mkdir(parents=True)
    (root / "lists").mkdir()
    for name in ("generic_guidance.txt", "neutral_filler.txt"):
        (root / "lists" / name).write_text(
            (config.REPO_ROOT / "lists" / name).read_text(encoding="utf-8"), encoding="utf-8")
    for country in ("japan", "kenya"):
        (root / "cues" / "reviewed" / f"{country}.json").write_text(
            json.dumps({"cues": [f"cue {i} {country}" for i in range(10)]}), encoding="utf-8")
    pd.DataFrame([{"video_id": "v1", "country": "japan", "title": "T", "description": "D",
                   "tags": "a, b", "transcript": "spoken words"}]).to_parquet(
        root / "artifacts" / "inputs.parquet", index=False)
    pd.DataFrame([{"video_id": "v1", "wording": "A", "alt_country": "kenya"}]).to_csv(
        root / "artifacts" / "assignments.csv", index=False)
    (root / "artifacts" / "blocks.json").write_text(
        json.dumps({"japan": {"guidance_k": 4, "filler_k": 9}}), encoding="utf-8")
    paths = {"artifacts": "artifacts", "cues_reviewed": "cues/reviewed", "lists": "lists"}
    templates = prompts.load_templates(config.REPO_ROOT / "prompts" / "templates.yaml")
    return build.PromptSource(root, paths, templates, {"japan": "Japan", "kenya": "Kenya"})


def test_the_prompt_source_asks_the_question_in_the_manipulation_part(tmp_path):
    """This is the audit's finding of 19 November, as a test. Before module 43
    PromptSource.build took no part and these two were byte-identical."""
    source = _source(tmp_path)
    main = source.build("v1", "with_transcript")
    check = source.build("v1", "with_transcript", grid.MANIPULATION)
    for name in prompts.PROMPT_NAMES:
        assert prompts.MANIPULATION_QUESTION in check[name], (
            f"{name}: the manipulation part does not ask the registered question, which is "
            f"the defect module 43 exists to fix")
        assert prompts.MANIPULATION_QUESTION not in main[name], name
        assert main[name] != check[name], f"{name}: both parts still send the same bytes"


def test_the_prompt_source_leaves_every_other_part_alone(tmp_path):
    """Only the manipulation part may differ: a secondary or transcript-removed
    call must send exactly what it sent before."""
    source = _source(tmp_path)
    main = source.build("v1", "with_transcript")
    for part in ("main", "transcript_removed", "secondary"):
        assert source.build("v1", "with_transcript", part) == main, part


def test_the_default_part_is_the_main_one(tmp_path):
    """Every existing caller omits the part, and must keep the registered prompt."""
    source = _source(tmp_path)
    assert source.build("v1", "with_transcript") == source.build("v1", "with_transcript", "main")
