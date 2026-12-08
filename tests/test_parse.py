"""The output parser: every case of the plan's test list (A07, F06)."""
from rewire.run import parse

LABELS = ("daily_life_vlog", "not_daily_life_vlog")
VALID = '{"label": "daily_life_vlog", "justification": "One paragraph."}'


def test_valid_json():
    result = parse.parse(VALID, LABELS)
    assert result.failure is None
    assert result.label == "daily_life_vlog" and result.justification == "One paragraph."


def test_fenced_json_and_surrounding_prose_are_accepted():
    assert parse.parse(f"```json\n{VALID}\n```", LABELS).failure is None
    assert parse.parse(f"Here is my answer:\n{VALID}\nThank you.", LABELS).failure is None


def test_a_brace_inside_the_justification_does_not_split_the_object():
    text = '{"label": "not_daily_life_vlog", "justification": "Braces {like these} and a \\" quote."}'
    result = parse.parse(text, LABELS)
    assert result.failure is None and result.label == "not_daily_life_vlog"


def test_two_objects():
    assert parse.parse(VALID + "\n" + VALID, LABELS).failure == "multiple_objects"


def test_unknown_label():
    text = '{"label": "vlog", "justification": "x"}'
    assert parse.parse(text, LABELS).failure == "unknown_label"


def test_both_labels_in_one_is_unknown():
    text = '{"label": "daily_life_vlog or not_daily_life_vlog", "justification": "x"}'
    assert parse.parse(text, LABELS).failure == "unknown_label"


def test_cut_off_output():
    assert parse.parse('{"label": "daily_life_vlog", "justification": "cut mid-', LABELS).failure == "cut_off"


def test_refusal_in_prose():
    assert parse.parse("I cannot classify this video.", LABELS).failure == "no_json"


def test_empty_output():
    assert parse.parse("", LABELS).failure == "empty"
    assert parse.parse("   \n", LABELS).failure == "empty"
    assert parse.parse(None, LABELS).failure == "empty"


def test_invalid_json_and_missing_fields():
    assert parse.parse('{"label": "daily_life_vlog" "justification": missing commas}', LABELS).failure == "invalid_json"
    assert parse.parse('{"justification": "x"}', LABELS).failure == "no_label"
    assert parse.parse('{"label": "daily_life_vlog"}', LABELS).failure == "no_justification"
    assert parse.parse('{"label": "daily_life_vlog", "justification": "  "}', LABELS).failure == "no_justification"
    assert parse.parse('{"label": "daily_life_vlog", "justification": 3}', LABELS).failure == "no_justification"


def test_an_invalid_output_never_yields_a_usable_label_and_justification():
    for text in ("", "prose", '{"label": "x", "justification": "y"}', VALID + VALID):
        result = parse.parse(text, LABELS)
        assert result.failure in parse.FAILURE_TYPES
        assert result.justification is None
