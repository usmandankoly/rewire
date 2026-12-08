"""Parses a model output into label, justification and failure type (A07, F06).

Methods, Prompts: the output instruction requests a JSON object with a label,
one of the two fixed strings, and a one-paragraph justification. A call is
valid only if its output yields exactly one of the two labels and a non-empty
justification (decision G9). Anything else is recorded with a failure type and
scored as missing; it is never guessed at.

Accepted beyond the letter of the instruction: a JSON object wrapped in a
code fence or in surrounding prose, because fencing changes nothing about the
decision. Everything else fails.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

FAILURE_TYPES = ("empty", "no_json", "cut_off", "invalid_json", "multiple_objects",
                 "no_label", "unknown_label", "no_justification")


@dataclass(frozen=True)
class Parsed:
    """One parsed output. `failure` is None exactly when the output is valid.

    `country_named` is the manipulation check's answer, read only when a key is
    asked for. It is None when the key was absent, which is NOT a failure: the
    registered check "excludes nothing from any analysis", so a manipulation
    call that answers the label but omits the country is a valid
    classification whose check answer is simply missing, and the accuracy
    report counts it as incorrect rather than discarding the call.
    """
    label: str | None
    justification: str | None
    failure: str | None
    country_named: str | None = None


def _objects(text: str) -> list[tuple[str, bool]]:
    """Top-level {...} spans in the text, each with whether it is balanced.

    Braces inside JSON strings are skipped by tracking quotes and escapes, so
    a justification that contains a brace does not split the object.
    """
    spans: list[tuple[str, bool]] = []
    depth, start, in_string, escaped = 0, -1, False, False
    for position, character in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
        elif character == '"' and depth > 0:
            in_string = True
        elif character == "{":
            if depth == 0:
                start = position
            depth += 1
        elif character == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append((text[start:position + 1], True))
    if depth > 0:
        spans.append((text[start:], False))
    return spans


def parse(text: str | None, labels: tuple[str, str], country_key: str | None = None) -> Parsed:
    """Parse one output. `labels` is (positive, negative), the two fixed strings.

    `country_key`, when given, is read from the same object as the label. A
    value that is not a string is read as absent.
    """
    if text is None or not text.strip():
        return Parsed(None, None, "empty")
    spans = _objects(text)
    if not spans:
        return Parsed(None, None, "no_json")
    if len(spans) > 1:
        return Parsed(None, None, "multiple_objects")
    body, balanced = spans[0]
    if not balanced:
        return Parsed(None, None, "cut_off")
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return Parsed(None, None, "invalid_json")
    if not isinstance(data, dict) or "label" not in data:
        return Parsed(None, None, "no_label")
    label = data["label"]
    if label not in labels:
        return Parsed(None, None, "unknown_label")
    country = None
    if country_key is not None:
        answer = data.get(country_key)
        if isinstance(answer, str):
            country = answer
    justification = data.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        return Parsed(label, None, "no_justification", country)
    return Parsed(label, justification, None, country)
