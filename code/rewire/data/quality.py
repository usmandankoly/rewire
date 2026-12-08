"""Word count, repetition measure, quality category and length class (A06, DS06-DS07).

Supplementary Methods 3, Transcript description. All thresholds come from the
`transcript_quality` and `length_classes` sections of config/study.yaml. The
categories are descriptive and remove no video.
"""
from __future__ import annotations

import re

_WHITESPACE = re.compile(r"\s+")


def uses_two_character_words(language: str | None, settings: dict) -> bool:
    """Chinese, Japanese, Korean and Thai count two characters as one word."""
    code = (language or "").lower().split("-")[0]
    return code in settings["two_character_languages"]


def word_count(text: str, language: str | None, settings: dict) -> int:
    """Words on whitespace; for the four scripts above, two characters per word."""
    if uses_two_character_words(language, settings):
        characters = len(_WHITESPACE.sub("", text))
        return (characters + 1) // 2
    return len(text.split())


def loop_share(text: str, language: str | None, settings: dict) -> float:
    """Share of n-grams that repeat an earlier n-gram of the same transcript.

    Word 4-grams, or character 8-grams for the two-character scripts. A text
    with no complete n-gram has share 0.
    """
    if uses_two_character_words(language, settings):
        units: list = list(_WHITESPACE.sub("", text))
        n = settings["character_ngram"]
    else:
        units = text.split()
        n = settings["word_ngram"]
    total = len(units) - n + 1
    if total <= 0:
        return 0.0
    seen: set = set()
    repeated = 0
    for i in range(total):
        gram = tuple(units[i:i + n])
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return repeated / total


def quality_category(status: str, text: str, language: str | None, settings: dict) -> str:
    """none / empty / loop / sparse / full, applied in this order (SM3)."""
    if status != "ok" or not text.strip():
        return "none"
    words = word_count(text, language, settings)
    if words < settings["empty_under_words"]:
        return "empty"
    if loop_share(text, language, settings) >= settings["loop_share_threshold"]:
        return "loop"
    if words < settings["sparse_under_words"]:
        return "sparse"
    return "full"


def length_class(duration_s: float | None, settings: dict) -> str:
    """Video-length class; zero or missing duration is its own class."""
    if duration_s is None or not duration_s > 0:
        return settings["unknown_name"]
    for bound, name in zip(settings["upper_bounds_s"], settings["names"]):
        if duration_s <= bound:
            return name
    return settings["over_name"]
