"""Did the models read the country the prompt named? (Supplementary Methods 4)

  "An answer is normalised and matched against the expected country's name and
   a fixed list of aliases. It is correct only if it names the expected country
   and no other; where none is expected, an empty answer, 'none' or 'no
   country' is correct. The expected answer is none for the plain and
   definition-only prompts, the alternative country for the wrong-country
   prompt, and the video's country for the other five. Accuracy is reported
   per prompt and model, and the check excludes nothing from any analysis."

Every clause of that is implemented here and nowhere else.

  normalised        lower case, punctuation dropped, whitespace collapsed.
  aliases           config/country_aliases.yaml, fixed before any answer
                    existed. A country's own display name always counts.
  and no other      every one of the study's countries is matched against the
                    answer, and the answer is correct only when the set of
                    countries it names is exactly the expected one. An answer
                    naming two countries is wrong even if one of them is right.
  none expected     the whole normalised answer must be one of the recorded
                    no-country answers, so "none of Japan's regions" is not
                    read as "none".
  excludes nothing  an answer that is absent, unmatched, said_none or wrong is
                    counted and reported. No call, video or classification is
                    dropped, and nothing here feeds a test.

An answer naming a country outside the study's seventeen cannot be told from
one naming no country: both match nothing. Such answers are counted incorrect
and reported as `unmatched` rather than as "no country", and this limit is
stated rather than hidden.

An answer that states no country was named, where one was, is NOT ambiguous in
that way, and is reported as `said_none`. Pooling it with `unmatched` would
report "we could not read this" about an answer that was read perfectly well:
on 20 November 2026, 135 of 195 answers labelled unmatched were the word
"none", 70 of them from one model under one prompt, which made a definite and
interesting failure look like a limitation of this matcher. Accuracy -- correct
over n -- is identical either way; only the reporting changes.

Matrix rows: none. This is the registered manipulation check, not a test.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

NONE_EXPECTED = "none"
ABSENT, UNMATCHED, CORRECT, WRONG = "absent", "unmatched", "correct", "wrong"
SAID_NONE = "said_none"
# The order the outcomes are reported in: correct first, then the three ways of
# being incorrect, then no answer at all.
OUTCOMES = (CORRECT, WRONG, SAID_NONE, UNMATCHED, ABSENT)


def normalise(text: str | None) -> str:
    """Lower case, accents folded, punctuation dropped, whitespace collapsed."""
    if text is None:
        return ""
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    folded = folded.lower().replace("'", "").replace("’", "")
    folded = re.sub(r"[^a-z0-9]+", " ", folded)
    return " ".join(folded.split())


def _phrases(aliases: dict, country: str) -> list[str]:
    """A country's own name first, then its recorded aliases, longest first.

    Longest first so that "mainland china" is found before "china" and the
    match is attributed once.
    """
    names = [country] + list(aliases["countries"].get(country, []))
    return sorted({normalise(name) for name in names if normalise(name)}, key=len, reverse=True)


def countries_named(answer: str | None, aliases: dict) -> set[str]:
    """Which of the study's countries this answer names.

    A phrase matches only on whole words, so "india" is not found inside
    "indian ocean trade" by accident of letters, and "iran" is not found inside
    "iranian" except through the alias list, which carries the adjectival form
    deliberately.
    """
    text = normalise(answer)
    if not text:
        return set()
    found = set()
    for country in aliases["countries"]:
        for phrase in _phrases(aliases, country):
            # A trailing s on the last word is allowed, so a possessive answer --
            # "Japan's", which normalises to "japans" -- names Japan. Without it
            # such an answer matched nothing and was reported as naming no
            # country at all, which is a different and wronger thing.
            if re.search(r"(?:^| )" + re.escape(phrase) + r"s?(?:$| )", text):
                found.add(country)
                break
    return found


def says_no_country(answer: str | None, aliases: dict) -> bool:
    """Whether the whole answer reports that no country was named."""
    return normalise(answer) in {normalise(a) for a in aliases["no_country"]}


def expected_country(prompt: str, country: str, alt_country: str, settings: dict) -> str:
    """What this prompt should make the model name.

    From the registered rule, keyed off the prompt table in Supplementary
    Methods 5 rather than a list written out again here: a prompt with no
    country framing names none, the wrong-country prompt names the
    alternative, and every other prompt names the video's own country.
    """
    framing = settings["manipulation"]["framing"]
    if prompt not in framing:
        raise ValueError(f"config/analysis.yaml does not say which country {prompt!r} names")
    which = framing[prompt]
    if which == "none":
        return NONE_EXPECTED
    if which == "own":
        return country
    if which == "alternative":
        return alt_country
    raise ValueError(f"{prompt}: unknown expected country {which!r}")


@dataclass(frozen=True)
class Judgement:
    outcome: str                  # correct / wrong / unmatched / absent
    expected: str
    named: tuple[str, ...]


def judge(answer: str | None, expected: str, aliases: dict) -> Judgement:
    """One answer against what the prompt named.

    Three ways of being incorrect are kept apart, because they say different
    things about the model and only one of them is ambiguous:

      wrong       it named a country, and not the expected one.
      said_none   it stated that no country was named, while one was. This is
                  a definite answer and a definite failure to read the framing,
                  so it is not pooled with the ambiguous case below. An empty
                  answer is not counted here: writing nothing is not stating
                  that nothing was named. (Where no country IS expected, an
                  empty answer is correct, which Supplementary Methods 4
                  registers and which the branch above keeps.)
      unmatched   it named something this study's alias list does not hold, so
                  an off-study country cannot be told from an unreadable answer.

    All three are incorrect, so accuracy -- correct over n -- is the same
    however they are divided. The division is for reporting only.
    """
    if answer is None:
        return Judgement(ABSENT, expected, ())
    named = tuple(sorted(countries_named(answer, aliases)))
    if expected == NONE_EXPECTED:
        if says_no_country(answer, aliases):
            return Judgement(CORRECT, expected, named)
        return Judgement(WRONG if named else UNMATCHED, expected, named)
    if named == (expected,):
        return Judgement(CORRECT, expected, named)
    if named:
        return Judgement(WRONG, expected, named)
    if normalise(answer) and says_no_country(answer, aliases):
        return Judgement(SAID_NONE, expected, named)
    return Judgement(UNMATCHED, expected, named)


def accuracy(judgements: list[Judgement]) -> dict:
    """Counts and the share correct, with every outcome kept separate."""
    counts = {outcome: 0 for outcome in OUTCOMES}
    for judgement in judgements:
        counts[judgement.outcome] += 1
    total = sum(counts.values())
    return {"n": total, **counts,
            "accuracy": (counts[CORRECT] / total) if total else float("nan")}
