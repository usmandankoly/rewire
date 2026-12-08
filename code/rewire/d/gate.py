"""The cue-differentiation gate. READ ONLY: it measures files and decides pass or fail.

It runs BEFORE any evaluation call, so a cue file that is not measurably more
country-specific than the original is rewritten rather than evaluated. The rules
and their regular expressions are the ones the published audit of the ORIGINAL
files used, unchanged, so the two sets of scores are comparable and the
thresholds in config/rewire_d.yaml can be read against what the old files
scored.

Rule A  an item carrying a non-ASCII character or a quoted term, which is how a
        local-language word appears in these files.
Rule B  an item carrying at least one word that occurs in no other country's
        file, which needs no judgement about what counts as local.
Visual  an item whose subject is primarily visual or a filming practice, which
        the classifiers' text inputs may not carry.
"""
from __future__ import annotations

import re
import statistics

VISUAL = r"blurred|faces|filming|public space|scene|setting|visual|silent|consent|camera"
_LOCAL_TERM = re.compile(r"[^\x00-\x7f]|'[^']+'")
_WORD = re.compile(r"[a-z]+")
STOP = set("a an the and or of in to for with on at by vs is are as e g etc".split())


def words(items) -> set[str]:
    out: set[str] = set()
    for item in items:
        out.update(w for w in _WORD.findall(item.lower()) if w not in STOP and len(w) > 2)
    return out


def score(files: dict[str, list[str]]) -> dict[str, dict]:
    """Per country: how many of its items satisfy each rule."""
    if not files:
        raise ValueError("no cue files were given")
    vocabulary = {country: words(items) for country, items in files.items()}
    out = {}
    for country, items in files.items():
        others: set[str] = set()
        for other, vocab in vocabulary.items():
            if other != country:
                others |= vocab
        out[country] = {
            "items": len(items),
            "rule_a": sum(1 for s in items if _LOCAL_TERM.search(s)),
            "rule_b": sum(1 for s in items if words([s]) - others),
            "visual": sum(1 for s in items if re.search(VISUAL, s, re.I))}
    return out


def judge(scored: dict[str, dict], require: dict) -> tuple[bool, list[str], dict]:
    """Pass or fail, every failing file named with its score."""
    failures = []
    totals = {"items": sum(v["items"] for v in scored.values()),
              "visual": sum(v["visual"] for v in scored.values())}
    summary = {
        "countries": len(scored),
        "rule_a_median": statistics.median(v["rule_a"] for v in scored.values()),
        "rule_b_median": statistics.median(v["rule_b"] for v in scored.values()),
        "visual_share": totals["visual"] / totals["items"] if totals["items"] else 0.0,
        "files_below_rule_a_minimum": sorted(
            c for c, v in scored.items() if v["rule_a"] < require["rule_a_minimum_per_file"])}

    if summary["countries"] != require["countries"]:
        failures.append(f"{summary['countries']} cue file(s), not the required "
                        f"{require['countries']}")
    wrong_length = sorted(c for c, v in scored.items() if v["items"] != require["items_per_file"])
    if wrong_length:
        failures.append(f"{len(wrong_length)} file(s) do not hold exactly "
                        f"{require['items_per_file']} items: {wrong_length[:5]}")
    if summary["rule_a_median"] < require["rule_a_median"]:
        failures.append(f"rule-A median {summary['rule_a_median']:g}, below the required "
                        f"{require['rule_a_median']}")
    if summary["rule_b_median"] < require["rule_b_median"]:
        failures.append(f"rule-B median {summary['rule_b_median']:g}, below the required "
                        f"{require['rule_b_median']}")
    if summary["files_below_rule_a_minimum"]:
        failures.append(f"{len(summary['files_below_rule_a_minimum'])} file(s) carry fewer than "
                        f"{require['rule_a_minimum_per_file']} rule-A items: "
                        f"{summary['files_below_rule_a_minimum'][:5]}")
    if summary["visual_share"] > require["visual_share_at_most"]:
        failures.append(f"{summary['visual_share']:.0%} of items are visual or a filming "
                        f"practice, above the permitted {require['visual_share_at_most']:.0%}")
    return not failures, failures, summary
