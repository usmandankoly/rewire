"""The one function that builds every prompt (matrix rows B01-B06, F03).

Methods, Prompts (Box 1); Supplementary Methods 5. Each of a video's eight
prompts is built from the same parts, separated by blank lines:

    task line
    definition                      prompts 2-8
    country framing                 prompts 3-8
    added block                     prompts 4-8
    Video: and the stored input
    output instruction

The builder receives only what a prompt may contain. It never sees the
reference label, the class of the stratum or the channel (Plan, Safeguards),
and it checks that the task line, video text and output instruction are
byte-identical across the eight prompts.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROMPT_NAMES = ("plain", "definition", "definition_country", "full_rewire",
                "generic_guidance", "mismatched_cue", "wrong_country", "neutral_filler")
WORDINGS = ("A", "B")
_SEPARATOR = "\n\n"


def load_templates(path: Path) -> dict:
    """Load and check prompts/templates.yaml."""
    with open(path, encoding="utf-8") as handle:
        templates = yaml.safe_load(handle)
    for key in ("labels", "task_line", "output_instruction", "definition",
                "country_framing", "knowledge_header", "guidance_header", "filler_header"):
        if key not in templates:
            raise ValueError(f"templates file lacks {key}")
    for key in ("definition", "country_framing", "knowledge_header"):
        if set(templates[key]) != set(WORDINGS):
            raise ValueError(f"{key} needs exactly the wordings A and B")
    return templates


@dataclass(frozen=True)
class VideoForPrompt:
    """Everything the builder may know about a video.

    The reference label, the stratum's class and the channel are deliberately
    not here: a prompt cannot depend on them.
    """
    video_id: str
    country: str          # display name used in prompt text
    alt_country: str      # the assigned alternative country's display name
    wording: str          # "A" or "B"
    input_text: str       # the stored model input (title, description, tags, transcript)


def added_block(header: str, items: list[str]) -> str:
    """A header line followed by the items, one per line, each starting with a hyphen."""
    if not items:
        raise ValueError("an added block needs at least one item")
    return "\n".join([header] + [f"- {item}" for item in items])


MANIPULATION_QUESTION = "Also answer this question: Which country, if any, do the instructions above name?"
MANIPULATION_KEY = "country_named"


def manipulation_output_instruction(templates: dict) -> str:
    """The registered output instruction with the manipulation check added.

    Supplementary Methods 4: "One sentence was added to the output instruction,
    with a matching key in the requested JSON". The sentence is
    MANIPULATION_QUESTION, fixed; the key is MANIPULATION_KEY, which the
    registered text describes but does not name. The requested form gains that
    key and the sentence follows, so a model reads the shape it must return
    before it reads the question about it. Everything else is byte-identical to
    the registered instruction, and the two labels keep their order.
    """
    instruction = templates["output_instruction"]
    marker = '"justification": "<one paragraph>"}'
    if marker not in instruction:
        raise AssertionError("the output instruction is not the registered one, so the "
                             "manipulation key cannot be placed in the requested JSON form")
    with_key = instruction.replace(
        marker, '"justification": "<one paragraph>", "' + MANIPULATION_KEY + '": "<country or none>"}', 1)
    return with_key + "\n" + MANIPULATION_QUESTION


def build_all(video: VideoForPrompt, templates: dict, cues: dict[str, list[str]],
              guidance_items: list[str], filler_items: list[str],
              output_instruction: str | None = None) -> dict[str, str]:
    """Build the video's eight prompts and check their shared parts.

    `cues` maps a country's display name to its cue items; `guidance_items`
    and `filler_items` are already cut to the video's country's matched length
    (first k items; Supplementary Methods 5, Length matching).

    `output_instruction` replaces the registered one for every one of the eight
    prompts at once, which is how the manipulation part asks its extra question.
    The byte-identity check below is unaffected: it holds that the instruction
    is the same across a video's eight prompts, whichever instruction that is.
    """
    if video.wording not in WORDINGS:
        raise ValueError(f"unknown wording {video.wording!r}")
    if video.alt_country == video.country:
        raise ValueError("the alternative country must differ from the video's country")
    task = templates["task_line"]
    output = templates["output_instruction"] if output_instruction is None else output_instruction
    definition = templates["definition"][video.wording]
    framing_own = templates["country_framing"][video.wording].format(country=video.country)
    framing_alt = templates["country_framing"][video.wording].format(country=video.alt_country)
    knowledge_own = templates["knowledge_header"][video.wording].format(country=video.country)
    knowledge_alt = templates["knowledge_header"][video.wording].format(country=video.alt_country)
    video_part = "Video:\n" + video.input_text

    blocks = {
        "full_rewire": added_block(knowledge_own, cues[video.country]),
        "generic_guidance": added_block(templates["guidance_header"], guidance_items),
        "mismatched_cue": added_block(knowledge_own, cues[video.alt_country]),
        "wrong_country": added_block(knowledge_alt, cues[video.alt_country]),
        "neutral_filler": added_block(templates["filler_header"], filler_items),
    }
    parts = {
        "plain": [task, video_part, output],
        "definition": [task, definition, video_part, output],
        "definition_country": [task, definition, framing_own, video_part, output],
        "full_rewire": [task, definition, framing_own, blocks["full_rewire"], video_part, output],
        "generic_guidance": [task, definition, framing_own, blocks["generic_guidance"], video_part, output],
        "mismatched_cue": [task, definition, framing_own, blocks["mismatched_cue"], video_part, output],
        "wrong_country": [task, definition, framing_alt, blocks["wrong_country"], video_part, output],
        "neutral_filler": [task, definition, framing_own, blocks["neutral_filler"], video_part, output],
    }
    for name in PROMPT_NAMES:                       # the shared parts are byte-identical
        these = parts[name]
        if these[0] != task or these[-1] != output or these[-2] != video_part:
            raise AssertionError(f"shared part differs in {name}")
    for part in (task, definition, framing_own, framing_alt, output, *blocks.values()):
        if _SEPARATOR in part:                      # a blank line would split a part in two
            raise AssertionError("a part other than the video text contains a blank line")
    return {name: _SEPARATOR.join(parts[name]) for name in PROMPT_NAMES}
