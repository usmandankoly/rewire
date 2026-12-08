"""Assembles, cuts, checksums and stores each model input (A05-A06).

Supplementary Methods 3, Input. Each video's input is assembled once in the
fixed layout, the transcript cut at the token limit (o200k) with the cut
recorded, and the SHA-256 of the input stored. The secondary cell's inputs
are built the same way with the transcript left empty. The context-limit
check against each classifier runs at the budget stage, where the model
configuration lives.
"""
from __future__ import annotations

import ast
import hashlib
import json

import pandas as pd

from . import quality


def tags_text(raw) -> tuple[str, str]:
    """The tags as a comma-separated string, and how the stored value parsed.

    The master stores tags as list text; a value that parses as a list is
    joined with commas, anything else is used as it is.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "", "missing"
    if isinstance(raw, (list, tuple)):
        return ", ".join(str(t).strip() for t in raw), "list"
    text = str(raw).strip()
    if text.startswith("[") and text.endswith("]"):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
                if isinstance(parsed, list):
                    return ", ".join(str(t).strip() for t in parsed), "list_text"
            except (ValueError, SyntaxError):
                continue
    return text, "raw"


def assemble(title, description, tags: str, transcript: str) -> str:
    """The stored input layout of Supplementary Methods 3."""
    def clean(value) -> str:
        return "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    return (f"Title: {clean(title)}\n"
            f"Description: {clean(description)}\n"
            f"Tags: {tags}\n"
            f"Transcript: {transcript}")


def cut_transcript(text: str, encoding, limit: int) -> tuple[str, int, bool]:
    """The transcript, cut at `limit` tokens; its full token count; whether cut."""
    if not text:
        return "", 0, False
    tokens = encoding.encode(text, disallowed_special=())
    if len(tokens) <= limit:
        return text, len(tokens), False
    return encoding.decode(tokens[:limit]), len(tokens), True


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_row(video: dict, master_row: dict, transcript, encoding, settings: dict) -> dict:
    """One row of the inputs table (fields of the Methods' data specification)."""
    secondary = video["tier"] == "secondary"
    tags, tags_parse = tags_text(master_row.get("tags"))
    used_text = "" if secondary else transcript.text
    cut_text, n_tokens, was_cut = cut_transcript(used_text, encoding, settings["transcript_token_cut"])
    input_text = assemble(master_row.get("title"), master_row.get("description"), tags, cut_text)
    q = settings["transcript_quality"]
    return {
        "video_id": video["video_id"], "country": video["country"], "stratum": video["stratum"],
        "tier": video["tier"], "label": 1 if video["decision"] == "INCLUDE" else 0,
        "channel_id": master_row["channel_id"],
        "title": master_row.get("title"), "description": master_row.get("description"),
        "tags": tags, "tags_parse": tags_parse,
        "transcript": cut_text,
        "transcript_status": video["asr_status"] if secondary else transcript.status,
        "transcript_tokens": n_tokens, "transcript_cut": was_cut,
        "transcript_lang": transcript.language,
        "words": quality.word_count(transcript.text, transcript.language, q),
        "quality": quality.quality_category(transcript.status, transcript.text, transcript.language, q),
        "duration_s": video.get("duration_s"),
        "length_class": quality.length_class(video.get("duration_s"), settings["length_classes"]),
        "N_h": video["N_h"], "rank": video["rank"], "decision_source": video["decision_source"],
        "input_sha256": sha256_text(input_text),
    }
