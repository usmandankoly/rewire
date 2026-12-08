"""Finds each sampled video's transcript file and its status (A06).

Supplementary Methods 3. Transcripts live under data/raw/transcripts/
{positives,negatives}/<country>/<video_id>.json, read-only. The per-country
manifest (_asr_manifest.csv) records videos the transcriber handled; where a
video has several rows, the last row wins. A primary video without a usable
transcript gets its status from file and manifest:

    ok          a file with non-empty transcript text, not recorded as no speech
    no_speech   the manifest or file records no speech (under 2% of the audio);
                a transcript file may exist but its text is not used
    empty       transcription ran and returned no text, reason recorded
    unrecorded  manifest status none, or no record at all: no recorded reason
                (the 348 positives)

The manifest's record outranks the presence of a file (A06), and the frozen
sample's asr_status outranks both: the sample is the finalisation's record.
The 35 positives recorded as no speech at the finalisation have a transcript
file and a manifest row saying ok; only the sample records their status, so
`reconcile` applies it.

Nothing here reads the master file, and no transcript text leaves the stage
except into the stored inputs.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

MANIFEST_NAME = "_asr_manifest.csv"
ID_COLUMNS = ("video_id", "videoid", "id", "video")
STATUS_COLUMNS = ("status", "asr_status", "result", "outcome")
REASON_COLUMNS = ("reason", "empty_reason", "error", "note", "detail")
NO_SPEECH_WORDS = ("no_speech", "no speech", "nospeech")
NONE_STATUSES = ("none", "missing", "not_run")
TEXT_KEYS = ("text",)
LANGUAGE_KEYS = ("language_code", "language", "lang")


@dataclass(frozen=True)
class Transcript:
    video_id: str
    status: str               # ok / no_speech / empty / unrecorded
    text: str                 # "" unless status is ok
    language: str | None
    source: str | None        # path of the file read, relative to the transcripts root
    reason: str | None        # as recorded, for the report


def folder_map(root: Path) -> dict[str, Path]:
    """Country folders by lowercase name, so the sample's casing need not match."""
    if not root.is_dir():
        raise ValueError(f"transcripts folder missing: {root}")
    return {child.name.lower(): child for child in root.iterdir() if child.is_dir()}


def read_manifest(folder: Path) -> tuple[dict[str, dict], list[str]]:
    """Rows of the folder's manifest by video id, last row winning."""
    path = folder / MANIFEST_NAME
    if not path.is_file():
        return {}, []
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        columns = [c.strip() for c in reader.fieldnames or []]
        id_column = next((c for c in columns if c.lower() in ID_COLUMNS), None)
        rows: dict[str, dict] = {}
        if id_column:
            for row in reader:
                key = (row.get(id_column) or "").strip()
                if key:
                    rows[key] = row
    return rows, columns


def _first(row: dict, names: tuple[str, ...]) -> str | None:
    for column, value in row.items():
        if column and column.strip().lower() in names and value and str(value).strip():
            return str(value).strip()
    return None


def _is_no_speech(*texts: str | None) -> bool:
    joined = " ".join(t.lower() for t in texts if t)
    return any(word in joined for word in NO_SPEECH_WORDS)


class TranscriptStore:
    """One class's transcripts: positives or negatives."""

    def __init__(self, root: Path):
        self.root = root
        self.folders = folder_map(root)
        self._manifests: dict[str, tuple[dict[str, dict], list[str]]] = {}

    def manifest(self, country: str) -> tuple[dict[str, dict], list[str]]:
        key = country.lower()
        if key not in self._manifests:
            folder = self.folders.get(key)
            self._manifests[key] = read_manifest(folder) if folder else ({}, [])
        return self._manifests[key]

    def manifest_columns(self) -> dict[str, list[str]]:
        return {country: columns for country, (rows, columns) in self._manifests.items() if columns}

    def find(self, video_id: str, country: str) -> Transcript:
        folder = self.folders.get(country.lower())
        rows, _ = self.manifest(country)
        row = rows.get(video_id, {})
        status_text = _first(row, STATUS_COLUMNS)
        reason = _first(row, REASON_COLUMNS)
        path = folder / f"{video_id}.json" if folder else None
        text, language, file_reason, source = "", None, None, None
        if path is not None and path.is_file():
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            text = str(next((data[k] for k in TEXT_KEYS if data.get(k)), "") or "").strip()
            language = next((str(data[k]) for k in LANGUAGE_KEYS if data.get(k)), None)
            file_reason = _first(data, REASON_COLUMNS)
            source = str(path.relative_to(self.root.parent))
        # The manifest's record outranks the file's presence.
        if _is_no_speech(status_text, reason, file_reason):
            return Transcript(video_id, "no_speech", "", language, source,
                              reason or status_text or file_reason)
        if text:
            return Transcript(video_id, "ok", text, language, source, file_reason or reason)
        if source is not None:                       # a file with no text
            return Transcript(video_id, "empty", "", language, source,
                              file_reason or reason or "transcription returned no text")
        if status_text and status_text.lower() in NONE_STATUSES and not reason:
            return Transcript(video_id, "unrecorded", "", None, None, None)
        if reason or status_text:
            return Transcript(video_id, "empty", "", None, None, reason or status_text)
        return Transcript(video_id, "unrecorded", "", None, None, None)


def reconcile(sample_status: str, record: Transcript) -> tuple[Transcript, str | None]:
    """Apply the frozen sample's asr_status to what the files and manifests say.

    Returns the transcript to use and, where sample and files disagree in a
    way the Methods do not describe, the name of the disagreement.
    """
    if sample_status == "ok":
        if record.status == "ok":
            return record, None
        return record, "sample says ok but no usable transcript was found"
    if record.status == "ok":
        # Recorded as no speech at the sample finalisation; the file's text is not used.
        return Transcript(record.video_id, "no_speech", "", record.language, record.source,
                          "recorded as no speech at the sample finalisation; transcript text not used"), None
    return record, None
