"""The preflight's video pool: videos outside the sample, with their inputs.

Supplementary Methods 4, Preflight. The preflight measures each endpoint
before the grid is run and must not touch the sample, so its videos come from
outside it:

* negatives: primary-stratum negatives at ranks beyond those the draw used,
  with a usable transcript;
* positives: frame positives of the study countries outside the 27 primary
  strata and the secondary cell, with a usable transcript.

Both conditions are read off the files that recorded them. The ranked files
(sample/ranked_negatives.csv, sample/ranked_positives.csv) hold the ranking
the draw used, so "beyond the ranks used" is rank greater than the largest
rank the sample holds in that stratum, and "outside the 27 strata" is a frame
positive of a study country that appears in no ranked file.

Nothing is substituted when a pool is short: the caller is told the counts and
stops. The chosen videos' inputs are assembled exactly as the study's inputs
are (rewire.data.inputs), and their wording and alternative country come from
the preflight's own random stream, so no sampled video's assignment changes.
"""
from __future__ import annotations

import pandas as pd

from rewire import rng
from rewire.data import frame_tables, inputs as inputs_module
from rewire.design.prompts import WORDINGS

STREAM = "preflight.assignments"


def ranks_used(sample: pd.DataFrame) -> pd.Series:
    """The largest negative rank the sample holds in each primary stratum."""
    primary = sample[(sample["tier"] == "primary") & (sample["decision"] == "EXCLUDE")]
    return primary.groupby("stratum")["rank"].max()


def negative_candidates(ranked_negatives: pd.DataFrame, sample: pd.DataFrame,
                        store, countries: set[str]) -> pd.DataFrame:
    """Primary negatives beyond the ranks used, with a usable transcript."""
    used = ranks_used(sample)
    sampled = set(sample["video_id"])
    rows = ranked_negatives[ranked_negatives["tier"] == "primary"].copy()
    rows = rows[~rows["video_id"].isin(sampled)]
    rows["rank_used_here"] = rows["stratum"].map(used)
    rows = rows[rows["rank_used_here"].notna() & (rows["rank"] > rows["rank_used_here"])]
    rows["country"] = rows["stratum"].str.split(":").str[0]
    rows = rows[rows["country"].str.lower().isin(countries)]
    return _with_transcript(rows.sort_values(["stratum", "rank"]), store, label=0)


def positive_candidates(master: pd.DataFrame, sample: pd.DataFrame, ranked_ids: set[str],
                        store, countries: set[str]) -> pd.DataFrame:
    """Frame positives of the study countries outside every ranked stratum."""
    in_frame = master[~frame_tables.is_duplicate(master)]
    rows = in_frame[in_frame["decision"] == "INCLUDE"].copy()
    rows = rows[rows["country"].str.lower().isin(countries)]
    rows = rows[~rows["video_id"].isin(set(sample["video_id"]) | ranked_ids)]
    rows = rows[["video_id", "country"]].drop_duplicates(subset="video_id")
    return _with_transcript(rows.sort_values("video_id"), store, label=1)


def _with_transcript(rows: pd.DataFrame, store, label: int) -> pd.DataFrame:
    """Keep the rows whose transcript file is usable, in the order given."""
    kept = []
    for row in rows.to_dict("records"):
        record = store.find(row["video_id"], row["country"])
        if record.status == "ok":
            kept.append({"video_id": row["video_id"], "country": row["country"], "label": label,
                         "transcript_status": record.status, "transcript_text": record.text})
    return pd.DataFrame(kept, columns=["video_id", "country", "label", "transcript_status",
                                       "transcript_text"])


def assignments(pool: pd.DataFrame, countries: list[str], seed: int) -> pd.DataFrame:
    """A wording and an alternative country for each preflight video.

    The preflight is not analysed, so these need only be fixed by the seed and
    never equal the video's own country: the wordings are split evenly and
    permuted, and each alternative is drawn from the other study countries.
    """
    stream = rng.stream(STREAM, seed)
    ordered = pool.sort_values("video_id").to_dict("records")
    n = len(ordered)
    wordings = [WORDINGS[index % len(WORDINGS)] for index in range(n)]
    wordings = [wordings[index] for index in stream.permutation(n)]
    rows = []
    for row, wording in zip(ordered, wordings):
        others = sorted(c for c in countries if c != row["country"].lower())
        if not others:
            raise ValueError("no alternative country is available")
        rows.append({"video_id": row["video_id"], "wording": wording,
                     "alt_country": others[int(stream.integers(len(others)))]})
    return pd.DataFrame(rows)


def input_rows(pool: pd.DataFrame, master: pd.DataFrame, encoding, study: dict) -> pd.DataFrame:
    """The inputs table of the pool, in the study's own input layout."""
    master_rows = master.set_index(["video_id", "country"]).to_dict("index")
    rows = []
    for row in pool.to_dict("records"):
        record = master_rows[(row["video_id"], row["country"])]
        tags, tags_parse = inputs_module.tags_text(record.get("tags"))
        text, n_tokens, was_cut = inputs_module.cut_transcript(
            row["transcript_text"], encoding, study["transcript_token_cut"])
        assembled = inputs_module.assemble(record.get("title"), record.get("description"), tags, text)
        rows.append({"video_id": row["video_id"], "country": row["country"], "label": row["label"],
                     "title": record.get("title"), "description": record.get("description"),
                     "tags": tags, "tags_parse": tags_parse, "transcript": text,
                     "transcript_status": row["transcript_status"], "transcript_tokens": n_tokens,
                     "transcript_cut": was_cut,
                     "input_sha256": inputs_module.sha256_text(assembled)})
    return pd.DataFrame(rows)
