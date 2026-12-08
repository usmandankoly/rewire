"""The transcript store, input assembly and the inputs stage (A05-A06)."""
from pathlib import Path

import pytest
from rewire import cli, config
from rewire.data import inputs, transcripts

import synthetic_frame

SMOKE = config.load("smoke")
SEED = config.load("study")["seed"]
REPO = Path(__file__).resolve().parents[1]


def encoding_or_none():
    try:
        import tiktoken
        return tiktoken.get_encoding(config.load("study")["transcript_token_limit_encoding"])
    except Exception:
        return None


def test_tags_text():
    assert inputs.tags_text('["a", "b c"]') == ("a, b c", "list_text")
    assert inputs.tags_text("['a', 'b']") == ("a, b", "list_text")
    assert inputs.tags_text(["x", "y"]) == ("x, y", "list")
    assert inputs.tags_text("plain, text") == ("plain, text", "raw")
    assert inputs.tags_text(None) == ("", "missing")


def test_assemble_layout_of_the_supplement():
    text = inputs.assemble("T", "D", "a, b", "spoken words")
    assert text == "Title: T\nDescription: D\nTags: a, b\nTranscript: spoken words"
    assert inputs.assemble(None, "", "", "") == "Title: \nDescription: \nTags: \nTranscript: "


class FakeEncoding:
    def encode(self, text, disallowed_special=()):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


def test_cut_transcript_records_the_cut():
    encoding = FakeEncoding()
    text = " ".join(f"w{i}" for i in range(10))
    kept, n, cut = inputs.cut_transcript(text, encoding, 4)
    assert (kept, n, cut) == ("w0 w1 w2 w3", 10, True)
    kept, n, cut = inputs.cut_transcript(text, encoding, 10)
    assert (kept, n, cut) == (text, 10, False)
    assert inputs.cut_transcript("", encoding, 4) == ("", 0, False)


@pytest.fixture(scope="module")
def inputs_root(tmp_path_factory):
    master, sample, study_config = synthetic_frame.build_frames(SMOKE, SEED)
    return synthetic_frame.write_root(tmp_path_factory.mktemp("rewire") / "REWIRE",
                                      master, sample, study_config, REPO, with_frame=True), sample


def test_transcript_store_statuses(inputs_root):
    root, sample = inputs_root
    store = transcripts.TranscriptStore(root / "data" / "raw" / "transcripts" / "positives")
    primary = sample[(sample["tier"] == "primary") & (sample["decision"] == "INCLUDE")]
    stratum = sorted(set(primary["stratum"]))[0]
    videos = primary[primary["stratum"] == stratum].to_dict("records")
    found = store.find(videos[0]["video_id"], videos[0]["country"])
    assert found.status == "ok"                          # file and manifest say ok...
    reconciled, disagreement = transcripts.reconcile(videos[0]["asr_status"], found)
    assert videos[0]["asr_status"] == "none" and disagreement is None
    assert reconciled.status == "no_speech"              # ...but the frozen sample's status wins
    assert reconciled.text == "" and reconciled.source is not None
    assert store.find(videos[1]["video_id"], videos[1]["country"]).status == "unrecorded"
    missing = transcripts.Transcript("x", "unrecorded", "", None, None, None)
    assert transcripts.reconcile("ok", missing)[1] is not None   # sample ok without a file is flagged
    ok = store.find(videos[2]["video_id"], videos[2]["country"])
    assert ok.status == "ok" and ok.language == "en" and ok.text.startswith("synthword")
    negative_store = transcripts.TranscriptStore(root / "data" / "raw" / "transcripts" / "negatives")
    negatives = sample[(sample["stratum"] == stratum) & (sample["decision"] == "EXCLUDE")].to_dict("records")
    assert negative_store.find(negatives[1]["video_id"], negatives[1]["country"]).status == "empty"
    assert negative_store.find(negatives[3]["video_id"], negatives[3]["country"]).status == "empty"
    assert negative_store.find(negatives[3]["video_id"], negatives[3]["country"]).reason == "age_restricted"


def test_inputs_stage_end_to_end(inputs_root, capsys):
    if encoding_or_none() is None:
        pytest.skip("o200k encoding not available here; exercised on the study machine")
    root, sample = inputs_root
    status = cli.main(["inputs", "--root", str(root)])
    printed = capsys.readouterr().out
    assert status == 0, printed
    assert "RESULT: PASSED" in printed
    import pandas as pd
    table = pd.read_parquet(root / "artifacts" / "inputs.parquet")
    assert len(table) == len(sample)
    assert (root / "artifacts" / "inputs.parquet.provenance.json").is_file()
    assert (root / "results" / "inputs_report.json").is_file()
    assert (root / "tables" / "table2_quality.csv").is_file()
    row = table[(table["tier"] == "primary") & (table["transcript_status"] == "ok")].iloc[0]
    rebuilt = inputs.assemble(row["title"], row["description"], row["tags"], row["transcript"])
    assert inputs.sha256_text(rebuilt) == row["input_sha256"]
    assert not row["transcript_cut"] and row["transcript_tokens"] > 0
    secondary = table[table["tier"] == "secondary"]
    assert (secondary["transcript"] == "").all()             # the cell is classified without transcripts
    statuses = table[(table["tier"] == "primary") & (table["label"] == 1)]["transcript_status"].value_counts()
    expectations = synthetic_frame.transcript_expectations(
        {"n_countries": SMOKE["n_countries"], "n_double": SMOKE["n_double"]})
    assert statuses.get("no_speech", 0) == expectations["positives_no_speech"]
    assert statuses.get("unrecorded", 0) == expectations["positives_unrecorded"]
