"""The freeze and amendment log, the seeded subsets and the budget arithmetic."""
import json
from pathlib import Path

import pandas as pd
import pytest
from rewire import cli, config, freeze
from rewire.design import subsets
from rewire.design.prompts import PROMPT_NAMES

import synthetic_frame

REPO = Path(__file__).resolve().parents[1]
SMOKE = config.load("smoke")
SEED = config.load("study")["seed"]


def minimal_root(tmp_path: Path) -> Path:
    root = tmp_path / "REWIRE"
    for name in freeze.REQUIRED:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"content of {name}\n", encoding="utf-8")
    (root / "code" / "rewire").mkdir(parents=True)
    (root / "code" / "rewire" / "x.py").write_text("print(1)\n", encoding="utf-8")
    (root / "config" / "study.yaml").write_text("seed: 1\n", encoding="utf-8")
    return root


def test_freeze_refuses_while_a_required_input_is_missing(tmp_path, capsys):
    root = minimal_root(tmp_path)
    (root / "artifacts" / "inputs.parquet").unlink()
    assert cli.main(["freeze", "--root", str(root)]) == 1
    assert "inputs.parquet" in capsys.readouterr().out
    assert not (root / "freeze" / "fingerprints.json").exists()


def test_the_withdrawn_origin_audit_is_not_required():
    # Withdrawn on 15 November 2026, before classification (Methods, Creator origin).
    assert not any("origin" in name for name in freeze.REQUIRED)


def test_freeze_verify_and_amend(tmp_path, capsys):
    root = minimal_root(tmp_path)
    assert cli.main(["freeze", "--root", str(root), "--note", "test"]) == 0
    assert cli.main(["freeze", "--root", str(root)]) == 1          # a second freeze is refused
    assert cli.main(["freeze", "--verify", "--root", str(root)]) == 0
    (root / "config" / "study.yaml").write_text("seed: 2\n", encoding="utf-8")
    (root / "code" / "rewire" / "new_stage.py").write_text("pass\n", encoding="utf-8")
    assert cli.main(["freeze", "--verify", "--root", str(root)]) == 1
    printed = capsys.readouterr().out
    assert "changed: config/study.yaml" in printed and "added: code/rewire/new_stage.py" in printed
    assert cli.main(["amend", "--root", str(root), "--text", "seed changed for the test; new stage added",
                     "--files", "config/study.yaml", "code/rewire/new_stage.py"]) == 0
    assert cli.main(["freeze", "--verify", "--root", str(root)]) == 0
    entries = freeze.amendments(root)
    assert len(entries) == 1 and set(entries[0]["files"]) == {"config/study.yaml", "code/rewire/new_stage.py"}


def test_manipulation_subset_three_or_four_per_stratum():
    _, sample, _ = synthetic_frame.build_frames(SMOKE, SEED)
    chosen = subsets.manipulation_videos(sample, 100, SEED)
    assert len(chosen) == 100 == len(set(chosen))
    per_stratum = sample.set_index("video_id").loc[chosen, "stratum"].value_counts()
    assert set(per_stratum.values) == {3, 4} and len(per_stratum) == 27
    assert chosen == subsets.manipulation_videos(sample, 100, SEED)
    labels = sample.set_index("video_id").loc[chosen, "decision"]
    assert set(labels) == {"INCLUDE", "EXCLUDE"}                   # drawn without regard to label


def test_preflight_pairs_rotate_the_prompts():
    pairs = subsets.preflight_videos([f"n{i}" for i in range(40)], [f"p{i}" for i in range(30)], 25, SEED)
    assert len(pairs) == 50 and len({v for v, _ in pairs}) == 50
    assert [p for _, p in pairs[:8]] == list(PROMPT_NAMES)
    assert sum(v.startswith("n") for v, _ in pairs) == 25
    assert pairs == subsets.preflight_videos([f"n{i}" for i in range(40)], [f"p{i}" for i in range(30)], 25, SEED)


def test_budget_prices_file_is_complete():
    prices = config.load("prices")
    models = config.load("models")
    assert set(prices["classifiers"]) == set(models["classifiers"]) == set(models["order"])
    assert all(models["classifiers"][m]["context_limit_tokens"] > 8000 for m in models["order"])
    assert models["approved_on"]


def test_prompt_source_builds_from_stored_inputs(tmp_path):
    """The run's prompt path: stored inputs + assignments + reviewed cues + blocks."""
    from rewire.design import prompts
    from rewire.run import build
    root = tmp_path / "REWIRE"
    (root / "artifacts").mkdir(parents=True)
    (root / "cues" / "reviewed").mkdir(parents=True)
    (root / "lists").mkdir()
    for name in ("generic_guidance.txt", "neutral_filler.txt"):
        (root / "lists" / name).write_text((REPO / "lists" / name).read_text(encoding="utf-8"), encoding="utf-8")
    for country in ("japan", "kenya"):
        (root / "cues" / "reviewed" / f"{country}.json").write_text(
            json.dumps({"cues": [f"cue {i} {country}" for i in range(10)]}), encoding="utf-8")
    pd.DataFrame([{"video_id": "v1", "country": "japan", "title": "T", "description": "D", "tags": "a, b",
                   "transcript": "spoken words here"}]).to_parquet(root / "artifacts" / "inputs.parquet", index=False)
    pd.DataFrame([{"video_id": "v1", "wording": "B", "alt_country": "kenya"}]).to_csv(
        root / "artifacts" / "assignments.csv", index=False)
    (root / "artifacts" / "blocks.json").write_text(json.dumps({"japan": {"guidance_k": 5, "filler_k": 12}}))
    paths = {"artifacts": "artifacts", "cues_reviewed": "cues/reviewed", "lists": "lists"}
    templates = prompts.load_templates(REPO / "prompts" / "templates.yaml")
    source = build.PromptSource(root, paths, templates, {"japan": "Japan", "kenya": "Kenya"})
    with_t = source.build("v1", "with_transcript")
    without = source.build("v1", "without_transcript")
    assert "Transcript: spoken words here" in with_t["plain"] and "Transcript: \n" in without["plain"] + "\n"
    assert "from Japan" in with_t["definition_country"] and "from Kenya" in with_t["wrong_country"]
    assert "cue 0 kenya" in with_t["mismatched_cue"] and "cue 0 japan" in with_t["full_rewire"]
    assert with_t["generic_guidance"].count("\n- ") == 5 and with_t["neutral_filler"].count("\n- ") == 12
    assert templates["definition"]["B"] in with_t["definition"]


# -------------------------- withdrawing a fingerprint that should never have been recorded
#
# Amendment 20, on 19 November 2026, named tests/test_descriptives.py among the
# files it changed. No frozen glob covers tests/, so `fingerprints` can never
# produce that path and `verify` reported it missing from then on. The log is
# append-only and an update cannot remove a key, so a withdrawal was added --
# restricted so that it can never reach a study file.

def test_an_entry_already_in_the_log_is_cleared_by_a_withdrawal(tmp_path, capsys):
    """The historical case: amendments 20 and 21 are already written.

    The amend stage now refuses to record a path the freeze does not scan, so
    the mistake is made here through freeze.amend directly, which is what the
    log already holds.
    """
    root = minimal_root(tmp_path)
    assert cli.main(["freeze", "--root", str(root), "--note", "test"]) == 0
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "test_thing.py").write_text("pass\n", encoding="utf-8")
    freeze.amend(root, "named a test file by mistake", ["tests/test_thing.py"])
    assert cli.main(["freeze", "--verify", "--root", str(root)]) == 1
    assert "missing: tests/test_thing.py" in capsys.readouterr().out, \
        "this is the state amendment 20 left the study in"
    assert cli.main(["amend", "--root", str(root), "--text", "withdraw that entry",
                     "--withdraw", "tests/test_thing.py"]) == 0
    capsys.readouterr()
    assert cli.main(["freeze", "--verify", "--root", str(root)]) == 0, \
        "the withdrawal clears it without editing the log"


def test_a_withdrawal_cannot_reach_a_study_file(tmp_path, capsys):
    root = minimal_root(tmp_path)
    assert cli.main(["freeze", "--root", str(root), "--note", "test"]) == 0
    assert cli.main(["amend", "--root", str(root), "--text", "try to unfreeze a prompt",
                     "--withdraw", "prompts/templates.yaml"]) == 2, \
        "the stage refuses it outright"
    assert freeze.amendments(root) == [], "and records nothing"


def test_a_withdrawal_written_by_hand_is_refused_and_reported(tmp_path):
    """The stage refuses one, so this is the hand-edited-log case."""
    root = minimal_root(tmp_path)
    assert cli.main(["freeze", "--root", str(root), "--note", "test"]) == 0
    line = {"at": "2026-11-19T23:00:00+00:00", "text": "by hand",
            "withdrawn": ["config/study.yaml", "code/rewire/x.py"]}
    with open(root / "freeze" / "amendments.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")
    frozen = freeze.effective_fingerprints(root)
    assert "config/study.yaml" in frozen and "code/rewire/x.py" in frozen, \
        "a study file stays frozen whatever the log says"
    problems = freeze.verify(root)
    assert any("withdrawal refused" in p and "config/study.yaml" in p for p in problems)
    assert any("withdrawal refused" in p and "code/rewire/x.py" in p for p in problems), \
        "and the attempt is reported rather than passed over in silence"


def test_which_paths_may_be_withdrawn():
    assert freeze.withdrawable("tests/test_descriptives.py")
    assert freeze.withdrawable("docs/provenance/notes.md")
    for name in ("config/analysis.yaml", "code/rewire/freeze.py", "prompts/templates.yaml",
                 "cues/reviewed/australia.json", "measures/cfst.csv", "sample/final_sample.csv",
                 "artifacts/inputs.parquet", "lists/generic_guidance.txt", "audits/x.csv",
                 "uv.lock", "pyproject.toml"):
        assert not freeze.withdrawable(name), name


def test_the_file_list_stops_at_the_next_flag(tmp_path, capsys):
    """Amendment 21 recorded the withdrawn path as a changed file as well."""
    root = minimal_root(tmp_path)
    assert cli.main(["freeze", "--root", str(root), "--note", "test"]) == 0
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "test_thing.py").write_text("pass\n", encoding="utf-8")
    (root / "config" / "study.yaml").write_text("seed: 3\n", encoding="utf-8")
    assert cli.main(["amend", "--root", str(root), "--text", "one changed, one withdrawn",
                     "--files", "config/study.yaml",
                     "--withdraw", "tests/test_thing.py"]) == 0
    capsys.readouterr()
    entry = freeze.amendments(root)[-1]
    assert set(entry["files"]) == {"config/study.yaml"}, \
        "the withdrawn path must not be recorded as a changed file"
    assert entry["withdrawn"] == ["tests/test_thing.py"]
    assert cli.main(["freeze", "--verify", "--root", str(root)]) == 0


def test_the_order_of_the_two_flags_does_not_matter(tmp_path, capsys):
    root = minimal_root(tmp_path)
    assert cli.main(["freeze", "--root", str(root), "--note", "test"]) == 0
    (root / "config" / "study.yaml").write_text("seed: 4\n", encoding="utf-8")
    assert cli.main(["amend", "--root", str(root), "--text", "withdraw named first",
                     "--withdraw", "tests/absent_is_fine.py",
                     "--files", "config/study.yaml"]) == 0
    capsys.readouterr()
    entry = freeze.amendments(root)[-1]
    assert set(entry["files"]) == {"config/study.yaml"}
    assert entry["withdrawn"] == ["tests/absent_is_fine.py"]


def test_a_file_the_freeze_does_not_scan_cannot_be_recorded_as_changed(tmp_path, capsys):
    """The mistake of amendment 20, refused at the point it was made."""
    root = minimal_root(tmp_path)
    assert cli.main(["freeze", "--root", str(root), "--note", "test"]) == 0
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "tests" / "test_thing.py").write_text("pass\n", encoding="utf-8")
    assert cli.main(["amend", "--root", str(root), "--text", "name a test file",
                     "--files", "tests/test_thing.py"]) == 2
    assert "does not cover" in capsys.readouterr().out
    assert freeze.amendments(root) == [], "and nothing is recorded"
    assert cli.main(["freeze", "--verify", "--root", str(root)]) == 0
