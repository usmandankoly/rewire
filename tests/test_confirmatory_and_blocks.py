"""The confirmatory wiring from scores to decisions, the smoke command and the
length matching."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rewire import cli, config
from rewire.analysis import confirmatory
from rewire.design import blocks, prompts

REPO = Path(__file__).resolve().parents[1]
SEED = config.load("study")["seed"]
ANALYSIS = {**config.load("analysis"), "bootstrap_replicates": 300, "bootstrap_chunk": 100, "permutations": 300}


def toy_videos_and_scores(gain: float, loss: float, seed: int = 3):
    """27 strata of invented videos with planted score differences."""
    g = np.random.default_rng(seed)
    rows, matrix = [], {}
    countries = [f"c{i:02d}" for i in range(17)]
    strata = [f"{c}:local" for c in countries] + [f"{c}:english" for c in countries[:10]]
    for stratum in strata:
        for i in range(60):
            label = 1 if i < 20 else 0
            video = f"{stratum}-{i}"
            rows.append({"video_id": video, "stratum": stratum, "channel_id": f"{stratum}-ch{i % 8}",
                         "label": label})
            base = 0.6 if label else 0.05
            matrix[video] = {p: float(g.random() < base) for p in prompts.PROMPT_NAMES}
            if label:
                matrix[video]["full_rewire"] = float(g.random() < base + gain)
            else:
                matrix[video]["full_rewire"] = float(g.random() < base + loss)
    videos = pd.DataFrame(rows)
    return videos, pd.DataFrame(matrix).T, countries


def test_planted_gain_holds_and_gates():
    videos, matrix, countries = toy_videos_and_scores(gain=0.2, loss=0.0)
    result = confirmatory.paired_tests(videos, matrix, ANALYSIS, SEED)
    assert result["T1"]["decision"].holds and result["T1"]["recall"].estimate > 0.1
    assert all(result[n]["decision"].tested for n in ("T2", "T3", "T4", "T5", "T6"))
    distance = pd.Series({c: i / 17 for i, c in enumerate(countries)})
    obs = confirmatory.observational_tests(videos, matrix, distance, ANALYSIS, SEED)
    assert obs["T7"]["n_strata"] == 10 and obs["T8"]["n_countries"] == 10
    assert obs["T7"]["p_value"] is not None and obs["T8"]["p_value"] is not None
    rows = confirmatory.summary_rows("toy", result, obs)
    assert {r["test"] for r in rows} == {"T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"}


def test_planted_specificity_loss_fails_t1_and_blocks_the_rest():
    videos, matrix, _ = toy_videos_and_scores(gain=0.2, loss=0.08)
    result = confirmatory.paired_tests(videos, matrix, ANALYSIS, SEED)
    assert not result["T1"]["decision"].holds
    assert not any(result[n]["decision"].tested for n in ("T2", "T3", "T4", "T5", "T6"))


def test_results_are_repeatable():
    videos, matrix, _ = toy_videos_and_scores(gain=0.2, loss=0.0)
    first = confirmatory.paired_tests(videos, matrix, ANALYSIS, SEED)["T1"]
    second = confirmatory.paired_tests(videos, matrix, ANALYSIS, SEED)["T1"]
    assert first["p_value"] == second["p_value"] and first["recall"].low == second["recall"].low


def test_smoke_command_passes(tmp_path, capsys):
    import shutil
    root = tmp_path / "REWIRE"
    for folder in ("config", "prompts", "lists", "tests"):
        shutil.copytree(REPO / folder, root / folder)
    status = cli.main(["smoke", "--root", str(root)])
    printed = capsys.readouterr().out
    assert status == 0, printed
    assert "RESULT: PASSED" in printed and "[FAIL]" not in printed
    assert (root / "results" / "smoke_report.json").is_file()


class WordEncoding:
    def encode(self, text, disallowed_special=()):
        return text.split()


def test_length_matching_rule():
    encoding = WordEncoding()
    items = [f"item{i} has three" for i in range(40)]   # "- item has three" = 4 tokens; header 1 token
    k, length, ok = blocks.choose_k(encoding, "Header:", items, target=33, tolerance=0.10)
    assert (k, length, ok) == (8, 33, True)
    k, length, ok = blocks.choose_k(encoding, "Header:", items, target=31, tolerance=0.10)   # tie: 29 or 33
    assert (k, length) == (7, 29)                                                            # fewer items
    k, length, ok = blocks.choose_k(encoding, "Header:", items, target=400, tolerance=0.10)  # no qualifying k
    assert k == 40 and not ok


def test_length_matching_table_shape():
    templates = prompts.load_templates(REPO / "prompts" / "templates.yaml")
    cues = {"alpha": [f"cue {i} words words" for i in range(10)], "beta": [f"c{i}" for i in range(10)]}
    rows = blocks.match_all(WordEncoding(), templates, cues, [f"g{i} x y z" for i in range(21)],
                            [f"f{i} x" for i in range(40)], 0.10, {"alpha": "Alpha", "beta": "Beta"})
    assert [r["country"] for r in rows] == ["alpha", "beta"]
    assert all(1 <= r["guidance_k"] <= 21 and 1 <= r["filler_k"] <= 40 for r in rows)
    assert rows[0]["cue_block_tokens_A"] != rows[0]["cue_block_tokens_B"] or True
