# REWIRE

REWIRE tests whether telling a language-model classifier about a video's
country helps it recognise culturally specific content. This repository holds
the `rewire` Python package and the complete code, prompts and settings of the
REWIRE study, plus a small synthetic dataset so that the audit runs with no
other download. It also holds the released study data — the identifier manifest 
and assignments for 19,349 sampled videos, and 793,641 classification records 
across four classifiers; see Data below.

**The audit.** For each video, the study builds eight prompts. Three
comparisons are central:

- the culture-conditioned prompt (`full_rewire`: definition, country framing
  and the country's cue file);
- the same prompt with the cue file swapped for a **length-matched control**
  (`generic_guidance`, or `neutral_filler`);
- the **wrong-country swap** (`wrong_country`: another country named, with that
  country's cues).

The audit reports recall and specificity by stratum under each prompt,
together with the study's paired tests (T1-T6), which use equal-stratum
differences and a channel-clustered bootstrap.

## Install

Python 3.12 is required. The dependencies are pinned to the versions the study ran.

```bash
git clone https://github.com/usmandankoly/rewire.git
cd rewire
python3.12 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

The first run of anything that counts tokens downloads the public `o200k_base`
tokenizer file through `tiktoken` (about 3.6 MB). After that it is cached.

## Quick start

```bash
.venv/bin/python -B examples/quickstart.py
```

This runs the audit on `examples/videos.csv`, which holds 540 synthetic videos
(6 strata in 4 invented countries). It prints recall and specificity by
stratum and the paired tests, and writes `examples/output/audit_by_stratum.csv`
and `examples/output/audit_tests.csv`. With no model outputs supplied, the
replies come from the study's **mock model** (`rewire.run.mock`, using the
planted rates in `config/smoke.yaml`). The mock makes no network call, and its
numbers demonstrate the procedure only: they say nothing about any real model.
The bootstrap uses the smoke test's reduced size; add `--full-bootstrap` for the
study's 10,000 replicates.

`python -B examples/make_sample.py` regenerates the synthetic files with a fixed seed.

## Run the audit on your own data

1. Prepare the files in the format below: a videos table, an assignments table,
   and one cue file per country (including every alternative country).
2. Write the prompts and send them to your model:
   ```bash
   .venv/bin/python -B examples/quickstart.py --videos my/videos.csv \
       --assignments my/assignments.csv --cues my/cues --write-prompts my/prompts.csv
   ```
   `prompts.csv` has the columns `video_id, prompt, text`, one row per video and prompt (eight per video).
3. Collect each raw reply in a CSV with the columns `video_id, prompt, output`, then run the audit:
   ```bash
   .venv/bin/python -B examples/quickstart.py --videos my/videos.csv \
       --assignments my/assignments.csv --cues my/cues --outputs my/outputs.csv --out my/audit
   ```
   Replies are read by the study's parser (`rewire.run.parse`). A reply that does
   not give exactly one of the two labels with a justification counts as missing,
   never as a guess.

A missing column, an empty value or a malformed label stops the script with a
one-line `input error:` message and exit code 2.

### Input format

These are the fields the package's own functions read: `VideoForPrompt` and
`build_all` in `rewire/design/prompts.py`, `paired_tests` in
`rewire/analysis/confirmatory.py`, `assignments.verify` in
`rewire/design/assignments.py`, and `cues.load_folder` in `rewire/design/cues.py`.

**videos.csv**, one row per video:

| Column | Type | Meaning |
|---|---|---|
| `video_id` | text, unique | identifier |
| `country` | text | the video's country; lowercased, it names the cue file |
| `stratum` | text | analysis stratum, e.g. `<country>:<language>`; each stratum lies in one country |
| `label` | `1` or `0` | reference label: 1 = daily-life vlog (positive) |
| `channel_id` | text | the channel; the bootstrap resamples channels within strata |
| `input_text` | text | the model input in the study's layout (`Title: ...`, `Description: ...`, `Tags: ...`, `Transcript: ...`, one per line; `rewire.data.inputs.assemble`) |

```csv
video_id,country,stratum,label,channel_id,input_text
vid_0001,country01,country01:local,1,chan_country01_local_0,"Title: Synthetic title vid_0001
Description: Synthetic description vid_0001.
Tags: synthetic, tag0
Transcript: Synthetic transcript for vid_0001."
```

**assignments.csv**: `video_id, stratum, label, wording, alt_country`. See
[`examples/ASSIGNMENTS_SCHEMA.md`](examples/ASSIGNMENTS_SCHEMA.md). To draw one
the way the study did, use `rewire.design.assignments.draw` (see
`examples/make_sample.py`).

**cues/<country>.json**: `{"cues": [ten strings]}`, as in `cues/reviewed/`.

## What the study ran

| Path | Contents |
|---|---|
| `code/rewire/` | the package: `design/` (prompt builder, assignments, length matching, cue files), `run/` (model clients, call grid, retries, parser, mock), `score/`, `stats/` (estimand, bootstrap, tests, multiplicity, SDT), `analysis/`, `stages/` (one module per pipeline step) |
| `tests/` | the test suite; synthetic data only |
| `config/` | every setting, threshold and count the code reads (`study.yaml`, `analysis.yaml`, `frame.yaml`, `models.yaml`, ...) |
| `prompts/templates.yaml` | the frozen prompt templates; the eight prompts are defined by `PROMPT_NAMES` and `build_all` in `code/rewire/design/prompts.py` and listed in `config/study.yaml` |
| `cues/reviewed/` | the 17 reviewed country cue files the study ran; `table3_corrections.csv` and `cue_change_log.csv` record the review. `generated/` holds the 17 files as the generator wrote them, unchanged, with the generator's two index files (`_catalog.json`, `_countries.json`), and `generated_fingerprints.sha256` their fingerprints. The generation script, with its instruction (`PROMPT_TEMPLATE`), is `pipeline/scripts/generate_country_cues.py` |
| `lists/` | the generic-guidance items and neutral-filler statements (the length-matched controls), with the guidance check |
| `measures/` | country-level measures (cultural distance, language resources) |
| `freeze/` | the freeze fingerprints and the dated amendment log |
| `audits/` | cue-delivery and negatives audits |
| `pipeline/` | collection, transcription, language identification and sampling scripts that ran before the experiment. They ran in their own environments: `pipeline/requirements.txt` and `requirements-spark.txt` for collection and serving, and `pipeline/transcription_env_pip_freeze.txt` for transcription (Whisper, faster-whisper, fastText). They are not covered by the package install |
| `study_scripts/` | the shell scripts that ran the later analysis modules. They were run from the project root, so to rerun one, copy it there |
| `env/check_env.py` | the study machine's environment check. It expects the full project folder (study data not released here, the project's own `.gitignore`), so it reports failures in a fresh clone |
| `examples/` | synthetic sample, assignment schema and the quick start (new; see below) |
| `sample/`, `artifacts/`, `tables/` | the released study data (see Data below) |
| `data/DATA_INVENTORY.md` | every file of the study's complete data holding, released or not, with its size, row count and SHA-256 |

In the study each step ran as `PYTHONPATH=code python -m rewire <stage>`, run
from the repository root (stages: `python -m rewire --help`). The steps that
read study data expect the study's files in the matching folders (`data/raw/`,
`sample/`, `artifacts/`, `cues/generated/`; see `config/paths.yaml`). Only the
files listed under Data below are released, and the model inputs hold video
text, so the steps that build inputs or call a model cannot be rerun from this
repository alone. The steps that
call a model need provider keys in the environment, under the names given in
`config/models.yaml`. `python -m rewire smoke` runs the whole pipeline on
synthetic data with the mock model.

The repository is the frozen study code, with one declared difference: a
packaging table in `pyproject.toml` that makes `pip install -e .` work. See
[`CHANGES_FROM_STUDY_CODE.md`](CHANGES_FROM_STUDY_CODE.md). The `examples/`
folder and the root documentation files are new.

## Data

Part of the study data is released in this repository:

* `sample/final_sample.csv` and `sample/final_sample_manifest.csv` — the video-identifier manifest for the 19,349 sampled videos, with reference labels, strata, channels, collection dates and input checksums
* `sample/ranked_positives.csv`, `sample/ranked_negatives.csv`, `sample/ranked_negatives_550.csv` and `sample/draw_settings.json` — the seeded sampling orders and the draw settings (seed 20261105); every column is released
* `artifacts/assignments.csv` — the stratum, wording and alternative-country assignment of every sampled video
* `artifacts/classification_records/` — 793,641 classification records across four classifiers: prompt, wording, run, model, returned identifier, label and failure type
* `measures/`, `tables/` and `freeze/` — country-level measures, the power calculation and the analysis-plan fingerprints
* `docs/provenance/checks/` — the annotation records with the free-text column withheld, and the screener concordance check
* `cues/generated/` — the 17 generated cue files with their catalogue and fingerprints (`cues/generated_fingerprints.sha256`)

Not released: video text, transcripts, titles and the master metadata file, because the copyright exception under which they were copied does not permit redistribution (Supplementary Note 2). Model justifications can quote video text and are available under controlled access from the corresponding author, for non-commercial research and without redistribution.

`data/DATA_INVENTORY.md` lists every file of the full study record with its size, row count and SHA-256, so it can be verified file by file against the published hashes.

## Citation and licence

This repository, code and released data together, is archived on Zenodo:
[doi:10.5281/zenodo.24986673](https://doi.org/10.5281/zenodo.24986673). Cite
with [`CITATION.cff`](CITATION.cff). The code is released under the MIT
licence: see [`LICENSE`](LICENSE).
