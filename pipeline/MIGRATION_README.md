# DGX Spark Migration — Execution Guide

`app.py` is never edited. Every file here runs BESIDE it.
(Sole exception: the clearly-marked OPTIONAL Path B patch, reversible in one command.)

## The two landmines this migration defuses

1. **`youtube-transcript-api` >= 1.0 removed the API `app.py` calls.** A fresh
   unpinned install makes every fetch fail *silently* (swallowed by the broad
   `except`), flipping the whole run onto the sparse-title path.
   → `requirements-spark.txt` pins `0.6.1`. Never unpin it.
2. **Your scraper writes 3-sheet Excel; `app.py` reads only sheet 1.**
   Patterns + Demographics rows would never be screened.
   → `prepare_country.py` flattens via your own `multi_sheet_adapter` and
   shards to ≤1000 rows (matching the app's transcript-cache limit).

## One-time setup on the Spark

```bash
cd ~/Documents/"youtube-screener beta"
python -m venv .venv_spark && source .venv_spark/bin/activate
pip install -r requirements-spark.txt

cp .env .env.openai.backup          # keep the OpenAI toggle
cp env.spark.template .env          # point the app at localhost

chmod +x serve_vllm.sh launch_fleet.sh
./serve_vllm.sh                     # terminal 1, leave running
# (verify exact HF repo id for the NVFP4 model inside serve_vllm.sh first)
```

## Per-country workflow

```bash
# 1. Flatten + shard the scraper's Excel (≤1000 rows/part)
python prepare_country.py israel_raw.xlsx --country israel

# 2. Prefetch transcripts — slow, polite, resumable; run overnight if needed
python prefetch_transcripts.py prepared/israel/ --country israel
python prefetch_transcripts.py prepared/israel/ --country israel --retry-failed  # after throttling

# 3. Seed each run directory's cache, then screen at full GPU speed
./launch_fleet.sh 8
python prefetch_transcripts.py prepared/israel/israel_part01.xlsx \
    --country israel --seed-cache runs/run_1/cache
# open http://<spark>:8501 → upload israel_part01.xlsx → Start Screening
# repeat per part/instance; results in runs/run_N/cache/screened_*_final.xlsx
```

## Maximal GPU — choose one

* **Path A (zero code change):** `launch_fleet.sh 8-12` — parallel byte-identical
  instances; ~60-80% GPU. Verify with `nvidia-smi` +
  `curl -s localhost:8000/metrics | grep num_requests_running`.
* **Path B (2 surgical edits, reversible):**
  `python apply_concurrency_patch.py app.py --check` then without `--check`.
  Single instance, GPU pinned 90%+. Revert: `--revert`.
  Methods wording: *"inference was parallelized; prompt, model parameters,
  and decision logic unchanged."*

## The gate before country #2 — non-optional

```bash
# Country #1 (~500+ videos) through BOTH pipelines:
#   OpenAI baseline: cp .env.openai.backup .env → run → save final xlsx
#   Spark:           cp env.spark.template .env → run → save final xlsx
python concordance_study.py baseline_openai.xlsx spark_qwen.xlsx --label-b Qwen3.6-27B
```

κ ≥ 0.85 overall and no region < 0.70 → migrate, cite the study.
Clustered regional disagreement → test the other candidate
(`SPARK_MODEL=RedHatAI/Qwen3.5-122B-A10B-NVFP4 ./serve_vllm.sh`) before scaling.
**Time this run** — it converts all throughput estimates into measured fact.

## Open item

Your `_catalog.json` check printed nothing in the paste. Re-run:
```bash
python -c "import json;c=json.load(open('countries/notes/_catalog.json'));print(c['count'])"
```
If it errors or prints 0, the app falls back to region-name inference
(`_infer_language_from_region`) — it still works, but confirm before the pilot
so baseline and Spark runs share identical cue routing.
