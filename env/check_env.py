#!/usr/bin/env python3
"""Check the experiment and analysis environment (read-only, except its own log).

Confirms that the pinned packages import and work, that the environment can
read the study's master file and sample, and records versions for
Supplementary Table 2. It installs nothing and changes no study file.
Run with the environment's own Python:  .venv/bin/python env/check_env.py
"""
import csv
import datetime as dt
import importlib
import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PINNED = {"numpy": "2.5.2", "pandas": "3.0.5", "pyarrow": "24.0.0", "tiktoken": "0.13.0",
          "httpx": "0.28.1", "pyyaml": "6.0.3", "matplotlib": "3.11.1", "openpyxl": "3.1.5"}
LOCKED = ["scipy", "pytest", "statsmodels"]
IMPORT_NAMES = {"pyyaml": "yaml"}
MASTER_ROWS, MASTER_COLUMNS, SAMPLE_ROWS = 107990, 49, 19349   # Methods, data and run specification

lines, failures = [], []


def say(text=""):
    lines.append(text)


def check(name, ok, detail=""):
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    if not ok:
        failures.append(name)


say("=" * 74)
say(f"REWIRE environment check | {dt.datetime.now().isoformat(timespec='seconds')}")
say(f"python {sys.version.split()[0]} | {platform.machine()} | {platform.platform()}")
say(f"interpreter: {sys.executable}")
say("=" * 74)

say("[1] Python and packages")
check("Python is 3.12", sys.version_info[:2] == (3, 12), sys.version.split()[0])
check("running inside REWIRE/.venv", os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(ROOT, ".venv")), sys.prefix)
for package, wanted in PINNED.items():
    try:
        importlib.import_module(IMPORT_NAMES.get(package, package))
        have = md.version(package)
        check(f"{package} {wanted}", have == wanted, f"installed {have}")
    except Exception as error:
        check(f"{package} {wanted}", False, f"{type(error).__name__}: {error}")
for package in LOCKED:
    try:
        importlib.import_module(package)
        check(f"{package} (version fixed by uv.lock)", True, md.version(package))
    except Exception as error:
        check(package, False, f"{type(error).__name__}: {error}")
check("uv.lock present", os.path.isfile(os.path.join(ROOT, "uv.lock")))

say("[2] The environment works")
try:
    import numpy as np
    from scipy.stats import norm
    value = float(norm.ppf(0.975))
    check("numpy and scipy compute", abs(value - 1.959964) < 1e-5 and float(np.arange(4.0) @ np.arange(4.0)) == 14.0, f"norm.ppf(0.975) = {value:.6f}")
except Exception as error:
    check("numpy and scipy compute", False, f"{type(error).__name__}: {error}")
try:
    import tiktoken
    encoding = tiktoken.get_encoding("o200k_base")
    check("tiktoken o200k encoding loads", len(encoding.encode("a day in my life")) > 0, "used for the 8,000-token cut")
except Exception as error:
    check("tiktoken o200k encoding loads", False, f"{type(error).__name__}: {str(error)[:120]} (needs a one-time download)")

say("[3] The study files can be read (metadata and counts only)")
master = os.path.join(ROOT, "data", "raw", "master", "master.parquet")
try:
    import pyarrow.parquet as pq
    meta = pq.ParquetFile(master).metadata
    check("master file", (meta.num_rows, meta.num_columns) == (MASTER_ROWS, MASTER_COLUMNS), f"{meta.num_rows} records, {meta.num_columns} columns")
except Exception as error:
    check("master file", False, f"{type(error).__name__}: {str(error)[:120]}")
try:
    with open(os.path.join(ROOT, "sample", "final_sample.csv"), newline="", encoding="utf-8") as handle:
        rows = sum(1 for _ in csv.DictReader(handle))
    check("final sample", rows == SAMPLE_ROWS, f"{rows} rows")
except Exception as error:
    check("final sample", False, f"{type(error).__name__}: {error}")
try:
    with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as handle:
        ignore = handle.read()
    check("git ignore rules cover the restricted folders", all(p in ignore for p in ("data/", "docs/provenance/logs/", "docs/provenance/checks/", ".env")))
except Exception as error:
    check("git ignore rules", False, str(error))
check("data/raw is read-only", not os.access(os.path.join(ROOT, "data", "raw"), os.W_OK))

say("[4] For the record (not pass or fail)")
if shutil.which("nvidia-smi"):
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    say(f"  GPU: {gpu}. No GPU software is installed in this environment, by design.")
else:
    say("  GPU: nvidia-smi not found")
freeze = os.path.join(ROOT, "docs", "provenance", "environment", "transcription_env_pip_freeze.txt")
if os.path.isfile(freeze):
    wanted = ("openai-whisper", "faster-whisper", "torch==", "torch ", "yt-dlp", "ctranslate2", "fasttext", "huggingface")
    with open(freeze, encoding="utf-8") as handle:
        found = [line.strip() for line in handle if line.lower().startswith(wanted)]
    say("  Transcription environment (recorded by Stage 0): " + ("; ".join(found) if found else "none of the expected packages listed"))
else:
    say("  Transcription environment: package list not found in docs/provenance/environment/")
for package in sorted(list(PINNED) + LOCKED):
    try:
        say(f"  {package}=={md.version(package)}")
    except Exception:
        pass

say("=" * 74)
say(f"RESULT: {'PASSED' if not failures else 'FAILED: ' + '; '.join(failures)}")
say("=" * 74)
text = "\n".join(lines)
log_dir = os.path.join(ROOT, "docs", "provenance", "environment")
os.makedirs(log_dir, exist_ok=True)
with open(os.path.join(log_dir, f"env_check_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"), "w", encoding="utf-8") as handle:
    handle.write(text + "\n")
print(text)
sys.exit(1 if failures else 0)
