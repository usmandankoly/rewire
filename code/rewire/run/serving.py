"""Serving an open-weight classifier locally, and the record of how it was served.

Supplementary Methods 4, Models. A hosted endpoint is identified by the
provider's model string; a locally served model is identified by what the
server actually loaded, so every launch writes a record: the engine and its
version, the repository and the revision the engine resolved, the
quantisation, the launch flags, and the model ids the server answers under.
The record is what the paper cites, not this module's configuration.

Nothing here downloads weights, and nothing here is assumed about the
machine: the launch command is built from configuration and printed, and the
readiness check reports what the server says.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path


def serving_python(serving: dict) -> str:
    """The interpreter of the environment the engine is installed in.

    vLLM lives in its own virtual environment, not in the one that runs
    REWIRE, so the engine-version probe must not use `sys.executable`: it
    would import nothing and the record would carry null where a version
    belongs.
    """
    return str(Path(str(serving.get("serving_python") or "python3")).expanduser())


def serving_binary(serving: dict) -> str:
    """The server executable, for the same reason: `vllm` is not on this path."""
    return str(Path(str(serving.get("serving_binary") or "vllm")).expanduser())


def model_settings(name: str, serving: dict) -> dict:
    """A model's settings: the defaults, overridden by its own entry."""
    models = serving.get("models") or {}
    if name not in models:
        raise ValueError(f"{name} is not in config/serving.yaml (models: "
                         + (", ".join(sorted(models)) or "none") + ")")
    entry = {key: value for key, value in (models[name] or {}).items() if value is not None}
    if not entry.get("repository"):
        raise ValueError(f"{name}: no repository in config/serving.yaml")
    return {**(serving.get("defaults") or {}), **entry}


def launch_argv(name: str, serving: dict) -> list[str]:
    """The exact command that serves the model, as a list of arguments."""
    if serving["engine"] != "vllm":
        raise ValueError(f"unknown serving engine {serving['engine']!r}")
    settings = model_settings(name, serving)
    argv = [serving_binary(serving), "serve", str(settings["repository"]),
            "--host", str(serving["host"]), "--port", str(serving["port"]),
            "--served-model-name", str(settings["repository"]),
            "--max-model-len", str(settings["max_model_len"]),
            "--gpu-memory-utilization", str(settings["gpu_memory_utilization"]),
            "--max-num-seqs", str(settings["max_num_seqs"])]
    if settings.get("revision"):
        argv += ["--revision", str(settings["revision"])]
    if settings.get("pass_quantization") and settings.get("quantisation"):
        argv += ["--quantization", str(settings["quantisation"])]
    argv += [str(argument) for argument in (settings.get("extra_args") or [])]
    return argv


def wait_until_ready(base_url: str, timeout_s: float, poll_s: float, get: Callable[[str], dict],
                     sleep: Callable[[float], None] = time.sleep,
                     clock: Callable[[], float] = time.monotonic) -> dict:
    """Poll <base_url>/models until it lists a model, or the timeout passes.

    `get(url)` returns the decoded JSON body or raises; any failure is a
    not-ready answer, since the server is still loading while it refuses
    connections.
    """
    deadline = clock() + timeout_s
    detail, polls = "no answer yet", 0
    while True:
        polls += 1
        try:
            body = get(f"{base_url.rstrip('/')}/models")
            served = [entry.get("id") for entry in (body.get("data") or []) if entry.get("id")]
            if served:
                return {"ready": True, "served_ids": served, "polls": polls, "detail": None}
            detail = "the server answered but listed no model"
        except Exception as error:                     # the server is not up yet, in any of its forms
            detail = f"{type(error).__name__}: {error}"[:200]
        if clock() >= deadline:
            return {"ready": False, "served_ids": [], "polls": polls, "detail": detail}
        sleep(poll_s)


def engine_version(python: str = "python3",
                   run: Callable[[list[str]], str] | None = None) -> str | None:
    """The serving engine's version as the environment reports it, or None.

    An answer that is not a version string (an import error, say) is None, so
    the record never carries a traceback where a version belongs.
    """
    def _run(argv: list[str]) -> str:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        return "" if done.returncode else (done.stdout or "").strip()
    runner = run or _run
    try:
        answer = runner([python, "-c", "import vllm; print(vllm.__version__)"])
    except (OSError, subprocess.SubprocessError):
        return None
    line = answer.splitlines()[-1].strip() if answer else ""
    if not line or " " in line or not any(character.isdigit() for character in line):
        return None
    return line


def build_record(name: str, serving: dict, argv: list[str], readiness: dict,
                 version: str | None, extra: dict | None = None) -> dict:
    """What is cited about a locally served model."""
    settings = model_settings(name, serving)
    return {
        "name": name,
        "recorded_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "engine": serving["engine"],
        "engine_version": version,
        "repository": settings["repository"],
        "revision_requested": settings.get("revision"),
        "quantisation": settings.get("quantisation"),
        "quantisation_passed_to_engine": bool(settings.get("pass_quantization")),
        "max_model_len": settings["max_model_len"],
        "gpu_memory_utilization": settings["gpu_memory_utilization"],
        "max_num_seqs": settings["max_num_seqs"],
        "base_url": serving["base_url"],
        "command": argv,
        "environment": dict(serving.get("environment") or {}),
        "ready": bool(readiness.get("ready")),
        "served_ids": readiness.get("served_ids") or [],
        "readiness_detail": readiness.get("detail"),
        **(extra or {}),
    }


def write_record(folder: Path, record: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"serving_record_{record['name']}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1, sort_keys=True)
        handle.write("\n")
    return path


def available_memory_gib() -> float | None:
    """What the kernel says is available now, or None where it cannot be read.

    On this machine the GPU has no memory of its own, so the engine's weights,
    the operating system and any compiler the engine starts all draw on one
    pool. MemAvailable is the kernel's own estimate of what can be had without
    swapping, which is the figure a launch has to respect.
    """
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        return None
    return None


def launch(argv: list[str], log_path: Path, cwd: Path,
           environment: dict | None = None) -> int:
    """Start the server so it survives a disconnected terminal; return its pid.

    `environment` is added to the server's own environment, not to this
    process's. It carries the settings the engine needs at build time, above
    all the number of compilers it may start at once: left to itself ninja
    starts one per processor plus two, and on 18 November 2026 twenty-two CUDA
    compiler front ends at five gigabytes each exhausted this machine's memory
    while the classifier's weights were already loaded, and the kernel killed
    the desktop. Carrying the limit here rather than in a shell means no launch
    can be made without it.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_environment = None
    if environment:
        child_environment = {**os.environ, **{str(k): str(v) for k, v in environment.items()}}
    handle = open(log_path, "a", encoding="utf-8")      # stays open for the child's lifetime
    handle.write(f"\n# launched {dt.datetime.now().isoformat(timespec='seconds')}\n"
                 f"# command: {' '.join(argv)}\n")
    if environment:
        handle.write("# environment: "
                     + " ".join(f"{k}={v}" for k, v in sorted(environment.items())) + "\n")
    handle.flush()
    process = subprocess.Popen(argv, cwd=str(cwd), stdout=handle, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True,
                               env=child_environment)
    return process.pid
