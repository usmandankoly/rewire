"""python -m rewire serve: serve an open-weight classifier on this machine and
record how it was served (before step 6, the preflight).

READS config/serving.yaml only. WRITES results/serving_record_<name>.json and,
with --launch, a server log under the folder config/serving.yaml names. It
downloads nothing by itself: the engine fetches weights on its first launch.
No study data, no sample, no transcript and no key is read.

    python -m rewire serve --check                 what is installed, nothing started
    python -m rewire serve --command gpt-oss-20b   print the exact command
    python -m rewire serve --launch  gpt-oss-20b   start it, wait, write the record
    python -m rewire serve --record  gpt-oss-20b   record an already running server
    python -m rewire serve --stop                  print how to stop a server

The record is what the paper cites for a locally served model: the engine and
its version, the repository and revision, the quantisation, the launch flags
and the model ids the server answers under.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from rewire import config
from rewire.run import serving


def _value(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and len(argv) > argv.index(flag) + 1 else None


def _run(argv: list[str], timeout: int = 60) -> str:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return (done.stdout + done.stderr).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"({type(error).__name__}: {error})"


def _get_json(url: str, timeout: float = 10.0) -> dict:
    import httpx
    response = httpx.get(url, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _weights_cache() -> tuple[Path, bool]:
    """Where the engine keeps weights, and whether HF_HOME said so."""
    named = os.environ.get("HF_HOME")
    if named:
        return Path(named).expanduser(), True
    return Path.home() / ".cache" / "huggingface", False


def check(serving_cfg: dict, say) -> None:
    say("[1] Serving engine")
    engine_python = serving.serving_python(serving_cfg)
    engine_binary = serving.serving_binary(serving_cfg)
    say(f"  engine wanted: {serving_cfg['engine']}")
    say(f"  serving interpreter: {engine_python} "
        f"({'present' if Path(engine_python).exists() else 'NOT FOUND'})")
    say(f"  vllm version it reports: {serving.engine_version(engine_python) or 'no (not installed)'}")
    say(f"  server executable: {engine_binary} "
        f"({'present' if Path(engine_binary).exists() else 'NOT FOUND'})")
    say(f"  (REWIRE's own interpreter is {sys.executable}; vllm is deliberately not installed "
        f"there: {serving.engine_version(sys.executable) or 'not installed'})")
    say("[2] Machine")
    available = serving.available_memory_gib()
    floor = serving_cfg.get("min_available_gib")
    say(f"  memory available: {available:,.1f} GiB" if available is not None
        else "  memory available: could not be read")
    if floor:
        say(f"  a launch is refused below: {floor} GiB")
    if (environment := serving_cfg.get("environment") or {}):
        say("  the server is launched with: "
            + " ".join(f"{k}={v}" for k, v in sorted(environment.items())))
    if shutil.which("nvidia-smi"):
        say("  " + _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
                         "--format=csv,noheader"]).replace("\n", "\n  "))
    else:
        say("  nvidia-smi not found")
    total, _used, free = shutil.disk_usage(Path.home())
    say(f"  disk at {Path.home()}: {free / 1e9:,.0f} GB free of {total / 1e9:,.0f} GB")
    cache, from_env = _weights_cache()
    where = "HF_HOME" if from_env else "the default, HF_HOME is not set"
    if cache.is_dir():
        size = _run(["bash", "-c", f"du -sh '{cache}' 2>/dev/null | cut -f1"]) or "unknown"
        say(f"  weights cache {cache} ({where}): {size}")
    else:
        say(f"  weights cache {cache} ({where}): not present")
    say("[3] Models in config/serving.yaml")
    for name, entry in sorted((serving_cfg.get("models") or {}).items()):
        state = "confirmed" if (entry or {}).get("confirmed") else "NOT yet confirmed against the machine"
        say(f"  {name}: {(entry or {}).get('repository')} | {state}")
        say("    command: " + " ".join(serving.launch_argv(name, serving_cfg)))


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    serving_cfg = config.load("serving", root / "config")
    paths = config.load("paths", root / "config")
    out = []
    say = out.append
    say("== python -m rewire serve ==")

    if "--stop" in argv:
        say("  To stop a server:  pkill -TERM -f 'vllm serve'")
        say("  Then check the GPU: nvidia-smi")
        print("\n".join(out))
        return 0

    name = _value(argv, "--command") or _value(argv, "--launch") or _value(argv, "--record")
    if not name:
        check(serving_cfg, say)
        say("RESULT: reported only; nothing was started.")
        print("\n".join(out))
        return 0

    try:
        command = serving.launch_argv(name, serving_cfg)
    except ValueError as error:
        print("\n".join(out) + f"\nSTOP (serve): {error}")
        return 1
    say(f"  model: {name}")
    say("  command: " + " ".join(command))

    if "--command" in argv:
        say("RESULT: printed only; nothing was started.")
        print("\n".join(out))
        return 0

    environment = serving_cfg.get("environment") or {}
    if environment:
        say("  environment: " + " ".join(f"{k}={v}" for k, v in sorted(environment.items())))

    if "--launch" in argv:
        floor = serving_cfg.get("min_available_gib")
        available = serving.available_memory_gib()
        if available is not None:
            say(f"  memory available now: {available:,.1f} GiB"
                + (f" (a launch needs {floor} GiB)" if floor else ""))
        if floor and available is not None and available < float(floor):
            say(f"  STOP: {available:,.1f} GiB is available and a launch needs {floor} GiB.")
            say("        The engine's weights, this machine's desktop and the engine's own")
            say("        kernel build all draw on the same memory. Close what you can and")
            say("        try again; nothing was started.")
            say("RESULT: FAILED: too little memory to start safely")
            print("\n".join(out))
            return 1
        log_path = root / serving_cfg["log_folder"] / f"serving_{name}.log"
        pid = serving.launch(command, log_path, root, environment)
        say(f"  started: pid {pid}, log {log_path.relative_to(root)}")
        say(f"  it survives a closed terminal; watch it with: tail -f {log_path.relative_to(root)}")

    say(f"  waiting for {serving_cfg['base_url']} to list a model "
        f"(up to {serving_cfg['ready_timeout_s'] / 60:.0f} minutes)")
    readiness = serving.wait_until_ready(serving_cfg["base_url"], serving_cfg["ready_timeout_s"],
                                         serving_cfg["ready_poll_s"], _get_json)
    say(f"  ready: {readiness['ready']} after {readiness['polls']} checks"
        + (f" | {readiness['detail']}" if readiness.get("detail") else ""))
    if readiness["ready"]:
        say("  model ids the server answers under: " + ", ".join(readiness["served_ids"]))

    extra = {}
    if readiness["ready"]:
        try:
            extra["models_endpoint"] = _get_json(serving_cfg["base_url"].rstrip("/") + "/models")
        except Exception as error:                     # the record simply says it could not be read
            extra["models_endpoint_error"] = f"{type(error).__name__}: {error}"[:200]
    cache, from_env = _weights_cache()
    extra["weights_cache"] = str(cache)
    extra["weights_cache_from_hf_home"] = from_env
    record = serving.build_record(name, serving_cfg, command, readiness,
                                  serving.engine_version(serving.serving_python(serving_cfg)),
                                  extra)
    path = serving.write_record(root / paths["results"], record)
    say(f"  written: {path.relative_to(root)}")
    if not readiness["ready"]:
        say("  The server did not come up. The log named above says why; nothing else was changed.")
    else:
        say("  Copy the recorded repository, revision and quantisation into config/serving.yaml "
            "and set confirmed: true.")
    say("RESULT: " + ("PASSED" if readiness["ready"] else "FAILED: the server did not become ready"))
    print("\n".join(out))
    return 0 if readiness["ready"] else 1


def record_summary(path: Path) -> dict:
    """The parts of a serving record the preflight and the paper quote."""
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    return {key: record.get(key) for key in
            ("name", "engine", "engine_version", "repository", "revision_requested",
             "quantisation", "served_ids", "recorded_at")}
