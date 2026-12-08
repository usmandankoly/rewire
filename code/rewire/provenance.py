"""Writes the provenance record beside every output (Plan, Section 4).

Each output file gets <name>.provenance.json next to it: what wrote it, when,
from which inputs (path and SHA-256), with which configuration files and which
package versions. The record lets any output be traced to its inputs without
trusting the conversation that produced it.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.metadata as metadata
import json
import platform
import sys
from pathlib import Path

RECORDED_PACKAGES = ("numpy", "pandas", "pyarrow", "scipy", "tiktoken", "pyyaml")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record(output: Path, stage: str, inputs: list[Path], root: Path,
           settings: dict | None = None) -> Path:
    """Write the provenance record for `output` and return the record's path."""
    versions = {}
    for package in RECORDED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    lock = root / "uv.lock"
    body = {
        "output": output.name,
        "output_sha256": sha256_of(output),
        "written_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "stage": stage,
        "inputs": [{"path": str(path.relative_to(root) if path.is_relative_to(root) else path),
                    "sha256": sha256_of(path)} for path in inputs],
        "settings": settings or {},
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "packages": versions,
        "uv_lock_sha256": sha256_of(lock) if lock.is_file() else None,
    }
    path = output.with_name(output.name + ".provenance.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(body, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    return path
