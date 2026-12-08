"""Loads the configuration files.

No threshold, margin or count is written in the analysis code; all are read
from `config/` through this module (Plan, Section 4, Configuration).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


def load(name: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load `config/<name>.yaml` as a dictionary."""
    path = (config_dir or CONFIG_DIR) / f"{name}.yaml"
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a mapping")
    return data
