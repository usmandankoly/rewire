"""The single entry point: python -m rewire <stage> (Plan, Section 4).

Each stage is a module in rewire.stages with a main(argv) function. The
dispatcher discovers them, so adding a stage never changes this file.
"""
from __future__ import annotations

import importlib
import pkgutil
import sys

from rewire import stages


def available() -> list[str]:
    return sorted(module.name for module in pkgutil.iter_modules(stages.__path__)
                  if not module.name.startswith("_"))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: python -m rewire <stage> [options]")
        print("stages: " + ", ".join(available()))
        return 2
    name = argv[0]
    if name not in available():
        print(f"unknown stage {name!r}; stages: " + ", ".join(available()))
        return 2
    module = importlib.import_module(f"rewire.stages.{name}")
    try:
        return int(module.main(argv[1:]))
    except (AssertionError, ValueError) as error:
        print(f"STOP ({name}): {error}")
        return 1
    except OSError as error:                 # a file the stage needs is absent or unreadable
        print(f"STOP ({name}): {error}")
        return 1
