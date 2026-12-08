"""Every module imports what it uses.

Module 18 added `measured_at` to the preflight's report using `dt.datetime`
without importing datetime. Nothing caught it: the line sits inside the
per-model loop of main(), which no test reaches without a live endpoint, so the
tests passed and the freeze was written over a module that raised NameError the
first time a real preflight finished its calls. It cost the Qwen preflight a
crash after all 200 attempts had been made.

A name used as `alias.attribute` anywhere in a module must be imported
somewhere in that module. This is narrow on purpose -- it checks the standard
module aliases this codebase uses, not every name -- but it is exactly the
mistake that got through, and it needs no linter to be installed.
"""
import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Aliases that are always modules in this codebase. A local variable with one of
# these names would be a convention breach worth failing on.
ALIASES = {
    "ast", "collections", "csv", "dataclasses", "datetime", "dt", "functools",
    "hashlib", "html", "io", "itertools", "json", "math", "np", "os", "pd",
    "pathlib", "pickle", "platform", "random", "re", "shutil", "signal",
    "sqlite3", "statistics", "string", "subprocess", "sys", "textwrap",
    "threading", "tiktoken", "time", "tomllib", "traceback", "unicodedata",
    "urllib", "uuid", "warnings", "yaml", "zipfile",
}


def _modules() -> list[Path]:
    return sorted(path for path in (REPO / "code" / "rewire").rglob("*.py")
                  if "__pycache__" not in path.parts)


def test_there_are_modules_to_check():
    assert len(_modules()) > 20, "the check found almost nothing, so it is not checking anything"


def test_every_module_imports_the_modules_it_uses():
    problems = []
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imported.add(alias.asname or alias.name)
        used = {node.value.id for node in ast.walk(tree)
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)}
        missing = sorted((used & ALIASES) - imported)
        if missing:
            problems.append(f"{path.relative_to(REPO)} uses {', '.join(missing)} without importing it")
    assert not problems, "\n".join(problems)


def test_the_check_would_have_caught_the_bug_it_was_written_for(tmp_path):
    """A module using dt.datetime without importing datetime must fail the check."""
    source = "def when():\n    return dt.datetime.now()\n"
    tree = ast.parse(source)
    imported = {alias.asname or alias.name.split(".")[0]
                for node in ast.walk(tree) if isinstance(node, ast.Import)
                for alias in node.names}
    used = {node.value.id for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)}
    assert sorted((used & ALIASES) - imported) == ["dt"]
