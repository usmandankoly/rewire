"""No numeric constant other than 0, 1 or 2 may sit in the statistics code.

Every threshold, margin and count is read from config/ (Plan, Section 4).
"""
import ast
from pathlib import Path

ALLOWED = {0, 1, 2}
PACKAGE = Path(__file__).resolve().parents[1] / "code" / "rewire"


def numeric_constants(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            if node.value not in ALLOWED:
                yield node.lineno, node.value


def test_statistics_code_holds_no_hidden_constants():
    found = []
    for folder in ("stats", "analysis"):
        for path in sorted((PACKAGE / folder).glob("*.py")):
            found += [f"{path.name}:{line}: {value}" for line, value in numeric_constants(path)]
    assert not found, "numeric constants outside config: " + "; ".join(found)
