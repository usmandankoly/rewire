"""python -m rewire amend --text "..." [--files a b c] [--withdraw d]: record an
amendment to the freeze (plan G11).

Appends a dated entry to freeze/amendments.jsonl with the current fingerprint
of each named file, so that a change made after the freeze is on record and
the verification accepts exactly that change. Nothing in
freeze/fingerprints.json is ever edited.
"""
from __future__ import annotations

from pathlib import Path

from rewire import config, freeze


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    if "--text" not in argv:
        print("usage: python -m rewire amend --text \"why and what\" [--files path ...] "
              "[--withdraw path ...]")
        return 2
    text = argv[argv.index("--text") + 1]

    def listed(flag: str) -> list[str]:
        """The values after `flag`, stopping at the next flag.

        The first version of this dropped the flags themselves but did not
        stop at one, so `--files a b --withdraw c` recorded c as a changed
        file as well. Amendment 21 carries that error: it names
        tests/test_descriptives.py among its files and also withdraws it.
        """
        if flag not in argv:
            return []
        values = []
        for value in argv[argv.index(flag) + 1:]:
            if value.startswith("--"):
                break
            values.append(value)
        return values

    files = listed("--files")
    withdrawn = listed("--withdraw")
    refused = [name for name in withdrawn if not freeze.withdrawable(name)]
    if refused:
        print("a fingerprint may be withdrawn only for a path no frozen glob covers; "
              "these stay frozen: " + ", ".join(refused))
        return 2
    # The mistake of amendment 20: a path the freeze does not scan can be recorded
    # as changed, and verify then reports it missing for the rest of the study.
    covered = freeze.fingerprints(root)
    uncovered = [name for name in files if (root / name).is_file() and name not in covered]
    if uncovered:
        print("the freeze does not cover these paths, so recording them as changed would make "
              "verify report them missing from now on: " + ", ".join(uncovered))
        print("nothing was recorded. Use --withdraw if you are correcting such an entry.")
        return 2
    entry = freeze.amend(root, text, files, withdrawn)
    print(f"recorded at {entry['at']}: {entry['text']}")
    for name, digest in entry["files"].items():
        print(f"  {name} {digest[:16]}")
    for name in entry.get("withdrawn", []):
        print(f"  withdrawn from the freeze: {name}")
    return 0
