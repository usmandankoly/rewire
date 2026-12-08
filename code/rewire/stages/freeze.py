"""python -m rewire freeze [--verify] [--note TEXT]: fix everything before the
first call (step 8 of the execution order; Methods, Pre-specification).

Without --verify it WRITES freeze/fingerprints.json once, refusing if the
file exists or if a required input is missing (the origin audit, the
negatives audit, the stored inputs, the assignments, the blocks, the reviewed
cues, the measures, the model configuration). With --verify it recomputes
every fingerprint, applies the amendment log, and reports any difference.
It also lists the amendments on record.
"""
from __future__ import annotations

from pathlib import Path

from rewire import config, freeze


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    note = argv[argv.index("--note") + 1] if "--note" in argv else ""
    out = []
    say = out.append
    if "--verify" in argv:
        if not (root / "freeze" / "fingerprints.json").is_file():
            say("RESULT: FAILED: no freeze on record")
            print("\n".join(out))
            return 1
        problems = freeze.verify(root)
        say(f"[1] Verification of the freeze of {freeze.load(root)['frozen_at']}")
        for problem in problems[:40]:
            say(f"  {problem}")
        if len(problems) > 40:
            say(f"  ... and {len(problems) - 40} more")
        say(f"[2] Amendments on record: {len(freeze.amendments(root))}")
        for entry in freeze.amendments(root):
            say(f"  {entry['at']}: {entry['text']} ({len(entry.get('files', {}))} files)")
        say("RESULT: " + ("PASSED (the freeze holds)" if not problems else f"FAILED: {len(problems)} differences"))
        print("\n".join(out))
        return 1 if problems else 0
    missing = freeze.missing_required(root)
    say("[1] Required inputs")
    for name in freeze.REQUIRED:
        say(f"  [{'FAIL' if name in missing else 'PASS'}] {name}")
    if missing:
        say("RESULT: FAILED: the freeze refuses to proceed without: " + ", ".join(missing))
        print("\n".join(out))
        return 1
    path = freeze.write(root, note)
    body = freeze.load(root)
    say(f"[2] Frozen {len(body['files'])} files at {body['frozen_at']} -> {path.relative_to(root)}")
    say("  Export a dated copy of the study notebook now and archive it with the code (Supplementary Note 1).")
    say("RESULT: PASSED")
    print("\n".join(out))
    return 0
