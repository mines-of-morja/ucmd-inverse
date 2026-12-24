"""Check that every quote in ``data/transcribed.json`` is verbatim in the source repository.

    python3 tools/check_transcribed.py PATH_TO_UnitcellMD

Reads the files at the snapshot's commit. Exits 1 and names the entries that do not match.
"""

import json
import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    commit = json.loads((DATA / "snapshot/MANIFEST.json").read_text(encoding="utf-8"))["commit"]
    entries = json.loads((DATA / "transcribed.json").read_text(encoding="utf-8"))["entries"]
    bad = []
    for key, entry in entries.items():
        shown = subprocess.run(
            ["git", "-C", sys.argv[1], "show", f"{commit}:{entry['path']}"],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
        if entry["quote"] not in shown:
            bad.append(key)
    print(f"{len(entries) - len(bad)} of {len(entries)} quotes found at {commit[:7]}")
    for key in bad:
        print(f"NOT FOUND: {key}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
