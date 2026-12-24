"""Read-only access to the committed input data in ``data/snapshot``.

The snapshot is a byte-identical copy of result files of the UnitcellMD umbrella repository at one
commit (``data/snapshot/MANIFEST.json``). Every read checks the file's SHA-256, so a result cannot
rest on an edited input. ``tools/make_snapshot.py`` is the only writer.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any


class SnapshotError(RuntimeError):
    """A snapshot file is missing, not listed, or differs from its recorded hash."""


def data_dir() -> Path:
    """``UCMD_INVERSE_DATA`` if set, else ``data/`` of the source checkout."""
    env = os.environ.get("UCMD_INVERSE_DATA")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "data"


def manifest() -> dict[str, Any]:
    path = data_dir() / "snapshot" / "MANIFEST.json"
    if not path.is_file():
        raise SnapshotError(f"no manifest at {path}: set UCMD_INVERSE_DATA to the data folder")
    return json.loads(path.read_text(encoding="utf-8"))


def load(source_path: str) -> Any:
    """Parsed JSON of one snapshot file, named by its path in the umbrella repository."""
    files = manifest()["files"]
    if source_path not in files:
        raise SnapshotError(f"{source_path} is not in the snapshot manifest")
    path = data_dir() / "snapshot" / source_path
    if not path.is_file():
        raise SnapshotError(f"{source_path} is listed in the manifest but missing")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != files[source_path]["sha256"]:
        raise SnapshotError(f"{source_path} differs from its recorded SHA-256")
    return json.loads(raw)


def available(source_path: str) -> bool:
    """Is this optional file in the snapshot? False only where the manifest records it as absent.

    A name the manifest does not know raises, so neither a typo nor an old manifest can pass for
    "not computed yet". True says only that the file is listed: ``load`` still refuses a broken one.
    """
    listed = manifest()
    if source_path in listed["files"]:
        return True
    if source_path in listed.get("optional_absent", []):
        return False
    raise SnapshotError(f"{source_path} is neither in the snapshot nor recorded as absent")


def ledger(entry: str) -> dict[str, Any]:
    """One entry of the project's literature ledger (value, source, location, notes)."""
    entries = load("docs/research/summary/literature.json")["entries"]
    if entry not in entries:
        raise SnapshotError(f"no ledger entry {entry}")
    return entries[entry]


def transcribed(key: str) -> dict[str, Any]:
    """One number that the umbrella repository states only in prose (``data/transcribed.json``)."""
    entries = json.loads((data_dir() / "transcribed.json").read_text(encoding="utf-8"))["entries"]
    if key not in entries:
        raise SnapshotError(f"no transcribed entry {key}")
    return entries[key]
