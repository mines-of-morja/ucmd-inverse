"""The committed inputs are complete and unedited."""

import json

import pytest

from ucmd_inverse import snapshot


def test_every_manifest_file_loads_and_matches_its_hash() -> None:
    for name in snapshot.manifest()["files"]:
        snapshot.load(name)


def test_edited_file_is_refused(tmp_path, monkeypatch) -> None:
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "a.json").write_text('{"x": 2}', encoding="utf-8")
    listed = {"commit": "0" * 40, "files": {"a.json": {"sha256": "0" * 64, "bytes": 8}}}
    (root / "MANIFEST.json").write_text(json.dumps(listed), encoding="utf-8")
    monkeypatch.setenv("UCMD_INVERSE_DATA", str(tmp_path))
    with pytest.raises(snapshot.SnapshotError, match="SHA-256"):
        snapshot.load("a.json")


def test_unknown_names_are_refused() -> None:
    with pytest.raises(snapshot.SnapshotError):
        snapshot.load("not/listed.json")
    with pytest.raises(snapshot.SnapshotError):
        snapshot.ledger("no_such_entry")
    with pytest.raises(snapshot.SnapshotError):
        snapshot.transcribed("no_such_entry")
