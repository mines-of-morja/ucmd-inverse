"""The committed inputs are complete and unedited."""

import importlib.util
import json
import subprocess
from pathlib import Path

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


def test_optional_file_is_listed_absent_or_an_error(tmp_path, monkeypatch) -> None:
    root = tmp_path / "snapshot"
    root.mkdir()
    entry = {"sha256": "0" * 64, "bytes": 8}
    listed = {"commit": "0" * 40, "files": {"a.json": entry}, "optional_absent": ["b.json"]}
    (root / "MANIFEST.json").write_text(json.dumps(listed), encoding="utf-8")
    monkeypatch.setenv("UCMD_INVERSE_DATA", str(tmp_path))
    assert snapshot.available("a.json")
    assert not snapshot.available("b.json")
    with pytest.raises(snapshot.SnapshotError, match="nor recorded as absent"):
        snapshot.available("typo.json")
    with pytest.raises(snapshot.SnapshotError, match="missing"):  # listed, but not there
        snapshot.load("a.json")


@pytest.fixture
def make_snapshot():
    path = Path(__file__).resolve().parents[1] / "tools" / "make_snapshot.py"
    spec = importlib.util.spec_from_file_location("make_snapshot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_snapshot_optional_and_required(tmp_path, make_snapshot) -> None:
    repo, out = tmp_path / "repo", tmp_path / "out"
    out.mkdir()

    def commit(name: str) -> None:
        (repo / name).write_text(f'{{"name": "{name}"}}', encoding="utf-8")
        user = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        for args in (["add", name], [*user, "commit", "-q", "--no-gpg-sign", "-m", name]):
            subprocess.run(["git", "-C", str(repo), *args], check=True)

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    commit("required.json")
    (repo / "optional.json").write_text("{}", encoding="utf-8")  # not committed: does not count
    (out / "optional.json").write_text("stale", encoding="utf-8")
    names = (["required.json"], ["optional.json"])
    manifest = make_snapshot.make(repo, out, *names)
    assert list(manifest["files"]) == ["required.json"]
    assert manifest["optional_absent"] == ["optional.json"]
    assert not (out / "optional.json").exists()

    commit("optional.json")
    manifest = make_snapshot.make(repo, out, *names)
    assert list(manifest["files"]) == ["required.json", "optional.json"]
    assert manifest["optional_absent"] == []
    assert json.loads((out / "optional.json").read_text("utf-8")) == {"name": "optional.json"}
    with pytest.raises(subprocess.CalledProcessError):
        make_snapshot.make(repo, out, ["required.json", "never.json"], [])


def test_manifest_covers_what_the_tool_copies(make_snapshot) -> None:
    listed = snapshot.manifest()
    assert set(make_snapshot.FILES) <= set(listed["files"])
    known = {*listed["files"], *listed["optional_absent"]}
    assert known == {*make_snapshot.FILES, *make_snapshot.OPTIONAL}
