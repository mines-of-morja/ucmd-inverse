"""The committed results are what the code computes from the committed inputs."""

import json
import math

import pytest

from ucmd_inverse.cli import LEVELS, compute
from ucmd_inverse.snapshot import data_dir


def differences(a, b, where=""):
    """Paths at which two JSON values differ (floats: relative 1e-6, absolute 1e-9)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [f"{where}: keys {sorted(a.keys() ^ b.keys())}"]
        return [d for k in a for d in differences(a[k], b[k], f"{where}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: length {len(a)} and {len(b)}"]
        pairs = enumerate(zip(a, b, strict=True))
        return [d for i, (x, y) in pairs for d in differences(x, y, f"{where}/{i}")]
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, int | float) and isinstance(b, int | float):
            same = math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
            return [] if same else [f"{where}: {a} and {b}"]
    return [] if a == b else [f"{where}: {a!r} and {b!r}"]


@pytest.mark.parametrize("level", LEVELS)
def test_committed_result_is_reproduced(level: str) -> None:
    path = data_dir().parent / "results" / f"{level}.json"
    committed = json.loads(path.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(compute(level), allow_nan=False))
    assert not differences(committed, fresh)[:10]


def test_differences_sees_a_changed_number() -> None:
    assert differences({"x": [1.0, 2.0]}, {"x": [1.0, 2.1]}) == ["/x/1: 2.0 and 2.1"]
    assert not differences({"x": 1.0}, {"x": 1.0 + 1e-9})
