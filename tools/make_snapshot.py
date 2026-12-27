"""Copy the input files from an UnitcellMD checkout into ``data/snapshot`` (byte-identical).

    python3 tools/make_snapshot.py PATH_TO_UnitcellMD

Files are read from the checkout's HEAD commit (``git show``), never from its working tree, so the
recorded commit is what the snapshot contains. Every file in FILES must exist there. A file in
OPTIONAL is a result that may not be computed yet: if it is absent, its name is printed and recorded
in the manifest, so the code can tell "not there at this commit" from "nobody looked".
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

FILES = [
    "docs/research/summary/literature.json",
    "docs/research/targets/targets.json",
    "docs/research/summary_261125/data/scan.json",
    "docs/research/summary_261215/data/msd.json",
    "docs/research/trials/T1/t1_result.json",
    "docs/research/trials/T2/t2_result.json",
    "docs/research/trials/T3/t3_result.json",
    "docs/research/finite-size/v2.json",
    "docs/research/density-c-T/v4.json",
    "docs/research/emc-literature/dhvap_baseline.json",
    "docs/research/emc-literature/dhvap_dt0.json",
    "docs/research/emc-literature/dhvap_dmc.json",
    "docs/research/emc-literature/cohesion_split.json",
    "studies/2026-11-28_v1-viscosity-gk/result/viscosity.json",
    "studies/2026-11-28_v1-viscosity-gk/result/transport_t2.json",
    "studies/2026-12-07_sc2-a15-gk-velocities/result/sc2_a15_long.json",
    "studies/2026-12-07_sc7-step1a/result/step1a.json",
    "studies/2026-12-07_sc7-step1a/result/solve.json",
    "studies/2026-12-16_gruber-vc-viscosity-gk-T/result/viscosity_t_com_gated.json",
    "studies/2026-12-21_emc-openmm-crosscheck/result.json",
    "studies/2026-12-21_m1-conformers-qm/result.json",
    "studies/2026-12-21_m1-emc-pairs-qm/result.json",
    "studies/2026-12-22_m1-dmc-ec-pairs/result.json",
]
OPTIONAL = [
    "studies/2026-12-24_m1-tplus-v2/result/tplus.json",
    "studies/2026-12-27_i2a-emc-gradient/result/gradient.json",
]
REPO_URL = "https://github.com/mines-of-morja/UnitcellMD"


def git(checkout: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(checkout), *args], check=True, capture_output=True
    ).stdout


def exists(checkout: Path, commit: str, name: str) -> bool:
    """Is the file in the commit? A git failure raises; only an empty listing means absent."""
    return bool(git(checkout, "ls-tree", "--name-only", commit, "--", name).strip())


def make(checkout: Path, out: Path, required: list[str], optional: list[str]) -> dict:
    """Write the files and the manifest to ``out``; return the manifest."""
    commit = git(checkout, "rev-parse", "HEAD").decode().strip()
    absent = [name for name in optional if not exists(checkout, commit, name)]
    files = {}
    for name in [*required, *(name for name in optional if name not in absent)]:
        raw = git(checkout, "show", f"{commit}:{name}")
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        files[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    for name in absent:  # a copy from another commit must not lie next to this manifest
        (out / name).unlink(missing_ok=True)
    manifest = {
        "repository": REPO_URL,
        "commit": commit,
        "files": files,
        "optional_absent": absent,
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(__file__).resolve().parents[1] / "data" / "snapshot"
    manifest = make(Path(sys.argv[1]), out, FILES, OPTIONAL)
    print(f"{len(manifest['files'])} files from {manifest['commit']}")
    for name in manifest["optional_absent"]:
        print(f"optional, not in this commit: {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
