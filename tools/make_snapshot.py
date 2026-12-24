"""Copy the input files from an UnitcellMD checkout into ``data/snapshot`` (byte-identical).

    python3 tools/make_snapshot.py PATH_TO_UnitcellMD

Files are read from the checkout's HEAD commit (``git show``), never from its working tree, so the
recorded commit is what the snapshot contains.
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
REPO_URL = "https://github.com/mines-of-morja/UnitcellMD"


def git(checkout: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(checkout), *args], check=True, capture_output=True
    ).stdout


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    checkout = Path(sys.argv[1])
    commit = git(checkout, "rev-parse", "HEAD").decode().strip()
    out = Path(__file__).resolve().parents[1] / "data" / "snapshot"
    files = {}
    for name in FILES:
        raw = git(checkout, "show", f"{commit}:{name}")
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        files[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest = {"repository": REPO_URL, "commit": commit, "files": files}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"{len(files)} files from {commit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
