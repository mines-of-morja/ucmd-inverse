"""Command line: ``ucmd-inverse transport|budget|sensitivity|gradient|all [--out DIR]``."""

import argparse
import json
from importlib import import_module
from pathlib import Path

from ucmd_inverse import __version__
from ucmd_inverse.snapshot import data_dir, manifest

LEVELS = ("transport", "budget", "sensitivity", "gradient")


def compute(level: str) -> dict:
    """The result of one level, with its provenance."""
    result = import_module(f"ucmd_inverse.{level}").run()
    source = manifest()
    result["_meta"] = {
        "tool": f"ucmd-inverse {__version__}",
        "level": level,
        "input_repository": source["repository"],
        "input_commit": source["commit"],
        "status": "diagnosis, not a force-field parameter (docs/design.md section 1)",
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ucmd-inverse", description=__doc__)
    parser.add_argument("level", choices=[*LEVELS, "all"])
    parser.add_argument("--out", type=Path, default=data_dir().parent / "results")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for level in LEVELS if args.level == "all" else (args.level,):
        path = args.out / f"{level}.json"
        text = json.dumps(compute(level), indent=1, ensure_ascii=False, allow_nan=False)
        path.write_text(text + "\n", encoding="utf-8")
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
