"""Import boundary (UnitcellMD CLAUDE.md invariant 2) and 'no builder input' (design section 1)."""

import ast
from pathlib import Path

FORBIDDEN = ("ucmd_builder", "ucmd_bridge", "ucmd_engine", "ucmd_launch", "ucmd_analysis")
ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "src" / "ucmd_inverse"


def imported_modules(path: Path) -> set[str]:
    """Absolute module names imported by a Python source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_no_cross_component_imports() -> None:
    violations = [
        f"{path.name} imports {name}"
        for path in sorted(PACKAGE_DIR.rglob("*.py"))
        for name in sorted(imported_modules(path))
        if name.split(".")[0] in FORBIDDEN
    ]
    assert not violations, "\n".join(violations)


def test_scanner_detects_forbidden_imports(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text(f"import numpy\nfrom {FORBIDDEN[0]}.sub import thing\n", encoding="utf-8")
    assert f"{FORBIDDEN[0]}.sub" in imported_modules(source)


def test_results_hold_no_system_package_or_recipe() -> None:
    assert not list((ROOT / "results").rglob("*.ucsys")) + list((ROOT / "results").rglob("*.toml"))
