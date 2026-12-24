# ucmd-inverse — agent notes

The shared rules are in `../CLAUDE.md`, in the UnitcellMD umbrella repo one level up in the workspace.
Design and reading rules: `docs/design.md`.

## Commands

```sh
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'   # once
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/ucmd-inverse all            # recompute results/*.json
python3 tools/check_transcribed.py .. # quotes against the umbrella repository
```

## Repo rules

- **Diagnosis, never a fit** (design §1). No result is a force-field parameter, and none is called one.
- No typed-in data: every number comes through `ucmd_inverse.snapshot` from `data/`. Physical constants only in
  `constants.py`.
- Never imports builder, engine, bridge or analysis code; `tests/test_architecture.py` enforces this.
- The reading rules in `docs/design.md` §5 were fixed before the results. Do not edit them to fit a result; add a dated
  amendment.
- Every method is validated on synthetic data with a known answer before real data.
