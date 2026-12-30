# ucmd-inverse

The bridge from experiment back to the simulation in **UnitcellMD**. It takes measured electrolyte properties and asks what
the molecular dynamics should have produced, why it did not, and which force-field errors could explain the gap.

**It is a diagnosis, never a fit.** No output is a force-field parameter. Parameters come from quantum chemistry
([ADR 0027](https://github.com/mines-of-morja/UnitcellMD/blob/main/docs/decisions/0027-ab-initio-first.md)); this repository
says where to look.

**Status:** first version, 2026-12-24; M1's t₊ and phase I2 stage A added 2026-12-31. Not yet reviewed by the author.

## What it found

The current model M1 is too slow. Its clearest error is a linear carbonate, EMC, that is too cohesive. This shows without any
ions and is large enough to cause the whole conductivity gap at 1 M, but it is not shown to be the only error. Details, error
bars and limits: **[docs/findings.md](docs/findings.md)**.

- **Which ion M1 gets more wrong: not resolved.** The measured t₊ is not precise enough.
- **Which EMC parameter is the cause: none is named.** Seven of 14 are ruled out as the *only* cause, seven are not resolved.

## Three levels

| command | from | to |
|---|---|---|
| `ucmd-inverse transport` | κ, t₊, D±, thermodynamic factor | Onsager L_ij, Stefan–Maxwell Đ_ij: what the MD should produce |
| `ucmd-inverse budget` | κ, η, ρ, measured and simulated | how much of the κ gap is viscosity, density, or ions |
| `ucmd-inverse sensitivity` | gaps in ρ, ΔH_vap, κ, and QM pair energies | which force-field changes could explain them, and what stays undetermined |
| `ucmd-inverse gradient` | slopes of neat EMC for 14 parameters | which single parameters cannot be the only cause ([phase I2](docs/design-i2.md), stage A) |

`ucmd-inverse all` recomputes `results/*.json` in a few seconds. No simulation is run.

## Use

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/ucmd-inverse all
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

Python ≥ 3.12; NumPy is the only dependency.

## Data

`data/snapshot` holds byte-identical copies of result files from [UnitcellMD](https://github.com/mines-of-morja/UnitcellMD) at
one commit, with SHA-256 hashes. `data/transcribed.json` holds the few numbers that exist only in its text, each with a
verbatim quote. After new simulations:

```sh
python3 tools/make_snapshot.py PATH_TO_UnitcellMD
python3 tools/check_transcribed.py PATH_TO_UnitcellMD
```

## Documents

- [docs/design.md](docs/design.md): the method, and the reading rules fixed before the results
- [docs/findings.md](docs/findings.md): results and limits
- [docs/roadmap.md](docs/roadmap.md): what comes next

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
