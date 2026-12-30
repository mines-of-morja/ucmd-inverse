# What comes next

Step 1 and stage A of step 2 are done (2026-12-31); nothing else is started. Each step needs the author's go, and GPU or long CPU work goes through the UnitcellMD queue.

| # | step | needs | what it settles |
|---|---|---|---|
| **1, done** | **t₊ and L_ij of M1 from the existing V-2 trajectories** (1 M EC:EMC, 20 °C, 66.5 ns analysed) | — | t₊ = 0.295 ± 0.023. Which ion M1 gets more wrong (rule R1): **not resolved**, because of the error of the measured t₊ (±0.1) |
| **2** | **The full gradient from fluctuations** (phase I2, [proposal](design-i2.md)): stage A for EMC **(done)**, stage B adds DMC and EC | B: about 5 h of GPU, after R1's neat-liquid test; not decided | A: the method works (R8 "agrees"); seven of 14 parameters are ruled out as the only cause, seven are not resolved (R9). B: Lennard-Jones or charges |
| **3** | **σ(EMC) and a larger ε(EMC) step in the electrolyte**, plus the same knobs for DMC | about 5 ns per probe on the GPU, as in the scan of 2026-11-24 | removes the two assumptions that carry most of the level-3 error |
| **4** | **The same inversion on R1**, the polarizable model, once it has neat-EMC and neat-DMC results | R1's gates 2 and 3 | whether polarization removes the gap, or only moves it |

## When a new result is there

`tools/make_snapshot.py` lists the files this repository reads. After one of them changes on UnitcellMD's main branch, with that
branch checked out:

```sh
python3 tools/make_snapshot.py PATH_TO_UnitcellMD
.venv/bin/ucmd-inverse all
```

- **The first command** copies every input from that commit, not only the new file. Look at the diff of `data/snapshot`
  before reading any change in the results. A file that does not exist yet is named.
- **The second command** checks the files of the two studies (`2026-12-24_m1-tplus-v2`: frames, signs, pooling, κ against V-2;
  `2026-12-27_i2a-emc-gradient`: estimator, energy check, sums) and then evaluates the rules. A file that fails is refused with the
  name of the check.
- **Then update [findings.md](findings.md) by hand.** `tests/test_findings.py` ties its numbers and the outcomes of R1, R8 and R9
  to `results/*.json`, so the tests fail until the text and that test say what the results say.

## Phase I2: every parameter at once

**Corrected 2026-12-27:** the existing trajectories cover only part of this. The gas runs stored no frames, and neat DMC and EC
have no long run with the right thermostat. The design, its costs and its reading rules are in [design-i2.md](design-i2.md).

The scan moved three knobs, one run per value. For a static property A the derivative with respect to any parameter θ
follows from one equilibrium trajectory:

∂⟨A⟩/∂θ = ⟨∂A/∂θ⟩ − β (⟨A ∂U/∂θ⟩ − ⟨A⟩⟨∂U/∂θ⟩)

Density and ΔH_vap then give one gradient entry per Lennard-Jones type and charge, instead of one per scanned knob.

- **Check first:** the derivative with respect to ε(EMC) must agree with the SC-7 map, which was made by explicit runs. It does
  (R8, 2026-12-31).
- **Limit:** the formula holds for static averages. Diffusion, viscosity and conductivity still need explicit runs, or a
  static quantity that stands in for them.
- **Limit:** many parameters against few measurements stays under-determined. The gain is in the resolution matrix: it
  shows which atom types the neat-liquid data can tell apart, and where QM has to decide.
- **Where it runs:** energies are re-evaluated outside this repository. It reads the resulting table, and never imports
  engine code.
