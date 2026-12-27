# What comes next

Step 1 is prepared, nothing else is started. Each step needs the author's go, and GPU or long CPU work goes through the UnitcellMD queue.

| # | step | needs | what it settles |
|---|---|---|---|
| **1** | **t₊ and L_ij of M1 from the existing V-2 trajectories** (1 M EC:EMC, 20 °C, 66.5 ns analysed) | the trajectories on the compute workstation; no new MD | which ion M1 gets more wrong (rule R1). Expected error of t₊ about 0.06. The measured t₊ (±0.1) then limits the answer |
| **2** | **The full gradient from fluctuations** (phase I2, [proposal](design-i2.md)): stage A for EMC, stage B adds DMC and EC | A: SC-7's EMC trajectories and about 1 h of new gas runs, CPU only. B: about 5 h of GPU, after R1's neat-liquid test | A: whether the method works, and which single parameters cannot be the only cause. B: Lennard-Jones or charges |
| **3** | **σ(EMC) and a larger ε(EMC) step in the electrolyte**, plus the same knobs for DMC | about 5 ns per probe on the GPU, as in the scan of 2026-11-24 | removes the two assumptions that carry most of the level-3 error |
| **4** | **The same inversion on R1**, the polarizable model, once it has neat-EMC and neat-DMC results | R1's gates 2 and 3 | whether polarization removes the gap, or only moves it |

## Step 1: when the result is there

The study is prepared in UnitcellMD as `studies/2026-12-24_m1-tplus-v2`; it has no result yet. This repository already knows
the file it will write, `result/tplus.json`. Once that file is on UnitcellMD's main branch, with that branch checked out:

```sh
python3 tools/make_snapshot.py PATH_TO_UnitcellMD
.venv/bin/ucmd-inverse all
```

- **The first command** copies every input from that commit, not only the new file. Look at the diff of `data/snapshot`
  before reading any change in the results. As long as the file is missing, the command names it.
- **The second command** checks the file (frames, signs, pooling, κ against V-2) and then evaluates R1. A file that fails
  is refused with the name of the check.
- **Then update [findings.md](findings.md) section 1 by hand.** `tests/test_findings.py` ties its numbers and the R1 outcome
  to `results/*.json`, so the tests fail until the text and that test say what the results say.

## Phase I2: every parameter at once

**Corrected 2026-12-27:** the existing trajectories cover only part of this. The gas runs stored no frames, and neat DMC and EC
have no long run with the right thermostat. The design, its costs and its reading rules are in [design-i2.md](design-i2.md).

The scan moved three knobs, one run per value. For a static property A the derivative with respect to any parameter θ
follows from one equilibrium trajectory:

∂⟨A⟩/∂θ = ⟨∂A/∂θ⟩ − β (⟨A ∂U/∂θ⟩ − ⟨A⟩⟨∂U/∂θ⟩)

Density and ΔH_vap then give one gradient entry per Lennard-Jones type and charge, instead of one per scanned knob.

- **Check first:** the derivative with respect to ε(EMC) must agree with the SC-7 map, which was made by explicit runs.
- **Limit:** the formula holds for static averages. Diffusion, viscosity and conductivity still need explicit runs, or a
  static quantity that stands in for them.
- **Limit:** many parameters against few measurements stays under-determined. The gain is in the resolution matrix: it
  shows which atom types the neat-liquid data can tell apart, and where QM has to decide.
- **Where it runs:** energies are re-evaluated outside this repository. It reads the resulting table, and never imports
  engine code.
