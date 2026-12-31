# ucmd-inverse, design of phase I2: Lennard-Jones or charges, and which atoms?

- **Status:** written 2026-12-27. **Stage A approved by the author the same day** ("continue, agreed") and evaluated 2026-12-31:
  R8 "agrees", R9 in [findings.md](findings.md) §3. The text below is as it was before the result. Stage B is not
  decided; it waits for D5. Sources named by study are in [UnitcellMD](https://github.com/mines-of-morja/UnitcellMD).
- **Question:** phase I1 found that M1's EMC holds together too strongly. Which part of the force field does it: the
  Lennard-Jones (LJ) terms or the charges, and on which atoms?
- **Order:** stage A now (CPU only). Stage B is decided after D5, the test of the polarizable model R1 on
  neat EMC and DMC. If R1 is right there, M1's error is of little interest and stage B is not worth its GPU time.
- **Diagnosis, never a fit** (design.md §1). No number from here is a parameter.

## 1. Idea

SC-7 changed ε of all EMC atoms together, one run per value. The derivative with respect to *any* parameter θ follows from
one equilibrium run at constant pressure, without changing θ in the dynamics:

    ∂ln ρ/∂θ   = β cov(V, ∂U/∂θ) / ⟨V⟩
    ∂ΔH_vap/∂θ = [⟨∂U/∂θ⟩ − β cov(U, ∂U/∂θ)]_gas − (1/N) [⟨∂U/∂θ⟩ − β cov(U, ∂U/∂θ)]_liquid

∂U/∂θ comes from re-evaluating the energies of the stored frames. The LJ tail correction and the 1–4 pairs depend on θ and
are included. This holds for static averages only, not for κ, η or D.

**Knobs: 14.** The five LJ classes have the same values in LigParGen's EMC, DMC and EC.

| family | knobs |
|---|---|
| LJ (10) | ln ε and ln σ of: carbonyl C, carbonyl O, ester O, alkyl C, H |
| charges (4) | overall factor (LigParGen's 1.14); charge moved between C and O of C=O, between carbonyl C and ester O, between alkyl C and its H |

## 2. What the existing runs allow

Checked in the study plans on 2026-12-27. **The roadmap said that existing trajectories are enough. That was wrong.**

| data | state | usable? |
|---|---|---|
| EMC liquid, SC-7, ε × 1.00, 0.85, 0.70 | 2 ns each, a frame every 10 ps, thermostat of ADR 0020 | **yes**, 150 frames each after the skip |
| EMC liquid, SC-1 | 3 × 2 ns, a frame every 2 ps, but Nosé–Hoover: slow modes about 3.6 K too warm | only as a cross-check |
| EMC gas, SC-7 | energies only, no frames | rerun with frames: 9 runs, 46 min of CPU last time |
| DMC liquid | 0.5 ns, Nosé–Hoover | no, new runs |
| EC liquid, LigParGen | 0.5 ns, Nosé–Hoover | no, new runs |

**Expected noise.** For Gaussian fluctuations a covariance from n independent frames has the relative error √((1 + 1/r²)/n),
with r the correlation of the two quantities. For 150 frames that is 12 % at r = 1, 18 % at 0.5, 28 % at 0.3. Frames 10 ps
apart may still be correlated, which makes it worse. So the slope for all ε together should come out, and single atom classes
may not. Stage A measures this.

## 3. Stage A: EMC, no GPU

1. Rerun the 9 gas runs of SC-7 with a frame every 10 ps; otherwise unchanged.
2. Evaluate ∂U/∂θ of the 450 liquid frames and the gas frames for all 14 knobs. The code belongs in a UnitcellMD study
   (`studies/2026-12-27_i2a-emc-gradient`) and uses `tools/oracle` (OpenMM), as D2 did. It writes one table; `ucmd-inverse`
   reads only that.
3. Apply rules R8 and R9.

**Cost:** about 1 h of CPU for the gas, about half an hour for the liquid (4.4 s per frame at 7680 atoms, measured on another,
busy computer). With geometric mixing, sums of r⁻¹² and r⁻⁶ per pair of atom classes give all ten LJ derivatives in one pass, and
seven Coulomb energies give the charges.

## 4. Stage B: the control, after D5

**EMC alone cannot separate LJ from charges:** two measurements stand against 14 knobs. Liquids with the same LJ classes and
different polarity can. EC built from these types misses ΔH_vap by only +1.7 % (ADR 0014), EMC by about 35 %. A change that
repairs EMC must not break EC.

- **Runs:** neat EMC, DMC and LigParGen EC, 3 seeds of 2 ns each, a frame every 1 ps, ADR 0020 statics, plus gas runs.
- **Cost:** about 5 h of GPU, from SC-7's 32 min per 2 ns at 7500 atoms.
- **Check on data not used:** SAPT2+ energies of the 12 EMC and 12 DMC pairs. The 12 EC pairs do not count here, because they
  were computed with M1's Caleman EC, not with LigParGen's.

## 5. Reading rules, fixed before any result

Known when these were written: SC-7's map, D2, the pair energies, and all results of I1.

- **R8, does the method work (stage A).** Compare the slope for all ε together with SC-7's explicit map. The parabola through
  its three points gives:

  | ε × | 1.00 | 0.85 | 0.70 |
  |---|---|---|---|
  | ∂ln ρ/∂ln ε | 0.219 ± 0.006 | 0.272 ± 0.002 | 0.334 ± 0.004 |
  | ∂ln ΔH_vap/∂ln ε | 1.061 ± 0.016 | 1.043 ± 0.007 | 1.023 ± 0.024 |

  - Any slope with an error above 25 % of its value: "too noisy". Existing frames do not suffice.
  - Otherwise, any of the six apart by more than 3.36 combined SE (5 % for six comparisons): "disagrees". No result for single
    atom classes is reported until the reason is found.
  - The errors above are the map's noise only. A parabola through three points has no check on its own shape.
- **R9, single causes (stage A).** Neat EMC needs Δln ρ = −0.031 and Δln ΔH_vap = −0.299. A knob that is the only cause must move
  both in this proportion: g_ρ · Δ_H = g_H · Δ_ρ.
  - Off by more than 2.91 SE (5 % for 14 knobs): "ruled out as the only cause".
  - Otherwise: "possible", or "not resolved" if the test would also have passed the slopes of all ε together, which are
    known to fail (no single ε meets both targets).
  - **Power, estimated beforehand:** the slopes of all ε together would fail by 3.1 SE if each slope is good to 12 %, and by only
    2.2 SE at 18 % (errors taken as independent, target ΔH_vap ± 1 kJ/mol). So the existing frames are just enough at best.
  - Slopes are local and the change is large. A knob is ruled out only if it also fails with the slopes at ε × 0.85.
  - **Made precise on 2026-12-27, before any result.** "Would also have passed": the test is repeated with the knob's own
    g_H and errors, but with g_ρ/g_H of all ε together from the map. If |misfit| ≤ 2.91 there at either point, the test is blind.
  - **R8's limit was 2.64 SE until 2026-12-27.** The author raised it to 3.36 before any result existed (§6, question 4). The
    errors come from 10 blocks, so the differences follow Student's t with about 9 degrees of freedom, not a normal distribution.
    A correct method would have read "disagrees" in about 15 % of cases at 2.64 SE; at 3.36 SE it is 5 %. The price: a real
    disagreement between 2.64 and 3.36 SE now passes.
- **R10, LJ or charges (stage B).** Six data, ρ and ΔH_vap of three liquids. Compare the marginal likelihood of "LJ only" with
  that of "charges only". A family is named if |ln K| > 3 with the same sign at all three prior widths (§6, Q2). If neither
  family fits (p < 0.05): "neither alone". Otherwise: "not separated".
- **R11, check on the pairs (stage B).** The change required by the named family predicts new pair energies. Apart from SAPT2+
  by more than 2 combined SE: "the liquid and the pairs cannot both be met", which points to many-body effects or to the
  functional form.

## 6. Questions for the author

1. **Approve stage A?** Yes, 2026-12-27.
2. **Prior widths for stage B.** R10 depends on how far LJ and charges may plausibly move, and the two have different units.
   Proposal: for the charges, the difference between LigParGen's and the QM (RESP) charges in `tools/qm`; for LJ, 0.15, 0.3 and
   0.6 in ln θ as in R5. The LJ widths have no source yet.
3. **EC control: which temperature?** EC melts near 36 °C, so 25 °C is a supercooled liquid. Proposal: 40 °C, if a checked
   ΔH_vap at that temperature is found for the ledger.
4. **R8's limit: 2.64 or 3.36 SE?** 3.36, decided by the author on 2026-12-27 and confirmed on 2026-12-28, before the study ran.
   2.64 was meant to give 5 % false alarms and gave about 15 %, see §5. R9's 2.91 SE and the 25 % limit stay.

## 7. Not in this phase

New parameters, the electrolyte, transport, M1's Caleman EC, and R1 itself.
