# Findings of phase I1 and of phase I2, stage A

2026-12-24, inputs from UnitcellMD at `1a1f88b`. **Updated 2026-12-31** with M1's t₊ (rule R1, §1) and stage A of phase I2
(rules R8 and R9, §3); no other result changed. **Diagnosis, not a fit:** no number here is a force-field parameter
([design §1](design.md)). M1 is the project's fixed-charge OPLS-AA model. All values come from `results/*.json`; errors are
1 SD.

## In short

**Can the measurements be modelled backwards?** Yes, with a different answer at each level:

| from the measurement back to | works? | why |
|---|---|---|
| how the ions must move together (Onsager and Stefan–Maxwell coefficients) | **yes, uniquely** | κ, t₊, D± and the thermodynamic factor are enough to fix all three coefficients |
| why the conductivity is wrong (viscosity, density, ions) | **yes, coarsely** | an ion error below a factor of 1.3–1.6 stays hidden |
| which force-field term is wrong | **only a direction** | few measurements, many parameters; seven of 14 EMC parameters are ruled out as the *only* cause |

**What is wrong with M1?**

> M1's clearest error is that its linear carbonate EMC is too cohesive. Liquids without any ions show it: neat EMC is 3 %
> too dense, its heat of vaporization is 14 kJ/mol too high and its viscosity 2.8 times too high. This error is large
> enough to cause the whole conductivity gap of 1 M LiPF₆ in EC:EMC. Depending on two untested assumptions, its share lies
> between about one third and all of the gap. **It is not shown to be the only error**, and the data hint at a second one
> between salt and solvent.

## 1. What the MD should produce

LiPF₆ in EC:EMC 3:7, 1 M, 20 °C, solvent frame, from Landesfeind & Gasteiger 2019:

| quantity | target | M1 |
|---|---|---|
| κ | 0.840 ± 0.025 S/m | 0.347 ± 0.047 S/m |
| t₊ | 0.16 ± 0.10 | 0.295 ± 0.023 |
| carried by Li⁺ / by PF₆⁻ | 0.134 ± 0.084 / 0.705 ± 0.086 S/m | 0.103 ± 0.019 / 0.245 ± 0.030 S/m |
| L⁰₊₊, L⁰₋₋, L⁰₊₋ in 10³⁷ (J m s)⁻¹ | 1.49 ± 0.50, 3.72 ± 0.74, 0.97 ± 0.54 | 0.58 ± 0.05, 1.13 ± 0.06, 0.18 ± 0.09 |
| L⁰₊₋ / √(L⁰₊₊ L⁰₋₋) | 0.41 ± 0.13 | 0.22 ± 0.10 |

M1's column comes from the seven 10 ns runs of V-2 (UnitcellMD, `studies/2026-12-24_m1-tplus-v2`). Its errors are a jackknife over
the runs.

- **Li⁺ and PF₆⁻ should drift partly together.** That is what the positive cross coefficient means. Nyman 2008, a second
  laboratory at 25 °C, agrees within 1 SD.
- **Which ion is worse (R1): not resolved.** R1 compares ln(target/M1) of the two partial conductivities:
  g₊ − g₋ = −0.79 ± 0.75, only 1.05 SD, and the rule asks for 2. Every variant of M1's value reads the same.
- **"Not resolved" does not mean that both ions are equally wrong, or that Li⁺ is right.** With M1's error of 0.023, R1 names
  PF₆⁻ only if M1's t₊ is above 0.46, and it cannot name Li⁺ at any value.
- **The measured t₊ is the limit, not the simulation.** Of the error of 0.75, the measurement alone gives 0.74, M1 alone 0.11.
  The measured error is the project's band of ±0.1, taken as 1 SD. Taken as 2 SD, R1 would just name PF₆⁻ (2.03 SD); the rule
  uses 1 SD.
- **Each ion alone:** M1's PF₆⁻ carries too little current, by a factor of 2.9 (ln: 1.06 ± 0.17). For Li⁺ nothing is
  resolved (ln: 0.27 ± 0.65).
- **Limits of M1's t₊:** one concentration and one temperature. The lags (0.19–0.94 ns) lie before the ions' diffusive regime,
  so the true error may be larger. V-2's slow modes are about 3.6 K too warm. The error came out below the 0.04 to 0.06
  expected before the run, and from seven runs it is itself good to about 30 %. At 0.06 R1 would read the same.
- **The errors are mostly stand-ins.** Only κ has a printed uncertainty. For t₊, D± and the thermodynamic factor the
  project's acceptance bands serve as 1 SD.

## 2. Why the conductivity is too low

ln(κ_exp/κ_M1), split with Gruber's measured Walden relation:

| state | gap | viscosity | rest | reading (R2) |
|---|---|---|---|---|
| Gruber electrolyte, 0 °C | 1.32 ± 0.17 | 1.32 ± 0.14 | +0.01 ± 0.23 | viscosity and density explain the gap |
| 25 °C | 0.71 ± 0.13 | 0.86 ± 0.18 | −0.15 ± 0.24 | the same |
| 45 °C | 0.64 ± 0.08 | 0.84 ± 0.11 | −0.19 ± 0.15 | the same |
| EC:EMC 3:7, 20 °C | 0.88 ± 0.14 | 1.35 ± 0.13 | −0.45 ± 0.20 | the ions are faster than the viscosity implies |

- **"Explain" means that no ion error is resolved.** It does not show that the ions are right.
- **The simulated viscosity is the weak input.** Read at half the integration time, the rest at 0 and 25 °C becomes
  +0.32 ± 0.20 and +0.29 ± 0.19. The EC:EMC reading flips in 5 of 8 variants.
- **In EC:EMC the solvent error alone does not cover the viscosity.** The electrolyte's viscosity error exceeds that of neat
  EMC by 0.45 ± 0.16 in ln η. In the Gruber electrolyte nothing is resolved beyond neat EMC.

## 3. Which interaction

**From neat EMC to the electrolyte.** Neat EMC's density and heat of vaporization would need ε(EMC) × 0.766 ± 0.016 and
σ(EMC) × 0.972 ± 0.004. That is an extrapolation outside the simulated map, never confirmed by a run. Carried into the
electrolyte with the scan's response, and without using any conductivity, it predicts

- a gain of **0.80 ± 0.24** in ln κ, against a gap of **0.88 ± 0.14** (R3: "one error, the EMC cohesion, is enough").
- **The test has little power.** Over the untested choices the predicted share runs from 0.34 to 1.20 of the gap, and a
  further factor of 1.7 in κ would go unseen.

**DMC shows the same error**, again without ions: its heat of vaporization is at least 12 kJ/mol too high.

**The other suspects:**

| suspect | what the data say |
|---|---|
| **ion charges (ζ)** | ζ × 0.78 alone would also close κ. It cannot repair neat EMC, which has no ions. With neat EMC included: ln ζ = −0.02 ± 0.13, no change resolved |
| **Li⁺ size (σ)** | not determined |
| **ε(EMC): wrong value, or something else?** (R4) | the SAPT2+ pairs would need ε × 0.873 ± 0.062, the liquid × 0.766: 1.8 SD apart. Undecided between a wrong value, a wrong functional form, and many-body effects |

**Which EMC parameter alone? (phase I2, stage A.)** The fluctuations of neat EMC give the slopes of ln ρ and ln ΔH_vap for 14
parameters ([design-i2](design-i2.md)).

- **The method works (R8): "agrees".** For ε of all atoms together, the six slopes have errors of 6 to 16 % (limit 25 %) and differ
  from SC-7's explicit runs by at most 1.7 combined SE (limit 3.36).
- **What R9 tests:** could *one* parameter, changed alone, move ρ and ΔH_vap in the proportion that neat EMC needs (−0.031 and −0.299
  in the logarithm)? It is "ruled out as the only cause" if it misses by more than 2.91 SE with the slopes at ε × 1.00 **and** at
  ε × 0.85.

| parameter | misfit in SE at ε × 1.00 / × 0.85 | R9 |
|---|---|---|
| ε, carbonyl C | −3.6 / −5.0 | ruled out as the only cause |
| ε, carbonyl O | +0.4 / −0.3 | not resolved |
| ε, ester O | −4.8 / −5.0 | ruled out as the only cause |
| ε, alkyl C | −4.4 / −3.7 | ruled out as the only cause |
| ε, H | −1.1 / −0.7 | not resolved |
| σ, carbonyl C | +1.7 / +2.1 | not resolved |
| σ, carbonyl O | +3.7 / +3.6 | ruled out as the only cause |
| σ, ester O | +1.2 / +0.7 | not resolved |
| σ, alkyl C | +3.8 / +4.8 | ruled out as the only cause |
| σ, H | +4.1 / +4.8 | ruled out as the only cause |
| all charges × one factor | −4.0 / −3.5 | ruled out as the only cause |
| charge from O to C in C=O | −2.4 / −1.3 | not resolved |
| charge from ester O to carbonyl C | +0.7 / +1.7 | not resolved |
| charge from alkyl C to its H | −3.0 / −1.4 | not resolved |

- **Seven are ruled out as the only cause, seven are not resolved, none reads "possible".** So no parameter is named.
- **"Ruled out as the only cause" is not "right".** Each of the seven may still be wrong together with others. Combinations are not
  tested, and neither are torsions, many-body effects or the form of the potential.
- **"Not resolved" is not "possible".** With the errors of these seven, the same test would also have passed a proportion known to
  be wrong, at one or both points. So a small misfit, as for ε of the carbonyl O, is no evidence for that parameter.
- **Lennard-Jones or charges stays open.** Both kinds are in both groups. It is the question of stage B, which is not decided.
- **The 14 readings are not independent.** All slopes at one ε come from the same 150 liquid frames.
- **Some exclusions are close.** The errors come from 10 blocks, so chance exceeds 2.91 SE more often than the intended 5 %. With
  Student's t the limit for one point and 14 parameters would be 3.91 SE; only ε of the ester O and σ of H exceed that at both points.
- **R8 tests the formula, not the runs.** The slopes and SC-7's map come from the same liquid runs.
- **The slopes are local, the needed change is large**, and it includes the measured ΔH_vap with ±1 kJ/mol.

**A hint of a second error.** M1's density error changes sign with concentration: +2.8 % without salt, +1.3 % at 1 M, −2.0 %
at 3 M (in ln ρ). If a solvent correction lowers the density at every concentration, it makes 3 M worse; whether a softer
solvent would also change the salt's volume is untested. So the good density at 1 M is where two errors cancel, and it is
not evidence for anything.

**Limits that apply to all of this section**

- The scan's ε(EMC) knob also changes the attraction between EMC and the ions, and between EMC and EC.
- It covered ε × 0.85–1.05. The value used here lies outside.
- σ(EMC) was never varied in the electrolyte. Its effect is bounded, not measured.
- Three knobs are a small family. An error outside it is absorbed by ζ, not flagged.

## 4. What this means for the force field

1. **Repair the linear carbonates first, on the neat liquids.** The error is visible there, without ions, at the lowest cost.
   This supports the project's order: R1 on neat EMC and DMC before the electrolyte.
2. **Do not lower ζ to reach the conductivity.** It would work numerically and hide the solvent error.
3. **Then check the salt.** Density against concentration, 0 to 3 M, is the cheapest test of the second error.
4. **To learn which ion M1 gets more wrong, a better measured t₊ is needed**, not more simulation (R1, §1). At the
   present two values its error would have to be below about 0.05.

The order of work is in the [roadmap](roadmap.md).

## 5. How far to trust it

- **The method recovers known answers.** In synthetic cases the 68 % intervals hold the truth in 64–71 % of cases.
- **Independent review.** A reviewer re-derived all headline numbers from the raw data and got the same values. It found the
  first conclusion too strong: that version counted the 1 M density as evidence. The rules it made sharper are dated in
  [design §7](design.md).
- **Held-out data.** Gruber 2026, Landesfeind 2019 and the neat-EMC data were used here to say where to look. A change chosen
  because of this page cannot be validated on the same numbers alone. Each result lists its data under `uses_experiment`.
- **AI disclosure.** Code, review and text were written by Claude Code (Claude Opus 5.6) at the author's request. The author
  has not yet reviewed them.
