# Findings of phase I1

2026-12-24, inputs from UnitcellMD at `806c5e8`. **Diagnosis, not a fit:** no number here is a force-field parameter
([design §1](design.md)). M1 is the project's fixed-charge OPLS-AA model. All values come from `results/*.json`; errors are
1 SD.

## In short

**Can the measurements be modelled backwards?** Yes, with a different answer at each level:

| from the measurement back to | works? | why |
|---|---|---|
| how the ions must move together (Onsager and Stefan–Maxwell coefficients) | **yes, uniquely** | κ, t₊, D± and the thermodynamic factor are enough to fix all three coefficients |
| why the conductivity is wrong (viscosity, density, ions) | **yes, coarsely** | an ion error below a factor of 1.3–1.6 stays hidden |
| which force-field term is wrong | **only a direction** | few measurements, many parameters |

**What is wrong with M1?**

> M1's clearest error is that its linear carbonate EMC is too cohesive. Liquids without any ions show it: neat EMC is 3 %
> too dense, its heat of vaporization is 14 kJ/mol too high and its viscosity 2.8 times too high. This error is large
> enough to cause the whole conductivity gap of 1 M LiPF₆ in EC:EMC. Depending on two untested assumptions, its share lies
> between about one third and all of the gap. **It is not shown to be the only error**, and the data hint at a second one
> between salt and solvent.

## 1. What the MD should produce

LiPF₆ in EC:EMC 3:7, 1 M, 20 °C, solvent frame, from Landesfeind & Gasteiger 2019:

| quantity | target |
|---|---|
| κ | 0.840 ± 0.025 S/m |
| carried by Li⁺ / by PF₆⁻ | 0.134 ± 0.084 / 0.705 ± 0.086 S/m |
| L⁰₊₊, L⁰₋₋, L⁰₊₋ in 10³⁷ (J m s)⁻¹ | 1.49 ± 0.50, 3.72 ± 0.74, 0.97 ± 0.54 |
| L⁰₊₋ / √(L⁰₊₊ L⁰₋₋) | 0.41 ± 0.13 |

- **Li⁺ and PF₆⁻ should drift partly together.** That is what the positive cross coefficient means. Nyman 2008, a second
  laboratory at 25 °C, agrees within 1 SD.
- **M1's anion is too slow** by a factor of about 2 or more, unless its t₊ is negative. For Li⁺ nothing follows.
- **Which ion is worse (R1): not evaluable.** No long-time t₊ of M1 exists at this state. One short-time value does
  (lags up to 10 ps, centre-of-mass frame): 0.49 ± 0.03. The ions are not diffusive there, so it is not used.
- **R1 may stay open even with t₊.** The study is prepared ([roadmap](roadmap.md), step 1). With its expected error of about
  0.06, R1 names PF₆⁻ only if M1's t₊ is above 0.48, and it cannot name Li⁺ at any value. The measured 0.16 ± 0.10 is the
  main limit. "Not resolved" would therefore not mean that Li⁺ is right.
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
4. **Compute t₊ and L_ij of M1** from the trajectories that already exist.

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
