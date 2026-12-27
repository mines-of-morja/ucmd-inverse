# ucmd-inverse, design of phase I1

- **Status:** written 2026-12-24, before any analysis code. Built on the author's request of that day; **waits for the
  author's review**. The reading rules (§5) are fixed here first.
- **Question (author, 2026-12-24):** can the measurements be modelled backwards, to find what the MD should produce and
  why, and which mistakes the force field makes?

## 1. The one rule: diagnosis, never a fit

ADR 0027 and decision F1 of UnitcellMD: no experimental number enters a force-field parameter; viscosity, conductivity
and t₊ are the test. An inverse model could quietly break this. Therefore:

1. **No output of this repository is a force-field parameter.** Results are named "required change if this knob alone
   (or these knobs) had to explain the gap". They say where to look; the new value comes from QM.
2. No file here is in a format the builder reads.
3. **Data used here to choose a change is no longer held out for that change.** Every result lists the experimental
   data it used (`uses_experiment`), so a later validation can exclude them.

## 2. Three levels, from unique to ambiguous

| level | from | to | unique? |
|---|---|---|---|
| **1. Transport** (`transport`) | κ, t₊, D±, thermodynamic factor (TDF) | Onsager L⁰_ij, Stefan–Maxwell Đ_ij, partial ion conductivities | **yes**, where all four are measured: three numbers from three |
| **2. Error budget** (`budget`) | κ, η, ρ, model and measured | share of the κ gap explained by viscosity, density, and a rest | yes, given the measured Walden relation |
| **3. Force field** (`sensitivity`) | gaps in ρ, ΔH_vap, κ and QM pair energies | changes of ζ, σ(Li⁺), ε(EMC), σ(EMC) | **no**: many force fields give the same few numbers. We report what is determined, what is not, and whether any point of the family fits |

Level 1 is what the MD *should* produce. Level 2 says *why* it does not. Level 3 says *which interactions* could be
responsible.

## 3. Data

Byte-identical copies of result files from UnitcellMD at one commit (`data/snapshot`, SHA-256 in the manifest), plus
numbers that exist only in its prose (`data/transcribed.json`, each with a verbatim quote). No new MD is run. Every
number in the code comes from one of these through `ucmd_inverse.snapshot`; none is typed in.

## 4. Methods

**Level 1.** Linear Onsager theory of a binary 1:1 salt in the solvent frame, conventions of UnitcellMD design A11 and
ADR 0013. With σ± = F²(L⁰±± − L⁰₊₋): κ = σ₊ + σ₋, t₊ = σ₊/κ. D± with the Newman TDF gives det L⁰, hence L⁰₊₋. The
Stefan–Maxwell frictions follow from L⁰. Uncertainty by Monte Carlo over the measured inputs. The frame of a measured D±
(solvent or volume) is carried as a stated alternative.

**Level 2.** Gruber's density-corrected Walden fit (ledger `gruber2026_table1_dcw_mass_action`), log σ = A + α log(c/η) +
γ log ρ, gives ln(κ_exp/κ_MD) = α ln(η_MD/η_exp) + γ ln(ρ_exp/ρ_MD) + rest. The rest is what viscosity and density do
not explain.

**Level 3.** Gaps in ln y are linear in ln θ: Δ = J θ + noise. J from the 1 M scan (2026-11-24) and the neat-EMC map
(SC-7); noise covariance from the replicated baselines, because κ_NE and the D_i are strongly correlated. Gaussian prior on
θ, posterior in closed form, resolution matrix, and a χ² test of whether any θ fits.

Assumptions that must be stated with every level-3 number:
- **linearity in the logarithms**, checked only inside the scanned range;
- the scan measured κ_NE, experiment gives κ: the ionicity κ/κ_NE is taken as unchanged by the knobs;
- σ(EMC) was never varied in the electrolyte, so its transport effect is unknown and must be bounded, not guessed.

## 5. Reading rules, fixed before the code

Known when these were written: all inputs in `data/`, and rough hand estimates of the ε(EMC) comparison in R4 (about 0.77
from thermodynamics, 0.8–0.9 from the QM pairs). So R4 is a stated rule, not a blind one.

- **R1, which ion (level 1).** Gap g± = ln(σ±,exp/σ±,MD). If |g₊ − g₋| > 2 SD: the ion with the larger gap is named.
  Otherwise "not resolved".
- **R2, viscosity (level 2).** SD(rest) > 0.35: "not decisive". Otherwise |rest| < 2 SD: "viscosity and density explain the
  gap"; rest > 2 SD: "an ion-specific error on top"; rest < −2 SD: "the ions are faster than the viscosity implies".
- **R3, thermodynamics predicts transport (level 3).** The ε(EMC), σ(EMC) that neat EMC's ρ and ΔH_vap require predict a κ
  gap P; the observed one is N. SD(P − N) > 0.5: "not decisive"; |P − N| < 2 SD: "one error, the EMC cohesion, is enough";
  otherwise the sign says whether something is missing or overshoots.
- **R4, value or form (level 3).** ε(EMC) required by neat-liquid thermodynamics against ε(EMC) required by the SAPT2+
  EMC–EMC pairs. Apart by more than 2 combined SD: "no single ε serves both: the functional form, not only the value, is
  wrong". Otherwise "compatible with a wrong value".
- **R5, determined or not (level 3).** A knob is *determined* if its posterior variance is below 25 % of the prior's,
  *implicated* if also |mean| > 2 SD. Reported for prior widths 0.15, 0.3 and 0.6 in ln θ; a verdict that changes with the
  width is "prior-dependent".
- **R6, does any point fit (level 3).** χ² of the joint fit with p < 0.05: "no force field in this family fits all data".
- **R7, does the method work.** Twin experiments: known θ, synthetic data with the real noise, invert. The 68 % intervals
  must contain the truth in 60–76 % of at least 1000 cases, and level 1 must return its input to 10⁻⁹. If not, no level-3
  result is reported.

## 6. Not in phase I1

- **The full force-field gradient.** Three scanned knobs are a small family. For static properties (ρ, ΔH_vap, g(r)) the
  derivative with respect to *every* LJ and charge parameter follows from fluctuations in trajectories that already
  exist: ∂⟨A⟩/∂θ = ⟨∂A/∂θ⟩ − β(⟨A ∂U/∂θ⟩ − ⟨A⟩⟨∂U/∂θ⟩). This needs the trajectories on the compute workstation. It is the
  proposed phase I2 (`docs/roadmap.md`). (2026-12-27: they exist only for neat EMC, see `docs/design-i2.md` §2.)
- Any new MD run, any parameter proposal, any use of the results in a recipe.

## 7. Amendments after the results

**2026-12-24, after the independent review of the first results.** The rules of §5 stand as written. These points were open
in them and are fixed now, with the results known:

- **R1** compares t₊ only: κ cancels in g₊ − g₋. Where no t₊ of the model exists, the outcome is "not evaluable", not "not
  resolved".
- **R2** "viscosity and density explain the gap" means that no ion-specific error is resolved. The smallest ion factor that
  would have shown is given with every outcome.
- **R3** has low power. Its outcome is always given with the range of P over all combinations of the two untested
  assumptions (curvature in ε(EMC), effect of σ(EMC)).
- **R4** knew two explanations, a wrong value and a wrong form. A third belongs beside them: many-body effects that a
  pair energy does not contain.
- **R6** takes χ² without the prior term, because the prior hides a misfit. The degrees of freedom are the data minus the
  knobs they determine. With none left, the outcome is "nothing is tested".
- **The 1 M density is not evidence.** M1's density error changes sign between 0 and 3 M, so the 1 M value is where two
  errors cancel.

**2026-12-24, before any t₊ of M1 from V-2 was computed.** R1 stands as written. Two points are fixed in advance:

- **t₊ of the model ≤ 0 or ≥ 1** gives "not evaluable", with the ion named in the reason. One partial conductivity is then
  not positive, so its gap g does not exist.
- **R1 is one-sided in practice.** g₊ − g₋ is a difference of logits, and near t₊ = 0 its first-order SD grows faster than
  the difference. With the measured band as 1 SD, Li⁺ can be named only if the error of M1's t₊ is below about 0.016. The
  study expects about 0.06. Each result states the range of t₊ in which an ion could have been named, and "not resolved" is
  never read as "Li⁺ is right".
