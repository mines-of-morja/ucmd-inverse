"""Level 1: from measured κ, t₊, D± and TDF to the coefficients an MD run should produce.

Binary 1:1 salt (+, −) in one merged solvent (0), solvent frame (SOL), per particle:
J_i = −Σ_j L_ij ∇μ_j, so L is in 1/(J m s). Conventions of UnitcellMD design A11 and ADR 0013.

**Inversion.** Write Λ = κ/e² = L₊₊ + L₋₋ − 2L₊₋, S₊ = L₊₊ − L₊₋ = t₊Λ, S₋ = L₋₋ − L₊₋ = (1 − t₊)Λ.
A11 gives D± = (2kT·TDF/c)·det L/Λ. With G = D± c/(2kT·TDF) that is det L = GΛ, and since
det L = S₊S₋ + L₊₋Λ,

    L₊₋ = G − t₊(1 − t₊)Λ,   L₊₊ = t₊Λ + L₊₋,   L₋₋ = (1 − t₊)Λ + L₊₋.

So κ, D±, TDF > 0 already force det L > 0 and with it a positive-definite L, for any t₊. The check
of positive-definiteness therefore cannot expose inconsistent measurements, only unphysical input.

**Stefan–Maxwell** (derived here). Force balance per volume, v the species velocities:

    c_i ∇μ_i = Σ_j K_ij (v_j − v_i),   K_ij = K_ji = kT c_i c_j / (c_T Đ_ij),   c_T = c₀ + 2c.

With J_i = c(v_i − v₀) this is −∇μ = R J, R = L⁻¹, with R₊₊ = (K₊₀ + K₊₋)/c², R₋₋ = (K₋₀ + K₊₋)/c²,
R₊₋ = −K₊₋/c². Inverting the 2×2 matrix,

    K₊₋ = c² L₊₋/det L,   K₊₀ = c² S₋/det L,   K₋₀ = c² S₊/det L,

    Đ₊₋ = kT det L/(c_T L₊₋),   Đ₊₀ = kT c₀ det L/(c c_T S₋),   Đ₋₀ = kT c₀ det L/(c c_T S₊).

The usual concentrated-solution forms follow: t₊ = Đ₊₀/(Đ₊₀ + Đ₋₀); 1/κ = kT/(c_T e²) · (1/Đ₊₋ +
c₀ t₋/(c Đ₋₀)); D± = TDF (c_T/c₀) D̃ with D̃ = 2Đ₊₀Đ₋₀/(Đ₊₀ + Đ₋₀), the D̃ that Nyman 2008 tabulates.
Đ₊₋ and Đ₋₀ have poles where L₊₋ or t₊ passes zero, so uncertainties are taken on 1/Đ.

**Frames.** D±^VOL = (1 − c ν_e) D±^SOL (A11 §2). MD reports the barycentric frame (COM); the
inverse of A11's transformation is (T⁻¹)_ij = δ_ij − ω_j, so L^COM = T⁻¹ L T⁻ᵀ, t₊^COM = ω₀t₊ + ω₋.

**t₊ and L_ij of M1** come from the study in ``TPLUS`` once its result is in the snapshot. Until
then rule R1 is "not evaluable" and the output names the missing file. The file is checked against
the relations above and against V-2 before any use (``check_tplus``).

This is a diagnosis: no number here is a force-field parameter (docs/design.md section 1).
"""

import math
from typing import Any

import numpy as np

from ucmd_inverse.constants import E_CHARGE_C, K_B_J_PER_K, N_A_PER_MOL, ZERO_CELSIUS_K
from ucmd_inverse.snapshot import available, ledger, load

SEED = 20261224
DRAWS = 40_000
Z95 = 1.959963984540054  # normal quantile: the half-width of a 95 % interval in SD

TARGETS = "docs/research/targets/targets.json"
V2 = "docs/research/finite-size/v2.json"
T1 = "docs/research/trials/T1/t1_result.json"
SC2 = "studies/2026-12-07_sc2-a15-gk-velocities/result/sc2_a15_long.json"
TPLUS = "studies/2026-12-24_m1-tplus-v2/result/tplus.json"  # optional: may not be computed yet

LF_KAPPA = "landesfeind2019_kappa_eq15_ec_emc"
LF_TPLUS_TEXT = "landesfeind2019_tplus_1M_20C_ec_emc"
LF_TABLE3 = "landesfeind2019_table3_eq21_eq22_ec_emc"
LF_DPM = "landesfeind2019_dpm_eq18_ec_emc"
LF_RHO = "landesfeind2019_density_fit_ec_emc_3_7"
NY_KAPPA = "nyman2008_kappa_eq22_ec_emc_25C"
NY_TABLE3 = "nyman2008_table3_transport_25C"
NY_DEFS = "nyman2008_table1_transport_definitions"
LEHNERT_T = "lehnert2025_tplus_vol_ec_emc"
MARCUS = "marcus2004_single_ion_volumes_pc_25C"

L_UNIT = "1/(J m s)"
D_UNIT = "m2/s"


# --- the exact relations -----------------------------------------------------------------------


def number_density(c_mol_l):
    """mol/L to 1/m³."""
    return np.asarray(c_mol_l) * 1e3 * N_A_PER_MOL


def onsager_from_measured(kappa, t_plus, d_pm_sol, tdf, c_mol_l, temperature_k):
    """(L₊₊, L₋₋, L₊₋) in the solvent frame from κ (S/m), t₊^SOL, D±^SOL (m²/s) and Newman's TDF."""
    lam = kappa / E_CHARGE_C**2
    g = d_pm_sol * number_density(c_mol_l) / (2 * K_B_J_PER_K * temperature_k * tdf)
    l_pm = g - t_plus * (1 - t_plus) * lam
    return t_plus * lam + l_pm, (1 - t_plus) * lam + l_pm, l_pm


def measured_from_onsager(l_pp, l_mm, l_pm, tdf, c_mol_l, temperature_k):
    """The forward map: (κ, t₊^SOL, D±^SOL)."""
    lam = l_pp + l_mm - 2 * l_pm
    det = l_pp * l_mm - l_pm**2
    d_pm = 2 * K_B_J_PER_K * temperature_k * tdf / number_density(c_mol_l) * det / lam
    return E_CHARGE_C**2 * lam, (l_pp - l_pm) / lam, d_pm


def inverse_stefan_maxwell(l_pp, l_mm, l_pm, c_mol_l, c0_mol_l, temperature_k):
    """(1/Đ₊₀, 1/Đ₋₀, 1/Đ₊₋) in s/m². The inverse has no pole where L₊₋ or t₊ is zero."""
    c, c0 = number_density(c_mol_l), number_density(c0_mol_l)
    pre = (c0 + 2 * c) / (K_B_J_PER_K * temperature_k * (l_pp * l_mm - l_pm**2))
    return pre * (l_mm - l_pm) * c / c0, pre * (l_pp - l_pm) * c / c0, pre * l_pm


def onsager_from_inverse_stefan_maxwell(i_p0, i_m0, i_pm, c_mol_l, c0_mol_l, temperature_k):
    """(L₊₊, L₋₋, L₊₋) from (1/Đ₊₀, 1/Đ₋₀, 1/Đ₊₋), by inverting the friction matrix."""
    c, c0 = number_density(c_mol_l), number_density(c0_mol_l)
    pre = K_B_J_PER_K * temperature_k / ((c0 + 2 * c) * c**2)
    k_p0, k_m0, k_pm = pre * c * c0 * i_p0, pre * c * c0 * i_m0, pre * c**2 * i_pm
    det = k_p0 * k_m0 + k_pm * (k_p0 + k_m0)
    return (k_m0 + k_pm) / det, (k_p0 + k_pm) / det, k_pm / det


def com_from_sol(l_pp, l_mm, l_pm, omega_plus, omega_minus):
    """L in the barycentric frame, the one MD reports, from the solvent-frame L."""
    a, b, d, e = 1 - omega_plus, -omega_minus, -omega_plus, 1 - omega_minus
    return (
        a * a * l_pp + 2 * a * b * l_pm + b * b * l_mm,
        d * d * l_pp + 2 * d * e * l_pm + e * e * l_mm,
        a * d * l_pp + (a * e + b * d) * l_pm + b * e * l_mm,
    )


def sol_from_com(l_pp, l_mm, l_pm, omega_plus, omega_minus):
    """A11 section 2: L⁰ = T L^COM Tᵀ with T_ij = δ_ij + ω_j/ω₀, from the frame MD reports."""
    omega_0 = 1 - omega_plus - omega_minus
    p, m = omega_plus / omega_0, omega_minus / omega_0
    return (
        (1 + p) ** 2 * l_pp + 2 * (1 + p) * m * l_pm + m**2 * l_mm,
        p**2 * l_pp + 2 * p * (1 + m) * l_pm + (1 + m) ** 2 * l_mm,
        (1 + p) * p * l_pp + ((1 + p) * (1 + m) + p * m) * l_pm + m * (1 + m) * l_mm,
    )


def nernst_einstein(d_plus, d_minus, c_mol_l, temperature_k):
    """κ of uncorrelated ions, S/m."""
    beta = 1 / (K_B_J_PER_K * temperature_k)
    return E_CHARGE_C**2 * number_density(c_mol_l) * beta * (d_plus + d_minus)


def not_positive_definite(l_pp, l_mm, l_pm):
    """Element-wise: does this L violate the second law?"""
    return np.logical_not((l_pp > 0) & (l_mm > 0) & (l_pp * l_mm - l_pm**2 > 0))


def logit(t):
    """ln(t/(1 − t)) = ln(σ₊/σ₋)."""
    return np.log(t / (1 - t))


# --- composition of the measured electrolyte ---------------------------------------------------


def molar_masses() -> dict[str, float]:
    """g/mol of the ions and of EC:EMC 3:7 taken as one solvent."""
    w = ledger("iupac_atomic_weights")["value"]
    m_ec, m_emc = (
        n_c * w["C"] + n_h * w["H"] + 3 * w["O"] for n_c, n_h in ((3, 4), (4, 8))
    )  # C3H4O3 and C4H8O3
    # EC:EMC 3:7 by weight is the name of the electrolyte, not a measured number.
    solvent = 1 / (0.3 / m_ec + 0.7 / m_emc)
    return {"Li": w["Li"], "PF6": w["P"] + 6 * w["F"], "solvent": solvent}


def composition(c_mol_l: float, t_celsius: float) -> dict[str, float]:
    """Solvent concentration, mass fractions and salt volume from the measured density fit."""
    fit = ledger(LF_RHO)["value"]
    m_li, m_pf6, m_solvent = molar_masses().values()
    rho0 = fit["p1"] + fit["p3"] * (t_celsius + ZERO_CELSIUS_K)
    rho = rho0 + fit["p2"] * c_mol_l
    c = c_mol_l / 1e3  # mol/cm³
    omega_plus, omega_minus = c * m_li / rho, c * m_pf6 / rho
    return {
        "density_g_cm3": rho,
        "c0_mol_l": 1e3 * (rho - c * (m_li + m_pf6)) / m_solvent,
        "omega_plus": omega_plus,
        "omega_minus": omega_minus,
        "omega_0": 1 - omega_plus - omega_minus,
        # For ρ linear in c the partial molar volume of the salt is constant: (M − dρ/dc)/ρ(c = 0).
        "nu_e_cm3_per_mol": (m_li + m_pf6 - 1e3 * fit["p2"]) / rho0,
    }


def volume_factor(c_mol_l: float, t_celsius: float) -> float:
    """D±^VOL/D±^SOL = 1 − c ν_e."""
    return 1 - c_mol_l * composition(c_mol_l, t_celsius)["nu_e_cm3_per_mol"] / 1e3


# --- measured inputs ---------------------------------------------------------------------------


def _bands() -> dict[str, float]:
    bands = load(TARGETS)["bands"]
    return {
        "t_plus": bands["T4"]["absolute"],
        "tdf": bands["T5"]["relative"],
        "d_pm": bands["T6"]["relative"],
    }


def _row(target: str, source: str, c: float, t_celsius: float) -> dict[str, Any]:
    """The one row of the project's target table for this quantity, source and state."""
    hits = [
        r
        for r in load(TARGETS)["rows"]
        if (r["target"], r["ledger_id"], r["c_mol_per_L"], r["T_C"])
        == (target, source, c, t_celsius)
    ]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} rows for {target}, {source}, {c} mol/L, {t_celsius} °C")
    return hits[0]


def _input(value: float, sd: float, unit: str, sources: list[str], sd_basis: str) -> dict[str, Any]:
    return {
        "value": float(value),
        "sd": float(sd),
        "unit": unit,
        "sources": sources,
        "sd_basis": sd_basis,
    }


BAND_T = "stand-in: project band T4 (absolute) taken as 1 SD; the source prints no usable error"
BAND_TDF = "stand-in: project band T5 (relative) taken as 1 SD; parameter bounds without covariance"
BAND_D = (
    "stand-in: project band T6 (relative) taken as 1 SD; T6 was written for self-diffusion, no "
    "band for D± exists; parameter bounds without covariance"
)


def landesfeind_inputs(c: float, t_celsius: float) -> dict[str, Any]:
    """Landesfeind 2019 at one state. Eqs. 19 and 20 are not evaluated (ledger: do_not_evaluate).

    D± is read as the volume-frame coefficient, as Lehnert 2025 reads it and as A11 decided (§7 D1);
    the paper names no frame, so the solvent-frame reading is carried as an alternative.
    """
    band = _bands()
    kappa_row = _row("T3", LF_KAPPA, c, t_celsius)
    # The 3 % error bar of Fig. 8 leads the uncertainty text; float() fails if that text changes.
    kappa_relative = float(kappa_row["uncertainty"].split(" %")[0]) / 100
    if (c, t_celsius) == (1.0, 20):
        t_row, t_source = _row("T4", LF_TPLUS_TEXT, c, t_celsius), LF_TPLUS_TEXT
    else:
        t_row, t_source = _row("T4", LF_TABLE3, c, t_celsius), LF_TABLE3
    tdf = _row("T5", LF_TABLE3, c, t_celsius)["value"]
    d_vol = _row("T6", LF_DPM, c, t_celsius)["value"]
    d_sol = d_vol / volume_factor(c, t_celsius)
    return {
        "source": "landesfeind2019",
        "c_mol_per_L": c,
        "T_C": t_celsius,
        "t_plus_kind": t_row["kind"],
        "kappa": _input(
            kappa_row["value"],
            kappa_relative * kappa_row["value"],
            "S/m",
            [LF_KAPPA],
            "printed error bar of Fig. 8, taken as 1 SD; rounding of the printed fit not added",
        ),
        "t_plus": _input(t_row["value"], band["t_plus"], "1", [t_source], BAND_T),
        "tdf": _input(tdf, band["tdf"] * tdf, "1", [LF_TABLE3], BAND_TDF),
        "d_pm_sol": _input(d_sol, band["d_pm"] * d_sol, D_UNIT, [LF_DPM, LF_RHO], BAND_D),
        "d_pm_as_printed": _input(d_vol, band["d_pm"] * d_vol, D_UNIT, [LF_DPM], BAND_D),
        "d_pm_frame_reading": "VOL",
    }


def nyman_inputs(c: float) -> dict[str, Any]:
    """Nyman 2008 at 25 °C, from the printed polynomials (valid 0.2–2.0 mol/L).

    Nyman prints D̃, which is D±/(TDF·c_T/c₀) in the solvent frame, not Landesfeind's D±. The TDF
    comes from the Fig. 9 numerator, because Table 3 misprints its sign (ledger erratum).
    """
    if not 0.2 <= c <= 2.0:
        raise ValueError(f"Nyman's polynomials hold for 0.2-2.0 mol/L, not {c}")
    band = _bands()
    a = ledger(NY_KAPPA)["value"]
    powers = {"A1": 3.0, "A2": 1.5, "A3": 1.0}
    kappa = sum(a[k][0] * c**p for k, p in powers.items()) / 10
    kappa_sd = np.sqrt(sum((a[k][1] * c**p) ** 2 for k, p in powers.items())) / 10 / Z95
    v = ledger(NY_TABLE3)["value"]
    d_tilde, t_plus, numerator = (
        sum(value * c ** int(key[1:]) for key, value in v[name].items())
        for name in ("D_tilde_m2_s", "tplus_EC_EMC", "TDF_numerator_fig9")
    )
    tdf = numerator / (1 - t_plus)
    c0 = composition(c, 25)["c0_mol_l"]
    d_sol = tdf * (c0 + 2 * c) / c0 * d_tilde
    return {
        "source": "nyman2008",
        "c_mol_per_L": c,
        "T_C": 25,
        "t_plus_kind": "fit",
        "kappa": _input(
            kappa,
            kappa_sd,
            "S/m",
            [NY_KAPPA],
            "printed 95 % intervals of A1..A3, drawn independently (no covariance printed)",
        ),
        "t_plus": _input(t_plus, band["t_plus"], "1", [NY_TABLE3], BAND_T),
        "tdf": _input(tdf, band["tdf"] * tdf, "1", [NY_TABLE3], BAND_TDF),
        "d_pm_sol": _input(
            d_sol, band["d_pm"] * d_sol, D_UNIT, [NY_TABLE3, NY_DEFS, LF_RHO], BAND_D
        ),
        "d_tilde_as_printed": _input(
            d_tilde, np.hypot(band["d_pm"], band["tdf"]) * d_tilde, D_UNIT, [NY_TABLE3], BAND_D
        ),
        "d_pm_frame_reading": "SOL (from D-tilde, Nyman Eq. 5)",
    }


# --- uncertainty -------------------------------------------------------------------------------


def _lognormal(rng, value: float, sd: float, size: int) -> np.ndarray:
    """Median ``value``, relative SD sd/value to first order; for positive quantities."""
    return value * np.exp(sd / value * rng.standard_normal(size))


def draw_inputs(inputs: dict[str, Any], rng, size: int, shared_a: bool = False) -> dict[str, Any]:
    """Monte Carlo draws of the four inputs: t₊ normal (it may be negative), the rest lognormal.

    ``shared_a``: Landesfeind measures a = TDF(1 − t₊) (UnitcellMD design A1.7 §1) and divides out
    t₊, so the errors of TDF and t₊ are linked. The TDF keeps its total SD; the part t₊ causes is
    shared.
    """
    t0, st = inputs["t_plus"]["value"], inputs["t_plus"]["sd"]
    t_plus = t0 + st * rng.standard_normal(size)
    out = {"t_plus": t_plus}
    for key in ("kappa", "d_pm_sol"):
        out[key] = _lognormal(rng, inputs[key]["value"], inputs[key]["sd"], size)
    tdf, rel = inputs["tdf"]["value"], inputs["tdf"]["sd"] / inputs["tdf"]["value"]
    if shared_a:
        own = np.sqrt(max(rel**2 - (st / (1 - t0)) ** 2, 0.0))
        # TDF = a/(1 − t₊) to first order in t₊, so no draw meets the pole at t₊ = 1.
        shared = (t_plus - t0) / (1 - t0)
        out["tdf"] = tdf * np.exp(shared + own * rng.standard_normal(size))
    else:
        out["tdf"] = _lognormal(rng, tdf, rel * tdf, size)
    return out


def derive(kappa, t_plus, d_pm_sol, tdf, c: float, t_celsius: float) -> dict[str, tuple[Any, str]]:
    """Every level-1 quantity from the four inputs, as {name: (value, unit)}."""
    temperature = t_celsius + ZERO_CELSIUS_K
    comp = composition(c, t_celsius)
    sol = onsager_from_measured(kappa, t_plus, d_pm_sol, tdf, c, temperature)
    com = com_from_sol(*sol, comp["omega_plus"], comp["omega_minus"])
    inv = inverse_stefan_maxwell(*sol, c, comp["c0_mol_l"], temperature)
    per_ion = K_B_J_PER_K * temperature / number_density(c)
    l_pp, l_mm, l_pm = sol
    names = ("pp", "mm", "pm")
    out: dict[str, tuple[Any, str]] = {
        "sigma_plus": (t_plus * kappa, "S/m"),
        "sigma_minus": ((1 - t_plus) * kappa, "S/m"),
        **{f"L0_{n}_SOL": (x, L_UNIT) for n, x in zip(names, sol, strict=True)},
        # kT L/c: the collective displacement per ion, on the scale of a self-diffusion.
        **{f"collective_D_{n}_SOL": (per_ion * x, D_UNIT) for n, x in zip(names, sol, strict=True)},
        "distinct_ratio_SOL": (l_pm / np.sqrt(l_pp * l_mm), "1"),
        "kappa_lost_to_cation_anion_correlation": (2 * l_pm / (l_pp + l_mm), "1"),
        **{f"L_{n}_COM": (x, L_UNIT) for n, x in zip(names, com, strict=True)},
        "t_plus_COM": (comp["omega_0"] * t_plus + comp["omega_minus"], "1"),
        "inverse_D_SM_plus_solvent": (inv[0], "s/m2"),
        "inverse_D_SM_minus_solvent": (inv[1], "s/m2"),
        "inverse_D_SM_plus_minus": (inv[2], "s/m2"),
        "D_tilde": (d_pm_sol / tdf * comp["c0_mol_l"] / (comp["c0_mol_l"] + 2 * c), D_UNIT),
    }
    return out


SM_PAIRS = ("plus_solvent", "minus_solvent", "plus_minus")


def _from_inverse(inverse: dict[str, Any]) -> dict[str, Any]:
    """Đ from 1/Đ, with the flag that says whether the pole at 1/Đ = 0 is excluded."""
    return {
        "value": 1 / inverse["value"],
        "sd": inverse["sd"] / inverse["value"] ** 2,
        "unit": D_UNIT,
        "sources": inverse["sources"],
        "resolved": bool(abs(inverse["value"]) > 2 * inverse["sd"]),
        "sd_basis": "first order from 1/D; meaningless where not resolved (pole at 1/D = 0)",
    }


def invert(inputs: dict[str, Any], stream: int, shared_a: bool = False) -> dict[str, Any]:
    """One state: central values, Monte Carlo spread, and what the draws violate (none dropped)."""
    c, t_celsius = inputs["c_mol_per_L"], inputs["T_C"]
    keys = ("kappa", "t_plus", "d_pm_sol", "tdf")
    centre = derive(*(inputs[k]["value"] for k in keys), c, t_celsius)
    draws = draw_inputs(inputs, np.random.default_rng([SEED, stream]), DRAWS, shared_a)
    spread = derive(*(draws[k] for k in keys), c, t_celsius)
    sources = sorted({s for k in keys for s in inputs[k]["sources"]} | {LF_RHO})
    results = {}
    for name, (value, unit) in centre.items():
        x = spread[name][0]
        lo, hi = np.percentile(x, [16, 84])
        results[name] = {
            "value": float(value),
            "sd": float(np.std(x)),
            "p16": float(lo),
            "p84": float(hi),
            "unit": unit,
            "sources": sources,
        }
    for pair in SM_PAIRS:
        results[f"D_SM_{pair}"] = _from_inverse(results[f"inverse_D_SM_{pair}"])
    sol = [spread[f"L0_{n}_SOL"][0] for n in ("pp", "mm", "pm")]
    return {
        "source": inputs["source"],
        "c_mol_per_L": c,
        "T_C": t_celsius,
        "inputs": {k: v for k, v in inputs.items() if k not in ("source", "c_mol_per_L", "T_C")},
        "results": results,
        "checks": {
            "draws": DRAWS,
            "central_L_positive_definite": not bool(
                not_positive_definite(*(centre[f"L0_{n}_SOL"][0] for n in ("pp", "mm", "pm")))
            ),
            "fraction_not_positive_definite": float(np.mean(not_positive_definite(*sol))),
            "fraction_t_plus_not_above_0": float(np.mean(draws["t_plus"] <= 0)),
            "fraction_L_pm_not_above_0": float(np.mean(sol[2] <= 0)),
            "note": "no draw is dropped; kappa, D, TDF > 0 force L positive definite for any t+, "
            "so this check cannot reveal inconsistent measurements",
        },
    }


# --- the MD model M1 ---------------------------------------------------------------------------


def _mean_se(x: list[float]) -> tuple[float, float]:
    a = np.asarray(x, dtype=float)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(a.size))


def model_m1() -> dict[str, Any]:
    """Collective κ and κ_NE of M1 at 1 M, 20 °C from the seven NVT runs of study V-2."""
    v2 = load(V2)
    fit, se = v2["fit"]["estimate"], v2["fit"]["jackknife_se"]
    kappas = [r["kappa"] for r in v2["runs"]]
    mean, sem = _mean_se(kappas)
    lowest = int(np.argmin(kappas))
    rest = _mean_se(kappas[:lowest] + kappas[lowest + 1 :])
    return {
        "model": "M1",
        "kappa": {
            "value": mean,
            "sd": max(sem, se["kappa_mean"]),
            "unit": "S/m",
            "sources": [V2],
            "sd_basis": "larger of the SEM over runs and the source's jackknife",
        },
        "kappa_NE_infinite_box": {
            "value": fit["kappa_NE_inf"],
            "sd": se["kappa_NE_inf"],
            "unit": "S/m",
            "sources": [V2],
        },
        "ionicity": {
            "value": fit["ratio_corrected"],
            "sd": se["ratio_corrected"],
            "unit": "1",
            "sources": [V2],
        },
        "c_mol_per_L": float(np.mean([r["pairs_per_m3"] for r in v2["runs"]]) / N_A_PER_MOL / 1e3),
        "runs": len(kappas),
        "analysed_ns": sum(r["analysed_ps"] for r in v2["runs"]) / 1e3,
        "kappa_per_run": {r["run"]: r["kappa"] for r in v2["runs"]},
        "outlier": {
            "run": v2["runs"][lowest]["run"],
            "kappa": kappas[lowest],
            "mean_without_it": rest[0],
            "sem_without_it": rest[1],
            "note": "kept in the mean; shown because it alone moves it",
        },
    }


# --- t₊ and L_ij of M1 -------------------------------------------------------------------------

C_TOLERANCE = 0.02  # mol/L. Over it the measured t₊ moves by 0.006 (its band is 0.1).
# S/m, of one run's κ. Two codes with the same estimator differ by up to 0.0013 in v2.json
# (``trial_protocol``); the SE of the mean is 0.047.
KAPPA_TOLERANCE = 5e-3
IDENTITY = 1e-5  # of exact relations: above rounding in the file, far below any error bar
SE_TOLERANCE = 0.1  # relative: jackknife conventions differ by less, a wrong formula by more

PAIRS = ("pp", "mm", "pm")
SIZES = ("1x", "2x", "8x")
ESTIMATOR = {"skip_ps": 500.0, "blocks": 5, "fit_window_fraction": [0.1, 0.5], "charges": "formal"}
RUN_KEYS = (
    *(f"L_{n}_COM" for n in PAIRS),
    *("kappa_S_per_m", "kappa_NE_S_per_m", "t_plus_COM", "t_plus_SOL"),
)
TOP_KEYS = {
    *("study", "model", "system", "T_K", "c_mol_per_L", "estimator", "provenance"),
    *("omega_minus", "omega_0", "runs", "pooled", "variants", "by_size"),
}
POOLED_KEYS = (
    *RUN_KEYS,
    *(f"L_{n}_SOL" for n in PAIRS),
    *("sigma_plus_SOL_S_per_m", "sigma_minus_SOL_S_per_m"),
)


def _jackknife(per_run: np.ndarray, f) -> tuple[float, float]:
    """f(mean over runs) and its delete-one-run SE; ``per_run`` has one row per run."""
    n = len(per_run)
    left_out = f(*((per_run.sum(axis=0) - per_run) / (n - 1)).T)
    se = np.sqrt((n - 1) / n * np.sum((left_out - np.mean(left_out)) ** 2))
    return float(f(*per_run.mean(axis=0))), float(se)


def _bad_numbers(data: dict[str, Any]) -> list[str]:
    """Paths of the contract at which no finite number stands, or no positive error."""
    paths = [("T_K",), ("c_mol_per_L",), ("omega_minus",), ("omega_0",), ("pooled", "n_runs")]
    paths += [("pooled", k, x) for k in POOLED_KEYS for x in ("value", "se")]
    paths += [("variants", "mean_of_ratios", "t_plus_SOL", x) for x in ("value", "se")]
    for key in ("t_plus_SOL", "kappa_S_per_m"):
        paths += [("variants", "without_m1_1x_s3", key, x) for x in ("value", "se")]
    for size in SIZES:
        paths += [("by_size", size, "n_runs")]
        paths += [("by_size", size, "t_plus_SOL", x) for x in ("value", "se")]
    for i in range(len(data.get("runs") or [])):
        paths += [("runs", i, "kappa_v2_S_per_m"), ("runs", i, "analysed_ps")]
        paths += [("runs", i, k, x) for k in RUN_KEYS for x in ("mean", "sem")]
    bad = []
    for path in paths:
        node: Any = data
        try:
            for key in path:
                node = node[key]
            good = math.isfinite(node) and (path[-1] not in ("se", "sem") or node > 0)
        except (KeyError, IndexError, TypeError):
            good = False
        if not good:
            bad.append("/".join(map(str, path)))
    return bad


def _require(check: str, ok: Any, detail: str) -> None:
    if not ok:  # a comparison with NaN is False, so it is refused too
        raise ValueError(f"{TPLUS} refused, check '{check}': {detail}")


def _close(check: str, what: str, got: float, want: float, tolerance: float) -> None:
    _require(check, abs(got - want) <= tolerance, f"{what} is {got:.6g}, expected {want:.6g}")


def _kappa(l_pp, l_mm, l_pm):
    return E_CHARGE_C**2 * (l_pp + l_mm - 2 * l_pm)


def _t_plus(l_pp, l_mm, l_pm):
    return (l_pp - l_pm) / (l_pp + l_mm - 2 * l_pm)


def check_tplus(data: dict[str, Any]) -> None:
    """Refuse the file of ``TPLUS`` unless it is what its contract says; the error names the check.

    A wrong frame, sign or pooling would give a plausible t₊ and a wrong reading of R1. So every
    exact relation between the numbers is tested, and κ against V-2, which used the same runs.
    """
    _check_contract(data)
    _check_relations(data)
    _check_runs(data)


def _check_contract(data: dict[str, Any]) -> None:
    names = {
        "study": "2026-12-24_m1-tplus-v2",
        "model": "M1",
        "system": "LiPF6 in EC:EMC 3:7 w:w",
    }
    for key, want in names.items():
        _require("contract names", data.get(key) == want, f"{key} is {data.get(key)!r}")
    # A key nobody agreed on may be a warning: test files of the study carry "synthetic".
    extra = sorted(set(data) - TOP_KEYS)
    _require("contract names", not extra, f"unknown keys {extra}")
    for key, want in ESTIMATOR.items():
        got = (data.get("estimator") or {}).get(key)
        _require("estimator", got == want, f"{key} is {got!r}, V-2 used {want!r}")
    bad = _bad_numbers(data)
    _require("contract numbers", not bad, f"missing, not finite or without a positive SE: {bad}")
    version = (data.get("provenance") or {}).get("ucmd_analysis_version")
    _require("provenance", version, "no version of ucmd-analysis")

    _close("temperature", "T_K", data["T_K"], 20 + ZERO_CELSIUS_K, 0.01)
    _close("concentration", "c_mol_per_L", data["c_mol_per_L"], 1.0, C_TOLERANCE)
    w_minus, w_0, mass = data["omega_minus"], data["omega_0"], molar_masses()
    w_plus, ratio = 1 - w_minus - w_0, mass["Li"] / mass["PF6"]
    _require("mass fractions", min(w_plus, w_minus, w_0) > 0, "one of them is not positive")
    _close("mass fractions", "omega_+/omega_-", w_plus / w_minus, ratio, 0.01 * ratio)


def _check_relations(data: dict[str, Any]) -> None:
    """The exact relations inside the file: κ and t₊ from L in both frames, and the two frames."""
    w_minus, w_0 = data["omega_minus"], data["omega_0"]
    pooled = {k: v["value"] for k, v in data["pooled"].items() if k != "n_runs"}
    com, sol = ([pooled[f"L_{n}_{frame}"] for n in PAIRS] for frame in ("COM", "SOL"))

    kappas = [("pooled kappa (COM)", pooled["kappa_S_per_m"], com)]
    kappas += [("pooled kappa (SOL)", pooled["kappa_S_per_m"], sol)]
    t_plus = [("pooled", pooled["t_plus_COM"], pooled["t_plus_SOL"])]
    for r in data["runs"]:
        mean = {k: r[k]["mean"] for k in RUN_KEYS}
        run_l = [mean[f"L_{n}_COM"] for n in PAIRS]
        kappas.append((f"kappa of {r['run']}", mean["kappa_S_per_m"], run_l))
        t_plus.append((r["run"], mean["t_plus_COM"], mean["t_plus_SOL"]))
    for what, kappa, onsager in kappas:
        size = E_CHARGE_C**2 * (abs(onsager[0]) + abs(onsager[1]))
        _close("kappa from L", what, kappa, _kappa(*onsager), IDENTITY * size)
    for frame, onsager in (("COM", com), ("SOL", sol)):
        key = f"t_plus_{frame}"
        _close("t+ from L", f"pooled {key}", pooled[key], _t_plus(*onsager), IDENTITY)
    for what, t_com, t_sol in t_plus:
        want = (t_com - w_minus) / w_0
        _close("t+ frames", f"t_plus_SOL, {what}", t_sol, want, IDENTITY * max(1, abs(want)))

    moved = sol_from_com(*com, 1 - w_minus - w_0, w_minus)
    for n, got, want in zip(PAIRS, sol, moved, strict=True):
        _close("L frames", f"L_{n}_SOL", got, want, IDENTITY * (abs(moved[0]) + abs(moved[1])))
    for key, l_ii in (("sigma_plus_SOL_S_per_m", sol[0]), ("sigma_minus_SOL_S_per_m", sol[1])):
        want = E_CHARGE_C**2 * (l_ii - sol[2])
        _close("partial conductivities", key, pooled[key], want, IDENTITY * abs(pooled[key]))


def _check_runs(data: dict[str, Any]) -> None:
    """The runs are those of V-2 with its κ, and the pooled values and errors follow from them."""
    runs, v2 = data["runs"], load(V2)["runs"]
    listed, expected = ([(r.get("run"), r.get("size")) for r in x] for x in (runs, v2))
    _require("runs", listed == expected, f"{listed} are not the runs of V-2")
    counts = {"pooled": len(v2)} | {s: sum(r["size"] == s for r in v2) for s in SIZES}
    for name, n in counts.items():
        got = (data["pooled"] if name == "pooled" else data["by_size"][name])["n_runs"]
        _require("runs", got == n, f"n_runs of {name} is {got}, V-2 has {n}")
    for r, old in zip(runs, v2, strict=True):
        name = f"kappa of {r['run']}"
        _close("kappa of V-2", f"copied {name}", r["kappa_v2_S_per_m"], old["kappa"], IDENTITY)
        _close("kappa of V-2", name, r["kappa_S_per_m"]["mean"], old["kappa"], KAPPA_TOLERANCE)
    outlier, without = model_m1()["outlier"], data["variants"]["without_m1_1x_s3"]
    _require("kappa of V-2", outlier["run"].endswith("/m1_1x_s3"), "the outlier is another run")
    got, want = without["kappa_S_per_m"]["value"], outlier["mean_without_it"]
    _close("kappa of V-2", "kappa without m1_1x_s3", got, want, KAPPA_TOLERANCE)

    per_run = _onsager_per_run(data)
    l_size = float(np.abs(per_run).max())
    w_minus = data["omega_minus"]
    w_plus = 1 - w_minus - data["omega_0"]
    pooled = {
        **{f"L_{n}_COM": (lambda *x, i=i: x[i], l_size) for i, n in enumerate(PAIRS)},
        "kappa_S_per_m": (_kappa, 1.0),
        "t_plus_COM": (_t_plus, 1.0),
        "t_plus_SOL": (lambda *x: _t_plus(*sol_from_com(*x, w_plus, w_minus)), 1.0),
    }
    for key, (f, size) in pooled.items():
        (mean, se), got = _jackknife(per_run, f), data["pooled"][key]
        _close("pooling", f"pooled {key}", got["value"], mean, IDENTITY * size)
        _close("pooling", f"SE of pooled {key}", got["se"], se, SE_TOLERANCE * se)


def _onsager_per_run(data: dict[str, Any]) -> np.ndarray:
    """(L₊₊, L₋₋, L₊₋) in the barycentric frame, one row per run."""
    return np.array([[r[f"L_{n}_COM"]["mean"] for n in PAIRS] for r in data["runs"]])


def model_onsager() -> dict[str, Any] | None:
    """t₊, L_ij and what follows from them for M1 at 1 M, 20 °C; None while there is no result.

    Values of the file are taken as they are. What it does not hold (Đ_ij, the distinct ratio) uses
    its estimator: a function of the mean L_ij over the runs, with the jackknife over runs.
    """
    if not available(TPLUS):
        return None
    data = load(TPLUS)
    check_tplus(data)
    w_minus, w_0, c = data["omega_minus"], data["omega_0"], data["c_mol_per_L"]
    w_plus, mass = 1 - w_minus - w_0, molar_masses()
    c0 = c * w_0 / w_minus * mass["PF6"] / mass["solvent"]

    def quantity(value: float, se: float, unit: str) -> dict[str, Any]:
        return {"value": value, "sd": se, "unit": unit, "sources": [TPLUS]}

    units = {
        "kappa": ("kappa_S_per_m", "S/m"),
        "kappa_NE": ("kappa_NE_S_per_m", "S/m"),
        "sigma_plus": ("sigma_plus_SOL_S_per_m", "S/m"),
        "sigma_minus": ("sigma_minus_SOL_S_per_m", "S/m"),
        "t_plus_SOL": ("t_plus_SOL", "1"),
        "t_plus_COM": ("t_plus_COM", "1"),
        **{f"L0_{n}_SOL": (f"L_{n}_SOL", L_UNIT) for n in PAIRS},
        **{f"L_{n}_COM": (f"L_{n}_COM", L_UNIT) for n in PAIRS},
    }
    pooled = data["pooled"]
    results = {k: quantity(pooled[f]["value"], pooled[f]["se"], u) for k, (f, u) in units.items()}

    per_run = _onsager_per_run(data)
    left_out = (per_run.sum(axis=0) - per_run) / (len(per_run) - 1)
    allowed = not not_positive_definite(*np.vstack([per_run.mean(axis=0), left_out]).T).any()
    not_reported = None
    if allowed:
        derived = {
            "distinct_ratio_SOL": (lambda l_pp, l_mm, l_pm: l_pm / np.sqrt(l_pp * l_mm), "1"),
            **{
                f"inverse_D_SM_{pair}": (
                    lambda *sol, i=i: inverse_stefan_maxwell(*sol, c, c0, data["T_K"])[i],
                    "s/m2",
                )
                for i, pair in enumerate(SM_PAIRS)
            },
        }
        for name, (f, unit) in derived.items():
            both = _jackknife(per_run, lambda *com, f=f: f(*sol_from_com(*com, w_plus, w_minus)))
            results[name] = quantity(*both, unit)
        for pair in SM_PAIRS:
            results[f"D_SM_{pair}"] = _from_inverse(results[f"inverse_D_SM_{pair}"])
    else:
        not_reported = (
            "distinct ratio and Stefan-Maxwell D: the mean L of M1, or the mean without one run, "
            "is not positive definite"
        )
    variants, by_size = data["variants"], data["by_size"]
    runs = pooled["n_runs"]
    t_plus_variants = {
        "mean_of_ratios": (variants["mean_of_ratios"]["t_plus_SOL"], runs),
        "without_m1_1x_s3": (variants["without_m1_1x_s3"]["t_plus_SOL"], runs - 1),
        **{f"only_size_{k}": (v["t_plus_SOL"], v["n_runs"]) for k, v in by_size.items()},
    }
    return {
        "study": data["study"],
        "c_mol_per_L": c,
        "c0_mol_per_L": c0,
        "T_K": data["T_K"],
        "runs": runs,
        "estimator": data["estimator"],
        "provenance": data["provenance"],
        "sd_basis": f"jackknife over {runs} runs, so {runs - 1} degrees of freedom",
        "results": results,
        "not_reported": not_reported,
        "t_plus_SOL_per_run": {r["run"]: r["t_plus_SOL"]["mean"] for r in data["runs"]},
        "t_plus_SOL_variants": {
            k: {**quantity(v["value"], v["se"], "1"), "runs": n}
            for k, (v, n) in t_plus_variants.items()
        },
    }


def _sem_at_1ns(omega_0: float) -> float:
    """SEM of t₊^SOL of M1 for 1 ns of trajectory, from the error bar of the SC-2 run.

    Only that run's noise is used, never its values: its README marks them "for the record only".
    """
    sc2 = load(SC2)
    length_ns = (sc2["time_ps"][-1] - sc2["time_ps"][0]) / 1e3
    # t₊^SOL = (t₊^COM − ω₋)/ω₀, so the error scales with 1/ω₀.
    return sc2["onsager"]["einstein"]["t_plus_COM"]["sem"] / omega_0 * length_ns**0.5


def read_r1(t_exp: float, sd_exp: float, t_md: float | None, sd_md: float | None) -> dict[str, Any]:
    """Reading rule R1 of docs/design.md section 5: |g₊ − g₋| > 2 SD names an ion.

    With g± = ln(σ±,exp/σ±,MD) and σ± = t± κ, κ cancels: g₊ − g₋ = logit t₊,exp − logit t₊,MD. The
    SD is first order, because the logarithm does not exist for draws with t₊ ≤ 0.

    **t₊,MD ≤ 0 or ≥ 1** gives "not evaluable". One partial conductivity of the MD is then not
    positive, so that ion's g does not exist and the rule has no g₊ − g₋ to compare with 2 SD.
    "Not resolved" would claim a comparison that was never made. Naming the ion, because its gap
    grows without limit as σ → 0, would be a new rule, and not even the limit of this one: the
    first-order SD grows as 1/t₊, faster than ln(1/t₊), so just above zero R1 names nothing.
    """
    if t_md is None or sd_md is None:
        return {"outcome": "not evaluable", "evaluable": False, "g_plus_minus_g_minus": None}
    if not 0 < t_md < 1:
        ion, sign = ("Li+", "+") if t_md <= 0 else ("PF6-", "-")
        return {
            "outcome": "not evaluable",
            "evaluable": False,
            "g_plus_minus_g_minus": None,
            "reason": f"t+ of the MD is {t_md:.3f}: its partial conductivity of {ion} is not "
            f"positive, so g{sign} = ln(sigma_exp/sigma_MD) does not exist",
        }
    parts = [s / (t * (1 - t)) for t, s in ((t_exp, sd_exp), (t_md, sd_md))]
    diff, sd = float(logit(t_exp) - logit(t_md)), float(np.hypot(*parts))
    outcome = "not resolved"
    if abs(diff) > 2 * sd:
        outcome = f"{'Li+' if diff > 0 else 'PF6-'} has the larger gap"
    return {
        "outcome": outcome,
        "evaluable": True,
        "g_plus_minus_g_minus": {"value": diff, "sd": sd, "unit": "1"},
        "sd_from_experiment": float(parts[0]),
        "sd_from_md": float(parts[1]),
    }


RULE_R1 = (
    "g = ln(sigma_exp/sigma_MD) per ion; |g+ - g-| > 2 SD names the ion with the "
    "larger gap, otherwise 'not resolved'"
)
IDENTITY_R1 = "g+ - g- = logit(t+_exp) - logit(t+_MD): kappa cancels, R1 tests t+ alone"


def r1_thresholds(t_exp: float, sd_exp: float) -> dict[str, float]:
    """The t₊^SOL of an error-free MD beyond which R1 names an ion: the reach of the experiment."""
    reach = 2 * sd_exp / (t_exp * (1 - t_exp))
    low, high = (float(1 / (1 + np.exp(-(logit(t_exp) + s * reach)))) for s in (-1, 1))
    return {"Li+_named_if_t_plus_MD_below": low, "PF6-_named_if_t_plus_MD_above": high}


def r1_reach(t_exp: float, sd_exp: float, sd_md: float) -> dict[str, list[float] | None]:
    """The ranges of t₊^SOL in which an MD with this error gets an ion named; None: never.

    Needed to read "not resolved": near t₊ = 0 the first-order SD of the logit outgrows the gap, so
    an MD error of a few 0.01 is enough to make "Li+" impossible whatever the MD gives.
    """
    t = np.linspace(0, 1, 2001)[1:-1]
    sd = np.hypot(sd_exp / (t_exp * (1 - t_exp)), sd_md / (t * (1 - t)))
    z = (logit(t_exp) - logit(t)) / sd
    named = {"Li+_named_if_t_plus_MD_in": t[z > 2], "PF6-_named_if_t_plus_MD_in": t[z < -2]}
    return {k: [float(x[0]), float(x[-1])] if x.size else None for k, x in named.items()}


def student_beyond(x: float, dof: float) -> float:
    """P(|t| > x) of Student's t, by integrating its density; ``dof`` may be fractional."""
    if dof > 1e6:  # the normal limit; the difference of the lgammas would lose its digits
        return math.erfc(x / math.sqrt(2))
    u = np.linspace(0, x, 20_001)
    log_front = math.lgamma((dof + 1) / 2) - math.lgamma(dof / 2) - 0.5 * math.log(dof * math.pi)
    density = np.exp(log_front - (dof + 1) / 2 * np.log1p(u**2 / dof))
    return float(1 - 2 * np.sum((density[1:] + density[:-1]) / 2 * np.diff(u)))


def two_sd_rule(reading: dict[str, Any], runs: int) -> dict[str, Any]:
    """How often 2 SD is exceeded by chance when the MD error itself comes from a few runs."""
    dof = runs - 1
    out = {
        "md_degrees_of_freedom": dof,
        "relative_error_of_the_md_error": float(1 / np.sqrt(2 * dof)),
        "chance_beyond_2sd_if_the_md_error_dominates": student_beyond(2, dof),
        "chance_beyond_2sd_for_a_known_sd": math.erfc(math.sqrt(2)),
        "effective_degrees_of_freedom": None,
        "chance_beyond_2sd_here": None,
        "note": "the rule stays 2 SD as written; these numbers say what it is worth. The error of "
        "the measured t+ is a project band taken as 1 SD, treated here as known",
    }
    if reading["evaluable"]:
        md, exp = reading["sd_from_md"], reading["sd_from_experiment"]
        effective = dof * (1 + (exp / md) ** 2) ** 2  # Welch-Satterthwaite, one sampled term
        out["effective_degrees_of_freedom"] = float(effective)
        out["chance_beyond_2sd_here"] = student_beyond(2, effective)
    return out


def _robustness(t_exp: float, sd_exp: float, headline: str, onsager: dict) -> dict[str, Any]:
    """R1 for each other estimate of t₊ of M1, and for the other reading of the measured band.

    The two are kept apart: the first asks whether the MD analysis decides the outcome, the second
    whether the meaning of the experimental error does.
    """
    readings = {
        name: {
            "t_plus_SOL_MD": {k: v[k] for k in ("value", "sd", "unit", "sources")},
            "md_degrees_of_freedom": v["runs"] - 1,
            **read_r1(t_exp, sd_exp, v["value"], v["sd"]),
        }
        for name, v in onsager["t_plus_SOL_variants"].items()
    }
    changed = [f"{k}: {r['outcome']}" for k, r in readings.items() if r["outcome"] != headline]
    pooled = onsager["results"]["t_plus_SOL"]
    band = read_r1(t_exp, sd_exp / 2, pooled["value"], pooled["sd"])
    return {
        "outcome_changes": bool(changed),
        "statement": f"the outcome '{headline}' changes for {'; '.join(changed)}"
        if changed
        else f"the outcome '{headline}' is the same in every variant of the MD value",
        "variants": readings,
        "measured_band_as_2sd": {"outcome_changes": band["outcome"] != headline, **band},
    }


def rule_r1(
    state: dict[str, Any], m1: dict[str, Any], onsager: dict[str, Any] | None = None
) -> dict[str, Any]:
    """R1 for M1 at 1 M, 20 °C; without its t₊, what the M0 pilot says and what would settle it."""
    t_plus = state["inputs"]["t_plus"]
    t_exp, sd_exp = t_plus["value"], t_plus["sd"]
    if onsager is not None:
        t_md = onsager["results"]["t_plus_SOL"]
        reading = read_r1(t_exp, sd_exp, t_md["value"], t_md["sd"])
        return {
            "rule": RULE_R1,
            "model": "M1",
            **reading,
            "identity": IDENTITY_R1,
            "t_plus_SOL_MD": t_md,
            "t_plus_exp_minus_MD": {
                "value": t_exp - t_md["value"],
                "sd": float(np.hypot(sd_exp, t_md["sd"])),
                "unit": "1",
                "sources": [*t_plus["sources"], TPLUS],
                "note": "exists for any t+, but is not the quantity R1 compares",
            },
            "two_sd_rule": two_sd_rule(reading, onsager["runs"]),
            "robustness": _robustness(t_exp, sd_exp, reading["outcome"], onsager),
            "reach_with_this_MD_error": r1_reach(t_exp, sd_exp, t_md["sd"]),
            "reach_with_an_error_free_MD": {
                "band_as_1sd": r1_thresholds(t_exp, sd_exp),
                "band_as_2sd": r1_thresholds(t_exp, sd_exp / 2),
            },
            "sources": [*t_plus["sources"], TARGETS, TPLUS, V2],
        }
    pilot = load(T1)["stats"]["SOL"]
    sem_1ns = _sem_at_1ns(composition(state["c_mol_per_L"], state["T_C"])["omega_0"])
    target = sd_exp / 2
    return {
        "rule": RULE_R1,
        "model": "M1",
        **read_r1(t_exp, sd_exp, None, None),
        "reason": "no t+ of M1 at 1 M, 20 C is committed, so sigma+ and sigma- of M1 do not exist: "
        "V-2 stores only kappa; the pilot ran M0; the 1 ns Green-Kubo run is marked 'for the "
        "record only' by its README and is not used",
        "missing_input": TPLUS,
        "identity": IDENTITY_R1,
        "with_the_M0_pilot_instead": {
            "model": "M0, not M1: does not decide R1",
            "t_plus_SOL_MD": {
                "value": pilot["mean"],
                "sd": pilot["sem"],
                "unit": "1",
                "sources": [T1],
            },
            "band_as_1sd": read_r1(t_exp, sd_exp, pilot["mean"], pilot["sem"]),
            "band_as_2sd": read_r1(t_exp, sd_exp / 2, pilot["mean"], pilot["sem"]),
        },
        "reach_with_an_error_free_MD": {
            "band_as_1sd": r1_thresholds(t_exp, sd_exp),
            "band_as_2sd": r1_thresholds(t_exp, sd_exp / 2),
        },
        "to_settle": {
            "first": "re-analyse the existing V-2 trajectories of M1 for L_ij and t+ in the "
            "solvent frame; v2.json stores only kappa. No new MD is needed for this",
            "V2_analysed_ns": m1["analysed_ns"],
            "expected_sem_t_plus_SOL_from_V2": sem_1ns / m1["analysed_ns"] ** 0.5,
            "target_sem_t_plus_SOL": target,
            "ns_for_target_from_M1_noise": (sem_1ns / target) ** 2,
            "M0_pilot_lengths_for_target": (pilot["sem"] / target) ** 2,
            "sampling_note": "SEM falls as 1/sqrt(length); each input SEM rests on 5 blocks (good "
            "to about 35 %), so the lengths hold to about a factor 2",
            "limit": "at the target the measured t+ is the larger part of the SD; more MD cannot "
            "decide R1 unless t+ of M1 lies outside the thresholds above",
        },
        "sources": [*t_plus["sources"], TARGETS, T1, V2, SC2],
    }


def _relative(quantity: dict[str, Any]) -> float:
    return quantity["sd"] / quantity["value"]


def against_targets(state: dict[str, Any], onsager: dict[str, Any]) -> dict[str, Any]:
    """M1 beside the target, quantity by quantity: the difference in SD, and the log ratio.

    The two errors are independent. A log ratio needs both values positive; elsewhere it is null.
    Đ_ij are compared as 1/Đ, which has no pole.
    """
    targets = {**state["results"], "kappa": state["inputs"]["kappa"]}
    targets["t_plus_SOL"] = state["inputs"]["t_plus"]
    model, rows = onsager["results"], {}
    names = ["kappa", "t_plus_SOL", "sigma_plus", "sigma_minus"]
    names += [*(f"L0_{n}_SOL" for n in PAIRS), "distinct_ratio_SOL"]
    names += [f"inverse_D_SM_{pair}" for pair in SM_PAIRS]
    for name in (n for n in names if n in model):
        want, got = targets[name], model[name]
        sources = sorted({*want["sources"], TPLUS})
        gap, sd = want["value"] - got["value"], float(np.hypot(want["sd"], got["sd"]))
        log_ratio = None
        if want["value"] > 0 and got["value"] > 0:
            log_ratio = {
                "value": float(np.log(want["value"] / got["value"])),
                "sd": float(np.hypot(_relative(want), _relative(got))),
                "unit": "1",
                "sources": sources,
            }
        rows[name] = {
            "M1": got,
            "target": {k: want[k] for k in ("value", "sd", "unit", "sources")},
            "target_minus_M1": {"value": gap, "sd": sd, "unit": got["unit"], "sources": sources},
            "difference_in_sd": gap / sd,
            "ln_target_over_M1": log_ratio,
        }
    for name in (f"D_SM_{pair}" for pair in SM_PAIRS if f"D_SM_{pair}" in model):
        rows[name] = {
            "M1": model[name],
            "target": targets[name],
            "note": f"compare on inverse_{name}; a value that is not resolved has no error bar",
        }
    return rows


def compare_m1(
    state: dict[str, Any], m1: dict[str, Any], onsager: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The gap of each ion of M1. Without its t₊, κ alone bounds the anion's and leaves Li⁺ open."""
    r, inputs = state["results"], state["inputs"]
    k_exp, k_md = inputs["kappa"], m1["kappa"]
    sources = [*inputs["kappa"]["sources"], *inputs["t_plus"]["sources"], V2]
    minus = r["sigma_minus"]
    ions = {
        "g_plus": {
            "value": None,
            "sd": None,
            "unit": "1",
            "sources": sources,
            "note": "not determined without t+ of M1",
        },
    }
    if onsager is not None:
        rows = against_targets(state, onsager)
        ions = {
            f"g_{ion}": rows[f"sigma_{ion}"]["ln_target_over_M1"]
            or {
                "value": None,
                "sd": None,
                "unit": "1",
                "sources": [*sources, TPLUS],
                "note": f"sigma_{ion} of M1 is not positive, so its logarithm does not exist",
            }
            for ion in ("plus", "minus")
        }
        ions["onsager_against_targets"] = rows
    return {
        "ln_kappa_exp_over_kappa_M1": {
            "value": float(np.log(k_exp["value"] / k_md["value"])),
            "sd": float(np.hypot(_relative(k_exp), _relative(k_md))),
            "unit": "1",
            "sources": [*inputs["kappa"]["sources"], V2],
        },
        "lower_bound_g_minus": {
            "value": float(np.log(minus["value"] / k_md["value"])),
            "sd": float(np.hypot(_relative(minus), _relative(k_md))),
            "unit": "1",
            "sources": sources,
            "condition": "t+ of M1 in the solvent frame is not negative, so sigma-_M1 <= kappa_M1",
            "note": "a bound on the anion's gap, not a reading of R1: it says nothing about Li+",
        },
        **ions,
    }


# --- assembling the level ----------------------------------------------------------------------


def second_source(landesfeind: dict[str, Any], nyman: dict[str, Any]) -> dict[str, Any]:
    """Nyman at 25 °C against the logarithmic midpoint of Landesfeind at 20 and 30 °C, 1 M."""
    out = {}
    for key in ("L0_pp_SOL", "L0_mm_SOL", "L0_pm_SOL", "sigma_plus", "sigma_minus", "D_tilde"):
        cold, warm = (landesfeind[k]["results"][key] for k in ("1M_20C", "1M_30C"))
        other = nyman["1M_25C"]["results"][key]
        sd = np.hypot(_relative(other), np.hypot(_relative(cold), _relative(warm)) / 2)
        diff = np.log(other["value"] / np.sqrt(cold["value"] * warm["value"]))
        out[f"ln_ratio_{key}"] = {
            "value": float(diff),
            "sd": float(sd),
            "unit": "1",
            "sources": sorted({*other["sources"], *cold["sources"], *warm["sources"]}),
        }
    return out


def _with(inputs: dict[str, Any], **changes: dict[str, Any]) -> dict[str, Any]:
    return {**inputs, **changes}


def enmr_t_plus_sol(c: float, t_celsius: float) -> dict[str, Any]:
    """The eNMR t₊^VOL quoted by Lehnert 2025, moved to the solvent frame.

    Zero volume velocity gives t₊^VOL = (1 − c ν_e) t₊^SOL + c(ν_e − ν₊) (design A1.5 Eq. 3).
    """
    nu_e = composition(c, t_celsius)["nu_e_cm3_per_mol"] / 1e3
    nu_plus = ledger(MARCUS)["value"]["Li+"] / 1e3
    value = (ledger(LEHNERT_T)["value"]["enmr"] - c * (nu_e - nu_plus)) / (1 - c * nu_e)
    return _input(value, _bands()["t_plus"], "1", [LEHNERT_T, MARCUS, LF_RHO], BAND_T)


def alternatives(primary: dict[str, Any]) -> dict[str, Any]:
    """The 1 M, 20 °C inversion under each defensible other reading of the inputs."""
    c, t = primary["c_mol_per_L"], primary["T_C"]
    band = _bands()
    text = ledger(LF_TPLUS_TEXT)["value"]
    eq22 = _row("T4", LF_TABLE3, c, t)["value"]
    tdf_nyman = nyman_inputs(c)["tdf"]
    half = {
        k: _with(primary[k], sd=primary[k]["sd"] / 2, sd_basis="project band taken as 2 SD")
        for k in ("t_plus", "tdf", "d_pm_sol")
    }
    cases = {
        "D_read_as_solvent_frame": (
            _with(primary, d_pm_sol=primary["d_pm_as_printed"], d_pm_frame_reading="SOL"),
            False,
        ),
        "t_plus_fit_eq20_as_quoted": (
            _with(
                primary, t_plus=_input(text["fit"], band["t_plus"], "1", [LF_TPLUS_TEXT], BAND_T)
            ),
            False,
        ),
        "t_plus_fit_eq22": (
            _with(primary, t_plus=_input(eq22, band["t_plus"], "1", [LF_TABLE3], BAND_T)),
            False,
        ),
        "t_plus_eNMR": (_with(primary, t_plus=enmr_t_plus_sol(c, t)), False),
        "tdf_of_nyman_25C": (_with(primary, tdf=tdf_nyman), False),
        "tdf_and_t_plus_errors_linked": (primary, True),
        "bands_as_2sd": (_with(primary, **half), False),
    }
    keep = (
        "L0_pp_SOL",
        "L0_mm_SOL",
        "L0_pm_SOL",
        "distinct_ratio_SOL",
        "sigma_plus",
        "sigma_minus",
    )
    out = {}
    for i, (name, (inputs, linked)) in enumerate(cases.items()):
        state = invert(inputs, 100 + i, shared_a=linked)
        out[name] = {
            "inputs": {k: state["inputs"][k] for k in ("t_plus", "tdf", "d_pm_sol")},
            "results": {k: state["results"][k] for k in keep},
            "fraction_L_pm_not_above_0": state["checks"]["fraction_L_pm_not_above_0"],
            "fraction_not_positive_definite": state["checks"]["fraction_not_positive_definite"],
        }
    return out


def run() -> dict[str, Any]:
    """Level 1 of docs/design.md: targets for the MD, the comparison with M1, and reading R1."""
    states = {f"{c:g}M_20C": landesfeind_inputs(c, 20) for c in (0.5, 1.0, 1.5, 2.0)}
    states |= {f"1M_{t}C": landesfeind_inputs(1.0, t) for t in (10, 30, 40)}
    second = {f"{c:g}M_25C": nyman_inputs(c) for c in (0.5, 1.0, 1.5, 2.0)}
    landesfeind = {k: invert(v, i) for i, (k, v) in enumerate(states.items())}
    nyman = {k: invert(v, 50 + i) for i, (k, v) in enumerate(second.items())}
    primary = landesfeind["1M_20C"]
    m1, onsager = model_m1(), model_onsager()
    if onsager is not None:
        m1["onsager"] = onsager
    wanted = primary["results"]
    return {
        "uses_experiment": sorted(
            {LF_KAPPA, LF_TPLUS_TEXT, LF_TABLE3, LF_DPM, LF_RHO, NY_KAPPA, NY_TABLE3, NY_DEFS}
            | {LEHNERT_T, MARCUS}
        ),
        "uses_model": [V2, T1, SC2] if onsager is None else [V2, TPLUS],
        "conventions": {
            "frame": "SOL: velocity of EC + EMC, mass-weighted (ADR 0013); COM columns for MD",
            "L": "per particle, J_i = -sum_j L_ij grad mu_j",
            "TDF": "Newman, molarity basis; half of Lehnert's",
            "D_SM": "Stefan-Maxwell with c_T = c0 + 2c, solvent as one species",
            "monte_carlo": f"{DRAWS} draws per state, seed {SEED}; t+ normal, the rest lognormal",
            "value_and_sd": "value at the central inputs; sd, p16, p84 from the draws",
        },
        "targets": {"landesfeind2019": landesfeind, "nyman2008": nyman},
        "nyman_against_landesfeind_1M_25C": second_source(landesfeind, nyman),
        "alternatives_1M_20C": alternatives(states["1M_20C"]),
        "md_m1": m1,
        "comparison_m1_1M_20C": compare_m1(primary, m1, onsager),
        "md_should_produce_1M_20C": {
            "statement": "what an MD run at 1 M, 20 C would give if it matched Landesfeind 2019; a "
            "diagnosis target, not data for a parameter",
            "kappa": {k: primary["inputs"]["kappa"][k] for k in ("value", "sd", "unit", "sources")},
            **wanted,
            "how_to_check": "L_ij = d/dt <dR_i . dR_j>/(6 kT V), dR_i the summed displacement of "
            "ion species i; COM values compare with MD directly, SOL after A11's transformation",
        },
        "readings": {"R1": rule_r1(primary, m1, onsager)},
        "not_used": {
            "landesfeind2019_tdf_eq19_ec_emc": "ledger do_not_evaluate (rounded parameters)",
            "landesfeind2019_tplus_eq20_ec_emc": "ledger do_not_evaluate; its quoted value is used",
            "other concentrations": "only states with all four rows in targets.json are inverted",
        },
    }
