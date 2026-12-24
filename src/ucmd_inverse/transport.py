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

This is a diagnosis: no number here is a force-field parameter (docs/design.md section 1).
"""

from typing import Any

import numpy as np

from ucmd_inverse.constants import E_CHARGE_C, K_B_J_PER_K, N_A_PER_MOL, ZERO_CELSIUS_K
from ucmd_inverse.snapshot import ledger, load

SEED = 20261224
DRAWS = 40_000
Z95 = 1.959963984540054  # normal quantile: the half-width of a 95 % interval in SD

TARGETS = "docs/research/targets/targets.json"
V2 = "docs/research/finite-size/v2.json"
T1 = "docs/research/trials/T1/t1_result.json"
SC2 = "studies/2026-12-07_sc2-a15-gk-velocities/result/sc2_a15_long.json"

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


def composition(c_mol_l: float, t_celsius: float) -> dict[str, float]:
    """Solvent concentration, mass fractions and salt volume from the measured density fit."""
    fit = ledger(LF_RHO)["value"]
    w = ledger("iupac_atomic_weights")["value"]
    m_li, m_pf6 = w["Li"], w["P"] + 6 * w["F"]
    m_ec, m_emc = (
        n_c * w["C"] + n_h * w["H"] + 3 * w["O"] for n_c, n_h in ((3, 4), (4, 8))
    )  # C3H4O3 and C4H8O3
    # EC:EMC 3:7 by weight is the name of the electrolyte, not a measured number.
    m_solvent = 1 / (0.3 / m_ec + 0.7 / m_emc)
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
    for pair in ("plus_solvent", "minus_solvent", "plus_minus"):
        inverse = results[f"inverse_D_SM_{pair}"]
        resolved = bool(abs(inverse["value"]) > 2 * inverse["sd"])
        results[f"D_SM_{pair}"] = {
            "value": 1 / inverse["value"],
            "sd": inverse["sd"] / inverse["value"] ** 2,
            "unit": D_UNIT,
            "sources": sources,
            "resolved": resolved,
            "sd_basis": "first order from 1/D; meaningless where not resolved (pole at 1/D = 0)",
        }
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
    """
    if t_md is None or sd_md is None:
        return {"outcome": "not evaluable", "evaluable": False, "g_plus_minus_g_minus": None}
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


def r1_thresholds(t_exp: float, sd_exp: float) -> dict[str, float]:
    """The t₊^SOL of an error-free MD beyond which R1 names an ion: the reach of the experiment."""
    reach = 2 * sd_exp / (t_exp * (1 - t_exp))
    low, high = (float(1 / (1 + np.exp(-(logit(t_exp) + s * reach)))) for s in (-1, 1))
    return {"Li+_named_if_t_plus_MD_below": low, "PF6-_named_if_t_plus_MD_above": high}


def rule_r1(state: dict[str, Any], m1: dict[str, Any]) -> dict[str, Any]:
    """R1 for M1 at 1 M, 20 °C, what the M0 pilot would say, and what would settle it."""
    t_plus = state["inputs"]["t_plus"]
    t_exp, sd_exp = t_plus["value"], t_plus["sd"]
    pilot = load(T1)["stats"]["SOL"]
    sem_1ns = _sem_at_1ns(composition(state["c_mol_per_L"], state["T_C"])["omega_0"])
    target = sd_exp / 2
    return {
        "rule": "g = ln(sigma_exp/sigma_MD) per ion; |g+ - g-| > 2 SD names the ion with the "
        "larger gap, otherwise 'not resolved'",
        "model": "M1",
        **read_r1(t_exp, sd_exp, None, None),
        "reason": "no t+ of M1 at 1 M, 20 C is committed, so sigma+ and sigma- of M1 do not exist: "
        "V-2 stores only kappa; the pilot ran M0; the 1 ns Green-Kubo run is marked 'for the "
        "record only' by its README and is not used",
        "identity": "g+ - g- = logit(t+_exp) - logit(t+_MD): kappa cancels, R1 tests t+ alone",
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


def compare_m1(state: dict[str, Any], m1: dict[str, Any]) -> dict[str, Any]:
    """What κ of M1 alone says about each ion, without its t₊."""
    r, inputs = state["results"], state["inputs"]
    k_exp, k_md = inputs["kappa"], m1["kappa"]
    sources = [*inputs["kappa"]["sources"], *inputs["t_plus"]["sources"], V2]
    minus = r["sigma_minus"]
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
        "g_plus": {
            "value": None,
            "sd": None,
            "unit": "1",
            "sources": sources,
            "note": "not determined without t+ of M1",
        },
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
    m1 = model_m1()
    wanted = primary["results"]
    return {
        "uses_experiment": sorted(
            {LF_KAPPA, LF_TPLUS_TEXT, LF_TABLE3, LF_DPM, LF_RHO, NY_KAPPA, NY_TABLE3, NY_DEFS}
            | {LEHNERT_T, MARCUS}
        ),
        "uses_model": [V2, T1, SC2],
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
        "comparison_m1_1M_20C": compare_m1(primary, m1),
        "md_should_produce_1M_20C": {
            "statement": "what an MD run at 1 M, 20 C would give if it matched Landesfeind 2019; a "
            "diagnosis target, not data for a parameter",
            "kappa": {k: primary["inputs"]["kappa"][k] for k in ("value", "sd", "unit", "sources")},
            **wanted,
            "how_to_check": "L_ij = d/dt <dR_i . dR_j>/(6 kT V), dR_i the summed displacement of "
            "ion species i; COM values compare with MD directly, SOL after A11's transformation",
        },
        "readings": {"R1": rule_r1(primary, m1)},
        "not_used": {
            "landesfeind2019_tdf_eq19_ec_emc": "ledger do_not_evaluate (rounded parameters)",
            "landesfeind2019_tplus_eq20_ec_emc": "ledger do_not_evaluate; its quoted value is used",
            "other concentrations": "only states with all four rows in targets.json are inverted",
        },
    }
