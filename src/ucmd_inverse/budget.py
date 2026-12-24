"""Level 2: how much of the conductivity gap do viscosity and density explain?

ln(κ_exp/κ_MD) = α ln(η_MD/η_exp) + γ ln(ρ_exp/ρ_MD) + rest, with the measured density-corrected
Walden relation of Gruber 2026 (docs/design.md section 4). A positive rest means that the model's
ions are slower than its viscosity implies, a negative rest that they are faster.

Errors are propagated to first order in the logarithms; the tests check this against Monte Carlo.
The numbers are a diagnosis. None of them is a force-field parameter.
"""

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ucmd_inverse.constants import N_A_PER_MOL, R_J_PER_MOL_K, ZERO_CELSIUS_K
from ucmd_inverse.snapshot import ledger, load, transcribed

# Reading rule R2, docs/design.md section 5. Not to be changed here.
R2_MAX_SD = 0.35
R2_MULTIPLE = 2.0
NOT_DECISIVE = "not decisive"
EXPLAINED = "viscosity and density explain the gap"
ION_SPECIFIC = "an ion-specific error on top"
IONS_FASTER = "the ions are faster than the viscosity implies"

GRUBER_ETA = "studies/2026-12-16_gruber-vc-viscosity-gk-T/result/viscosity_t_com_gated.json"
V1_ETA = "studies/2026-11-28_v1-viscosity-gk/result/viscosity.json"
FINITE_SIZE = "docs/research/finite-size/v2.json"
TARGETS = "docs/research/targets/targets.json"
MSD = "docs/research/summary_261215/data/msd.json"
T3 = "docs/research/trials/T3/t3_result.json"

DCW = "gruber2026_table1_dcw_mass_action"
SIGMA_GRID = "gruber2026_si1_sigma_grid"
ETA_GRID = "gruber2026_si1_eta_rho_grid"
LOGAN = "logan2018a21_eta_ec_emc_3_7"
KAPPA_EC_EMC = "landesfeind2019_kappa_eq15_ec_emc"
RHO_EC_EMC = "landesfeind2019_density_fit_ec_emc_3_7"
BERGSTROM = "bergstrom2021_table1_ec_emc_3_7_30C"
PAIRING = "krachkovskiy2017_ion_pairing_ec_emc"

LN10 = math.log(10.0)
L_PER_NM3 = 1e-24
GRUBER_T = (0, 25, 45)


# ---------------------------------------------------------------- quantities and the split


@dataclass(frozen=True)
class Quantity:
    """A value with one standard deviation; ``sd`` None means that the source states none."""

    value: float
    sd: float | None
    unit: str
    sources: tuple[str, ...] = ()

    @property
    def ln_sd(self) -> float:
        """SD of ln(value) to first order; an unstated error counts as zero."""
        return 0.0 if self.sd is None else abs(self.sd / self.value)

    def scaled(self, factor: float, ln_sd: float = 0.0, *sources: str) -> "Quantity":
        """The quantity times a factor that has its own independent error in the logarithm."""
        value = self.value * factor
        sd = None if self.sd is None and not ln_sd else abs(value) * math.hypot(self.ln_sd, ln_sd)
        return Quantity(value, sd, self.unit, self.sources + sources)

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": _round(self.value),
            "sd": None if self.sd is None else _round(self.sd),
            "unit": self.unit,
            "sources": list(self.sources),
        }


@dataclass(frozen=True)
class Relation:
    """σ ∝ (c/η)^α ρ^γ, with the scatter of one measured point about it (SD in ln σ)."""

    alpha: float
    alpha_sd: float
    gamma: float
    gamma_sd: float
    scatter: float
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class State:
    """One electrolyte at one temperature, model beside measurement at the same composition."""

    name: str
    T_C: float
    gap: Quantity  # κ_exp/κ_MD
    eta_md: Quantity
    eta_exp: Quantity
    rho_md: Quantity
    rho_exp: Quantity
    kappa_exp: Quantity
    eta_check: Quantity  # the running Green–Kubo integral read at t_cut/2
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Split:
    """The terms of the budget in ln κ, as (value, SD)."""

    gap: tuple[float, float]
    viscosity: tuple[float, float]
    density: tuple[float, float]
    scatter_sd: float
    rest: tuple[float, float]


def split(state: State, relation: Relation) -> Split:
    """The budget of one state.

    The scatter enters as √2 × that of one point: the relation is used for the difference of two
    liquids, and each may sit off it by its own amount.
    """
    gap = math.log(state.gap.value)
    ln_eta = math.log(state.eta_md.value / state.eta_exp.value)
    ln_rho = math.log(state.rho_exp.value / state.rho_md.value)
    viscosity = relation.alpha * ln_eta
    density = relation.gamma * ln_rho
    sd_eta = math.hypot(state.eta_md.ln_sd, state.eta_exp.ln_sd)
    sd_rho = math.hypot(state.rho_md.ln_sd, state.rho_exp.ln_sd)
    sd_viscosity = math.hypot(relation.alpha * sd_eta, relation.alpha_sd * ln_eta)
    sd_density = math.hypot(relation.gamma * sd_rho, relation.gamma_sd * ln_rho)
    scatter = math.sqrt(2.0) * relation.scatter
    return Split(
        gap=(gap, state.gap.ln_sd),
        viscosity=(viscosity, sd_viscosity),
        density=(density, sd_density),
        scatter_sd=scatter,
        rest=(
            gap - viscosity - density,
            math.hypot(state.gap.ln_sd, sd_viscosity, sd_density, scatter),
        ),
    )


def read_r2(rest: float, sd: float) -> str:
    """Reading rule R2, exactly as in docs/design.md section 5."""
    if sd > R2_MAX_SD:
        return NOT_DECISIVE
    if abs(rest) < R2_MULTIPLE * sd:
        return EXPLAINED
    return ION_SPECIFIC if rest > 0 else IONS_FASTER


def closing_viscosity(state: State, relation: Relation) -> Quantity:
    """The model viscosity at which κ_MD would equal κ_exp, with the model's density and rest kept.

    Hitting κ_exp this way is right for the right reason only if this equals the measured η.
    """
    ln_gap = math.log(state.gap.value)
    value = state.eta_md.value * math.exp(-ln_gap / relation.alpha)
    ln_sd = math.hypot(
        state.eta_md.ln_sd,
        state.gap.ln_sd / relation.alpha,
        ln_gap * relation.alpha_sd / relation.alpha**2,
        math.sqrt(2.0) * relation.scatter / relation.alpha,
    )
    sources = state.gap.sources + state.eta_md.sources + relation.sources
    return Quantity(value, value * ln_sd, "mPa s", sources)


def free_fraction(ka: float, c: float) -> float:
    """α_diss of the mass-action model, Gruber Eq. 5; K_a in L/mol, c in mol/L."""
    x = ka * c
    return 1.0 if x == 0 else (-1.0 + math.sqrt(1.0 + 4.0 * x)) / (2.0 * x)


def association_constant(free: float, c: float) -> float:
    """K_a in L/mol from a free fraction, Gruber Eq. 4."""
    return (1.0 - free) / (free**2 * c)


def _free_ln_sd(ka: float, ka_sd: float, c: float) -> float:
    """SD of ln α_diss, from d ln α_diss/dK_a = −α² c/(2 − α), the inverse of Eq. 4."""
    free = free_fraction(ka, c)
    return free**2 * c / (2.0 - free) * ka_sd


def activation_energy(
    T_K: list[float], ln_y: list[float], ln_sd: list[float], common: list[float] | None = None
) -> tuple[float, float]:
    """−R d ln y/d(1/T) in kJ/mol, unweighted, with its SD.

    ``ln_sd`` are independent errors; ``common`` are the changes of ln y per one SD of an error
    that all temperatures share.
    """
    x = 1.0 / np.asarray(T_K)
    weight = (x - x.mean()) / float(((x - x.mean()) ** 2).sum())
    scale = -R_J_PER_MOL_K / 1000.0
    shared = 0.0 if common is None else float(weight @ np.asarray(common))
    variance = float((weight**2) @ np.asarray(ln_sd) ** 2) + shared**2
    return scale * float(weight @ np.asarray(ln_y)), abs(scale) * math.sqrt(variance)


def refit_dcw(grids: tuple[dict, dict], gamma: float) -> dict[str, Any]:
    """Least squares of log10 σ − γ log10 ρ = A + α log10(c/η) on every measured σ point.

    Reproduces the printed fit, and gives the correlation of A and α, which the paper does not.
    """
    x, y = [], []
    for T_C in grids[0]["T_degC"]:
        for c in grids[0]["c_mol_L"]:
            sigma, _, eta, rho = _gruber_point(grids, T_C, c)
            x.append(math.log10(c / eta))
            y.append(math.log10(sigma) - gamma * math.log10(rho))
    design = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(design, np.asarray(y), rcond=None)
    residual = np.asarray(y) - design @ coef
    cov = np.linalg.inv(design.T @ design) * float(residual @ residual) / (len(x) - 2)
    return {
        "points": len(x),
        "A": float(coef[0]),
        "A_se": math.sqrt(cov[0, 0]),
        "alpha": float(coef[1]),
        "alpha_se": math.sqrt(cov[1, 1]),
        "correlation": float(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1])),
        "rmse_log10": math.sqrt(float(np.mean(residual**2))),
    }


# ---------------------------------------------------------------- inputs


def _round(value: float) -> float:
    return float(f"{value:.6g}")


def _pair(pair: tuple[float, float], unit: str, sources: tuple[str, ...]) -> dict[str, Any]:
    return Quantity(pair[0], pair[1], unit, tuple(dict.fromkeys(sources))).as_dict()


def _grids() -> tuple[dict, dict]:
    return ledger(SIGMA_GRID)["value"], ledger(ETA_GRID)["value"]


def _gruber_point(
    grids: tuple[dict, dict], T_C: float, c: float
) -> tuple[float, float, float, float]:
    """Measured σ and its SD (mS/cm), η (mPa s), ρ (g/cm³); between grid points linear in ln."""
    sigma, eta = grids
    key = f"{T_C:g}"

    def at(grid: dict, table: str) -> float:
        logs = np.log(grid[table][key])
        return math.exp(float(np.interp(c, grid["c_mol_L"], logs)))

    return (
        at(sigma, "sigma_mS_cm"),
        at(sigma, "sigma_std_mS_cm"),
        at(eta, "eta_mPas"),
        at(eta, "rho_g_cm3"),
    )


def _relations() -> dict[str, Relation]:
    """The measured relations; scatter converted from log10 to ln."""
    fits = ledger(DCW)["value"]["full_dataset"]
    source = (f"ledger:{DCW}",)
    dcw, walden, mass = fits["DCW_gamma2"], fits["Walden_eq1"], fits["mass_action"]
    gamma_sd = fits["DCW_gamma_free"]["gamma"][1]
    scatter = dcw["RMSE_log"] * LN10
    return {
        "dcw": Relation(*dcw["alpha"], dcw["gamma"], gamma_sd, scatter, source),
        "ideal": Relation(1.0, 0.0, dcw["gamma"], gamma_sd, scatter, source),
        "walden": Relation(*walden["alpha"], 0.0, 0.0, walden["RMSE_log"] * LN10, source),
        "mass_action": Relation(*mass["alpha_W"], 0.0, 0.0, mass["RMSE_log"] * LN10, source),
    }


def _model_viscosity(path: str, key: str) -> tuple[Quantity, Quantity, dict[str, Any]]:
    """Headline η (fit), the second estimator, and how far the second one had converged.

    The second estimator is the same running integral read at t_cut/2. If the fitted slow time is
    comparable with that lag, it is low by construction: ``fit_at_check_lag`` is what the fit
    itself gives there.
    """
    entry = load(path)[key]
    source = f"{path}#{key}"
    fit, lag = entry["fit"], entry["plateau_check_lag_ps"]
    at_lag = sum(fit[f"c{i}"] * (1.0 - math.exp(-lag / fit[f"tau{i}_ps"])) for i in (1, 2))
    eta = Quantity(entry["eta_mPa_s"], entry["eta_sd_mPa_s"], "mPa s", (f"{source}.eta_mPa_s",))
    check = Quantity(
        entry["plateau_check_mPa_s"],
        entry["plateau_check_sem_mPa_s"],
        "mPa s",
        (f"{source}.plateau_check_mPa_s",),
    )
    info = {
        "segments": entry["segments"],
        "check_lag_ps": _round(lag),
        "slow_time_ps": _round(fit["tau2_ps"]),
        "lag_over_slow_time": _round(lag / fit["tau2_ps"]),
        "fit_at_check_lag_mPa_s": _round(at_lag),
        "check_over_fit_at_lag": _round(check.value / at_lag),
        "part_of_eta_extrapolated": _round(1.0 - check.value / eta.value),
        "sources": [source],
    }
    return eta, check, info


def _gruber_states(grids: tuple[dict, dict]) -> list[State]:
    """1 M LiPF6 in EC:DMC:EMC + VC at 0, 25 and 45 °C.

    The model's density is stated only at 25 °C. The boxes hold the same molecules at every
    temperature, so the edges give it at the others: ρ(T) = ρ(25 °C) (L25/L_T)³. Neither source
    states an error, so the largest deviation from experiment itself is taken as the SD.
    """
    entries = load(GRUBER_ETA)
    edge = {T_C: entries[f"T{T_C}"]["L_nm"] for T_C in GRUBER_T}
    rho_25 = transcribed("m1_gruber_density_25C")["value"]
    rho_md = {T_C: rho_25 * (edge[25] / edge[T_C]) ** 3 for T_C in GRUBER_T}
    measured = {T_C: _gruber_point(grids, T_C, 1.0) for T_C in GRUBER_T}
    ln_sd_rho = max(abs(math.log(rho_md[T_C] / measured[T_C][3])) for T_C in GRUBER_T)
    ions = load(MSD)["NVT20 25 s1"]["n_li"]
    # mol/L; the 25 °C volume, because the composition is fixed while the volume changes with T
    c_box = ions / (N_A_PER_MOL * edge[25] ** 3 * L_PER_NM3)
    states = []
    for T_C in GRUBER_T:
        sigma, sigma_sd, eta, rho = measured[T_C]
        key = f"m1_gruber_kappa_deficit_{T_C}C"
        entry = transcribed(key)
        gap = Quantity(entry["value"], entry["sd"], "1", (f"transcribed:{key}",))
        eta_md, check, info = _model_viscosity(GRUBER_ETA, f"T{T_C}")
        rho_sources = ("transcribed:m1_gruber_density_25C", f"{GRUBER_ETA}#T{T_C}.L_nm")
        states.append(
            State(
                name=f"gruber_{T_C}C",
                T_C=T_C,
                gap=gap.scaled(1.0, sigma_sd / sigma, f"ledger:{SIGMA_GRID}"),
                eta_md=eta_md,
                eta_exp=Quantity(eta, None, "mPa s", (f"ledger:{ETA_GRID}",)),
                rho_md=Quantity(rho_md[T_C], rho_md[T_C] * ln_sd_rho, "g/cm3", rho_sources),
                rho_exp=Quantity(rho, None, "g/cm3", (f"ledger:{ETA_GRID}",)),
                kappa_exp=Quantity(sigma / 10.0, sigma_sd / 10.0, "S/m", (f"ledger:{SIGMA_GRID}",)),
                eta_check=check,
                extra={"estimators": info, "c_box_mol_L": c_box},
            )
        )
    return states


def _target(ledger_id: str, T_C: float, c: float) -> dict[str, Any]:
    rows = [
        row
        for row in load(TARGETS)["rows"]
        if row["ledger_id"] == ledger_id and row["T_C"] == T_C and row["c_mol_per_L"] == c
    ]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} target rows for {ledger_id} at {T_C} °C, {c} mol/L")
    return rows[0]


def _stated(pattern: str, row: dict[str, Any]) -> float:
    """A number that a target row states only inside its uncertainty text."""
    match = re.search(pattern, row["uncertainty"])
    if match is None:
        raise ValueError(f"no {pattern!r} in the uncertainty of {row['ledger_id']}")
    return float(match.group(1))


def landesfeind_kappa(p: dict[str, float], c: float, T_K: float) -> float:
    """Landesfeind 2019 Eq. 15, S/m; c in mol/L."""
    arrhenius = math.exp(1000.0 / T_K)
    above = 1.0 + p["p3"] * math.sqrt(c) + p["p4"] * (1.0 + p["p5"] * arrhenius) * c
    below = 1.0 + c**4 * p["p6"] * arrhenius
    return p["p1"] * (1.0 + T_K - p["p2"]) * c * above / below / 10.0


def _molar_mass_lipf6() -> float:
    """kg/mol."""
    weights = ledger("iupac_atomic_weights")["value"]
    return (weights["Li"] + weights["P"] + 6.0 * weights["F"]) / 1000.0


def _molarity_of_1_molal(T_K: float) -> float:
    """mol/L of 1.0 mol LiPF6 per kg EC:EMC 3:7, from the linear density fit ρ(c, T)."""
    p = ledger(RHO_EC_EMC)["value"]
    return (p["p1"] + p["p3"] * T_K) / (1.0 + _molar_mass_lipf6() - p["p2"])


def _ec_emc_state(grids: tuple[dict, dict]) -> State:
    """1 M LiPF6 in EC:EMC 3:7 at 20 °C.

    η was measured at 1.0 mol/kg, which is slightly more than 1 mol/L. It is moved to 1 mol/L with
    the concentration slope of ln η that Gruber measured at the same temperature; the SD of the
    slope is its difference from Logan's own mean slope between 0 and 1.0 mol/kg.
    """
    T_C = 20
    logan = ledger(LOGAN)["value"]
    at = logan["T_C"].index(T_C)
    salt_free, one_molal = logan["0 m_cP"][at], logan["1.0 m_cP"][at]
    eta_row = next(
        row
        for row in load(TARGETS)["rows"]
        if row["ledger_id"] == LOGAN and row["T_C"] == T_C and row["molality_mol_per_kg"] == 1.0
    )
    eta_rel = _stated(r"^([\d.]+) %", eta_row) / 100.0
    c_molal = _molarity_of_1_molal(T_C + ZERO_CELSIUS_K)
    grid_c, grid_eta = grids[1]["c_mol_L"], grids[1]["eta_mPas"][f"{T_C}"]
    one = grid_c.index(1)
    slope = math.log(grid_eta[one + 1] / grid_eta[one - 1]) / (grid_c[one + 1] - grid_c[one - 1])
    slope_sd = abs(slope - math.log(one_molal / salt_free) / c_molal)
    eta_molal = Quantity(one_molal, one_molal * eta_rel, "mPa s", (f"ledger:{LOGAN}",))
    eta_exp = eta_molal.scaled(
        math.exp(-slope * (c_molal - 1.0)),
        slope_sd * (c_molal - 1.0),
        f"ledger:{ETA_GRID}",
        f"ledger:{RHO_EC_EMC}",
        "ledger:iupac_atomic_weights",
    )

    kappa_row, rho_row = _target(KAPPA_EC_EMC, T_C, 1.0), _target(RHO_EC_EMC, T_C, 1.0)
    # the printed digits bound the fit value to ± r, hence a flat distribution, SD r/√3
    rounding = _stated(r"rounding up to \+-([\d.]+) S/m", kappa_row) / math.sqrt(3.0)
    percent = _stated(r"^([\d.]+) %", kappa_row) / 100.0
    kappa = kappa_row["value"]
    kappa_exp = Quantity(
        kappa,
        math.hypot(percent * kappa, rounding),
        "S/m",
        (f"ledger:{KAPPA_EC_EMC}", TARGETS),
    )
    fit = load(FINITE_SIZE)["fit"]
    kappa_md = Quantity(
        fit["estimate"]["kappa_mean"],
        fit["jackknife_se"]["kappa_mean"],
        "S/m",
        (f"{FINITE_SIZE}#fit.kappa_mean",),
    )
    gap = kappa / kappa_md.value
    rho_md = load(T3)["arms"]["a"]["density_g_cm3"]
    eta_md, check, info = _model_viscosity(V1_ETA, "m1")
    box = load(V1_ETA)["m1"]
    return State(
        name="ec_emc_20C",
        T_C=T_C,
        gap=Quantity(
            gap,
            gap * math.hypot(kappa_exp.ln_sd, kappa_md.ln_sd),
            "1",
            kappa_exp.sources + kappa_md.sources,
        ),
        eta_md=eta_md,
        eta_exp=eta_exp,
        rho_md=Quantity(rho_md["mean"], rho_md["se"], "g/cm3", (f"{T3}#arms.a.density_g_cm3",)),
        rho_exp=Quantity(
            rho_row["value"],
            _stated(r"scatter ([\d.]+) g/cm3", rho_row),
            "g/cm3",
            (f"ledger:{RHO_EC_EMC}", TARGETS),
        ),
        kappa_exp=kappa_exp,
        eta_check=check,
        extra={
            "estimators": info,
            "eta_1_molal": eta_molal,
            "c_of_1_molal_mol_L": c_molal,
            "slow_mode_factor": box["v2_state"]["arrhenius_factor_eta"],
            "slow_mode_excess_K": box["v2_state"]["slow_mode_excess_K"],
        },
    )


# ---------------------------------------------------------------- sections of the result


def _absolute(state: State, refit: dict[str, Any]) -> tuple[float, float]:
    """The rest against the fit's own absolute value, ln(σ_DCW(c, η_MD, ρ_MD)/κ_MD) at 1 mol/L.

    Here the offset A enters. A and α are strongly correlated, so their printed errors are combined
    with the correlation of the recomputed fit.
    """
    fit = ledger(DCW)["value"]["full_dataset"]["DCW_gamma2"]
    x = -math.log10(state.eta_md.value)
    log10 = fit["A"][0] + fit["alpha"][0] * x + fit["gamma"] * math.log10(state.rho_md.value)
    kappa_md = 10.0 * state.kappa_exp.value / state.gap.value  # mS/cm
    a_sd, b_sd = fit["A"][1], fit["alpha"][1] * x
    fit_variance = a_sd**2 + b_sd**2 + 2.0 * refit["correlation"] * a_sd * b_sd
    sd = math.hypot(
        state.gap.ln_sd,
        fit["alpha"][0] * state.eta_md.ln_sd,
        fit["gamma"] * state.rho_md.ln_sd,
        LN10 * math.sqrt(fit_variance),
        LN10 * fit["RMSE_log"],
    )
    return log10 * LN10 - math.log(kappa_md), sd


def _variants(
    state: State, relations: dict[str, Relation], refit: dict[str, Any], grids: tuple[dict, dict]
) -> dict[str, tuple[str, tuple[float, float], tuple[str, ...]]]:
    """Other defensible choices, each changing one thing: name → (what, rest, sources added)."""
    dcw = relations["dcw"]
    out = {
        "second_viscosity_estimator": (
            "η_MD from the running integral at t_cut/2 instead of the fit",
            split(replace(state, eta_md=state.eta_check), dcw).rest,
            state.eta_check.sources,
        ),
        "ideal_exponent": ("Walden exponent 1", split(state, relations["ideal"]).rest, ()),
        "classical_walden": (
            "Gruber's fit without a density term",
            split(state, relations["walden"]).rest,
            (),
        ),
        "absolute_fit": (
            "against the fitted σ itself, offset A included, instead of the measured σ",
            _absolute(state, refit),
            (f"ledger:{SIGMA_GRID}", f"ledger:{ETA_GRID}"),
        ),
    }
    if "c_box_mol_L" in state.extra:
        at_box = _gruber_point(grids, state.T_C, state.extra["c_box_mol_L"])
        at_one = _gruber_point(grids, state.T_C, 1.0)
        matched = replace(
            state,
            gap=state.gap.scaled(at_box[0] / at_one[0]),
            eta_exp=state.eta_exp.scaled(at_box[2] / at_one[2]),
            rho_exp=state.rho_exp.scaled(at_box[3] / at_one[3]),
        )
        out["concentration_of_the_box"] = (
            f"measured values at the box's {state.extra['c_box_mol_L']:.3f} mol/L, not at 1",
            split(matched, dcw).rest,
            (f"{MSD}#NVT20 25 s1.n_li",),
        )
    if "slow_mode_factor" in state.extra:
        warmer_K = state.extra["slow_mode_excess_K"]
        warmer = replace(state, eta_md=state.eta_md.scaled(state.extra["slow_mode_factor"]))
        out["viscosity_at_the_temperature_of_the_kappa_runs"] = (
            f"η_MD × {state.extra['slow_mode_factor']:.3f}, V-1's factor for the {warmer_K:.1f} K "
            "warmer slow modes of the κ runs",
            split(warmer, dcw).rest,
            (f"{V1_ETA}#m1.v2_state",),
        )
        bergstrom, logan = ledger(BERGSTROM)["value"], ledger(LOGAN)["value"]
        one = int(np.argmin(np.abs(np.asarray(bergstrom["molality_m"]) - 1.0)))
        ratio = bergstrom["eta_mPas"][one][0] / logan["1.0 m_cP"][logan["T_C"].index(30)]
        other_lab = replace(state, eta_exp=state.eta_exp.scaled(ratio))
        out["measured_viscosity_of_another_laboratory"] = (
            "η_exp × Bergström/Logan, their ratio at 30 °C and 1.0 mol/kg",
            split(other_lab, dcw).rest,
            (f"ledger:{BERGSTROM}",),
        )
        # one of the three smallest boxes has a far lower κ than the other six runs
        larger = [run["kappa"] for run in load(FINITE_SIZE)["runs"] if run["size"] != "1x"]
        kappa_md = float(np.mean(larger))
        kappa_se = float(np.std(larger, ddof=1)) / math.sqrt(len(larger))
        gap = state.kappa_exp.value / kappa_md
        gap_sd = gap * math.hypot(state.kappa_exp.ln_sd, kappa_se / kappa_md)
        larger_boxes = replace(state, gap=Quantity(gap, gap_sd, "1"))
        out["model_conductivity_of_the_larger_boxes"] = (
            f"κ_MD from the {len(larger)} runs of the 2x and 8x boxes, without the 1x box",
            split(larger_boxes, dcw).rest,
            (f"{FINITE_SIZE}#runs",),
        )
        out["measured_viscosity_at_1_molal"] = (
            "η_exp as printed at 1.0 mol/kg, not moved to 1 mol/L",
            split(replace(state, eta_exp=state.extra["eta_1_molal"]), dcw).rest,
            (),
        )
    return out


def _state_result(
    state: State, relations: dict[str, Relation], refit: dict[str, Any], grids: tuple[dict, dict]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The budget of one state, and its R2 entry."""
    dcw = relations["dcw"]
    terms = split(state, dcw)
    outcome = read_r2(*terms.rest)
    eta_sources = state.eta_md.sources + state.eta_exp.sources + dcw.sources
    rho_sources = state.rho_md.sources + state.rho_exp.sources + dcw.sources
    every = tuple(dict.fromkeys(state.gap.sources + eta_sources + rho_sources))
    variants = {
        name: {
            "change": what,
            "rest": _pair(rest, "ln", every + added),
            "rest_over_sd": _round(rest[0] / rest[1]),
            "R2": read_r2(*rest),
        }
        for name, (what, rest, added) in _variants(state, relations, refit, grids).items()
    }
    share = terms.viscosity[0] / terms.gap[0]
    share_sd = abs(share) * math.hypot(
        terms.viscosity[1] / terms.viscosity[0], terms.gap[1] / terms.gap[0]
    )

    def closing(eta: Quantity) -> dict[str, Any]:
        needed = closing_viscosity(replace(state, eta_md=eta), dcw)
        ln_sd = math.hypot(needed.ln_sd, state.eta_exp.ln_sd)
        over = needed.value / state.eta_exp.value
        return {
            "model_viscosity_now": eta.as_dict(),
            "viscosity_that_closes_the_gap": needed.as_dict(),
            "over_measured_viscosity": Quantity(
                over, over * ln_sd, "1", needed.sources + state.eta_exp.sources
            ).as_dict(),
        }

    predicted = state.kappa_exp.value * math.exp(-terms.rest[0])
    implied = state.eta_exp.value * math.exp((terms.gap[0] - terms.density[0]) / dcw.alpha)
    implied_sd = (
        math.hypot(
            terms.gap[1], terms.density[1], terms.scatter_sd, dcw.alpha * state.eta_exp.ln_sd
        )
        / dcw.alpha
    )
    result = {
        "T_C": state.T_C,
        "inputs": {
            "kappa_exp_over_kappa_md": state.gap.as_dict(),
            "kappa_exp": state.kappa_exp.as_dict(),
            "eta_md": state.eta_md.as_dict(),
            "eta_exp": state.eta_exp.as_dict(),
            "rho_md": state.rho_md.as_dict(),
            "rho_exp": state.rho_exp.as_dict(),
        },
        "budget": {
            "gap": _pair(terms.gap, "ln", state.gap.sources),
            "viscosity": _pair(terms.viscosity, "ln", eta_sources),
            "density": _pair(terms.density, "ln", rho_sources),
            "rest": _pair(terms.rest, "ln", every),
            "scatter_sd_in_rest": _round(terms.scatter_sd),
            "viscosity_over_gap": _pair((share, share_sd), "1", every),
        },
        "viscosity_estimators": {"second": state.eta_check.as_dict(), **state.extra["estimators"]},
        "variants": variants,
        "what_the_md_should_produce": {
            "headline_viscosity": closing(state.eta_md),
            "second_viscosity_estimator": closing(state.eta_check),
            "kappa_if_model_viscosity_and_density_were_right": Quantity(
                predicted, predicted * terms.rest[1], "S/m", every
            ).as_dict(),
            "viscosity_implied_by_model_kappa_if_rest_were_zero": Quantity(
                implied, implied * implied_sd, "mPa s", every
            ).as_dict(),
        },
    }
    reading = {
        "outcome": outcome,
        "rest": _round(terms.rest[0]),
        "sd": _round(terms.rest[1]),
        "rest_over_sd": _round(terms.rest[0] / terms.rest[1]),
        "smallest_ion_factor_that_would_show": _round(math.exp(R2_MULTIPLE * terms.rest[1])),
        "variants_that_change_it": {
            name: entry["R2"] for name, entry in variants.items() if entry["R2"] != outcome
        },
    }
    return result, reading


def _pooled_rest(states: list[State], relation: Relation) -> dict[str, Any]:
    """Weighted mean rest of the Gruber states: no R2 reading, but the tightest common bound."""
    rests = [split(state, relation).rest for state in states]
    weight = [1.0 / sd**2 for _, sd in rests]
    mean = sum(w * value for w, (value, _) in zip(weight, rests, strict=True)) / sum(weight)
    shared = [math.log(state.eta_md.value / state.eta_exp.value) for state in states]
    common = relation.alpha_sd * sum(w * x for w, x in zip(weight, shared, strict=True))
    sd = math.hypot(1.0 / math.sqrt(sum(weight)), common / sum(weight))
    sources = [
        key
        for state in states
        for key in state.gap.sources + state.eta_md.sources + state.eta_exp.sources
    ]
    return _pair((mean, sd), "ln", (*sources, *relation.sources))


def _solvent_share(states: dict[str, State]) -> dict[str, Any]:
    """The viscosity error of neat EMC beside that of the electrolytes, in ln(η_MD/η_exp)."""
    reference = ledger(LOGAN)["value"]["EMC_25C_cP"]
    fitted, check, info = _model_viscosity(V1_ETA, "emc")
    out: dict[str, Any] = {
        "neat_emc_viscosity_estimators": info,
        "can_stand_for": "the linear carbonates: EMC has M1's LJ types and charge scheme for DMC",
        "cannot_stand_for": (
            "EC and VC, their mixture with the linear carbonates, the salt, or temperatures other "
            "than 25 °C; the EC:EMC state is also 5 K colder. No salt-free blend was simulated"
        ),
        "reference_note": (
            f"the measured {reference} mPa s is a quoted handbook value without a stated error, so "
            "the SDs hold the model's error only"
        ),
    }
    for label, neat in (("headline_viscosity", fitted), ("second_viscosity_estimator", check)):
        ln_neat = math.log(neat.value / reference)
        source = (*neat.sources, f"ledger:{LOGAN}")
        block: dict[str, Any] = {"neat_emc_25C": _pair((ln_neat, neat.ln_sd), "ln", source)}
        for name in ("gruber_25C", "ec_emc_20C"):
            state = states[name]
            eta = state.eta_md if label == "headline_viscosity" else state.eta_check
            total = math.log(eta.value / state.eta_exp.value)
            total_sd = math.hypot(eta.ln_sd, state.eta_exp.ln_sd)
            share = ln_neat / total
            sources = source + eta.sources + state.eta_exp.sources
            block[name] = {
                "electrolyte": _pair((total, total_sd), "ln", sources),
                "beyond_neat_emc": _pair(
                    (total - ln_neat, math.hypot(total_sd, neat.ln_sd)), "ln", sources
                ),
                "neat_emc_over_electrolyte": _pair(
                    (share, share * math.hypot(neat.ln_sd / ln_neat, total_sd / total)),
                    "1",
                    sources,
                ),
            }
        out[label] = block
    return out


def _association(states: dict[str, State], relations: dict[str, Relation]) -> dict[str, Any]:
    """What the model's stronger ion association would put on κ, by Gruber's mass-action formula.

    Gruber's K_a is a parameter of a Walden-type fit, not a population of pairs. The factor is
    therefore a size estimate in Gruber's own picture, with Gruber's own exponent α_W.
    """
    fits = ledger(DCW)["value"]
    fitted = {
        "all_concentrations": fits["full_dataset"]["mass_action"]["Ka_L_mol"],
        "three_concentrations": fits["three_point_0.25_1.20_3.00"]["mass_action"]["Ka_L_mol"],
    }
    implied = transcribed("m1_gruber_ka")["value"]
    msd = load(MSD)
    run = {0: "NVT20 0", 25: "NVT20 25 s1", 45: "NVT20 45"}
    pairing = ledger(PAIRING)["value"]
    per_state: dict[str, Any] = {}
    for T_C in GRUBER_T:
        state = states[f"gruber_{T_C}C"]
        c_box = state.extra["c_box_mol_L"]
        blocks = np.asarray(msd[run[T_C]]["free_blocks"])
        free = float(blocks.mean())
        free_se = float(blocks.std(ddof=1)) / math.sqrt(len(blocks))
        recomputed = association_constant(free, c_box)
        # the stated K_a has no error: block error, and the distance to the recomputed value
        block_sd = (2.0 - free) / (free**3 * c_box) * free_se
        ka = Quantity(
            implied[str(T_C)],
            math.hypot(block_sd, implied[str(T_C)] - recomputed),
            "L/mol",
            ("transcribed:m1_gruber_ka", f"{MSD}#{run[T_C]}.free_blocks"),
        )
        needed = split(state, relations["mass_action"]).rest
        every = (
            *state.gap.sources,
            *state.eta_md.sources,
            *state.eta_exp.sources,
            *ka.sources,
            f"ledger:{DCW}",
        )
        entry: dict[str, Any] = {
            "model_ka": ka.as_dict(),
            "model_ka_recomputed_L_mol": _round(recomputed),
            "model_free_fraction_at_1M": _round(free_fraction(ka.value, 1.0)),
            "gap_left_by_viscosity_with_alpha_W": _pair(needed, "ln", every),
        }
        for name, (value, se) in fitted.items():
            effect = math.log(free_fraction(value, 1.0) / free_fraction(ka.value, 1.0))
            effect_sd = math.hypot(
                _free_ln_sd(value, se, 1.0), _free_ln_sd(ka.value, ka.sd or 0.0, 1.0)
            )
            left = needed[0] - effect, math.hypot(needed[1], effect_sd)
            entry[f"against_fit_of_{name}"] = {
                "gruber_free_fraction_at_1M": _round(free_fraction(value, 1.0)),
                "effect_on_ln_gap": _pair(
                    (effect, effect_sd), "ln", (*ka.sources, f"ledger:{DCW}")
                ),
                "left_after_viscosity_and_association": _pair(left, "ln", every),
            }
        per_state[state.name] = entry
    return {
        "states": per_state,
        "free_fractions_from_nmr_and_conductivity": {
            "EC_DMC_1_1_1M_30C": _round(1.0 - pairing["EC_DMC_1_1_1M_30C_alpha"]),
            "EC_EMC_3_7_1M_35C": _round(1.0 - pairing["EC_EMC_3_7_1M_35C_alpha"]),
            "sources": [f"ledger:{PAIRING}"],
        },
        "caveat": (
            "A fitted K_a is not a population. The model's free fraction counts Li+ without a PF6- "
            "in its first shell, Gruber's is a parameter of a Walden-type fit, and the NMR value "
            "compares diffusion with conductivity. Against Gruber the model has too many pairs, "
            "against the NMR values too few: even the sign of an association error depends on the "
            "definition, so the effect is a size estimate and no part of R2"
        ),
    }


def _temperature(states: list[State], relation: Relation) -> dict[str, Any]:
    """Excess activation energies over 0 to 45 °C and the trend of the rest."""
    T_K = [state.T_C + ZERO_CELSIUS_K for state in states]
    splits = [split(state, relation) for state in states]
    ln_eta = [math.log(state.eta_md.value / state.eta_exp.value) for state in states]
    sources = tuple(dict.fromkeys(s for state in states for s in state.gap.sources))
    eta_sources = tuple(
        dict.fromkeys(s for t in states for s in t.eta_md.sources + t.eta_exp.sources)
    )
    # d ln y/d(1/T): a gap κ_exp/κ_MD that shrinks on heating means a larger model E_a
    excess_kappa = activation_energy(T_K, [-s.gap[0] for s in splits], [s.gap[1] for s in splits])
    excess_fluidity = activation_energy(
        T_K, [-x for x in ln_eta], [state.eta_md.ln_sd for state in states]
    )
    viscosity = activation_energy(
        T_K,
        [-s.viscosity[0] for s in splits],
        [relation.alpha * state.eta_md.ln_sd for state in states],
        [relation.alpha_sd * x for x in ln_eta],
    )
    independent = [
        math.hypot(s.gap[1], relation.alpha * t.eta_md.ln_sd, s.density[1], s.scatter_sd)
        for s, t in zip(splits, states, strict=True)
    ]
    rest = activation_energy(
        T_K, [-s.rest[0] for s in splits], independent, [relation.alpha_sd * x for x in ln_eta]
    )
    kappa_exp = [math.log(state.kappa_exp.value) for state in states]
    fluidity_exp = [-math.log(state.eta_exp.value) for state in states]
    zero = [0.0] * len(states)
    measured = {
        "kappa": activation_energy(T_K, kappa_exp, zero)[0],
        "fluidity": activation_energy(T_K, fluidity_exp, zero)[0],
    }
    stated = {
        "kappa": transcribed("m1_ea_kappa"),
        "fluidity": transcribed("m1_ea_fluidity"),
        "measured": transcribed("exp_ea_kappa_fluidity")["value"],
    }
    unit = "kJ/mol"
    changes = abs(rest[0]) > R2_MULTIPLE * rest[1]
    return {
        "range_C": [states[0].T_C, states[-1].T_C],
        "stated_in_the_umbrella_repository": {
            name: _pair(
                (stated[name]["value"] - stated["measured"][name], stated[name]["sd"]),
                unit,
                (f"transcribed:m1_ea_{name}", "transcribed:exp_ea_kappa_fluidity"),
            )
            for name in ("kappa", "fluidity")
        },
        "recomputed": {
            "excess_kappa": _pair(excess_kappa, unit, sources),
            "excess_fluidity": _pair(excess_fluidity, unit, eta_sources),
            "measured_kappa": _round(measured["kappa"]),
            "measured_fluidity": _round(measured["fluidity"]),
        },
        "excess_kappa_explained_by_viscosity": _pair(viscosity, unit, eta_sources),
        "excess_kappa_left_in_the_rest": _pair(rest, unit, sources + eta_sources),
        "rest_changes_with_temperature": "yes" if changes else "not resolved",
    }


def _density_through_viscosity(states: dict[str, State]) -> dict[str, Any]:
    """The Walden density term leaves out that a denser liquid is also more viscous.

    T3 ran the EC:EMC box at the model's and at the measured density. The gain of the solvent
    diffusion measures how much of the viscosity term the density error can cause (η ∝ 1/D).
    """
    arms = load(T3)["arms"]
    logs = {
        name: (
            math.log(arms["b"][f"D_{name}"]["mean"] / arms["a"][f"D_{name}"]["mean"]),
            math.hypot(
                *(arms[arm][f"D_{name}"]["se"] / arms[arm][f"D_{name}"]["mean"] for arm in "ab")
            ),
        )
        for name in ("EC", "EMC")
    }
    ln_rho = math.log(arms["b"]["density_g_cm3"]["mean"] / arms["a"]["density_g_cm3"]["mean"])
    gain = (logs["EC"][0] + logs["EMC"][0]) / 2, math.hypot(logs["EC"][1], logs["EMC"][1]) / 2
    slope = gain[0] / ln_rho, abs(gain[1] / ln_rho)
    out: dict[str, Any] = {
        "dlnD_solvent_per_dlnrho": _pair(slope, "1", (T3,)),
        "note": (
            "ln(η_MD/η_exp) that the density error alone could cause; it is inside the viscosity "
            "term, not in addition to it. For the Gruber states the slope is transferred"
        ),
    }
    for name, state in states.items():
        error = math.log(state.rho_md.value / state.rho_exp.value)
        sd = math.hypot(
            slope[1] * error, slope[0] * math.hypot(state.rho_md.ln_sd, state.rho_exp.ln_sd)
        )
        out[name] = _pair(
            (-slope[0] * error, sd), "ln", (T3, *state.rho_md.sources, *state.rho_exp.sources)
        )
    return out


def _transfer(state: State, relations: dict[str, Relation]) -> dict[str, Any]:
    """Does Gruber's relation hold for EC:EMC 3:7? Tested on measured data only.

    The exponent along temperature at 1.0 mol/kg, and the offset at 1 M and 20 °C.
    """
    logan, kappa, rho = (ledger(key)["value"] for key in (LOGAN, KAPPA_EC_EMC, RHO_EC_EMC))
    dcw = relations["dcw"]
    x, y = [], []
    for T_C, eta in zip(logan["T_C"], logan["1.0 m_cP"], strict=True):
        T_K = T_C + ZERO_CELSIUS_K
        c = _molarity_of_1_molal(T_K)
        density = rho["p1"] + rho["p2"] * c + rho["p3"] * T_K
        x.append(math.log(c / eta))
        y.append(math.log(landesfeind_kappa(kappa, c, T_K)) - dcw.gamma * math.log(density))
    dx = np.asarray(x) - np.mean(x)
    slope = float(dx @ np.asarray(y) / (dx @ dx))
    # η has the larger random error (its SD here is dominated by Logan's 2 %)
    slope_sd = slope * state.extra["eta_1_molal"].ln_sd / math.sqrt(float(dx @ dx))
    fit = ledger(DCW)["value"]["full_dataset"]["DCW_gamma2"]
    log10 = (
        fit["A"][0]
        - fit["alpha"][0] * math.log10(state.eta_exp.value)
        + fit["gamma"] * math.log10(state.rho_exp.value)
    )
    offset = math.log(10.0 * state.kappa_exp.value) - log10 * LN10
    offset_sd = math.hypot(
        state.kappa_exp.ln_sd,
        dcw.alpha * state.eta_exp.ln_sd,
        dcw.gamma * state.rho_exp.ln_sd,
        dcw.scatter,
    )
    sources = tuple(f"ledger:{key}" for key in (LOGAN, KAPPA_EC_EMC, RHO_EC_EMC, DCW))
    return {
        "exponent_of_ec_emc_10_to_40C": _pair((slope, slope_sd), "1", sources),
        "exponent_of_gruber": _pair((dcw.alpha, dcw.alpha_sd), "1", dcw.sources),
        "measured_kappa_over_gruber_fit": _pair((offset, offset_sd), "ln", sources),
        "note": (
            "Only the exponent is transferred in the budget; the offset cancels there. A nonzero "
            "offset shows that the relation is not universal"
        ),
    }


def run() -> dict[str, Any]:
    """The level-2 result."""
    grids, relations = _grids(), _relations()
    dcw = relations["dcw"]
    refit = refit_dcw(grids, dcw.gamma)
    gruber = _gruber_states(grids)
    ec_emc = _ec_emc_state(grids)
    states = {state.name: state for state in (*gruber, ec_emc)}
    second = [replace(state, eta_md=state.eta_check) for state in gruber]
    results, readings = {}, {}
    for name, state in states.items():
        results[name], readings[name] = _state_result(state, relations, refit, grids)
    results["ec_emc_20C"]["concentration"] = {
        "molarity_of_1_molal": _round(ec_emc.extra["c_of_1_molal_mol_L"]),
        "eta_exp_at_1_molal": ec_emc.extra["eta_1_molal"].as_dict(),
        "sources": [f"ledger:{RHO_EC_EMC}", "ledger:iupac_atomic_weights", f"ledger:{LOGAN}"],
    }
    results["ec_emc_20C"]["transfer_of_the_relation"] = _transfer(ec_emc, relations)
    fit = ledger(DCW)["value"]["full_dataset"]["DCW_gamma2"]
    return {
        "question": "how much of ln(kappa_exp/kappa_MD) do viscosity and density explain?",
        "uses_experiment": [
            SIGMA_GRID,
            ETA_GRID,
            DCW,
            LOGAN,
            KAPPA_EC_EMC,
            RHO_EC_EMC,
            BERGSTROM,
            PAIRING,
        ],
        "readings": {"R2": readings},
        "relation": {
            "form": "log10 sigma = A + alpha log10(c/eta) + gamma log10(rho)",
            "A": _pair(tuple(fit["A"]), "log10 (mS/cm)", dcw.sources),
            "alpha": _pair((dcw.alpha, dcw.alpha_sd), "1", dcw.sources),
            "gamma": _pair((dcw.gamma, dcw.gamma_sd), "1", dcw.sources),
            "scatter_of_one_point_ln": _round(dcw.scatter),
            "recomputed_from_the_measured_points": {
                key: value if isinstance(value, int) else _round(value)
                for key, value in refit.items()
            },
            "note": "gamma was fixed at 2 in the fit; its SD is that of the fit with gamma free",
        },
        "states": results,
        "pooled_rest_of_the_gruber_states": {
            "headline_viscosity": _pooled_rest(gruber, dcw),
            "second_viscosity_estimator": _pooled_rest(second, dcw),
        },
        "solvent_share_of_the_viscosity_gap": _solvent_share(states),
        "association": _association(states, relations),
        "temperature": {
            "headline_viscosity": _temperature(gruber, dcw),
            "second_viscosity_estimator": _temperature(second, dcw),
        },
        "density_error_through_the_viscosity": _density_through_viscosity(states),
        "assumptions": [
            "the model's liquid follows the measured relation between sigma, eta and rho, with the "
            "scatter of the measured points",
            "the relation was measured on EC:DMC:EMC + VC; for EC:EMC 3:7 its exponent is "
            "transferred",
            "kappa_MD and eta_MD come from different runs, so their errors are independent",
            "no uncertainty is published for Gruber's eta and rho; none is added",
            "kappa_MD at 0 and 45 C rests on three runs each, so two SDs are less than 95 % there",
            f"the Gruber box holds {gruber[0].extra['c_box_mol_L']:.3f} mol/L; the headline "
            "compares it with 1 mol/L, the variant concentration_of_the_box corrects it",
        ],
    }
