"""Level 3: which force-field errors could explain the gaps (docs/design.md sections 4 and 5).

Knobs theta are logarithms of scale factors relative to the MD model M1: the ion charge scale
(zeta), the LJ sigma of Li+ (sigmaLi), and the LJ epsilon and sigma of EMC (epsEMC, sigmaEMC).
Gaps are ln(measured/model) and are taken as linear in theta.

Every number here is a diagnosis: "the change this family would need if it had to explain the
gap". None is a force-field parameter or a proposed value (ADR 0027 of UnitcellMD).
"""

import math
import re
from typing import Any

import numpy as np

from ucmd_inverse.constants import ZERO_CELSIUS_K
from ucmd_inverse.snapshot import SnapshotError, ledger, load, transcribed

SCAN = "docs/research/summary_261125/data/scan.json"
STEP1A = "studies/2026-12-07_sc7-step1a/result/step1a.json"
SOLVE = "studies/2026-12-07_sc7-step1a/result/solve.json"
TARGETS = "docs/research/targets/targets.json"
FINITE_SIZE = "docs/research/finite-size/v2.json"
DENSITY_C = "docs/research/density-c-T/v4.json"
T3 = "docs/research/trials/T3/t3_result.json"
VISCOSITY = "studies/2026-11-28_v1-viscosity-gk/result/viscosity.json"
EMC_PAIRS = "studies/2026-12-21_m1-emc-pairs-qm/result.json"
SETB_PAIRS = "studies/2026-12-22_m1-dmc-ec-pairs/result.json"
DHVAP_DMC = "docs/research/emc-literature/dhvap_dmc.json"
DHVAP_DT0 = "docs/research/emc-literature/dhvap_dt0.json"
SAPT_BIAS_KEY = "sapt2p_adz_s66_underbinding"

KAPPA_ID = "landesfeind2019_kappa_eq15_ec_emc"
DENSITY_ID = "landesfeind2019_density_fit_ec_emc_3_7"
EMC_DENSITY_ID = "oh2018_table1_emc_density_nd"
EMC_DHVAP_IDS = [
    "goldberg2026_table3_emc_vapour_pressure",
    "goldberg2026_table4_antoine_emc",
    "dougassa2014_table2_emc_vapour_pressure",
]
DMC_DHVAP_ID = "kozlova2008_table1_dmc_dhvap"
EC_DHVAP_ID = "caleman2012_ec_oplsaa"
ETA_FIT_ID = "lehnert2025_table_s8_eta_fit_logan"
DRS_ID = "self2024_drs_free_ec"
ELECTROLYTE = "LiPF6 in EC:EMC 3:7 w:w"

SCANNED = ("zeta", "sigmaLi", "epsEMC")
KNOBS = (*SCANNED, "sigmaEMC")
EPS, SIGMA = KNOBS.index("epsEMC"), KNOBS.index("sigmaEMC")
OBSERVABLES = (
    "kappa_NE", "D_Li", "D_PF6", "D_EC", "D_EMC", "density", "n_EC_028", "n_EMC_028",
)  # fmt: skip
# The two scanned observables that have a measured counterpart in this electrolyte.
INVERTED = ("kappa_NE", "density")

# Prior widths and thresholds of the reading rules, design section 5.
PRIOR_WIDTHS = (0.15, 0.3, 0.6)
MAIN_WIDTH = 0.3
R3_MAX_SD = 0.5
N_SD = 2.0
R5_VARIANCE_SHARE = 0.25
R6_P = 0.05
R7_RANGE = (0.60, 0.76)

SEED = 20261224
N_DRAWS = 20000
N_BOOTSTRAP = 20000
N_TWINS = 2000

ASSUMPTIONS = [
    "log-linearity: gaps are linear in the logarithm of every knob; checked only inside the scan "
    "(epsEMC 0.85-1.05), while the neat-EMC solution lies outside it",
    "ionicity: the scan measured kappa_NE, experiment gives kappa; kappa/kappa_NE is taken as "
    "unchanged by the knobs",
    "sigmaEMC was never varied in the electrolyte: its transport effect is only bounded, from "
    "zero to the full effect of the density change it causes",
    "geometric rule: in the electrolyte epsEMC also scales every EMC-other epsilon by the square "
    "root of the factor, so the Li-EMC, PF6-EMC and EC-EMC attraction change too; the "
    "electrolyte's response cannot separate EMC-EMC from ion-EMC attraction, while the neat liquid "
    "sees only EMC-EMC",
]


def _val(value: float, sd: float | None, unit: str, *sources: str) -> dict[str, Any]:
    return {
        "value": float(value),
        "sd": None if sd is None else float(sd),
        "unit": unit,
        "sources": list(sources),
    }


def _number(text: str, pattern: str) -> float:
    """A number that the data file states inside a sentence."""
    match = re.search(pattern, text)
    if match is None:
        raise ValueError(f"{pattern!r} not found in {text!r}")
    return float(match.group(1))


def _by_knob(values: np.ndarray) -> dict[str, float]:
    return {k: float(v) for k, v in zip(KNOBS, values, strict=True)}


def chi2_sf(x: float, dof: int) -> float:
    """P(chi2 with ``dof`` degrees of freedom > x): the regularised upper incomplete gamma."""
    if dof < 1 or not x >= 0:
        raise ValueError("chi2_sf needs dof >= 1 and x >= 0")
    if x == 0:
        return 1.0
    a, z = dof / 2, x / 2
    front = math.exp(a * math.log(z) - z - math.lgamma(a))
    if z < a + 1:  # series of the lower function converges fast here
        term = total = 1 / a
        n = a
        while abs(term) > 1e-17 * abs(total):
            n += 1
            term *= z / n
            total += term
        return max(0.0, 1 - front * total)
    tiny = 1e-300  # Lentz's continued fraction of the upper function
    b = z + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (d if abs(d) > tiny else tiny)
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return front * h


# --- 1. Jacobian from the 1 M scan ---------------------------------------------------------------


def _ln(runs: list[dict], names: tuple[str, ...]) -> np.ndarray:
    return np.log([[r[n] for n in names] for r in runs])


def noise_covariance(names: tuple[str, ...] = OBSERVABLES) -> tuple[np.ndarray, int]:
    """Covariance of ln y of one run, pooled within the two sets of three baselines, and its dof.

    The sets are centred separately because T2 used an older bridge.
    """
    scan = load(SCAN)
    sets = [
        _ln([r for r in scan["runs"].values() if r["knob"] == "base"], names),
        _ln(list(scan["t2_m1"].values()), names),
    ]
    dof = sum(len(s) - 1 for s in sets)
    centred = np.vstack([s - s.mean(axis=0) for s in sets])
    return centred.T @ centred / dof, dof


def published_trend(knob: str, name: str) -> tuple[float, float]:
    """The scan study's own fit: one knob, the three baselines as single points at x = 1."""
    runs = [r for r in load(SCAN)["runs"].values() if r["knob"] in (knob, "base")]
    x = np.log([r["x"] for r in runs])
    y = _ln(runs, (name,))[:, 0]
    dx = x - x.mean()
    sd = math.sqrt(noise_covariance((name,))[0][0, 0])
    return float(dx @ y / (dx @ dx)), sd / math.sqrt(dx @ dx)


def _scan_design() -> tuple[list[dict], np.ndarray]:
    runs = list(load(SCAN)["runs"].values())
    x = [[1.0, *(math.log(r["x"]) if r["knob"] == k else 0.0 for k in SCANNED)] for r in runs]
    return runs, np.array(x)


def scan_jacobian(names: tuple[str, ...] = OBSERVABLES) -> dict[str, np.ndarray]:
    """d ln y / d ln theta for the three scanned knobs, all 15 runs in one fit.

    One intercept for all knobs, so the exponents share the baseline noise. Every observable has
    the same design matrix, hence cov(J_ik, J_jl) = noise_ij * unit_kl.
    """
    runs, x = _scan_design()
    y = _ln(runs, names)
    inverse = np.linalg.inv(x.T @ x)
    coef = inverse @ x.T @ y
    residual = y - x @ coef
    return {
        "J": coef[1:].T,
        "noise": noise_covariance(names)[0],
        "unit": inverse[1:, 1:],
        "residual": residual.T @ residual / (len(runs) - x.shape[1]),
    }


def _correlation(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def _jacobian_result() -> dict[str, Any]:
    fit = scan_jacobian()
    noise, dof = noise_covariance()
    sd = np.sqrt(np.outer(np.diag(noise), np.diag(fit["unit"])))
    scan = load(SCAN)
    runs = [*scan["runs"].values(), *scan["t2_m1"].values()]
    ratio = np.log([r["kappa_NE"] / (r["density"] * (r["D_Li"] + r["D_PF6"])) for r in runs])
    eigen = np.linalg.eigvalsh(_correlation(noise))
    n_obs = len(OBSERVABLES)
    return {
        "exponents": {
            name: {
                knob: _val(fit["J"][i, k], sd[i, k], "1", SCAN) for k, knob in enumerate(SCANNED)
            }
            for i, name in enumerate(OBSERVABLES)
        },
        "order": {"observables": list(OBSERVABLES), "knobs": list(SCANNED)},
        "covariance": np.kron(noise, fit["unit"]).tolist(),
        "covariance_note": "of the exponents in the order (observable, knob), observable slowest",
        "published": {k: _val(*published_trend(k, "kappa_NE"), "1", SCAN) for k in SCANNED},
        "noise": {
            "dof": dof,
            "sd_ln": dict(zip(OBSERVABLES, np.sqrt(np.diag(noise)).tolist(), strict=True)),
            "sd_ln_from_fit_residuals": dict(
                zip(OBSERVABLES, np.sqrt(np.diag(fit["residual"])).tolist(), strict=True)
            ),
            "correlation": _correlation(noise).tolist(),
            "rank": int((eigen > n_obs * np.finfo(float).eps * eigen.max()).sum()),
            "relative_error_of_sd": 1 / math.sqrt(2 * dof),
        },
        "redundancy": {
            "sd_ln_kappa_NE_given_D_and_density": float(ratio.std(ddof=1)),
            "note": "kappa_NE is density x (D_Li + D_PF6) times a constant: no independent "
            "evidence beside the two D",
        },
        "used_in_inversion": list(INVERTED),
        "why": f"The noise covariance of {n_obs} observables has only {dof} degrees of freedom and "
        "is singular. Only kappa and density have a measured value in this electrolyte (no "
        "self-diffusion data exist for it), kappa_NE already contains both ion D, and these two "
        "are the smallest set that uses every measured gap once.",
    }


# --- 2. Neat EMC ---------------------------------------------------------------------------------

_POINT_KEYS = (("rho_g_cm3", "rho_se_g_cm3"), ("dh_vap_kjmol", "dh_vap_se_kjmol"))


def neat_map() -> dict[str, np.ndarray]:
    """The four map points: (epsEMC, sigmaEMC), values (rho, dH_vap) and their standard errors.

    Order: epsEMC 0.70, 0.85, 1.00 at sigmaEMC 1, then the one point with a smaller sigma.
    """
    points = sorted(load(STEP1A)["points"].values(), key=lambda p: p["s_eps"])
    points.append(next(p for p in load(SOLVE)["points_used"] if p["s_sigma"] != 1.0))
    return {
        "s": np.array([[p["s_eps"], p["s_sigma"]] for p in points]),
        "y": np.array([[p[v] for v, _ in _POINT_KEYS] for p in points]),
        "se": np.array([[p[e] for _, e in _POINT_KEYS] for p in points]),
    }


def neat_targets() -> tuple[np.ndarray, np.ndarray]:
    """Measured (rho, dH_vap) of neat EMC at 25 C and their SD (the dH_vap band taken as 1 SD)."""
    row = _target("density", "EMC (neat)", 25.0)
    t = load(SOLVE)["targets"]
    sd_rho = _number(row["uncertainty"], r"u = ([\d.e-]+)")
    return np.array([t["rho_g_cm3"], t["dh_vap_kjmol"]]), np.array([sd_rho, t["dh_vap_tol"]])


def _affine(s: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local linear model at (eps of the sigma point, sigma 1): base, value there, Jacobian.

    SC-7's rule: the eps slope from the bracketing segment, the sigma slope from the fourth point.
    ``y`` may carry leading batch axes. Works the same on (s, y) and on (ln s, ln y).
    """
    eps, one = s[3, 0], s[0, 1]
    weight = (eps - s[0, 0]) / (s[1, 0] - s[0, 0])
    value = y[..., 0, :] + weight * (y[..., 1, :] - y[..., 0, :])
    d_eps = (y[..., 1, :] - y[..., 0, :]) / (s[1, 0] - s[0, 0])
    d_sigma = (y[..., 3, :] - value) / (s[3, 1] - one)
    return np.array([eps, one]), value, np.stack([d_eps, d_sigma], axis=-1)


def solve_neat(y: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(epsEMC, sigmaEMC) at which SC-7's linear model meets both targets; batches allowed."""
    base, value, jac = _affine(neat_map()["s"], y)
    return base + np.linalg.solve(jac, (target - value)[..., None])[..., 0]


def solve_neat_log() -> np.ndarray:
    """The same solution with the model linear in the logarithms."""
    m, (target, _) = neat_map(), neat_targets()
    base, value, jac = _affine(np.log(m["s"]), np.log(m["y"]))
    return np.exp(base + np.linalg.solve(jac, np.log(target) - value))


def _quadratic_in_eps(eps: float) -> np.ndarray:
    """(rho, dH_vap) at sigma 1 from the parabola through the three eps points."""
    m = neat_map()
    x = m["s"][:3, 0]
    lagrange = [
        math.prod((eps - x[j]) / (x[i] - x[j]) for j in range(3) if j != i) for i in range(3)
    ]
    return np.array(lagrange) @ m["y"][:3]


def solve_neat_quadratic() -> np.ndarray:
    """The solution with a parabola in epsEMC and a sigma slope measured at the fourth point."""
    m, (target, _) = neat_map(), neat_targets()
    eps0, sigma0 = m["s"][3]
    d_sigma = (m["y"][3] - _quadratic_in_eps(eps0)) / (sigma0 - 1)
    s = solve_neat(m["y"], target)
    h = 1e-6
    for _ in range(50):
        f = _quadratic_in_eps(s[0]) + d_sigma * (s[1] - 1) - target
        slope = (_quadratic_in_eps(s[0] + h) - _quadratic_in_eps(s[0] - h)) / (2 * h)
        step = np.linalg.solve(np.column_stack([slope, d_sigma]), f)
        s = s - step
        if np.abs(step).max() < 1e-12:
            return s
    raise ArithmeticError("the quadratic neat-EMC solution did not converge")


def neat_draws(rng: np.random.Generator, n: int, target_error: bool = True) -> np.ndarray:
    """(epsEMC, sigmaEMC) for random map points and, if asked, random targets."""
    m, (target, sd) = neat_map(), neat_targets()
    y = m["y"] + m["se"] * rng.standard_normal((n, *m["y"].shape))
    if target_error:
        target = target + sd * rng.standard_normal((n, 2))
    return solve_neat(y, target)


def _neat_result(rng: np.random.Generator) -> dict[str, Any]:
    m, (target, sd) = neat_map(), neat_targets()
    s = solve_neat(m["y"], target)
    sd_map = neat_draws(rng, N_DRAWS, target_error=False).std(axis=0)
    draws = neat_draws(rng, N_DRAWS)
    sd_all = draws.std(axis=0)
    log_model, parabola = solve_neat_log(), solve_neat_quadratic()
    published = load(SOLVE)
    sigma_low = published["map"]["s_sigma"][0]
    keys = (STEP1A, SOLVE, TARGETS)
    names = ("epsEMC", "sigmaEMC")
    return {
        "meaning": "scale factors at which neat EMC would meet its measured density and dH_vap: "
        "the change required if these two knobs had to explain both gaps",
        "status": "extrapolated, never confirmed by a run",
        "sc7_candidate": published["candidate"],
        "tested": "nothing: two knobs meet two data",
        "targets": {
            "rho": _val(target[0], sd[0], "g/cm3", EMC_DENSITY_ID),
            "dh_vap": _val(target[1], sd[1], "kJ/mol", SOLVE, *EMC_DHVAP_IDS),
        },
        "gap_ln": {
            "rho": float(np.log(target[0] / m["y"][2, 0])),
            "dh_vap": float(np.log(target[1] / m["y"][2, 1])),
        },
        "solution": {
            name: _val(s[i], sd_all[i], "scale factor", *keys) for i, name in enumerate(names)
        },
        "sd_from_map_noise_only": dict(zip(names, sd_map.tolist(), strict=True)),
        "correlation": float(np.corrcoef(draws.T)[0, 1]),
        "sc7_published": {k: published[k] for k in ("s_eps_unrounded", "s_sigma_unrounded")},
        "other_interpolations": {
            "log_linear": dict(zip(names, log_model.tolist(), strict=True)),
            "parabola_in_epsEMC": dict(zip(names, parabola.tolist(), strict=True)),
        },
        "outside_map": {
            "sigmaEMC": bool(s[1] < sigma_low),
            "map_edge": sigma_low,
            "probability_inside": float((draws[:, 1] >= sigma_low).mean()),
            "note": "sigmaEMC rests on one map point and is extrapolated; curvature in sigma is "
            "not visible in the data",
        },
        "single_epsEMC": {
            "from_dh_vap": load(STEP1A)["s_eps_at_dh_target"],
            "from_rho": load(STEP1A)["s_eps_at_rho_target_sigma_1"],
            "note": "at sigmaEMC = 1 no single epsEMC meets both targets",
        },
        "dmc_support": _dmc_support(),
    }


def _dmc_support() -> dict[str, Any]:
    """DMC's excess heat of vaporization: the same LJ types, no ions, its own measurement."""
    md, exp = load(DHVAP_DMC), ledger(DMC_DHVAP_ID)["value"]
    target, target_sd = neat_targets()
    gap = math.log(exp["dH_vap_kJ_mol"] / md["dh_vap_kjmol"])
    gap_sd = math.hypot(exp["u_kJ_mol"] / exp["dH_vap_kJ_mol"], md["se_kjmol"] / md["dh_vap_kjmol"])
    return {
        "ln_gap_dh_vap_DMC": _val(gap, gap_sd, "ln(exp/M1)", DMC_DHVAP_ID, DHVAP_DMC),
        "ln_gap_dh_vap_EMC_same_protocol": _val(
            math.log(target[1] / md["emc_dh_vap_kjmol"]),
            target_sd[1] / target[1],
            "ln(exp/M1)",
            SOLVE,
            DHVAP_DMC,
        ),
        "excess_kJ_mol": _val(
            md["dh_vap_kjmol"] - exp["dH_vap_kJ_mol"],
            math.hypot(md["se_kjmol"], exp["u_kJ_mol"]),
            "kJ/mol",
            DMC_DHVAP_ID,
            DHVAP_DMC,
        ),
        "bound": "lower",
        "bound_why": "DMC's liquid ran too warm like EMC's in that protocol; for EMC the bias is "
        f"{load(DHVAP_DT0)['dt0_minus_1fs_kjmol']:.1f} kJ/mol ({DHVAP_DT0}), for DMC no corrected "
        "value exists",
        "meaning": "independent of the ions and of EMC's vapour pressures: the linear carbonates "
        "share the excess cohesion. It names no knob value",
    }


# --- Observed gaps of the electrolyte ------------------------------------------------------------


def _target(quantity: str, system: str, t_c: float) -> dict[str, Any]:
    rows = [
        r
        for r in load(TARGETS)["rows"]
        if r["quantity"] == quantity
        and r["system"] == system
        and r["T_C"] == t_c
        and r["primary"]
        and r["c_mol_per_L"] in (None, 1.0)
    ]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} primary targets for {quantity}, {system}, {t_c} C")
    return rows[0]


def observed_gaps() -> dict[str, Any]:
    """ln(measured/M1) of kappa and density, 1 M LiPF6 in EC:EMC 3:7, 20 C, with their SD."""
    kappa = _target("ionic conductivity", ELECTROLYTE, 20)
    rho = _target("density", ELECTROLYTE, 20)
    v2 = load(FINITE_SIZE)
    model, model_sd = v2["fit"]["estimate"]["kappa_mean"], v2["fit"]["jackknife_se"]["kappa_mean"]
    bar = _number(kappa["uncertainty"], r"^([\d.]+) %") / 100
    rounding = _number(kappa["uncertainty"], r"\+-([\d.]+) S/m") / kappa["value"] / math.sqrt(3)
    kappa_sd = math.sqrt((model_sd / model) ** 2 + bar**2 + rounding**2)

    ln_rho = np.log([r["rho"] for size in v2["density_npt"].values() for r in size])
    scatter = _number(rho["uncertainty"], r"scatter ([\d.]+) g/cm3") / rho["value"]
    # The same model at half the time step: the size of the 1 fs bias, not a correction.
    step_bias = math.log(load(DENSITY_C)["v_phi"]["1 M"]["rho"]) - ln_rho.mean()
    rho_sd = math.sqrt(scatter**2 + ln_rho.var(ddof=1) / len(ln_rho) + step_bias**2)

    # A variant only: no technical reason to drop the run is known.
    runs = np.array([r["kappa"] for r in v2["runs"]])
    rest = np.delete(runs, np.abs(runs - np.median(runs)).argmax())
    rest_sd = rest.std(ddof=1) / math.sqrt(len(rest)) / rest.mean()

    warm = load(VISCOSITY)["m1"]["v2_state"]
    return {
        "kappa_without_outlier": math.log(kappa["value"] / rest.mean()),
        "kappa_without_outlier_sd": math.sqrt(rest_sd**2 + bar**2 + rounding**2),
        "kappa": math.log(kappa["value"] / model),
        "kappa_sd": kappa_sd,
        "kappa_model_ln_sd": model_sd / model,
        "kappa_exp": kappa["value"],
        "kappa_model": model,
        "kappa_warm_shift": -math.log(warm["arrhenius_factor_eta"]),
        "slow_mode_excess_K": warm["slow_mode_excess_K"],
        "density": math.log(rho["value"]) - float(ln_rho.mean()),
        "density_sd": rho_sd,
        "density_step_bias": step_bias,
    }


def density_errors() -> list[dict[str, Any]]:
    """ln(rho_M1/rho_exp) at 20 C against salt concentration, each at the model's own c."""
    fit = ledger(DENSITY_ID)["value"]
    row = _target("density", ELECTROLYTE, 20)
    scatter = _number(row["uncertainty"], r"scatter ([\d.]+) g/cm3")
    v4 = load(DENSITY_C)
    points = [(0.0, v4["rho0"]["mean"], v4["rho0"]["se"])]
    points += [(p["c_mol_l"], p["rho"], p["se_rho"]) for p in v4["v_phi"].values()]
    out = []
    for c, rho, se in points:
        exp = fit["p1"] + fit["p2"] * c + fit["p3"] * (row["T_C"] + ZERO_CELSIUS_K)
        sd = math.hypot(scatter / exp, se / rho)
        out.append(
            {
                "c_mol_per_L": c,
                "ln_error": _val(
                    math.log(rho / exp), sd, "ln(rho_M1/rho_exp)", DENSITY_C, DENSITY_ID
                ),
            }
        )
    return out


def density_model_error() -> float:
    """SD of M1's density error over concentration: what one concentration cannot tell."""
    return float(np.std([p["ln_error"]["value"] for p in density_errors()], ddof=1))


def density_transfer() -> tuple[float, float]:
    """Neat EMC's d ln rho over the electrolyte's, for the same change: two assumptions.

    The ratio that the scan shows for epsEMC, and EMC's volume share (ideal mixing).
    """
    m = neat_map()
    ln_s, ln_y = np.log(m["s"][:, 0]), np.log(m["y"][:, 0])
    neat_eps = (ln_y[2] - ln_y[1]) / (ln_s[2] - ln_s[1])  # the scan's own eps range
    scan_eps = scan_jacobian(("density",))["J"][0, EPS]
    v4 = load(DENSITY_C)
    one_molar, mixing = v4["v_phi"]["1 M"], v4["ideal_mixing"]
    salt = one_molar["c_mol_l"] * v4["salt_molar_mass_g_mol"] / 1000
    share = (one_molar["rho"] - salt) * (1 - mixing["w_EC"]) / mixing["EMC_model_25C_0p5fs"]
    low, high = sorted((float(scan_eps / neat_eps), float(share)))
    return low, high


def _density_result(problem: "Problem") -> dict[str, Any]:
    """The electrolyte's density: why agreement at 1 M is no evidence for the neat-EMC solution."""
    gaps = observed_gaps()
    errors = density_errors()
    values = [p["ln_error"]["value"] for p in errors]
    m, (target, _) = neat_map(), neat_targets()
    ln_eps, ln_sigma = np.log(solve_neat(m["y"], target))
    eps_part = scan_jacobian(("density",))["J"][0, EPS] * ln_eps
    neat_sigma = _affine(np.log(m["s"]), np.log(m["y"]))[2][0, 1]
    neat_gap = math.log(target[0] / m["y"][2, 0])
    cases = {}
    for name, transfer in zip(("scan", "volume_share"), density_transfer(), strict=True):
        cases[f"sigmaEMC by {name}, epsEMC from the scan"] = float(
            eps_part + transfer * neat_sigma * ln_sigma
        )
        cases[f"both knobs by {name}"] = transfer * neat_gap
    zeta = _single_knob(problem)["zeta"]
    return {
        "error_against_concentration": errors,
        "reading": "M1's density error changes sign between 0 and 3 M: at 1 M two errors cancel, "
        "and its small gap there is not evidence"
        if min(values) < 0 < max(values)
        else "M1's density error keeps its sign over concentration",
        "model_error_used_in_the_inversion": density_model_error(),
        "observed_gap_1M": _val(
            gaps["density"], gaps["density_sd"], "ln(rho_exp/rho_M1)", DENSITY_ID, FINITE_SIZE
        ),
        "neat_solution_predicts": {
            "label": "partly built in, not a test",
            "why": "sigmaEMC was never varied in the electrolyte: its effect on the density is an "
            "assumed share of the neat liquid's",
            "transfer_factors": list(density_transfer()),
            "epsEMC_alone": float(eps_part),
            "cases": cases,
            "range": [min(cases.values()), max(cases.values())],
            "unit": "ln(rho/rho_M1)",
            "sources": [SCAN, STEP1A, SOLVE, DENSITY_C],
        },
        "zeta_alone": {
            "ln_density_change": zeta["ln_density_change"],
            "misfit_in_sd": zeta["density_misfit_in_sd"],
            "note": "zeta alone, sized to close the kappa gap, passes the 1 M density as well: the "
            "density does not choose between the explanations",
        },
    }


# --- 3. Does neat-liquid thermodynamics predict the conductivity gap? -----------------------------


def density_response() -> dict[str, tuple[float, float]]:
    """d ln y / d ln rho at fixed force field from trial T3 (three runs at each of two volumes)."""
    runs = load(T3)["runs"]
    ln_rho = [np.log([r["density_g_cm3"] for r in runs[arm]]).mean() for arm in "ab"]
    out = {}
    for name in ("kappa_NE", "D_Li", "D_PF6", "D_EC", "D_EMC"):
        a, b = (np.log([r[name] for r in runs[arm]]) for arm in "ab")
        d_rho = ln_rho[1] - ln_rho[0]
        se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        out[name] = ((b.mean() - a.mean()) / d_rho, se / abs(d_rho))
    return out


def sigma_emc_draws(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Bounded effect of sigmaEMC on the electrolyte (exponents), n draws.

    Density: the neat liquid's exponent times a transfer factor between the one the scan shows for
    epsEMC and EMC's volume share (ideal mixing). Transport: that density change times T3's
    response is the full effect ("full"). A smaller sigma also leaves the molecules more room at a
    given density, which acts the other way and is unknown, so the draw is uniform between zero
    and the full effect ("kappa").
    """
    m = neat_map()
    neat_sigma = _affine(np.log(m["s"]), np.log(m["y"]))[2][0, 1]
    density = neat_sigma * rng.uniform(*density_transfer(), n)

    response = density_response()
    resolved = [response[f"D_{name}"] for name in load(T3)["decision"]["changed"]]
    mean = np.mean([r for r, _ in resolved])
    # The species share their runs, so averaging them does not shrink the error.
    d_response = rng.normal(mean, max(se for _, se in resolved), n)
    full = d_response * density
    return {
        "density": density,
        "full": full,
        "full_kappa_NE": rng.normal(*response["kappa_NE"], n) * density,
        "kappa": rng.uniform(0, 1, n) * full,
        "D_response": np.array([mean, max(se for _, se in resolved)]),
    }


def eps_curve(degree: int) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Polynomial fit of ln kappa_NE in ln epsEMC: coefficients (no constant), cov, chi2, dof."""
    runs = [r for r in load(SCAN)["runs"].values() if r["knob"] in ("epsEMC", "base")]
    x = np.vander(np.log([r["x"] for r in runs]), degree + 1, increasing=True)
    y = _ln(runs, ("kappa_NE",))[:, 0]
    var = noise_covariance(("kappa_NE",))[0][0, 0]
    inverse = np.linalg.inv(x.T @ x)
    coef = inverse @ x.T @ y
    chi2 = float(((y - x @ coef) ** 2).sum() / var)
    return coef[1:], inverse[1:, 1:] * var, chi2, len(runs) - degree - 1


def r3_verdict(p: float, p_sd: float, n: float, n_sd: float) -> str:
    """Reading rule R3 of docs/design.md section 5."""
    sd = math.hypot(p_sd, n_sd)
    if sd > R3_MAX_SD:
        return "not decisive"
    if abs(p - n) < N_SD * sd:
        return "one error, the EMC cohesion, is enough"
    return "something is missing" if p < n else "the prediction overshoots"


def _prediction(rng: np.random.Generator) -> dict[str, Any]:
    gaps = observed_gaps()
    n, n_sd = gaps["kappa"], gaps["kappa_sd"]
    # Other readings of the observed gap: (ln gap, SD).
    n_variants = {
        "corrected for warm slow modes": (n + gaps["kappa_warm_shift"], n_sd),
        "without the outlier run": (
            gaps["kappa_without_outlier"],
            gaps["kappa_without_outlier_sd"],
        ),
    }
    theta = np.log(neat_draws(rng, N_DRAWS))
    sigma = sigma_emc_draws(rng, N_DRAWS)
    curves, eps_part = {}, {}
    for degree, label in ((1, "linear"), (2, "quadratic")):
        coef, cov, chi2, dof = eps_curve(degree)
        draws = rng.multivariate_normal(coef, cov, N_DRAWS)
        powers = np.stack([theta[:, 0] ** (i + 1) for i in range(degree)], axis=1)
        eps_part[label] = (draws * powers).sum(axis=1)
        curves[label] = {
            "coefficients": coef.tolist(),
            "sd": np.sqrt(np.diag(cov)).tolist(),
            "chi2": chi2,
            "dof": dof,
        }
    sigma_part = {
        "no sigmaEMC effect": np.zeros(N_DRAWS),
        "sigmaEMC bounded": sigma["kappa"] * theta[:, 1],
        "sigmaEMC full, T3 kappa_NE": sigma["full_kappa_NE"] * theta[:, 1],
        "sigmaEMC full, T3 D": sigma["full"] * theta[:, 1],
    }
    sources = (SCAN, STEP1A, SOLVE, T3, DENSITY_C)
    cases = {}
    for curve, eps_draws in eps_part.items():
        for effect, sigma_draws in sigma_part.items():
            draws = eps_draws + sigma_draws
            p, p_sd = float(draws.mean()), float(draws.std())
            cases[f"{curve}, {effect}"] = {
                "P": _val(p, p_sd, "ln(kappa/kappa_M1)", *sources),
                "P_minus_N": _val(
                    p - n, math.hypot(p_sd, n_sd), "1", *sources, FINITE_SIZE, KAPPA_ID
                ),
                "P_over_N": p / n,
                "verdict": r3_verdict(p, p_sd, n, n_sd),
                "verdict_for_other_N": {
                    name: r3_verdict(p, p_sd, *other) for name, other in n_variants.items()
                },
            }
    headline = "linear, sigmaEMC bounded"
    head = cases[headline]
    p, sd = head["P"]["value"], head["P_minus_N"]["sd"]
    ratios = [c["P_over_N"] for c in cases.values()]
    eps_exponent = eps_curve(1)[0][0]
    eps_density = scan_jacobian(("density",))["J"][0, EPS]
    # If sigmaEMC acted only through the cohesion, it would act with the other sign.
    ln_jac = _affine(np.log(neat_map()["s"]), np.log(neat_map()["y"]))[2][1]
    eps_runs = [r["x"] for r in load(SCAN)["runs"].values() if r["knob"] == "epsEMC"]
    return {
        "assumptions": ASSUMPTIONS,
        "observed_gap_N": _val(n, n_sd, "ln(kappa_exp/kappa_M1)", KAPPA_ID, FINITE_SIZE),
        "observed_gap_variants": {
            name: _val(*other, "ln(kappa_exp/kappa_M1)", KAPPA_ID, FINITE_SIZE, VISCOSITY)
            for name, other in n_variants.items()
        },
        "observed_gap_note": f"The runs of {FINITE_SIZE} had slow modes "
        f"{gaps['slow_mode_excess_K']:.1f} K too warm ({VISCOSITY}). One of the seven runs lies "
        "far below the others; no technical reason to drop it is known, so it stays in N.",
        "headline": headline,
        "cases": cases,
        "P_over_N_range": [min(ratios), max(ratios)],
        "power": {
            # Low: an unrelated error of half the observed gap would still pass the rule.
            "level": "low" if N_SD * sd > n / 2 else "sufficient",
            "undetected_factor": math.exp(N_SD * sd),
            "passes_kappa_exp_over_M1": [math.exp(p - N_SD * sd), math.exp(p + N_SD * sd)],
            "observed_kappa_exp_over_M1": math.exp(n),
            "note": "the headline prediction would have read 'is enough' for any measured ratio in "
            "this interval; an additional error in kappa up to undetected_factor stays hidden",
        },
        "sigmaEMC_effect": {
            "T3_response": {
                k: _val(v, se, "d ln y/d ln rho", T3) for k, (v, se) in density_response().items()
            },
            "response_used": _val(*sigma["D_response"], "d ln D/d ln rho", T3),
            "full_exponent": _val(
                sigma["full"].mean(), sigma["full"].std(), "d ln kappa/d ln sigmaEMC", T3, SOLVE
            ),
            "label": "bound, not a simulation result",
            "if_only_through_cohesion": _val(
                eps_exponent * ln_jac[1] / ln_jac[0] * theta[:, 1].mean(),
                None,
                "ln(kappa/kappa_M1)",
                SCAN,
                SOLVE,
            ),
            "limit": "zero is not a strict lower limit: acting only through the cohesion, sigmaEMC "
            "would raise kappa slightly",
        },
        "double_counting": {
            "density_share_of_epsEMC_exponent": float(
                density_response()["kappa_NE"][0] * eps_density / eps_exponent
            ),
            "note": "The epsEMC exponent comes from NPT runs and already contains the effect of "
            "the density change it causes. Only the density change caused by sigmaEMC is added.",
        },
        "extrapolation": {
            "scanned_epsEMC": [min(eps_runs), max(eps_runs)],
            "needed_epsEMC": float(np.exp(theta[:, 0].mean())),
            "fits": curves,
            "quadratic_minus_linear": float(
                eps_part["quadratic"].mean() - eps_part["linear"].mean()
            ),
            "variance_added_by_curvature": float(
                (eps_part["quadratic"].mean() - eps_part["linear"].mean()) ** 2
                + eps_part["quadratic"].var()
                - eps_part["linear"].var()
            ),
        },
    }


# --- 4. epsEMC from the QM pair energies ----------------------------------------------------------


def sapt_bias() -> tuple[float, float] | None:
    """Range of the relative underbinding of SAPT2+/aDZ, or None while it is not in the data."""
    try:
        band = transcribed(SAPT_BIAS_KEY)["value"]
    except SnapshotError:
        return None
    return band["low"], band["high"]


def pair_sums(pairs: list[dict], rng: np.random.Generator | None = None) -> np.ndarray:
    """Sums of (Coulomb, LJ, QM total) over the pairs, or over bootstrap samples of the pairs."""
    e = np.array([[p["m1"]["coulomb"], p["m1"]["lj"], p["qm"]["total"]] for p in pairs])
    if rng is None:
        return e.sum(axis=0)
    return e[rng.integers(0, len(e), (N_BOOTSTRAP, len(e)))].sum(axis=1)


def pair_scale(sums: np.ndarray, bias: float = 0.0) -> np.ndarray:
    """s with sum(Coulomb + s LJ) = sum(E_QM / (1 - bias)): LJ energy is linear in epsilon."""
    return (sums[..., 2] / (1 - bias) - sums[..., 0]) / sums[..., 1]


def _half_width(draws: np.ndarray) -> float:
    """Half the central 68 % interval: an SD that a ratio's heavy tails do not spoil."""
    low, high = np.quantile(draws, [0.16, 0.84])
    return float(high - low) / 2


def r4_verdict(a: float, a_sd: float, b: float, b_sd: float) -> str:
    """Reading rule R4 of docs/design.md section 5."""
    if abs(a - b) > N_SD * math.hypot(a_sd, b_sd):
        return "no single ε serves both: the functional form, not only the value, is wrong"
    return "compatible with a wrong value"


def _pairs_result(rng: np.random.Generator) -> dict[str, Any]:
    setb = load(SETB_PAIRS)
    sets = {
        "EMC": (load(EMC_PAIRS)["pairs"], EMC_PAIRS),
        "DMC": (setb["readings"]["dmc"]["pairs"], SETB_PAIRS),
        "EC": (setb["readings"]["ec"]["pairs"], SETB_PAIRS),
    }
    band = sapt_bias()
    out: dict[str, Any] = {}
    boot = {}
    for name, (pairs, key) in sets.items():
        sums, boot[name] = pair_sums(pairs), pair_sums(pairs, rng)
        draws, scale = pair_scale(boot[name]), float(pair_scale(sums))
        lj = np.array([p["m1"]["lj"] for p in pairs])
        rest = np.array([p["qm"]["total"] - p["m1"]["coulomb"] for p in pairs])
        out[name] = {
            "uncorrected_estimates": {
                "ratio_of_sums": scale,
                "least_squares": float(lj @ rest / (lj @ lj)),
            },
            "bootstrap_sd": float(draws.std()),
        }
        # Heavy tails: the sum of the LJ energies comes close to zero in the resamples.
        if draws.std() > scale:
            out[name]["status"] = "not determined"
        else:
            unit = "scale factor of LJ epsilon"
            out[name] |= {
                "status": "determined",
                "scale_uncorrected": _val(scale, _half_width(draws), unit, key),
                "at_sapt_underbinding": None
                if band is None
                else {f"{b:g}": float(pair_scale(sums, b)) for b in band},
            }
    m0 = setb["record"]["ec_m0_ligpargen_vs_sapt2+"]["pairs"]
    change = [a["m1"]["lj"] - b["m1"]["lj"] for a, b in zip(sets["EC"][0], m0, strict=True)]
    liquid = ledger(EC_DHVAP_ID)["value"]
    out["EC"] |= {
        "ln_gap_dh_vap_liquid": math.log(liquid["dhvap_exp"] / liquid["dhvap_sim"]),
        "note": "Control. M1's EC has its own LJ set: at the same geometries its LJ energies "
        f"differ from those with the LigParGen types by up to {max(map(abs, change)):.1f} kJ/mol. "
        "Twelve pairs do not determine its epsilon, so the control says nothing about R4.",
    }

    theta = np.log(neat_draws(rng, N_DRAWS))[:, 0]
    neat, neat_sd = float(theta.mean()), float(theta.std())
    sums = pair_sums(sets["EMC"][0])

    def compare(bias: float, extra_sd: float = 0.0) -> dict[str, Any]:
        value = math.log(pair_scale(sums, bias))
        sd = math.hypot(_half_width(np.log(pair_scale(boot["EMC"], bias))), extra_sd)
        return {
            "ln_epsEMC_pairs": _val(value, sd, "1", EMC_PAIRS),
            "epsEMC_pairs": _val(math.exp(value), math.exp(value) * sd, "scale factor", EMC_PAIRS),
            "apart_in_sd": abs(value - neat) / math.hypot(sd, neat_sd),
            "verdict": r4_verdict(value, sd, neat, neat_sd),
        }

    raw = compare(0.0)
    result = {
        "sets": out,
        "ln_epsEMC_neat": _val(neat, neat_sd, "1", STEP1A, SOLVE),
        "without_sapt_correction": raw,
    }
    if band is None:
        result |= {
            "band": None,
            "band_note": f"data/transcribed.json has no entry {SAPT_BIAS_KEY}: the underbinding "
            "of SAPT2+/aDZ is not applied",
            "headline": raw,
        }
    else:
        # The level's error is taken as uniform over the band: its centre shifts, its width adds.
        low, high = band
        width = math.log(pair_scale(sums, high) / pair_scale(sums, low)) / math.sqrt(12)
        result |= {
            "band": _val((low + high) / 2, (high - low) / math.sqrt(12), "1", SAPT_BIAS_KEY),
            "edges": {f"{b:g}": compare(b) for b in band},
            "headline": compare((low + high) / 2, width),
        }
    result["verdict_flips_at_underbinding"] = next(
        (b / 1000 for b in range(300) if compare(b / 1000)["verdict"] != raw["verdict"]), None
    )
    result["explanations"] = [
        "a wrong value of epsilon",
        "a wrong functional form",
        "many-body effects that a pair energy does not contain",
    ]
    result["limit"] = (
        "Fixed geometries from M1's own liquid; sigmaEMC is held at 1 because the results do not "
        "split the LJ energy into repulsion and attraction. An effective fixed-charge pair energy "
        "need not equal a gas-phase one."
    )
    return result


# --- 5. Joint inversion ---------------------------------------------------------------------------


def _sources(labels: list[str]) -> list[str]:
    return sorted({key for label in labels for key in ROW_SOURCES[label]})


class Problem:
    """A linear-Gaussian problem d = J theta + noise with an uncertain Jacobian.

    ``cov_j[i, k, j, l]`` is cov(J_ik, J_jl); ``draw_j`` samples true Jacobians for the twins.
    """

    def __init__(self, labels, d, jac, cov, cov_j, draw_j):
        self.labels = labels
        self.d, self.jac, self.cov, self.cov_j = d, jac, cov, cov_j
        self.draw_j = draw_j

    def subset(self, rows: list[int]) -> "Problem":
        return Problem(
            [self.labels[i] for i in rows],
            self.d[rows],
            self.jac[rows],
            self.cov[np.ix_(rows, rows)],
            self.cov_j[rows][:, :, rows],
            lambda rng, n: self.draw_j(rng, n)[:, rows],
        )

    def with_noise(self, kappa: float = 0.0, density: float = 0.0) -> "Problem":
        """The same problem with more variance on the electrolyte's kappa and density gaps."""
        cov = self.cov.copy()
        for label, extra in (("kappa_electrolyte", kappa), ("density_electrolyte", density)):
            i = self.labels.index(label)
            cov[i, i] += extra
        return Problem(self.labels, self.d, self.jac, cov, self.cov_j, self.draw_j)

    def total_cov(self, theta: np.ndarray) -> np.ndarray:
        """Data noise plus the effect of the Jacobian's error at theta."""
        return self.cov + np.einsum("...k,...l,ikjl->...ij", theta, theta, self.cov_j)

    def invert(self, width: float, d: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Posterior for the prior N(0, width^2) on every knob; ``d`` may be a batch.

        The Jacobian error enters at the posterior mean, found by iteration from zero.
        """
        d = self.d if d is None else d
        precision = np.eye(len(KNOBS)) / width**2
        theta = np.zeros((*d.shape[:-1], len(KNOBS)))
        for _ in range(200):
            weight = np.linalg.inv(self.total_cov(theta))
            jt_w = np.einsum("ik,...ij->...kj", self.jac, weight)
            cov = np.linalg.inv(jt_w @ self.jac + precision)
            new = np.einsum("...kl,...lj,...j->...k", cov, jt_w, d)
            step = np.abs(new - theta).max()
            theta = (theta + new) / 2  # damped, because the weight depends on theta
            if step < 1e-7:
                break
        else:
            raise ArithmeticError("the inversion did not converge")
        misfit = d - np.einsum("ik,...k->...i", self.jac, theta)
        chi2 = np.einsum("...i,...ij,...j->...", misfit, weight, misfit)
        chi2 = chi2 + (theta**2).sum(axis=-1) / width**2
        return {"mean": theta, "cov": cov, "chi2": chi2, "weight": weight}

    def free_fit(self, weight: np.ndarray, d: np.ndarray | None = None) -> dict[str, Any]:
        """Best theta of any size at the given weight: rule R6 takes chi2 without the prior."""
        d = self.d if d is None else d
        half = np.swapaxes(np.linalg.cholesky(weight), -1, -2)
        a, b = half @ self.jac, np.einsum("...ij,...j->...i", half, d)
        theta = np.einsum("...ki,...i->...k", np.linalg.pinv(a), b)
        misfit = b - np.einsum("...ik,...k->...i", a, theta)
        dof = len(self.labels) - int(np.linalg.matrix_rank(self.jac))
        return {"theta": theta, "chi2": (misfit**2).sum(axis=-1), "dof": dof}


def full_problem(rng: np.random.Generator, pairs: dict[str, Any]) -> Problem:
    """Data, Jacobian and noise of the five gaps, in the order of LABELS."""
    fit = scan_jacobian(INVERTED)
    gaps = observed_gaps()
    sigma = sigma_emc_draws(rng, N_DRAWS)
    sigma_exponents = np.stack([sigma["kappa"], sigma["density"]], axis=1)

    jac = np.zeros((5, len(KNOBS)))
    cov_j = np.zeros((5, len(KNOBS), 5, len(KNOBS)))
    n_scan = len(SCANNED)
    jac[:2, :n_scan] = fit["J"]
    jac[:2, SIGMA] = sigma_exponents.mean(axis=0)
    cov_j[:2, :n_scan, :2, :n_scan] = np.einsum("ij,kl->ikjl", fit["noise"], fit["unit"])
    cov_j[:2, SIGMA, :2, SIGMA] = np.cov(sigma_exponents.T)

    # Neat EMC: the local log-linear model near its solution, extrapolated back to theta = 0.
    m, (target, target_sd) = neat_map(), neat_targets()
    ln_s, ln_y = np.log(m["s"]), np.log(m["y"])
    base, value, neat_j = _affine(ln_s, ln_y)
    jac[2:4, [EPS, SIGMA]] = neat_j
    neat_d = np.log(target) - (value - neat_j @ base)
    solution = np.log(solve_neat_log())
    noisy = ln_y + m["se"] / m["y"] * rng.standard_normal((N_DRAWS, *ln_y.shape))
    _, value_n, jac_n = _affine(ln_s, noisy)
    map_cov = np.cov((value_n + (jac_n @ (solution - base))).T)
    linear = np.exp(value + neat_j @ (np.array([solution[0], 0.0]) - base))
    curvature = np.log(_quadratic_in_eps(math.exp(solution[0])) / linear)

    pair = pairs["headline"]["ln_epsEMC_pairs"]
    jac[4, EPS] = 1.0
    cov = np.zeros((5, 5))
    cov[0, 0], cov[1, 1] = gaps["kappa_sd"] ** 2, gaps["density_sd"] ** 2
    cov[2:4, 2:4] = np.diag((target_sd / target) ** 2 + curvature**2) + map_cov
    cov[4, 4] = pair["sd"] ** 2
    d = np.array([gaps["kappa"], gaps["density"], *neat_d, pair["value"]])

    scan_cov = np.kron(fit["noise"], fit["unit"])

    def draw_j(gen: np.random.Generator, n: int) -> np.ndarray:
        out = np.broadcast_to(jac, (n, *jac.shape)).copy()
        out[:, :2, :n_scan] += gen.multivariate_normal(np.zeros(2 * n_scan), scan_cov, n).reshape(
            n, 2, n_scan
        )
        out[:, :2, SIGMA] = sigma_exponents[gen.integers(0, N_DRAWS, n)]
        return out

    return Problem(list(LABELS), d, jac, cov, cov_j, draw_j)


ROW_SOURCES = {
    "kappa_electrolyte": (KAPPA_ID, FINITE_SIZE, SCAN, T3, DENSITY_C),
    "density_electrolyte": (DENSITY_ID, FINITE_SIZE, SCAN, DENSITY_C),
    "rho_EMC": (EMC_DENSITY_ID, STEP1A, SOLVE),
    "dh_vap_EMC": (*EMC_DHVAP_IDS, STEP1A, SOLVE),
    "EMC_pairs": (EMC_PAIRS,),
}
LABELS = tuple(ROW_SOURCES)
DATA_SETS = {
    "electrolyte_only": [0, 1],
    "neat_EMC_only": [2, 3],
    "both": [0, 1, 2, 3],
    "both_and_pairs": [0, 1, 2, 3, 4],
}
MAIN_SET = "both"
LEVEL_3_PARTS = (
    "electrolyte_density",
    "neat_liquid_predicts_kappa",
    "pair_energies",
    "inversion",
    "next_steps",
)


def _words(vector: np.ndarray) -> str:
    """A combination of ln(knob) in words; parts below 15 % of the largest are left out."""
    vector = vector * np.sign(vector[np.abs(vector).argmax()])
    keep = [i for i in np.abs(vector).argsort()[::-1] if abs(vector[i]) >= 0.15 * abs(vector).max()]
    return " ".join(f"{vector[i]:+.2f} ln {KNOBS[i]}" for i in keep)


def r5_verdict(mean: float, sd: float, width: float) -> str:
    """Reading rule R5 of docs/design.md section 5 at one prior width."""
    if sd**2 >= R5_VARIANCE_SHARE * width**2:
        return "not determined"
    return "implicated" if abs(mean) > N_SD * sd else "determined, no change resolved"


def r6_verdict(chi2: float, dof: int) -> str:
    """Reading rule R6 of docs/design.md sections 5 and 7."""
    if dof == 0:
        return "nothing is tested"
    if chi2_sf(chi2, dof) < R6_P:
        return "no force field in this family fits all data"
    return "a point of this family fits all data"


def _pair_test(problem: Problem, pairs: dict[str, Any]) -> dict[str, Any]:
    """R6 for the joint set with the pairs, with the band and at each of its edges."""
    rows = {"with the band": pairs["headline"], **pairs.get("edges", {})}
    i = problem.labels.index("EMC_pairs")
    out = {}
    for name, row in rows.items():
        value = row["ln_epsEMC_pairs"]
        d, cov = problem.d.copy(), problem.cov.copy()
        d[i], cov[i, i] = value["value"], value["sd"] ** 2
        case = Problem(problem.labels, d, problem.jac, cov, problem.cov_j, problem.draw_j)
        free = case.free_fit(case.invert(MAIN_WIDTH)["weight"])
        chi2 = float(free["chi2"])
        out[name] = {
            "chi2": chi2,
            "dof": free["dof"],
            "p": chi2_sf(chi2, free["dof"]),
            "outcome": r6_verdict(chi2, free["dof"]),
        }
    return out


def _inversion(problem: Problem, width: float) -> dict[str, Any]:
    fit = problem.invert(width)
    mean, cov = fit["mean"], fit["cov"]
    sd = np.sqrt(np.diag(cov))
    chol = np.linalg.cholesky(fit["weight"]).T
    whitened = chol @ problem.jac
    _, singular, directions = np.linalg.svd(whitened * width, full_matrices=True)
    strength = np.zeros(len(KNOBS))
    strength[: len(singular)] = singular
    resolved = strength**2 / (1 + strength**2)
    n = len(problem.d)
    free = problem.free_fit(fit["weight"])
    dof, free_chi2 = free["dof"], float(free["chi2"])
    chi2 = float(fit["chi2"])
    return {
        "ln_change": {
            k: _val(mean[i], sd[i], "ln(scale factor)", *_sources(problem.labels))
            for i, k in enumerate(KNOBS)
        },
        "required_factor": _by_knob(np.exp(mean)),
        "covariance": cov.tolist(),
        "resolution": (np.eye(len(KNOBS)) - cov / width**2).tolist(),
        "singular_values": strength.tolist(),
        "combinations": [
            {"resolved_share": float(r), "combination": _words(v)}
            for r, v in zip(resolved, directions, strict=True)
        ],
        "unresolved": [
            _words(v)
            for r, v in zip(resolved, directions, strict=True)
            if r <= 1 - R5_VARIANCE_SHARE
        ],
        "chi2": {
            "value": free_chi2 if dof else 0.0,
            "dof": dof,
            "p": chi2_sf(free_chi2, dof) if dof else None,
            "outcome": r6_verdict(free_chi2, dof),
            "required_factor": _by_knob(np.exp(np.clip(free["theta"], -50, 50))),
            "meaning": "without the prior: a change of any size; degrees of freedom are the data "
            "minus the knobs they determine",
        },
        "chi2_with_prior": {
            "value": chi2,
            "dof": n,
            "p": chi2_sf(chi2, n),
            "meaning": "secondary: data misfit plus prior term, which hides a misfit",
        },
        "misfit_in_sd": dict(
            zip(
                problem.labels,
                (
                    (problem.d - problem.jac @ mean) / np.sqrt(np.diag(problem.total_cov(mean)))
                ).tolist(),
                strict=True,
            )
        ),
        "verdicts": {k: r5_verdict(mean[i], sd[i], width) for i, k in enumerate(KNOBS)},
    }


def _single_knob(parts: Problem) -> dict[str, Any]:
    """The kappa gap explained by one scanned knob, and the density change that comes with it."""
    out = {}
    for k in range(len(SCANNED)):
        slope, slope_sd = parts.jac[0, k], math.sqrt(parts.cov_j[0, k, 0, k])
        if abs(slope) < N_SD * slope_sd:
            out[SCANNED[k]] = {"note": "its effect on kappa is not resolved: no statement"}
            continue
        change = parts.d[0] / slope
        scanned = [r["x"] for r in load(SCAN)["runs"].values() if r["knob"] == SCANNED[k]]
        sd = math.sqrt(parts.cov[0, 0] + (change * slope_sd) ** 2) / abs(slope)
        rho, rho_sd = parts.jac[1, k] * change, abs(parts.jac[1, k]) * sd
        out[SCANNED[k]] = {
            "ln_change": _val(change, sd, "ln(scale factor)", SCAN, KAPPA_ID, FINITE_SIZE),
            "required_factor": math.exp(change),
            "ln_density_change": _val(rho, rho_sd, "ln(rho/rho_M1)", SCAN),
            "outside_scanned_range": not min(scanned) <= math.exp(change) <= max(scanned),
            "density_misfit_in_sd": (rho - parts.d[1])
            / math.hypot(rho_sd, math.sqrt(parts.cov[1, 1])),
        }
    return out


def _r5(by_width: dict[str, Any]) -> dict[str, str]:
    """One verdict per knob; one that changes with the prior width is prior-dependent."""
    seen = {k: {w["verdicts"][k] for w in by_width.values()} for k in KNOBS}
    return {k: v.pop() if len(v) == 1 else "prior-dependent" for k, v in seen.items()}


# --- 6. Twin experiments --------------------------------------------------------------------------


def twin_data(
    problem: Problem, width: float, rng: np.random.Generator, n: int, given_neat: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Known theta and synthetic data with a true Jacobian and noise drawn from their errors.

    theta comes from the prior. With ``given_neat`` it comes from the posterior of the measured
    neat-EMC data, which are then kept, and only the electrolyte is synthetic: that is where the
    real result lies, while the prior mostly draws a sigmaEMC so large that kappa says nothing.
    """
    size = len(KNOBS)
    if given_neat:
        neat = [i for i, label in enumerate(problem.labels) if label.endswith("_EMC")]
        fit = problem.subset(neat).invert(width)
        theta = rng.multivariate_normal(fit["mean"], fit["cov"], n)
    else:
        theta = width * rng.standard_normal((n, size))
    noise = rng.multivariate_normal(np.zeros(len(problem.d)), problem.cov, n)
    d = np.einsum("nik,nk->ni", problem.draw_j(rng, n), theta) + noise
    if given_neat:
        d[:, neat] = problem.d[neat]
    return theta, d


def twin_scores(problem: Problem, width: float, theta: np.ndarray, d: np.ndarray) -> dict[str, Any]:
    """How often the 68 % intervals hold the truth, and how often chi2 rejects."""
    fit = problem.invert(width, d)
    sd = np.sqrt(np.diagonal(fit["cov"], axis1=-2, axis2=-1))
    error = fit["mean"] - theta
    p = np.array([chi2_sf(c, len(problem.d)) for c in fit["chi2"]])
    free = problem.free_fit(fit["weight"], d)
    dof = free["dof"]
    return {
        "cases": len(theta),
        "inside_68": _by_knob((np.abs(error) < sd).mean(axis=0)),
        "mean_error": _by_knob(error.mean(axis=0)),
        "rejected_by_R6": float(np.mean([chi2_sf(c, dof) < R6_P for c in free["chi2"]]))
        if dof
        else None,
        "rejected_with_prior_term": float((p < R6_P).mean()),
    }


def _twins(problems: dict[str, Problem], rng: np.random.Generator) -> dict[str, Any]:
    main = problems[MAIN_SET]
    cases = {
        name: {f"{w:g}": twin_scores(p, w, *twin_data(p, w, rng, N_TWINS)) for w in PRIOR_WIDTHS}
        for name, p in problems.items()
    }
    cases[f"{MAIN_SET}, at the measured neat EMC"] = {
        f"{w:g}": twin_scores(main, w, *twin_data(main, w, rng, N_TWINS, given_neat=True))
        for w in PRIOR_WIDTHS
    }
    inside = [v for c in cases.values() for w in c.values() for v in w["inside_68"].values()]
    outside = {}
    for row, size in (
        ("kappa_electrolyte", float(main.d[0])),
        (
            "density_electrolyte",
            max(abs(p["ln_error"]["value"]) for p in density_errors()),
        ),
    ):
        theta, d = twin_data(main, MAIN_WIDTH, rng, N_TWINS, given_neat=True)
        d[:, main.labels.index(row)] += size
        outside[row] = {"extra_ln_gap": size, **twin_scores(main, MAIN_WIDTH, theta, d)}
    return {
        "coverage": cases,
        "lowest": min(inside),
        "highest": max(inside),
        "passed": all(R7_RANGE[0] <= v <= R7_RANGE[1] for v in inside),
        "outside_the_family": outside,
        "outside_note": "an extra gap that no knob causes, at the measured neat EMC: in kappa as "
        "large as the whole observed gap, in the density as large as M1's largest error over "
        "concentration",
        "limit": "the twins are log-linear like the inversion; they do not test that assumption",
    }


# --- 7. What would help most ----------------------------------------------------------------------


def _next_steps(parts: Problem, curvature: float) -> dict[str, Any]:
    """Posterior covariance after one more measurement or simulation, at the present estimate."""
    rows = DATA_SETS[MAIN_SET]
    width = MAIN_WIDTH
    theta = parts.subset(rows).invert(width)["mean"]
    noise = noise_covariance()[0]
    scan = scan_jacobian()
    kappa_row = LABELS.index("kappa_electrolyte")

    def covariance(jac=None, cov=None, cov_j=None, extra=()) -> np.ndarray:
        jac = parts.jac if jac is None else jac
        cov = parts.cov if cov is None else cov
        cov_j = parts.cov_j if cov_j is None else cov_j
        total = cov + np.einsum("k,l,ikjl->ij", theta, theta, cov_j)
        j = jac[rows]
        precision = j.T @ np.linalg.inv(total[np.ix_(rows, rows)]) @ j + np.eye(4) / width**2
        for row, sd in extra:
            precision = precision + np.outer(row, row) / sd**2
        return np.linalg.inv(precision)

    def scan_row(name: str) -> tuple[np.ndarray, float]:
        """Exponents of a scanned observable and the variance their errors cause at theta."""
        i = OBSERVABLES.index(name)
        t = theta[: len(SCANNED)]
        return np.array([*scan["J"][i], 0.0]), noise[i, i] * float(t @ scan["unit"] @ t)

    options = {}
    probe = parts.cov_j.copy()
    probe[:2, SIGMA, :2, SIGMA] = (
        scan_jacobian(INVERTED)["noise"] * scan["unit"][SCANNED.index("sigmaLi")][1]
    )
    options["sigmaEMC probes in the electrolyte (four runs, as for sigmaLi)"] = (
        covariance(cov_j=probe),
        "simulation; replaces the bound on its effect",
    )
    repeat = parts.cov_j.copy()
    repeat[:2, : len(SCANNED), :2, : len(SCANNED)] /= 4
    options["the 1 M scan with four times the data"] = (
        covariance(cov_j=repeat),
        "simulation; halves the errors of the exponents",
    )
    straight = parts.cov.copy()
    straight[kappa_row, kappa_row] -= curvature
    options["epsEMC probes in the electrolyte at the neat-EMC value"] = (
        covariance(cov=straight),
        "simulation; replaces the allowance for curvature outside the scan",
    )
    longer = parts.cov.copy()
    longer[kappa_row, kappa_row] -= 0.75 * observed_gaps()["kappa_model_ln_sd"] ** 2
    options["collective kappa of M1 with four times the data"] = (
        covariance(cov=longer),
        "simulation; halves the error of the model's kappa",
    )

    dmc = _target("enthalpy of vaporization", "DMC (neat)", 25.0)
    calorimetric = _number(dmc["uncertainty"], r"\+-([\d.]+) kJ/mol") / dmc["value"]
    sharper = parts.cov.copy()
    dh = LABELS.index("dh_vap_EMC")
    target, target_sd = neat_targets()
    sharper[dh, dh] += calorimetric**2 - (target_sd[1] / target[1]) ** 2
    options["dH_vap of EMC measured as precisely as DMC's"] = (
        covariance(cov=sharper),
        f"measurement; precision of {dmc['ledger_id']}",
    )
    options["DMC knob: dH_vap(epsilon) of neat DMC"] = (
        covariance(extra=[(parts.jac[dh], calorimetric)]),
        "simulation; counts only if DMC and EMC share one error in their common LJ types, with "
        "EMC's exponents",
    )

    eta = load(VISCOSITY)["emc"]
    d_emc, d_emc_var = scan_row("D_EMC")
    eta_row = np.array([0.0, 0.0, -d_emc[EPS], -parts.jac[kappa_row, SIGMA]])
    eta_var = (
        (eta["eta_sd_mPa_s"] / eta["eta_mPa_s"]) ** 2
        + d_emc_var
        + theta[SIGMA] ** 2 * parts.cov_j[kappa_row, SIGMA, kappa_row, SIGMA]
    )
    options["viscosity of neat EMC against epsEMC"] = (
        covariance(extra=[(eta_row, math.sqrt(eta_var))]),
        "simulation; exponent guessed as minus that of D_EMC in the electrolyte (Stokes-Einstein)",
    )

    shell, shell_var = scan_row("n_EC_028")
    drs = ledger(DRS_ID)["value"]
    drs_sd = math.hypot(drs["1M_err"] / drs["1M"], drs["neat_err"] / drs["neat"])
    n_base = len(load(SCAN)["t2_m1"]) * 2
    shell_noise = noise[OBSERVABLES.index("n_EC_028")][OBSERVABLES.index("n_EC_028")] / n_base
    options["EC number in the first Li+ shell, measured"] = (
        covariance(extra=[(shell, math.sqrt(drs_sd**2 + shell_noise + shell_var))]),
        f"measurement; assumes the precision of {DRS_ID} and that the measured number "
        "is the simulated one",
    )

    before = covariance()
    sd = np.sqrt(np.diag(before))
    ranked = sorted(
        (
            {
                "what": name,
                "basis": basis,
                "information_gain_nat": 0.5
                * float(np.linalg.slogdet(before)[1] - np.linalg.slogdet(after)[1]),
                "sd_after": _by_knob(np.sqrt(np.diag(after))),
                "sd_ratio": _by_knob(np.sqrt(np.diag(after)) / sd),
            }
            for name, (after, basis) in options.items()
        ),
        key=lambda o: -o["information_gain_nat"],
    )
    return {
        "label": "estimate from the linear model at the present posterior mean, not a prediction",
        "data_set": MAIN_SET,
        "prior_width": width,
        "sd_before": _by_knob(sd),
        "ranked": ranked,
        "best_per_knob": {k: min(ranked, key=lambda o: o["sd_ratio"][k])["what"] for k in KNOBS},
    }


# --- Result ---------------------------------------------------------------------------------------


def _zeta(problem: Problem) -> dict[str, Any]:
    """The change of the ion charge scale and its R5 outcome in one treatment of the errors."""
    k = KNOBS.index("zeta")
    by_width = {}
    for width in PRIOR_WIDTHS:
        fit = problem.invert(width)
        mean, sd = fit["mean"][k], math.sqrt(fit["cov"][k, k])
        by_width[f"{width:g}"] = {
            "ln_change": _val(mean, sd, "ln(scale factor)", *_sources(problem.labels)),
            "verdict": r5_verdict(mean, sd, width),
        }
    seen = {v["verdict"] for v in by_width.values()}
    return {
        "by_prior_width": by_width,
        "outcome": seen.pop() if len(seen) == 1 else "prior-dependent",
    }


def _readings(result: dict[str, Any]) -> dict[str, Any]:
    r3, r4 = result["neat_liquid_predicts_kappa"], result["pair_energies"]
    inversion, twins = result["inversion"], result["twins"]
    if not twins["passed"]:
        failed = "no level-3 result is reported: the twin experiments failed (R7)"
        return {
            **{rule: {"outcome": failed} for rule in ("R3", "R4", "R5", "R6")},
            "R7": {"outcome": "failed", "lowest": twins["lowest"], "highest": twins["highest"]},
        }
    head, main = r3["cases"][r3["headline"]], f"{MAIN_WIDTH:g}"
    undecided = ", undecided within the band"
    edges = {b: e["verdict"] for b, e in r4.get("edges", {}).items()}
    tests = inversion["pair_test"]
    pair_outcomes = {t["outcome"] for t in tests.values()}
    zeta = inversion["posteriors"][MAIN_SET][main]["ln_change"]["zeta"]
    return {
        "R3": {
            "outcome": head["verdict"],
            "power": r3["power"],
            "P": head["P"],
            "N": r3["observed_gap_N"],
            "P_over_N_range": r3["P_over_N_range"],
            "by_case": {k: c["verdict"] for k, c in r3["cases"].items()},
        },
        "R4": {
            "outcome": r4["headline"]["verdict"]
            + (undecided if len({*edges.values()}) > 1 else ""),
            "epsEMC_pairs": r4["headline"]["epsEMC_pairs"],
            "epsEMC_pairs_uncorrected": r4["without_sapt_correction"]["epsEMC_pairs"],
            "apart_in_sd": r4["headline"]["apart_in_sd"],
            "band_applied": r4["band"] is not None,
            "band_centre": None if r4["band"] is None else r4["band"]["value"],
            "at_band_edges": edges,
            "flips_at_underbinding": r4["verdict_flips_at_underbinding"],
            "explanations": r4["explanations"],
        },
        "R5": {
            "outcome": inversion["r5"][MAIN_SET],
            "data_set": MAIN_SET,
            "all_data_sets": inversion["r5"],
            "zeta": {
                "ln_change": zeta,
                "ionicity_leverage": inversion["ionicity_leverage"],
                "other_error_treatments": {
                    name: {"ln_change": v["by_prior_width"][main]["ln_change"], "R5": v["outcome"]}
                    for name, v in inversion["zeta_variants"].items()
                },
                "note": "no change of zeta is resolved; that is not evidence that the ions are "
                "right, because an ion error in kappa would be absorbed here",
            },
        },
        "R6": {
            "outcome": inversion["posteriors"][MAIN_SET][main]["chi2"]["outcome"],
            "data_set": MAIN_SET,
            "with_pairs": {
                "outcome": tests["with the band"]["outcome"]
                + (undecided if len(pair_outcomes) > 1 else ""),
                "tests": tests,
                "note": "its one degree of freedom compares epsEMC from neat EMC with epsEMC from "
                "the pairs: this is R4 again, not new evidence",
            },
            "p_with_prior_term": {
                name: {w: v["chi2_with_prior"]["p"] for w, v in by_width.items()}
                for name, by_width in inversion["posteriors"].items()
            },
        },
        "R7": {
            "outcome": "passed",
            "lowest": twins["lowest"],
            "highest": twins["highest"],
            "cases": N_TWINS,
        },
    }


def run() -> dict[str, Any]:
    """Level 3, all parts; every random number comes from one seeded generator."""
    rng = np.random.default_rng(SEED)
    pairs = _pairs_result(rng)
    r3 = _prediction(rng)
    # The kappa gap carries what the scan cannot say about curvature outside its range, and the 1 M
    # density what M1's error over concentration says one density cannot tell.
    curvature = r3["extrapolation"]["variance_added_by_curvature"]
    face_value = full_problem(rng, pairs)
    parts = face_value.with_noise(curvature, density_model_error() ** 2)
    problems = {name: parts.subset(rows) for name, rows in DATA_SETS.items()}
    posteriors = {
        name: {f"{w:g}": _inversion(p, w) for w in PRIOR_WIDTHS} for name, p in problems.items()
    }
    neat = _neat_result(rng)
    real_gaps = parts.d.tolist()
    real_gaps[2:4] = [neat["gap_ln"][k] for k in ("rho", "dh_vap")]
    result = {
        "naming": "Changes are 'required if this family had to explain the gap'. None is a "
        "force-field parameter or a proposed value.",
        "assumptions": ASSUMPTIONS,
        "uses_experiment": [
            KAPPA_ID,
            DENSITY_ID,
            EMC_DENSITY_ID,
            *EMC_DHVAP_IDS,
            DMC_DHVAP_ID,
            EC_DHVAP_ID,
            ETA_FIT_ID,
        ],
        "uses_only_the_precision_of": [DRS_ID],
        "seed": SEED,
        "jacobian": _jacobian_result(),
        "neat_emc": neat,
        "electrolyte_density": _density_result(face_value),
        "neat_liquid_predicts_kappa": r3,
        "pair_energies": pairs,
        "inversion": {
            "assumptions": ASSUMPTIONS,
            "knobs": list(KNOBS),
            "data": {
                name: {
                    "ln_gap": real_gaps[i],
                    "ln_gap_linearised": float(parts.d[i]),
                    "sd": math.sqrt(parts.cov[i, i]),
                    "exponents": _by_knob(parts.jac[i]),
                }
                for i, name in enumerate(LABELS)
            },
            "data_note": "ln_gap is ln(measured/M1). For neat EMC the inversion uses the local "
            "linear model near the solution, extrapolated back to M1: ln_gap_linearised",
            "noise_allowances": {
                "kappa_curvature_sd": math.sqrt(curvature),
                "density_model_error_sd": density_model_error(),
            },
            "single_knob": _single_knob(face_value),
            "ionicity_leverage": {
                "d_ln_zeta_per_d_ln_ionicity": float(1 / -parts.jac[0, 0]),
                "note": "if the knobs also changed kappa/kappa_NE by a factor f, ln zeta would "
                "move by this number times ln f",
            },
            "posteriors": posteriors,
            "r5": {name: _r5(by_width) for name, by_width in posteriors.items()},
            "r5_note": "for electrolyte data alone, the verdict on sigmaEMC rests on its assumed "
            "effect on the density",
            "pair_test": _pair_test(problems["both_and_pairs"], pairs),
            "zeta_variants": {
                "curvature allowed, 1 M density at face value": _zeta(
                    face_value.with_noise(kappa=curvature).subset(DATA_SETS[MAIN_SET])
                ),
                "no allowance at all": _zeta(face_value.subset(DATA_SETS[MAIN_SET])),
            },
        },
        "twins": _twins(problems, rng),
        "next_steps": _next_steps(parts, curvature),
    }
    result["readings"] = _readings(result)
    if not result["twins"]["passed"]:  # rule R7: then no level-3 result is reported
        for part in LEVEL_3_PARTS:
            del result[part]
    return result
