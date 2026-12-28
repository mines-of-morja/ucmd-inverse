"""Phase I2, stage A: which single parameters could cause M1's over-cohesive EMC.

Rules R8 and R9 of docs/design-i2.md. The slopes of ln ρ and ln ΔH_vap of neat EMC with respect to
14 parameters come from the UnitcellMD study in ``SLOPES`` (fluctuations in SC-7's runs). Until its
result is in the snapshot, nothing is evaluable and the output names the file.

This is a diagnosis: no number here is a force-field parameter (docs/design.md section 1).
"""

import math
from typing import Any

import numpy as np

from ucmd_inverse.sensitivity import neat_targets
from ucmd_inverse.snapshot import available, load

SLOPES = "studies/2026-12-27_i2a-emc-gradient/result/gradient.json"  # optional: may not exist yet
MAP = "studies/2026-12-07_sc7-step1a/result/step1a.json"
SOLVE = "studies/2026-12-07_sc7-step1a/result/solve.json"
DENSITY = "oh2018_table1_emc_density_nd"

TAGS = ("e100", "e085", "e070")
QUANTITIES = ("dln_rho", "dln_dh_vap")
CLASSES = ("carbonyl_C", "carbonyl_O", "ester_O", "alkyl_C", "H")
CHARGES = ("charge_scale", "q_carbonyl_C_from_O", "q_carbonyl_C_from_ester_O", "q_alkyl_H_from_C")
KNOBS = (*(f"eps_{c}" for c in CLASSES), *(f"sigma_{c}" for c in CLASSES), *CHARGES)
TOP_KEYS = {
    *("study", "model", "system", "T_K", "molecules", "units", "estimator", "energy_check_sd"),
    *("points", "provenance"),
}
ESTIMATOR = {
    "skip_ps": 500.0,
    "frames": {"liquid": 150, "gas": 950},
    "liquid_blocks": 10,
    "gas_blocks_per_seed": 5,
}

NOISY = 0.25  # design-i2.md section 5, R8
LIMIT_R8 = 3.36  # 5 % for six comparisons (Bonferroni), Student's t with 9 degrees of freedom
LIMIT_R9 = 2.91  # 5 % for 14 knobs, normal errors


# --- SC-7's explicit map -----------------------------------------------------------------------


def map_slopes() -> dict[str, dict[str, dict[str, float]]]:
    """Slopes against ln ε of the parabola through SC-7's three points, and their first-order SD."""
    points = [load(MAP)["points"][t] for t in TAGS]
    x = np.log([p["s_eps"] for p in points])
    inverse = np.linalg.inv(np.vander(x, 3))
    out: dict[str, dict[str, dict[str, float]]] = {t: {} for t in TAGS}
    for name, key, error in (
        ("dln_rho", "rho_g_cm3", "rho_se_g_cm3"),
        ("dln_dh_vap", "dh_vap_kjmol", "dh_vap_se_kjmol"),
    ):
        y = np.array([p[key] for p in points])
        relative = np.array([p[error] for p in points]) / y
        for tag, at in zip(TAGS, x, strict=True):
            weights = np.array([2 * at, 1.0, 0.0]) @ inverse  # the slope is linear in the points
            out[tag][name] = {
                "value": float(weights @ np.log(y)),
                "sd": float(np.hypot.reduce(weights * relative)),
            }
    return out


def needed_change() -> dict[str, dict[str, float]]:
    """Δln ρ and Δln ΔH_vap that neat EMC needs, from SC-7's corner to the targets."""
    corner, (target, sd) = load(MAP)["points"]["e100"], neat_targets()
    now = np.array([corner["rho_g_cm3"], corner["dh_vap_kjmol"]])
    noise = np.array([corner["rho_se_g_cm3"], corner["dh_vap_se_kjmol"]]) / now
    change, error = np.log(target / now), np.hypot(sd / target, noise)
    return {q: {"value": float(change[k]), "sd": float(error[k])} for k, q in enumerate(QUANTITIES)}


# --- the study's file --------------------------------------------------------------------------


def check(data: dict[str, Any]) -> None:
    """Refuse the file of ``SLOPES`` unless it is what the rules expect; the error names why."""

    def require(name: str, ok: Any, detail: str) -> None:
        if not ok:  # a comparison with NaN is False, so it is refused too
            raise ValueError(f"{SLOPES} refused, check '{name}': {detail}")

    require("names", data.get("study") == SLOPES.split("/")[1], f"study {data.get('study')!r}")
    require("names", data.get("model") == "M1", f"model {data.get('model')!r}")
    require("names", set(data) == TOP_KEYS, f"keys {sorted(set(data) ^ TOP_KEYS)}")
    for key, want in ESTIMATOR.items():
        got = data["estimator"].get(key)
        require("estimator", got == want, f"{key} is {got!r}, not {want!r}")
    origin = data["provenance"]
    for key in ("script_sha256", "ucmd_analysis_version", "openmm_version"):
        require("provenance", origin.get(key), f"no {key}")
    same = set(origin.get("inputs_sha256") or {}) == set(data["energy_check_sd"])
    require("provenance", same, "no hashes of the inputs of every run")
    require("energy check", len(data["energy_check_sd"]) == 12, "not 3 liquid and 9 gas runs")
    for name, off in data["energy_check_sd"].items():  # one by one: max() would skip a NaN
        require("energy check", off <= 0.02, f"{name} is off by {off} SD")
    require("points", tuple(data["points"]) == TAGS, f"{list(data['points'])}")
    known = load(MAP)["points"]
    for tag, point in data["points"].items():
        for key in ("s_eps", "dh_vap_kjmol"):
            require("points", point[key] == known[tag][key], f"{key} of {tag} is not SC-7's")
        slopes = point["slopes"]
        names = {*KNOBS, "all_eps", "all_sigma"}
        require("knobs", set(slopes) == names, f"{sorted(set(slopes) ^ names)} of {tag}")
        for name, s in slopes.items():
            numbers = [s[q][k] for q in QUANTITIES for k in ("value", "se")] + [s["covariance"]]
            require("numbers", all(map(math.isfinite, numbers)), f"{tag} {name}: {numbers}")
            errors = [s[q]["se"] for q in QUANTITIES]
            require("numbers", min(errors) > 0, f"{tag} {name}: an error is not positive")
            bound = errors[0] * errors[1] * (1 + 1e-9)
            require("numbers", abs(s["covariance"]) <= bound, f"{tag} {name}: covariance too large")
        for total, kind in (("all_eps", "eps_"), ("all_sigma", "sigma_")):
            for q in QUANTITIES:
                parts = [slopes[f"{kind}{c}"][q]["value"] for c in CLASSES]
                off = abs(slopes[total][q]["value"] - sum(parts))
                require("sums", off <= 1e-6 * sum(map(abs, parts)), f"{total} of {tag}, {q}")


# --- the rules ---------------------------------------------------------------------------------


def rule_r8(points: dict[str, Any]) -> dict[str, Any]:
    """Does the fluctuation formula reproduce the explicit map, for ε of all atoms together?"""
    explicit, rows = map_slopes(), []
    for tag in TAGS:
        for q in QUANTITIES:
            got, want = points[tag]["slopes"]["all_eps"][q], explicit[tag][q]
            rows.append(
                {
                    "point": tag,
                    "quantity": q,
                    "fluctuations": got,
                    "map": want,
                    "relative_error": got["se"] / abs(got["value"]),
                    "difference_in_se": (got["value"] - want["value"])
                    / math.hypot(got["se"], want["sd"]),
                }
            )
    outcome = "agrees"
    if max(r["relative_error"] for r in rows) > NOISY:
        outcome = "too noisy"
    elif max(abs(r["difference_in_se"]) for r in rows) > LIMIT_R8:
        outcome = "disagrees"
    return {
        "rule": "slopes for all eps together against SC-7's map: an error above 25 % is 'too "
        "noisy'; otherwise a difference above 3.36 combined SE 'disagrees'",
        "outcome": outcome,
        "comparisons": rows,
    }


def misfit(slope: dict[str, Any], change: dict[str, dict[str, float]]) -> float:
    """(g_ρ Δ_H − g_H Δ_ρ) in its SE: zero if the knob moves both in the needed proportion."""
    (g_rho, s_rho), (g_h, s_h) = ((slope[q]["value"], slope[q]["se"]) for q in QUANTITIES)
    (d_rho, e_rho), (d_h, e_h) = ((change[q]["value"], change[q]["sd"]) for q in QUANTITIES)
    variance = (d_h * s_rho) ** 2 + (d_rho * s_h) ** 2 - 2 * d_h * d_rho * slope["covariance"]
    variance += (g_rho * e_h) ** 2 + (g_h * e_rho) ** 2
    return (g_rho * d_h - g_h * d_rho) / math.sqrt(variance)


def read_r9(slopes: list[dict[str, Any]], change: dict, proportions: list[float]) -> dict[str, Any]:
    """One knob, with its slopes at ε × 1.00 and × 0.85.

    ``proportions`` are g_ρ/g_H of all ε together at the same two points, from the map. They are
    known to be wrong, so a test that would pass them with this knob's errors shows nothing.
    """
    off = [misfit(s, change) for s in slopes]
    blind = []
    for s, ratio in zip(slopes, proportions, strict=True):
        g_h = s["dln_dh_vap"]["value"]
        stand_in = {**s, "dln_rho": {**s["dln_rho"], "value": ratio * g_h}}
        blind.append(misfit(stand_in, change))
    if min(map(abs, off)) > LIMIT_R9:
        outcome = "ruled out as the only cause"
    elif min(map(abs, blind)) > LIMIT_R9:
        outcome = "possible"
    else:
        outcome = "not resolved"
    return {
        "outcome": outcome,
        "misfit_in_se": dict(zip(TAGS[:2], off, strict=True)),
        "misfit_in_se_of_the_known_failure": dict(zip(TAGS[:2], blind, strict=True)),
    }


def rule_r9(points: dict[str, Any], method: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "rule": "a single cause must move ln rho and ln dH_vap in the needed proportion; off by "
        "more than 2.91 SE at eps x 1.00 and x 0.85: 'ruled out as the only cause'",
        "needed_change": needed_change(),
    }
    if method != "agrees":
        return out | {"outcome": "not evaluated", "reason": f"R8 reads '{method}'"}
    explicit = map_slopes()
    ratios = [
        explicit[t]["dln_rho"]["value"] / explicit[t]["dln_dh_vap"]["value"] for t in TAGS[:2]
    ]
    knobs = {
        name: read_r9([points[t]["slopes"][name] for t in TAGS[:2]], out["needed_change"], ratios)
        for name in (*KNOBS, "all_eps", "all_sigma")
    }
    groups = {o: [k for k in KNOBS if knobs[k]["outcome"] == o] for o in
              ("ruled out as the only cause", "possible", "not resolved")}  # fmt: skip
    return out | {
        "outcome": groups,
        "knobs": knobs,
        "note": "'possible' does not name a cause: a knob in the right proportion may need an "
        "implausible change, and several knobs together are not tested here",
    }


def run() -> dict[str, Any]:
    result: dict[str, Any] = {
        "uses_experiment": [DENSITY, SOLVE],
        "uses_model": [MAP],
        "map_slopes_all_eps": map_slopes(),
        "limits": {
            "R8": {"used": LIMIT_R8, "basis": "5 % for six, Student's t, 9 degrees of freedom"},
            "R9": {"used": LIMIT_R9, "basis": "5 % for 14, normal errors"},
            "note": "the errors come from 10 blocks, so chance exceeds R9's limit more often than "
            "5 %",
        },
    }
    if not available(SLOPES):
        missing = {"outcome": "not evaluable", "missing_input": SLOPES}
        return result | {
            "needed_change": needed_change(),
            "readings": {"R8": missing, "R9": missing},
        }
    data = load(SLOPES)
    check(data)
    r8 = rule_r8(data["points"])
    result["uses_model"].append(SLOPES)
    result["slopes"] = {t: data["points"][t]["slopes"] for t in TAGS}
    return result | {"readings": {"R8": r8, "R9": rule_r9(data["points"], r8["outcome"])}}
