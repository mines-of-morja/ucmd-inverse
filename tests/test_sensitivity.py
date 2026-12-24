"""Level 3: published results are reproduced, the method returns known answers, rules hold."""

import json
import math

import numpy as np
import pytest

from ucmd_inverse import sensitivity as sens
from ucmd_inverse.snapshot import data_dir, load


@pytest.fixture(scope="module")
def result() -> dict:
    return sens.run()


@pytest.fixture(scope="module")
def problem() -> sens.Problem:
    rng = np.random.default_rng(1)
    return sens.full_problem(rng, sens._pairs_result(rng))


# --- chi-squared survival function


@pytest.mark.parametrize(
    ("x", "dof", "p"),
    [
        (3.841458820694124, 1, 0.05),  # tabulated 95 % points
        (5.991464547107979, 2, 0.05),
        (11.070497693516351, 5, 0.05),
        (18.307038053275146, 10, 0.05),
        (6.634896601021213, 1, 0.01),
        (0.0, 3, 1.0),
    ],
)
def test_chi2_sf_known_points(x, dof, p) -> None:
    assert sens.chi2_sf(x, dof) == pytest.approx(p, rel=1e-10)


@pytest.mark.parametrize("x", [1e-3, 0.7, 2.0, 3.9, 4.1, 30.0, 200.0])
def test_chi2_sf_closed_forms(x) -> None:
    assert sens.chi2_sf(x, 1) == pytest.approx(math.erfc(math.sqrt(x / 2)), rel=1e-9)
    assert sens.chi2_sf(x, 2) == pytest.approx(math.exp(-x / 2), rel=1e-9)
    assert sens.chi2_sf(x, 4) == pytest.approx(math.exp(-x / 2) * (1 + x / 2), rel=1e-9)


def test_chi2_sf_refuses_bad_input() -> None:
    for x, dof in ((-1.0, 2), (math.nan, 2), (1.0, 0)):
        with pytest.raises(ValueError):
            sens.chi2_sf(x, dof)


# --- published results


@pytest.mark.parametrize(
    ("knob", "exponent", "se"),
    [("zeta", -3.6, 0.5), ("epsEMC", -4.0, 0.6), ("sigmaLi", -0.4, 0.7)],
)
def test_scan_study_exponents(knob, exponent, se) -> None:
    b, b_se = sens.published_trend(knob, "kappa_NE")
    assert (round(b, 1), round(b_se, 1)) == (exponent, se)  # the scan study's README
    stored = load(sens.SCAN)["trends"][knob]["kappa_NE"]
    assert b == pytest.approx(stored["exponent"], rel=1e-9)
    assert b_se == pytest.approx(stored["exponent_se"], rel=1e-9)


def test_joint_jacobian_agrees_with_the_single_knob_fits() -> None:
    fit = sens.scan_jacobian(("kappa_NE",))
    for k, knob in enumerate(sens.SCANNED):
        b, se = sens.published_trend(knob, "kappa_NE")
        assert abs(fit["J"][0, k] - b) < 0.2 * se


def test_sc7_solution_and_its_sd() -> None:
    published = load(sens.SOLVE)
    s = sens.solve_neat(sens.neat_map()["y"], sens.neat_targets()[0])
    assert s == pytest.approx(
        [published["s_eps_unrounded"], published["s_sigma_unrounded"]], abs=1e-12
    )
    assert [round(v, 3) for v in s] == [0.766, 0.972]
    assert s[1] < published["map"]["s_sigma"][0]  # outside the map
    sd = sens.neat_draws(np.random.default_rng(2), 20000, target_error=False).std(axis=0)
    assert sd == pytest.approx([published["s_eps_sd"], published["s_sigma_sd"]], rel=0.05)


def test_dh_vap_band_dominates_the_neat_solution() -> None:
    m, (target, sd) = sens.neat_map(), sens.neat_targets()
    up = sens.solve_neat(m["y"], target + np.array([0, sd[1]])) - sens.solve_neat(m["y"], target)
    drawn = sens.neat_draws(np.random.default_rng(3), 20000).std(axis=0)
    assert drawn == pytest.approx(np.abs(up), rel=0.05)


def test_interpolations_agree_within_the_target_band() -> None:
    s = sens.solve_neat(sens.neat_map()["y"], sens.neat_targets()[0])
    for other in (sens.solve_neat_log(), sens.solve_neat_quadratic()):
        assert np.abs(other - s).max() < 1e-3


# --- noise


def test_noise_covariance_is_singular_for_all_observables_but_not_for_the_two_used() -> None:
    cov, dof = sens.noise_covariance()
    assert dof == 4 and np.linalg.matrix_rank(sens._correlation(cov)) == dof
    small, _ = sens.noise_covariance(sens.INVERTED)
    assert np.linalg.cond(sens._correlation(small)) < 100
    stored = load(sens.SCAN)["noise_sd_ln"]
    assert math.sqrt(small[0, 0]) == pytest.approx(stored["kappa_NE"], rel=1e-9)


def test_kappa_ne_is_no_independent_evidence(result) -> None:
    assert result["jacobian"]["redundancy"]["sd_ln_kappa_NE_given_D_and_density"] < 1e-3


# --- pair energies


def test_pair_scale_recovers_a_known_factor() -> None:
    pairs = [
        {"m1": {"coulomb": c, "lj": lj}, "qm": {"total": c + 0.8 * lj}}
        for c, lj in ((-3.0, -7.0), (1.0, -4.0), (-5.0, -9.0))
    ]
    sums = sens.pair_sums(pairs)
    assert sens.pair_scale(sums) == pytest.approx(0.8, abs=1e-12)
    drawn = sens.pair_scale(sens.pair_sums(pairs, np.random.default_rng(4)))
    assert drawn == pytest.approx(0.8, abs=1e-12)
    # A level that underbinds by 10 % hides a deeper true energy.
    low = [{**p, "qm": {"total": 0.9 * p["qm"]["total"]}} for p in pairs]
    assert sens.pair_scale(sens.pair_sums(low), 0.1) == pytest.approx(0.8, abs=1e-12)


def test_pair_band_is_read_from_the_data_or_reported_as_missing(tmp_path, monkeypatch) -> None:
    (tmp_path / "snapshot").symlink_to(data_dir() / "snapshot")
    book = tmp_path / "transcribed.json"
    monkeypatch.setenv("UCMD_INVERSE_DATA", str(tmp_path))

    book.write_text('{"entries": {}}', encoding="utf-8")
    without = sens._pairs_result(np.random.default_rng(5))
    assert without["band"] is None and sens.SAPT_BIAS_KEY in without["band_note"]
    assert without["headline"] == without["without_sapt_correction"]

    entry = {"value": {"low": 0.02, "high": 0.06}}
    book.write_text(json.dumps({"entries": {sens.SAPT_BIAS_KEY: entry}}), encoding="utf-8")
    band = sens._pairs_result(np.random.default_rng(5))
    raw, head = (band[k]["ln_epsEMC_pairs"] for k in ("without_sapt_correction", "headline"))
    assert head["value"] > raw["value"]  # deeper true pair energies need less change
    assert set(band["edges"]) == {"0.02", "0.06"}


# --- inversion


def test_inversion_returns_a_known_theta_without_noise(problem) -> None:
    rows = sens.DATA_SETS["both"]
    exact = sens.Problem(
        [problem.labels[i] for i in rows],
        problem.d[rows],
        problem.jac[rows],
        1e-14 * np.eye(len(rows)),
        np.zeros((4, 4, 4, 4)),
        None,
    )
    theta = np.array([0.1, -0.05, -0.2, 0.03])
    fit = exact.invert(0.3, exact.jac @ theta)
    assert fit["mean"] == pytest.approx(theta, abs=1e-6)


def test_inversion_matches_the_textbook_formula_and_batches(problem) -> None:
    fixed = sens.Problem(
        problem.labels, problem.d, problem.jac, problem.cov, 0 * problem.cov_j, problem.draw_j
    )
    fit = fixed.invert(0.3)
    gram = 0.3**2 * problem.jac @ problem.jac.T + problem.cov
    mean = 0.3**2 * problem.jac.T @ np.linalg.solve(gram, problem.d)
    assert fit["mean"] == pytest.approx(mean, abs=1e-6)
    # Data misfit plus prior term equals the misfit of the prior prediction.
    assert fit["chi2"] == pytest.approx(problem.d @ np.linalg.solve(gram, problem.d), rel=1e-6)
    batch = problem.invert(0.3, np.stack([problem.d, 0.5 * problem.d]))
    assert batch["mean"][0] == pytest.approx(problem.invert(0.3)["mean"], abs=1e-6)


def test_neat_data_give_the_sc7_solution_and_say_nothing_about_the_ions(problem) -> None:
    fit = problem.subset(sens.DATA_SETS["neat_EMC_only"]).invert(10.0)
    assert np.exp(fit["mean"][2:]) == pytest.approx(sens.solve_neat_log(), abs=1e-3)
    assert np.abs(fit["mean"][:2]).max() < 1e-9
    assert np.sqrt(np.diag(fit["cov"]))[:2] == pytest.approx([10, 10])


def test_neat_data_reduce_the_zeta_epsilon_degeneracy(result) -> None:
    def ratio(width: str) -> float:
        both, alone = (
            result["inversion"]["posteriors"][name][width]["ln_change"]["zeta"]["sd"]
            for name in ("both", "electrolyte_only")
        )
        return both / alone

    # Broken by more than a factor of two only against a wide prior. At the main width the
    # reduction is smaller, since the errors include curvature and the density's own model error.
    assert ratio("0.6") < 0.5
    assert 0.5 < ratio("0.3") < 0.7


# --- reading rules, at their fixed thresholds


def test_r3_rule() -> None:
    assert sens.r3_verdict(1.0, 0.4, 1.0, 0.31) == "not decisive"
    assert sens.r3_verdict(1.0, 0.1, 0.8, 0.1) == "one error, the EMC cohesion, is enough"
    assert "missing" in sens.r3_verdict(0.4, 0.1, 0.8, 0.1)
    assert "overshoots" in sens.r3_verdict(1.2, 0.1, 0.8, 0.1)


def test_r4_rule() -> None:
    assert "functional form" in sens.r4_verdict(0.0, 0.1, -0.3, 0.1)
    assert sens.r4_verdict(0.0, 0.1, -0.28, 0.1) == "compatible with a wrong value"


def test_r5_rule() -> None:
    assert sens.r5_verdict(-0.9, 0.16, 0.3) == "not determined"
    assert sens.r5_verdict(-0.3, 0.14, 0.3) == "implicated"
    assert sens.r5_verdict(-0.2, 0.14, 0.3) == "determined, no change resolved"
    same = {"verdicts": dict.fromkeys(sens.KNOBS, "implicated")}
    other = {"verdicts": {**same["verdicts"], "zeta": "not determined"}}
    verdicts = sens._r5({"0.15": same, "0.3": other})
    assert verdicts["zeta"] == "prior-dependent" and verdicts["epsEMC"] == "implicated"


def test_r7_twin_experiments(result) -> None:
    twins = result["twins"]
    assert twins["passed"]
    for by_width in twins["coverage"].values():
        assert set(by_width) == {f"{w:g}" for w in sens.PRIOR_WIDTHS}
        for case in by_width.values():
            assert case["cases"] >= 1000
            assert all(0.60 <= share <= 0.76 for share in case["inside_68"].values())
    # Rule R6 rejects a true model at its nominal rate, where it has a degree of freedom.
    for case in twins["coverage"]["both_and_pairs"].values():
        assert case["rejected_by_R6"] == pytest.approx(0.05, abs=0.02)
    assert twins["coverage"]["both"]["0.3"]["rejected_by_R6"] is None


def test_false_kappa_gap_biases_zeta_and_is_not_rejected(result) -> None:
    case = result["twins"]["outside_the_family"]["kappa_electrolyte"]
    assert case["mean_error"]["zeta"] < -0.1 and case["inside_68"]["zeta"] < 0.5
    assert case["rejected_by_R6"] is None
    assert abs(case["mean_error"]["epsEMC"]) < 0.02  # held by the neat liquid


def test_r6_rule(result) -> None:
    assert sens.r6_verdict(0.0, 0) == "nothing is tested"
    assert sens.r6_verdict(3.8, 1) == "a point of this family fits all data"
    assert sens.r6_verdict(3.9, 1) == "no force field in this family fits all data"
    r6 = result["readings"]["R6"]
    assert r6["outcome"] == "nothing is tested"
    assert {t["dof"] for t in r6["with_pairs"]["tests"].values()} == {1}


def test_failed_twins_withhold_every_level_3_result(monkeypatch) -> None:
    monkeypatch.setattr(sens, "R7_RANGE", (0.99, 1.0))
    out = sens.run()
    assert out["readings"]["R7"]["outcome"] == "failed"
    assert all("no level-3 result" in out["readings"][r]["outcome"] for r in ("R3", "R4", "R5"))
    assert not set(sens.LEVEL_3_PARTS) & set(out)


# --- the headline numbers by hand, from the raw files and without the module's helpers


def raw(name: str) -> dict:
    return json.loads((data_dir() / "snapshot" / name).read_text(encoding="utf-8"))


def ln_mean(values) -> float:
    return float(np.mean(np.log(list(values))))


LN_EPS, LN_SIGMA = math.log(0.765640778505608), math.log(0.9722127507455701)  # SC-7's solution


@pytest.fixture(scope="module")
def hand_sigma_density() -> dict[str, float]:
    """The electrolyte's density exponent of sigmaEMC and what goes into it."""
    rho = {k: p["rho_g_cm3"] for k, p in raw(sens.STEP1A)["points"].items()}
    small = raw(sens.SOLVE)["points_used"][2]
    assert (small["s_eps"], small["s_sigma"]) == (0.751, 0.98)
    # ln rho at epsilon 0.751 and sigma 1, on the line between epsilon 0.70 and 0.85
    share = math.log(0.751 / 0.70) / math.log(0.85 / 0.70)
    same_eps = (1 - share) * math.log(rho["e070"]) + share * math.log(rho["e085"])
    neat = (math.log(small["rho_g_cm3"]) - same_eps) / math.log(0.98)
    runs = [r for r in raw(sens.SCAN)["runs"].values() if r["knob"] in ("base", "epsEMC")]
    scan = np.polyfit(np.log([r["x"] for r in runs]), np.log([r["density"] for r in runs]), 1)[0]
    by_scan = scan / (math.log(rho["e100"] / rho["e085"]) / math.log(1 / 0.85))
    # EMC volume in 1 cm3 of the 1 M box: 30 % of the solvent mass is EC, the salt 151.9 g/mol
    solvent = 1.19699 - 0.99576 * 0.151903
    by_volume = solvent * (1 - 0.299744) / 1.03732
    return {"neat": neat, "exponent": neat * (by_scan + by_volume) / 2, "scan": scan}


def test_hand_kappa_gap(result) -> None:
    exp = [
        r["value"]
        for r in raw(sens.TARGETS)["rows"]
        if r["ledger_id"] == "landesfeind2019_kappa_eq15_ec_emc"
        and r["c_mol_per_L"] == 1.0
        and r["T_C"] == 20
        and "3:7" in r["system"]
    ]
    assert exp == [0.839791]
    kappa = [r["kappa"] for r in raw(sens.FINITE_SIZE)["runs"]]
    mean, se = np.mean(kappa), np.std(kappa, ddof=1) / math.sqrt(7)
    gap = math.log(exp[0] / mean)
    # 3 % error bars, and the printed digits' +-0.025 S/m as a uniform error
    sd = math.sqrt((se / mean) ** 2 + 0.03**2 + (0.025 / 0.839791) ** 2 / 3)
    assert (gap, sd) == (pytest.approx(0.883, abs=5e-4), pytest.approx(0.1406, abs=5e-4))
    n = result["neat_liquid_predicts_kappa"]["observed_gap_N"]
    assert (n["value"], n["sd"]) == (pytest.approx(gap, rel=1e-9), pytest.approx(sd, rel=1e-6))
    data = result["inversion"]["data"]["kappa_electrolyte"]
    curvature = result["inversion"]["noise_allowances"]["kappa_curvature_sd"]
    assert data["ln_gap"] == data["ln_gap_linearised"] == pytest.approx(gap, rel=1e-9)
    assert data["sd"] == pytest.approx(math.hypot(sd, curvature), rel=1e-6)
    assert curvature > 0.3  # the zeta error must carry it
    rest = sorted(kappa)[1:]
    variant = result["neat_liquid_predicts_kappa"]["observed_gap_variants"]
    assert variant["without the outlier run"]["value"] == pytest.approx(
        math.log(exp[0] / np.mean(rest)), rel=1e-9
    )


def test_hand_t3_response(result) -> None:
    runs = raw(sens.T3)["runs"]
    d_rho = ln_mean(r["density_g_cm3"] for r in runs["b"]) - ln_mean(
        r["density_g_cm3"] for r in runs["a"]
    )
    assert d_rho == pytest.approx(-0.01045, abs=1e-5)  # arm b is the less dense one
    slopes = {
        k: (ln_mean(r[k] for r in runs["b"]) - ln_mean(r[k] for r in runs["a"])) / d_rho
        for k in ("kappa_NE", "D_Li", "D_EC", "D_EMC")
    }
    effect = result["neat_liquid_predicts_kappa"]["sigmaEMC_effect"]
    for name, slope in slopes.items():
        assert effect["T3_response"][name]["value"] == pytest.approx(slope, rel=1e-9)
    assert slopes["kappa_NE"] == pytest.approx(-10.7, abs=0.05)  # denser is slower
    used = np.mean([slopes[k] for k in ("D_Li", "D_EC", "D_EMC")])
    assert effect["response_used"]["value"] == pytest.approx(used, rel=1e-9)
    assert used == pytest.approx(-21.05, abs=0.01)


def test_hand_prediction_from_eps_alone(result) -> None:
    runs = [r for r in raw(sens.SCAN)["runs"].values() if r["knob"] in ("base", "epsEMC")]
    x = np.log([r["x"] for r in runs])
    slope = np.polyfit(x, np.log([r["kappa_NE"] for r in runs]), 1)[0]
    slope_sd = 0.10728 / math.sqrt(((x - x.mean()) ** 2).sum())
    # 1 kJ/mol in dH_vap moves epsilon by -drho/dsigma over the determinant of SC-7's Jacobian
    j = raw(sens.SOLVE)["jacobian"]
    det = j["drho_ds_eps"] * j["ddh_ds_sigma"] - j["drho_ds_sigma"] * j["ddh_ds_eps"]
    ln_eps_sd = -j["drho_ds_sigma"] / det / 0.76564
    p = result["neat_liquid_predicts_kappa"]["cases"]["linear, no sigmaEMC effect"]["P"]
    assert p["value"] == pytest.approx(slope * LN_EPS, abs=0.01)
    assert p["value"] == pytest.approx(1.06, abs=0.01)
    assert p["sd"] == pytest.approx(math.hypot(slope_sd * LN_EPS, slope * ln_eps_sd), rel=0.05)


def test_hand_sigma_effect_on_density_and_kappa(result, hand_sigma_density) -> None:
    exponent = hand_sigma_density["exponent"]
    assert hand_sigma_density["neat"] < -1  # smaller molecules pack denser
    assert exponent == pytest.approx(-0.87, abs=0.01)
    data = result["inversion"]["data"]
    assert data["density_electrolyte"]["exponents"]["sigmaEMC"] == pytest.approx(exponent, rel=0.02)
    change = exponent * LN_SIGMA
    assert change > 0  # denser, hence slower
    cases = {k: c["P"]["value"] for k, c in result["neat_liquid_predicts_kappa"]["cases"].items()}
    for curve in ("linear", "quadratic"):
        none = cases[f"{curve}, no sigmaEMC effect"]
        by_kappa = cases[f"{curve}, sigmaEMC full, T3 kappa_NE"] - none
        by_d = cases[f"{curve}, sigmaEMC full, T3 D"] - none
        assert by_kappa == pytest.approx(-10.68 * change, rel=0.04)
        assert by_d == pytest.approx(-21.05 * change, rel=0.04)
        assert cases[f"{curve}, sigmaEMC bounded"] - none == pytest.approx(by_d / 2, rel=0.04)
    assert data["kappa_electrolyte"]["exponents"]["sigmaEMC"] == pytest.approx(
        -21.05 * exponent / 2, rel=0.04
    )


def test_hand_headline_prediction_and_range(result) -> None:
    r3 = result["neat_liquid_predicts_kappa"]
    head = r3["cases"]["linear, sigmaEMC bounded"]
    assert head["P"]["value"] == pytest.approx(0.80, abs=0.015)
    assert head["P"]["sd"] == pytest.approx(0.24, abs=0.015)
    low = r3["cases"]["quadratic, sigmaEMC full, T3 D"]["P"]
    assert (low["value"], low["sd"]) == (
        pytest.approx(0.29, abs=0.02),
        pytest.approx(0.46, abs=0.02),
    )
    assert r3["P_over_N_range"] == pytest.approx([0.33, 1.20], abs=0.015)
    assert r3["power"]["level"] == "low"
    assert r3["power"]["passes_kappa_exp_over_M1"] == pytest.approx([1.28, 3.9], rel=0.03)


def test_hand_electrolyte_density(result, hand_sigma_density) -> None:
    model = [r["rho"] for size in raw(sens.FINITE_SIZE)["density_npt"].values() for r in size]
    gap = math.log(1.18167) - ln_mean(model)  # Landesfeind's fit, 1 M, 20 C
    block, data = result["electrolyte_density"], result["inversion"]["data"]
    assert gap == pytest.approx(-0.01046, abs=1e-5)  # M1 is too dense
    assert block["observed_gap_1M"]["value"] == pytest.approx(gap, abs=1e-9)
    assert data["density_electrolyte"]["ln_gap"] == pytest.approx(gap, abs=1e-9)

    v4 = raw(sens.DENSITY_C)
    at = [(0.0, v4["rho0"]["mean"])] + [(p["c_mol_l"], p["rho"]) for p in v4["v_phi"].values()]
    errors = [math.log(rho / (1.41 + 0.0912 * c - 0.00109 * 293.15)) for c, rho in at]
    seen = [p["ln_error"]["value"] for p in block["error_against_concentration"]]
    assert seen == pytest.approx(errors, abs=1e-9)
    assert errors == pytest.approx([0.028, 0.028, 0.013, -0.004, -0.020], abs=6e-4)
    assert "changes sign" in block["reading"]
    inflated = math.hypot(block["observed_gap_1M"]["sd"], np.std(errors, ddof=1))
    assert data["density_electrolyte"]["sd"] == pytest.approx(inflated, rel=1e-6)

    predicted = block["neat_solution_predicts"]
    assert predicted["range"] == pytest.approx([-0.022, -0.005], abs=5e-4)
    assert predicted["epsEMC_alone"] == pytest.approx(hand_sigma_density["scan"] * LN_EPS, rel=0.02)


def test_hand_pair_factor(result) -> None:
    pairs = raw(sens.EMC_PAIRS)["pairs"]
    coulomb = math.fsum(p["m1"]["coulomb"] for p in pairs)
    lj = math.fsum(p["m1"]["lj"] for p in pairs)
    qm = math.fsum(p["qm"]["total"] for p in pairs)
    r4 = result["readings"]["R4"]
    plain, corrected = (qm - coulomb) / lj, (qm / (1 - 0.045) - coulomb) / lj
    assert r4["epsEMC_pairs_uncorrected"]["value"] == pytest.approx(plain, rel=1e-9)
    assert plain == pytest.approx(0.817, abs=5e-4)
    assert r4["epsEMC_pairs"]["value"] == pytest.approx(corrected, rel=1e-9)
    assert corrected == pytest.approx(0.873, abs=5e-4)
    assert r4["epsEMC_pairs"]["sd"] == pytest.approx(0.062, abs=2e-3)
    assert r4["outcome"] == "compatible with a wrong value, undecided within the band"
    assert result["pair_energies"]["sets"]["EC"]["status"] == "not determined"


def test_hand_neat_gaps_are_not_the_linearised_ones(result) -> None:
    data, m1 = result["inversion"]["data"], raw(sens.STEP1A)["points"]["e100"]
    assert data["rho_EMC"]["ln_gap"] == pytest.approx(math.log(1.00688 / m1["rho_g_cm3"]))
    assert data["dh_vap_EMC"]["ln_gap"] == pytest.approx(math.log(40.5 / m1["dh_vap_kjmol"]))
    assert data["rho_EMC"]["ln_gap_linearised"] == pytest.approx(-0.0407, abs=5e-5)


def test_hand_single_knob_and_zeta(result) -> None:
    scan = raw(sens.SCAN)["trends"]
    single = result["inversion"]["single_knob"]
    for knob in ("zeta", "epsEMC"):
        by_hand = 0.88298 / scan[knob]["kappa_NE"]["exponent"]
        assert single[knob]["ln_change"]["value"] == pytest.approx(by_hand, rel=0.02)
        assert single[knob]["outside_scanned_range"]
    # What is left of N after the bounded prediction, over zeta's exponent, with all allowances.
    zeta = result["readings"]["R5"]["zeta"]
    assert abs(zeta["ln_change"]["value"]) < 0.05
    face_value = zeta["other_error_treatments"]["curvature allowed, 1 M density at face value"]
    plain = zeta["other_error_treatments"]["no allowance at all"]
    sds = [v["ln_change"]["sd"] for v in (plain, face_value, zeta)]
    assert sds == pytest.approx([0.063, 0.091, 0.128], abs=4e-3)
    assert result["readings"]["R5"]["outcome"]["zeta"] == "prior-dependent"


def test_dmc_excess_supports_the_reading_without_ions(result) -> None:
    dmc = result["neat_emc"]["dmc_support"]
    assert dmc["excess_kJ_mol"]["value"] == pytest.approx(50.2303 - 38.02, abs=1e-3)
    assert dmc["ln_gap_dh_vap_DMC"]["value"] == pytest.approx(-0.2785, abs=1e-4)
    assert dmc["bound"] == "lower"
    assert sens.DMC_DHVAP_ID in result["uses_experiment"]


# --- output


def test_result_is_complete_json_and_reproducible(result) -> None:
    text = json.dumps(result, allow_nan=False)
    assert json.dumps(sens.run(), allow_nan=False) == text
    assert {"R3", "R4", "R5", "R6", "R7"} <= set(result["readings"])
    entries = load("docs/research/summary/literature.json")["entries"]
    assert all(key in entries for key in result["uses_experiment"])
    assert len(result["assumptions"]) == 4
