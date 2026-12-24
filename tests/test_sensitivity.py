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
    assert without["headline"] == without["no_band"]

    entry = {"value": {"low": 0.02, "high": 0.06}}
    book.write_text(json.dumps({"entries": {sens.SAPT_BIAS_KEY: entry}}), encoding="utf-8")
    band = sens._pairs_result(np.random.default_rng(5))
    raw, head = (band[k]["ln_epsEMC_pairs"] for k in ("no_band", "headline"))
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


def test_neat_data_break_the_zeta_epsilon_degeneracy(result) -> None:
    sd = {
        name: result["inversion"]["posteriors"][name]["0.3"]["ln_change"]["zeta"]["sd"]
        for name in ("electrolyte_only", "both")
    }
    assert sd["both"] < 0.5 * sd["electrolyte_only"]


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
    assert sens.r5_verdict(-0.2, 0.14, 0.3) == "determined, no change needed"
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
    # From the prior, chi2 rejects a true model at its nominal rate.
    assert twins["coverage"]["both"]["0.3"]["rejected_at_5_percent"] == pytest.approx(
        0.05, abs=0.02
    )


def test_false_kappa_gap_biases_zeta_and_is_seldom_rejected(result) -> None:
    case = result["twins"]["outside_the_family"]["kappa_electrolyte"]
    assert case["mean_error"]["zeta"] < -0.05 and case["inside_68"]["zeta"] < 0.5
    assert case["rejected_at_5_percent"] < 0.2
    assert abs(case["mean_error"]["epsEMC"]) < 0.02  # held by the neat liquid


def test_failed_twins_withhold_every_level_3_result(monkeypatch) -> None:
    monkeypatch.setattr(sens, "R7_RANGE", (0.99, 1.0))
    out = sens.run()
    assert out["readings"]["R7"]["outcome"] == "failed"
    assert all("no level-3 result" in out["readings"][r]["outcome"] for r in ("R3", "R4", "R5"))
    assert "inversion" not in out and "neat_liquid_predicts_kappa" not in out


# --- output


def test_result_is_complete_json_and_reproducible(result) -> None:
    text = json.dumps(result, allow_nan=False)
    assert json.dumps(sens.run(), allow_nan=False) == text
    assert {"R3", "R4", "R5", "R6", "R7"} <= set(result["readings"])
    entries = load("docs/research/summary/literature.json")["entries"]
    assert all(key in entries for key in result["uses_experiment"])
    assert len(result["assumptions"]) == 3
