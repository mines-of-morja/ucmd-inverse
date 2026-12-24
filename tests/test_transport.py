"""Level 1 on synthetic data with a known answer first, then on the committed inputs."""

import json

import numpy as np
import pytest

from ucmd_inverse import transport as tr
from ucmd_inverse.constants import E_CHARGE_C, K_B_J_PER_K
from ucmd_inverse.snapshot import available, ledger, load

T = 293.15
C, C0 = 1.0, 10.4  # mol/L; any state will do for the synthetic tests


@pytest.fixture(scope="module")
def onsager():
    """1000 random positive-definite L, on the scale of an electrolyte."""
    rng = np.random.default_rng(7)
    a = rng.normal(size=(1000, 2, 2))
    m = (a @ a.transpose(0, 2, 1) + 0.05 * np.eye(2)) * 1e37
    return m[:, 0, 0], m[:, 1, 1], m[:, 0, 1]


@pytest.fixture(scope="module")
def result():
    return tr.run()


def test_round_trip_through_the_measured_quantities(onsager) -> None:
    kappa, t_plus, d_pm = tr.measured_from_onsager(*onsager, 1.7, C, T)
    back = tr.onsager_from_measured(kappa, t_plus, d_pm, 1.7, C, T)
    scale = np.sqrt(onsager[0] * onsager[1])
    for x, y in zip(onsager, back, strict=True):
        assert np.max(np.abs(x - y) / scale) < 1e-9


def test_round_trip_through_stefan_maxwell(onsager) -> None:
    inverse = tr.inverse_stefan_maxwell(*onsager, C, C0, T)
    back = tr.onsager_from_inverse_stefan_maxwell(*inverse, C, C0, T)
    scale = np.sqrt(onsager[0] * onsager[1])
    for x, y in zip(onsager, back, strict=True):
        assert np.max(np.abs(x - y) / scale) < 1e-9


def test_stefan_maxwell_solves_the_force_balance() -> None:
    """Independent of the closed form: solve the balance for the velocities, read L off J."""
    d = {"p0": 1.1e-10, "m0": 3.0e-10, "pm": 0.4e-10}
    c, c0 = tr.number_density(C), tr.number_density(C0)
    kt = K_B_J_PER_K * T
    k = {n: kt * c * x / ((c0 + 2 * c) * d[n]) for n, x in (("p0", c0), ("m0", c0), ("pm", c))}
    friction = np.array([[k["p0"] + k["pm"], -k["pm"]], [-k["pm"], k["m0"] + k["pm"]]])
    # c grad(mu) = -friction v, one unit gradient at a time; J = c v = -L grad(mu).
    flux = c * np.linalg.solve(friction, -c * np.eye(2))
    got = tr.onsager_from_inverse_stefan_maxwell(1 / d["p0"], 1 / d["m0"], 1 / d["pm"], C, C0, T)
    assert got == pytest.approx((-flux[0, 0], -flux[1, 1], -flux[0, 1]), rel=1e-12)


def test_concentrated_solution_forms() -> None:
    """κ, t₊ and D± written directly in Đ_ij, against the route through L."""
    d_p0, d_m0, d_pm, tdf = 1.1e-10, 3.0e-10, 0.4e-10, 1.6
    sol = tr.onsager_from_inverse_stefan_maxwell(1 / d_p0, 1 / d_m0, 1 / d_pm, C, C0, T)
    kappa, t_plus, d_salt = tr.measured_from_onsager(*sol, tdf, C, T)
    c_total = C0 + 2 * C
    assert t_plus == pytest.approx(d_p0 / (d_p0 + d_m0), rel=1e-12)
    resistance = K_B_J_PER_K * T / (tr.number_density(c_total) * E_CHARGE_C**2)
    resistance *= 1 / d_pm + C0 * (1 - t_plus) / (C * d_m0)
    assert 1 / kappa == pytest.approx(resistance, rel=1e-12)
    d_tilde = 2 * d_p0 * d_m0 / (d_p0 + d_m0)
    assert d_salt == pytest.approx(tdf * c_total / C0 * d_tilde, rel=1e-12)


def test_ideal_limit_is_nernst_einstein_and_nernst_hartley() -> None:
    d_plus, d_minus = 0.8e-10, 1.9e-10
    per_d = tr.number_density(C) / (K_B_J_PER_K * T)
    kappa, t_plus, d_pm = tr.measured_from_onsager(per_d * d_plus, per_d * d_minus, 0.0, 1.0, C, T)
    assert kappa == pytest.approx(tr.nernst_einstein(d_plus, d_minus, C, T), rel=1e-12)
    assert t_plus == pytest.approx(d_plus / (d_plus + d_minus), rel=1e-12)
    assert d_pm == pytest.approx(2 * d_plus * d_minus / (d_plus + d_minus), rel=1e-12)
    l_pm = tr.onsager_from_measured(kappa, t_plus, d_pm, 1.0, C, T)[2]
    assert abs(l_pm) < 1e-12 * per_d * d_minus


def test_com_frame_is_the_inverse_of_a11() -> None:
    omega = np.array([0.006, 0.123])
    omega_0 = 1 - omega.sum()
    forward = np.eye(2) + np.outer([1, 1], omega) / omega_0  # A11 section 2, COM to SOL
    com = np.array([[1.3, 0.4], [0.4, 2.8]])
    sol = forward @ com @ forward.T
    got = tr.com_from_sol(sol[0, 0], sol[1, 1], sol[0, 1], *omega)
    assert got == pytest.approx((com[0, 0], com[1, 1], com[0, 1]), rel=1e-12)
    lam = com[0, 0] + com[1, 1] - 2 * com[0, 1]
    t_com, t_sol = (com[0, 0] - com[0, 1]) / lam, (sol[0, 0] - sol[0, 1]) / lam
    assert omega_0 * t_sol + omega[1] == pytest.approx(t_com, rel=1e-12)


def test_volume_frame_factor() -> None:
    """D±^VOL/D±^SOL = 1 − c ν_e = c₀ν₀, with ν₀ from the same density fit."""
    comp = tr.composition(1.0, 20)
    assert comp["nu_e_cm3_per_mol"] == pytest.approx(load(tr.T1)["nu_e_cm3_per_mol"], abs=0.05)
    neat = tr.composition(0.0, 20)
    assert comp["c0_mol_l"] / neat["c0_mol_l"] == pytest.approx(
        tr.volume_factor(1.0, 20), rel=1e-12
    )
    state = tr.landesfeind_inputs(1.0, 20)
    ratio = state["d_pm_as_printed"]["value"] / state["d_pm_sol"]["value"]
    assert ratio == pytest.approx(tr.volume_factor(1.0, 20), rel=1e-12)


def test_positive_inputs_force_positive_definite_l_and_bad_ones_are_counted() -> None:
    t_plus = np.linspace(-0.5, 1.5, 41)
    assert not tr.not_positive_definite(
        *tr.onsager_from_measured(0.8, t_plus, 2.6e-10, 1.4, C, T)
    ).any()
    assert tr.not_positive_definite(*tr.onsager_from_measured(0.8, 0.2, 2.6e-10, -1.4, C, T))
    assert tr.not_positive_definite(1.0, 1.0, 1.1)
    assert tr.not_positive_definite(-1.0, -1.0, 0.0)


@pytest.mark.parametrize("linked", [False, True])
def test_draws_have_the_stated_spread(linked) -> None:
    inputs = tr.landesfeind_inputs(1.0, 20)
    draws = tr.draw_inputs(inputs, np.random.default_rng(3), 200_000, shared_a=linked)
    for key in ("kappa", "d_pm_sol", "tdf"):
        relative = inputs[key]["sd"] / inputs[key]["value"]
        assert np.std(np.log(draws[key])) == pytest.approx(relative, rel=0.02)
    assert np.std(draws["t_plus"]) == pytest.approx(inputs["t_plus"]["sd"], rel=0.02)
    correlation = np.corrcoef(draws["t_plus"], np.log(draws["tdf"]))[0, 1]
    assert (correlation > 0.3) == linked


def test_monte_carlo_covers_a_known_truth() -> None:
    """Measure a known L with noise 500 times, invert: the 68 % interval must hold it 60-76 %."""
    truth = tr.landesfeind_inputs(1.0, 20)
    keys = ("kappa", "t_plus", "d_pm_sol", "tdf")
    exact = tr.onsager_from_measured(*(truth[k]["value"] for k in keys), 1.0, 293.15)
    rng = np.random.default_rng(11)
    seen = tr.draw_inputs(truth, rng, 500)
    hits = np.zeros(3)
    for i in range(500):
        case = {k: {"value": seen[k][i], "sd": truth[k]["sd"]} for k in keys}
        for k in ("kappa", "d_pm_sol", "tdf"):  # relative errors
            case[k]["sd"] = truth[k]["sd"] / truth[k]["value"] * seen[k][i]
        d = tr.draw_inputs(case, rng, 2000)
        spread = tr.onsager_from_measured(*(d[k] for k in keys), 1.0, 293.15)
        for j, x in enumerate(spread):
            low, high = np.percentile(x, [16, 84])
            hits[j] += low <= exact[j] <= high
    assert np.all((hits / 500 > 0.60) & (hits / 500 < 0.76))


def test_nyman_polynomials_agree_with_the_target_table() -> None:
    rows = [r for r in load(tr.TARGETS)["rows"] if r["ledger_id"] in (tr.NY_KAPPA, tr.NY_TABLE3)]
    key = {"T3": "kappa", "T4": "t_plus", "T5": "tdf", "T6": "d_tilde_as_printed"}
    assert {r["target"] for r in rows} >= set(key)
    for row in rows:
        got = tr.nyman_inputs(row["c_mol_per_L"])[key[row["target"]]]["value"]
        assert got == pytest.approx(row["value"], rel=1e-5)


def test_nyman_inversion_returns_the_printed_d_tilde() -> None:
    """D̃ → D±^SOL → L → D̃: the two papers' coefficients are not mixed up."""
    state = tr.invert(tr.nyman_inputs(1.0), 0)
    printed = state["inputs"]["d_tilde_as_printed"]["value"]
    assert state["results"]["D_tilde"]["value"] == pytest.approx(printed, rel=1e-12)
    with pytest.raises(ValueError, match="polynomials hold"):
        tr.nyman_inputs(2.5)


def test_measured_tplus_is_primary_at_1m_20c() -> None:
    state = tr.landesfeind_inputs(1.0, 20)
    assert state["t_plus_kind"] == "measured"
    assert state["t_plus"]["value"] == ledger(tr.LF_TPLUS_TEXT)["value"]["measured"]


def test_r1_as_written() -> None:
    assert tr.read_r1(0.2, 0.01, 0.4, 0.01)["outcome"] == "PF6- has the larger gap"
    assert tr.read_r1(0.4, 0.01, 0.2, 0.01)["outcome"] == "Li+ has the larger gap"
    assert tr.read_r1(0.4, 0.10, 0.3, 0.10)["outcome"] == "not resolved"
    missing = tr.read_r1(0.2, 0.01, None, None)
    assert (missing["outcome"], missing["evaluable"]) == ("not evaluable", False)
    # The difference of the two gaps is independent of kappa.
    k_exp, k_md, t_exp, t_md = 0.84, 0.35, 0.2, 0.4
    gaps = np.log(t_exp * k_exp / (t_md * k_md)), np.log((1 - t_exp) * k_exp / ((1 - t_md) * k_md))
    got = tr.read_r1(t_exp, 0.01, t_md, 0.01)["g_plus_minus_g_minus"]["value"]
    assert got == pytest.approx(gaps[0] - gaps[1], rel=1e-12)


def test_r1_thresholds_are_where_the_reading_changes() -> None:
    limits = tr.r1_thresholds(0.2, 0.05)
    low, high = limits["Li+_named_if_t_plus_MD_below"], limits["PF6-_named_if_t_plus_MD_above"]
    assert tr.read_r1(0.2, 0.05, high + 1e-6, 0.0)["outcome"] == "PF6- has the larger gap"
    assert tr.read_r1(0.2, 0.05, high - 1e-6, 0.0)["outcome"] == "not resolved"
    assert tr.read_r1(0.2, 0.05, low - 1e-6, 0.0)["outcome"] == "Li+ has the larger gap"


def test_run_is_serialisable_reproducible_and_sourced(result) -> None:
    text = json.dumps(result, allow_nan=False)
    assert text == json.dumps(tr.run(), allow_nan=False)
    entries = load("docs/research/summary/literature.json")["entries"]
    assert set(result["uses_experiment"]) <= set(entries)
    used = set(result["uses_experiment"]) | {
        "iupac_atomic_weights",
        *result["uses_model"],
        tr.TARGETS,
    }

    def walk(node):
        if isinstance(node, dict):
            if "value" in node and "sources" in node:
                assert {"sd", "unit"} <= set(node)
                assert set(node["sources"]) <= used
            for child in node.values():
                walk(child)

    walk(result)


def test_run_reads_r1_for_m1_and_drops_nothing(result) -> None:
    r1 = result["readings"]["R1"]
    assert r1["model"] == "M1"
    # The committed snapshot decides: either the study's result is used, or it is named as missing.
    assert ("missing_input" in r1) == (not available(tr.TPLUS))
    if "missing_input" in r1:
        assert (r1["outcome"], r1["evaluable"]) == ("not evaluable", False)
        assert r1["with_the_M0_pilot_instead"]["model"].startswith("M0")
    for group in result["targets"].values():
        for state in group.values():
            assert state["checks"]["draws"] == tr.DRAWS
            assert state["checks"]["fraction_not_positive_definite"] == 0.0


def test_model_kappa_is_the_mean_over_the_v2_runs(result) -> None:
    assert result["md_m1"]["kappa"]["value"] == pytest.approx(
        load(tr.V2)["fit"]["estimate"]["kappa_mean"], rel=1e-12
    )
