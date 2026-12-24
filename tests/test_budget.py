"""Level 2: the budget on cases with a known answer, then on the committed inputs."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from ucmd_inverse import budget
from ucmd_inverse.budget import Quantity, Relation, State
from ucmd_inverse.snapshot import ledger, load, transcribed

RELATION = Relation(alpha=0.9, alpha_sd=0.03, gamma=2.0, gamma_sd=0.1, scatter=0.04)


def sigma(relation: Relation, eta: float, rho: float) -> float:
    """Any offset will do: it cancels in the budget."""
    return 7.0 * eta**-relation.alpha * rho**relation.gamma


def synthetic(ion_factor: float = 1.0, rel_sd: float = 0.0) -> State:
    """Both liquids on RELATION, except that the model's ions are ``ion_factor`` times slower."""
    eta_md, eta_exp, rho_md, rho_exp = 9.0, 2.5, 1.26, 1.21
    kappa_exp = sigma(RELATION, eta_exp, rho_exp)
    gap = kappa_exp / (sigma(RELATION, eta_md, rho_md) / ion_factor)

    def q(value: float, unit: str, factor: float = 1.0) -> Quantity:
        return Quantity(value, value * rel_sd * factor, unit, ("synthetic",))

    return State(
        name="synthetic",
        T_C=25.0,
        gap=q(gap, "1", 1.5),
        eta_md=q(eta_md, "mPa s", 2.0),
        eta_exp=q(eta_exp, "mPa s", 0.5),
        rho_md=q(rho_md, "g/cm3", 0.1),
        rho_exp=q(rho_exp, "g/cm3", 0.1),
        kappa_exp=q(kappa_exp, "S/m", 0.3),
        eta_check=q(eta_md, "mPa s"),
    )


@pytest.fixture(scope="module")
def result() -> dict:
    return budget.run()


# ---------------------------------------------------------------- synthetic cases


def test_two_liquids_on_the_relation_leave_no_rest() -> None:
    terms = budget.split(synthetic(), RELATION)
    assert terms.rest[0] == pytest.approx(0.0, abs=1e-12)
    assert terms.viscosity[0] + terms.density[0] == pytest.approx(terms.gap[0], abs=1e-12)


@pytest.mark.parametrize("factor", [0.5, 1.3, 3.0])
def test_injected_ion_factor_is_returned(factor: float) -> None:
    terms = budget.split(synthetic(factor), RELATION)
    assert math.exp(terms.rest[0]) == pytest.approx(factor, rel=1e-12)


def test_errors_agree_with_monte_carlo() -> None:
    state = synthetic(1.4, rel_sd=0.08)
    rng = np.random.default_rng(20261224)
    n = 200_000

    def draw(q: Quantity) -> np.ndarray:
        return np.log(q.value) + q.ln_sd * rng.standard_normal(n)

    gap, eta_md, eta_exp = draw(state.gap), draw(state.eta_md), draw(state.eta_exp)
    rho_md, rho_exp = draw(state.rho_md), draw(state.rho_exp)
    alpha = RELATION.alpha + RELATION.alpha_sd * rng.standard_normal(n)
    gamma = RELATION.gamma + RELATION.gamma_sd * rng.standard_normal(n)
    # one independent deviation from the relation per liquid
    off = RELATION.scatter * (rng.standard_normal(n) - rng.standard_normal(n))
    viscosity = alpha * (eta_md - eta_exp)
    density = gamma * (rho_exp - rho_md)
    rest = gap - viscosity - density + off
    terms = budget.split(state, RELATION)
    for sample, (value, sd) in (
        (viscosity, terms.viscosity),
        (density, terms.density),
        (rest, terms.rest),
    ):
        assert sample.mean() == pytest.approx(value, abs=5 * sd / math.sqrt(n) + 1e-3)
        assert sample.std() == pytest.approx(sd, rel=0.02)
    closing = budget.closing_viscosity(state, RELATION)
    assert (eta_md - (gap + off) / alpha).std() == pytest.approx(closing.ln_sd, rel=0.02)


def test_closing_viscosity_gives_the_measured_conductivity() -> None:
    state = synthetic(1.4)
    closing = budget.closing_viscosity(state, RELATION).value
    model = sigma(RELATION, closing, state.rho_md.value) / 1.4
    assert model == pytest.approx(state.kappa_exp.value, rel=1e-12)


@pytest.mark.parametrize(
    ("rest", "sd", "outcome"),
    [
        (5.0, 0.36, budget.NOT_DECISIVE),  # the SD is looked at first
        (0.0, 0.35, budget.EXPLAINED),
        (0.39, 0.2, budget.EXPLAINED),
        (-0.39, 0.2, budget.EXPLAINED),
        (0.41, 0.2, budget.ION_SPECIFIC),
        (-0.41, 0.2, budget.IONS_FASTER),
    ],
)
def test_reading_rule_r2(rest: float, sd: float, outcome: str) -> None:
    assert budget.read_r2(rest, sd) == outcome


def test_mass_action_formula_and_its_error() -> None:
    for ka in (0.04, 0.21, 2.0):
        for c in (0.25, 1.0, 3.0):
            free = budget.free_fraction(ka, c)
            assert budget.association_constant(free, c) == pytest.approx(ka, rel=1e-9)
            step = 1e-6 * ka
            up, down = budget.free_fraction(ka + step, c), budget.free_fraction(ka - step, c)
            slope = -math.log(up / down) / (2 * step)
            assert budget._free_ln_sd(ka, 1.0, c) == pytest.approx(slope, rel=1e-5)
    assert budget.free_fraction(0.0, 1.0) == 1.0


def test_activation_energy_and_its_error() -> None:
    from ucmd_inverse.constants import R_J_PER_MOL_K

    T_K = [273.15, 298.15, 318.15]
    exact = [-24_000.0 / (R_J_PER_MOL_K * t) for t in T_K]
    sds, common = [0.17, 0.13, 0.08], [0.03, 0.01, 0.02]
    energy, sd = budget.activation_energy(T_K, exact, sds, common)
    assert energy == pytest.approx(24.0, rel=1e-9)
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(20_000):
        noise = np.asarray(sds) * rng.standard_normal(3) + np.asarray(common) * rng.normal()
        draws.append(budget.activation_energy(T_K, list(exact + noise), [0.0] * 3)[0])
    assert np.std(draws) == pytest.approx(sd, rel=0.03)


# ---------------------------------------------------------------- the committed inputs


def test_printed_walden_fit_is_reproduced() -> None:
    """Checks the units of the relation and the reading of both measured grids."""
    printed = ledger(budget.DCW)["value"]["full_dataset"]["DCW_gamma2"]
    ours = budget.refit_dcw(budget._grids(), printed["gamma"])
    assert ours["points"] == 110
    assert ours["A"] == pytest.approx(printed["A_text"][0], abs=1e-4)
    assert ours["alpha"] == pytest.approx(printed["alpha_text"][0], abs=1e-4)
    assert ours["rmse_log10"] == pytest.approx(printed["RMSE_log"], abs=5e-4)
    assert ours["A_se"] == pytest.approx(printed["A_text"][1], abs=1e-4)
    assert ours["alpha_se"] == pytest.approx(printed["alpha_text"][1], abs=1e-4)


def test_mass_action_matches_the_fractions_gruber_prints() -> None:
    fit = ledger(budget.DCW)["value"]["full_dataset"]
    for c, printed in fit["alpha_diss_text"].items():
        free = budget.free_fraction(fit["mass_action"]["Ka_L_mol"][0], float(c))
        assert free == pytest.approx(printed, abs=5e-3)


def test_conductivity_fit_matches_the_target_table() -> None:
    p = ledger(budget.KAPPA_EC_EMC)["value"]
    rows = [r for r in load(budget.TARGETS)["rows"] if r["ledger_id"] == budget.KAPPA_EC_EMC]
    assert rows
    for row in rows:
        ours = budget.landesfeind_kappa(p, row["c_mol_per_L"], row["T_C"] + budget.ZERO_CELSIUS_K)
        assert ours == pytest.approx(row["value"], rel=1e-5)


def test_model_density_from_box_edges_is_within_the_stated_agreement() -> None:
    """The umbrella repository states agreement within 0.3 % at every temperature."""
    for state in budget._gruber_states(budget._grids()):
        assert abs(state.rho_md.value / state.rho_exp.value - 1.0) < 0.003


def test_stated_deficits_follow_from_the_stated_conductivities() -> None:
    grids = budget._grids()
    for T_C in (0, 25):
        kappa = transcribed(f"m1_gruber_kappa_{T_C}C")["value"]
        deficit = transcribed(f"m1_gruber_kappa_deficit_{T_C}C")["value"]
        measured = budget._gruber_point(grids, T_C, 1.0)[0] / 10.0
        assert measured / kappa == pytest.approx(deficit, abs=0.01)


def test_budget_adds_up_and_readings_follow_the_rule(result: dict) -> None:
    assert set(result["readings"]["R2"]) == set(result["states"])
    for name, state in result["states"].items():
        terms = {key: state["budget"][key] for key in ("gap", "viscosity", "density", "rest")}
        parts = sum(terms[key]["value"] for key in ("viscosity", "density", "rest"))
        assert parts == pytest.approx(terms["gap"]["value"], abs=1e-5)
        reading = result["readings"]["R2"][name]
        rest = terms["rest"]
        assert reading["outcome"] == budget.read_r2(rest["value"], rest["sd"])
        for variant, outcome in reading["variants_that_change_it"].items():
            assert state["variants"][variant]["R2"] == outcome != reading["outcome"]


def test_one_state_by_hand(result: dict) -> None:
    """45 °C from the raw numbers, without the module's own functions."""
    eta = load(budget.GRUBER_ETA)["T45"]["eta_mPa_s"]
    grid = ledger(budget.ETA_GRID)["value"]
    at = grid["c_mol_L"].index(1)
    deficit = transcribed("m1_gruber_kappa_deficit_45C")["value"]
    viscosity = 0.922 * math.log(eta / grid["eta_mPas"]["45"][at])
    terms = result["states"]["gruber_45C"]["budget"]
    assert terms["viscosity"]["value"] == pytest.approx(viscosity, abs=1e-5)
    left = math.log(deficit) - viscosity
    assert terms["rest"]["value"] == pytest.approx(left - terms["density"]["value"], abs=1e-5)


def test_recomputed_activation_energies_match_the_stated_ones(result: dict) -> None:
    block = result["temperature"]["headline_viscosity"]
    for name in ("kappa", "fluidity"):
        stated = block["stated_in_the_umbrella_repository"][name]
        ours = block["recomputed"][f"excess_{name}"]
        assert ours["value"] == pytest.approx(stated["value"], abs=0.2)
        assert ours["sd"] == pytest.approx(stated["sd"], abs=0.2)


def test_result_is_strict_json_with_sources_everywhere(result: dict) -> None:
    json.dumps(result, allow_nan=False)
    used = set(result["uses_experiment"])
    for entry in used:
        ledger(entry)

    def walk(node: object, where: str) -> None:
        if isinstance(node, dict):
            if "sd" in node and "value" in node:
                assert node["sources"], where
                assert node["unit"], where
            for key, value in node.items():
                walk(value, f"{where}.{key}")
        elif isinstance(node, list):
            for value in node:
                walk(value, where)
        elif isinstance(node, str) and node.startswith("ledger:"):
            entry = node.removeprefix("ledger:")
            assert entry in used | {"iupac_atomic_weights"}, where

    walk(result, "result")


def test_run_is_reproducible(result: dict) -> None:
    assert budget.run() == result


def test_second_estimator_replaces_only_the_model_viscosity(result: dict) -> None:
    state = budget._gruber_states(budget._grids())[1]
    dcw = budget._relations()["dcw"]
    expected = budget.split(replace(state, eta_md=state.eta_check), dcw).rest
    ours = result["states"]["gruber_25C"]["variants"]["second_viscosity_estimator"]["rest"]
    assert ours["value"] == pytest.approx(expected[0], abs=1e-5)
    assert ours["sd"] == pytest.approx(expected[1], abs=1e-5)
