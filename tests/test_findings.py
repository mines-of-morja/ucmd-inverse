"""The numbers quoted in docs/findings.md are the ones in results/*.json."""

import json

import pytest

from ucmd_inverse import transport
from ucmd_inverse.snapshot import data_dir, load

ROOT = data_dir().parent


def pm(entry: dict, digits: int, scale: float = 1.0, sign: bool = False) -> str:
    """'value ± sd' as the findings print it."""
    value = f"{entry['value'] * scale:{'+' if sign else ''}.{digits}f}".replace("-", "−")
    return f"{value} ± {entry['sd'] * scale:.{digits}f}"


@pytest.fixture(scope="module")
def results() -> dict:
    return {p.stem: json.loads(p.read_text("utf-8")) for p in (ROOT / "results").glob("*.json")}


@pytest.fixture(scope="module")
def text() -> str:
    return " ".join((ROOT / "docs" / "findings.md").read_text("utf-8").split())


def test_transport_targets(results, text) -> None:
    m = results["transport"]["md_should_produce_1M_20C"]
    assert f"| {pm(m['kappa'], 3)} S/m |" in text
    assert f"{pm(m['sigma_plus'], 3)} / {pm(m['sigma_minus'], 3)} S/m" in text
    onsager = [pm(m[f"L0_{ij}_SOL"], 2, 1e-37) for ij in ("pp", "mm", "pm")]
    assert ", ".join(onsager) in text
    r1 = results["transport"]["readings"]["R1"]
    # The text says that no long-time t₊ of M1 exists. "not evaluable" alone could also mean t₊ ≤ 0.
    assert r1["outcome"] == "not evaluable" and "missing_input" in r1
    short = load(transport.SC2)["onsager"]["green_kubo"]["t_plus_COM"]
    assert f"centre-of-mass frame): {short['mean']:.2f} ± {short['sem']:.2f}" in text


def test_reach_of_r1(results, text) -> None:
    primary = results["transport"]["targets"]["landesfeind2019"]["1M_20C"]["inputs"]["t_plus"]
    t_exp, sd_exp = primary["value"], primary["sd"]
    error = results["transport"]["readings"]["R1"]["to_settle"]["expected_sem_t_plus_SOL_from_V2"]
    reach = transport.r1_reach(t_exp, sd_exp, error)
    above = reach["PF6-_named_if_t_plus_MD_in"][0]
    assert f"about {error:.2f}, R1 names PF₆⁻ only if M1's t₊ is above {above:.2f}" in text
    assert f"The measured {t_exp:.2f} ± {sd_exp:.2f}" in text
    # "cannot name Li⁺ at any value", and the limit of design.md section 7
    assert reach["Li+_named_if_t_plus_MD_in"] is None
    assert transport.r1_reach(t_exp, sd_exp, 0.016)["Li+_named_if_t_plus_MD_in"]
    assert transport.r1_reach(t_exp, sd_exp, 0.017)["Li+_named_if_t_plus_MD_in"] is None


def test_budget_table(results, text) -> None:
    states = results["budget"]["states"]
    rows = [states[k]["budget"] for k in ("gruber_0C", "gruber_25C", "gruber_45C", "ec_emc_20C")]
    for b in rows:
        cells = [pm(b["gap"], 2), pm(b["viscosity"], 2), pm(b["rest"], 2, sign=True)]
        assert " | ".join(cells) in text


def test_sensitivity_numbers(results, text) -> None:
    r = results["sensitivity"]["readings"]
    neat = results["sensitivity"]["neat_emc"]["solution"]
    assert f"ε(EMC) × {pm(neat['epsEMC'], 3)}" in text
    assert f"σ(EMC) × {pm(neat['sigmaEMC'], 3)}" in text
    assert f"**{pm(r['R3']['P'], 2)}** in ln κ, against a gap of **{pm(r['R3']['N'], 2)}**" in text
    low, high = r["R3"]["P_over_N_range"]
    assert f"from {low:.2f} to {high:.2f} of the gap" in text
    assert f"further factor of {r['R3']['power']['undetected_factor']:.1f} in κ" in text
    assert f"ln ζ = {pm(r['R5']['zeta']['ln_change'], 2)}" in text
    assert f"ε × {pm(r['R4']['epsEMC_pairs'], 3)}" in text
    assert f"{r['R4']['apart_in_sd']:.1f} SD apart" in text
    assert f"{100 * r['R7']['lowest']:.0f}–{100 * r['R7']['highest']:.0f} %" in text


def test_density_against_concentration(results, text) -> None:
    rows = results["sensitivity"]["electrolyte_density"]["error_against_concentration"]
    at = {round(row["c_mol_per_L"]): 100 * row["ln_error"]["value"] for row in rows}
    quoted = f"{at[0]:+.1f} % without salt, {at[1]:+.1f} % at 1 M, {at[3]:+.1f} % at 3 M"
    assert quoted.replace("-", "−") in text
