"""The numbers quoted in docs/findings.md are the ones in results/*.json."""

import json
import math

import pytest

from ucmd_inverse import gradient, transport
from ucmd_inverse.snapshot import data_dir, manifest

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


def test_snapshot_commit(text) -> None:
    assert f"inputs from UnitcellMD at `{manifest()['commit'][:7]}`" in text


def test_transport_targets(results, text) -> None:
    m = results["transport"]["md_should_produce_1M_20C"]
    t_exp = results["transport"]["targets"]["landesfeind2019"]["1M_20C"]["inputs"]["t_plus"]
    m1 = results["transport"]["md_m1"]["onsager"]["results"]
    onsager = [
        ", ".join(pm(x[f"L0_{n}_SOL"], 2, 1e-37) for n in ("pp", "mm", "pm")) for x in (m, m1)
    ]
    ions = [f"{pm(x['sigma_plus'], 3)} / {pm(x['sigma_minus'], 3)} S/m" for x in (m, m1)]
    assert f"| κ | {pm(m['kappa'], 3)} S/m | {pm(m1['kappa'], 3)} S/m |" in text
    assert f"| t₊ | {pm(t_exp, 2)} | {pm(m1['t_plus_SOL'], 3)} |" in text
    assert f"| carried by Li⁺ / by PF₆⁻ | {ions[0]} | {ions[1]} |" in text
    assert f"(J m s)⁻¹ | {onsager[0]} | {onsager[1]} |" in text
    ratio = [pm(x["distinct_ratio_SOL"], 2) for x in (m, m1)]
    assert f"√(L⁰₊₊ L⁰₋₋) | {ratio[0]} | {ratio[1]} |" in text


def test_r1(results, text) -> None:
    r1 = results["transport"]["readings"]["R1"]
    assert (r1["outcome"], r1["evaluable"]) == ("not resolved", True)
    assert "**Which ion is worse (R1): not resolved.**" in text
    diff = r1["g_plus_minus_g_minus"]
    apart = abs(diff["value"]) / diff["sd"]
    assert f"g₊ − g₋ = {pm(diff, 2)}, only {apart:.2f} SD" in text
    assert not r1["robustness"]["outcome_changes"]  # "every variant reads the same"
    exp, md = r1["sd_from_experiment"], r1["sd_from_md"]
    assert f"Of the error of {diff['sd']:.2f}, the measurement alone gives {exp:.2f}" in text
    assert f"M1 alone {md:.2f}." in text
    other = r1["robustness"]["measured_band_as_2sd"]
    assert other["outcome"] == "PF6- has the larger gap"
    z = abs(other["g_plus_minus_g_minus"]["value"]) / other["g_plus_minus_g_minus"]["sd"]
    assert f"R1 would just name PF₆⁻ ({z:.2f} SD)" in text
    ions = results["transport"]["comparison_m1_1M_20C"]
    factor = math.exp(ions["g_minus"]["value"])
    assert f"by a factor of {factor:.1f} (ln: {pm(ions['g_minus'], 2)})" in text
    assert f"resolved (ln: {pm(ions['g_plus'], 2)})" in text


def test_reach_of_r1(results, text) -> None:
    r1 = results["transport"]["readings"]["R1"]
    primary = results["transport"]["targets"]["landesfeind2019"]["1M_20C"]["inputs"]["t_plus"]
    t_exp, sd_exp = primary["value"], primary["sd"]
    t_md, error = (r1["t_plus_SOL_MD"][k] for k in ("value", "sd"))
    reach = r1["reach_with_this_MD_error"]
    assert reach == transport.r1_reach(t_exp, sd_exp, error)
    above = reach["PF6-_named_if_t_plus_MD_in"][0]
    assert (
        f"With M1's error of {error:.3f}, R1 names PF₆⁻ only if M1's t₊ is above {above:.2f}"
        in text
    )
    # "cannot name Li⁺ at any value", and the limit of design.md section 7
    assert reach["Li+_named_if_t_plus_MD_in"] is None
    assert transport.r1_reach(t_exp, sd_exp, 0.016)["Li+_named_if_t_plus_MD_in"]
    assert transport.r1_reach(t_exp, sd_exp, 0.017)["Li+_named_if_t_plus_MD_in"] is None
    # "At 0.06 R1 would read the same", and the measurement that would settle it (section 4)
    assert transport.read_r1(t_exp, sd_exp, t_md, 0.06)["outcome"] == "not resolved"
    assert "below about 0.05." in text
    assert transport.read_r1(t_exp, 0.050, t_md, error)["outcome"] == "PF6- has the larger gap"
    assert transport.read_r1(t_exp, 0.052, t_md, error)["outcome"] == "not resolved"


def test_r8(results, text) -> None:
    r8 = results["gradient"]["readings"]["R8"]
    assert r8["outcome"] == "agrees" and '**The method works (R8): "agrees".**' in text
    errors = [100 * c["relative_error"] for c in r8["comparisons"]]
    apart = max(abs(c["difference_in_se"]) for c in r8["comparisons"])
    assert f"errors of {min(errors):.0f} to {max(errors):.0f} % (limit 25 %)" in text
    assert f"by at most {apart:.1f} combined SE (limit {gradient.LIMIT_R8})" in text


KNOBS = {
    "eps_carbonyl_C": "ε, carbonyl C",
    "eps_carbonyl_O": "ε, carbonyl O",
    "eps_ester_O": "ε, ester O",
    "eps_alkyl_C": "ε, alkyl C",
    "eps_H": "ε, H",
    "sigma_carbonyl_C": "σ, carbonyl C",
    "sigma_carbonyl_O": "σ, carbonyl O",
    "sigma_ester_O": "σ, ester O",
    "sigma_alkyl_C": "σ, alkyl C",
    "sigma_H": "σ, H",
    "charge_scale": "all charges × one factor",
    "q_carbonyl_C_from_O": "charge from O to C in C=O",
    "q_carbonyl_C_from_ester_O": "charge from ester O to carbonyl C",
    "q_alkyl_H_from_C": "charge from alkyl C to its H",
}


def test_r9(results, text) -> None:
    r9 = results["gradient"]["readings"]["R9"]
    assert tuple(KNOBS) == gradient.KNOBS
    for knob, name in KNOBS.items():
        reading = r9["knobs"][knob]
        off = " / ".join(f"{x:+.1f}" for x in reading["misfit_in_se"].values()).replace("-", "−")
        assert f"| {name} | {off} | {reading['outcome']} |" in text
    assert [len(names) for names in r9["outcome"].values()] == [7, 0, 7]
    assert (
        'Seven are ruled out as the only cause, seven are not resolved, none reads "possible".'
        in text
    )
    needed = (f"{r9['needed_change'][q]['value']:.3f}" for q in gradient.QUANTITIES)
    assert f"({' and '.join(needed)} in the logarithm)".replace("-", "−") in text
    # The limit for errors from 10 blocks, and who exceeds it at both points.
    assert 14 * transport.student_beyond(3.91, 9) == pytest.approx(0.05, abs=1e-3)
    far = [k for k in KNOBS if min(map(abs, r9["knobs"][k]["misfit_in_se"].values())) > 3.91]
    assert far == ["eps_ester_O", "sigma_H"]
    assert "only ε of the ester O and σ of H exceed that at both points" in text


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
