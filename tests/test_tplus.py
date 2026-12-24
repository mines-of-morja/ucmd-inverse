"""t₊ and L_ij of M1 (study 2026-12-24_m1-tplus-v2), on a synthetic result with a known answer.

The synthetic file is built here from chosen L_ij and exists only in pytest's temporary folder. Its
κ per run is the one of V-2, because the code compares the two. The builder uses plain matrix
arithmetic, never the helpers it tests.
"""

import copy
import hashlib
import json
import math
import shutil

import numpy as np
import pytest

from ucmd_inverse import cli, snapshot
from ucmd_inverse import transport as tr
from ucmd_inverse.constants import E_CHARGE_C

E2 = E_CHARGE_C**2
OMEGA = np.array([0.00577, 0.12053])  # Li+, PF6-; near 1 M
OMEGA_0 = 1 - OMEGA.sum()
TO_SOL = np.eye(2) + np.outer([1, 1], OMEGA) / OMEGA_0  # A11 section 2
# Scatter over the runs; each sums to zero, so the pooled values are exactly the chosen ones.
PATTERN = np.array([1, -1, 2, -2, 1, -1, 0]) / 2
PATTERN_PM = np.array([1, 1, -2, 1, 0, -2, 1]) / 20


def entry(value, se):
    return {"value": float(value), "se": float(se)}


def ratio_of_means(l_com):
    """Every pooled quantity from (n, 2, 2) barycentric L of n runs."""
    mean = l_com.mean(axis=0)
    out = {}
    for frame, m in (("COM", mean), ("SOL", TO_SOL @ mean @ TO_SOL.T)):
        total = m[0, 0] + m[1, 1] - 2 * m[0, 1]
        out |= {f"L_pp_{frame}": m[0, 0], f"L_mm_{frame}": m[1, 1], f"L_pm_{frame}": m[0, 1]}
        out[f"t_plus_{frame}"] = (m[0, 0] - m[0, 1]) / total
    out["kappa_S_per_m"] = E2 * total
    out["sigma_plus_SOL_S_per_m"] = E2 * (m[0, 0] - m[0, 1])
    out["sigma_minus_SOL_S_per_m"] = E2 * (m[1, 1] - m[0, 1])
    return out


def pooled(l_com):
    n = len(l_com)
    full = ratio_of_means(l_com)
    loo = [ratio_of_means(np.delete(l_com, i, axis=0)) for i in range(n)]
    out = {}
    for key, value in full.items():
        x = np.array([d[key] for d in loo])
        out[key] = entry(value, math.sqrt((n - 1) / n * ((x - x.mean()) ** 2).sum()))
    return out


def study(t_sol: float, scatter: float, l_pm_com: float = 2e36) -> dict:
    """The contract's file for an M1 with this t₊^SOL, its scatter over runs, and one L₊₋^COM."""
    v2 = snapshot.load(tr.V2)["runs"]
    lam = np.array([r["kappa"] for r in v2]) / E2
    # S+ in the solvent frame, then to the barycentric one: t_COM = w0 t_SOL + w-.
    s_plus = OMEGA_0 * (t_sol * lam + scatter * PATTERN * lam.mean()) + OMEGA[1] * lam
    l_pm = l_pm_com * (1 + PATTERN_PM)
    l_com = np.array(
        [
            [[s + pm, pm], [pm, total - s + pm]]
            for s, pm, total in zip(s_plus, l_pm, lam, strict=True)
        ]
    )
    runs = []
    for r, m in zip(v2, l_com, strict=True):
        q = ratio_of_means(m[None])
        keys = ("L_pp_COM", "L_mm_COM", "L_pm_COM", "kappa_S_per_m", "t_plus_COM", "t_plus_SOL")
        runs.append(
            {
                "run": r["run"],
                "size": r["size"],
                "n_atoms": r["n_atoms"],
                "analysed_ps": r["analysed_ps"],
                "trajectory_sha256": "0" * 64,
                "kappa_v2_S_per_m": r["kappa"],
                "kappa_NE_S_per_m": {"mean": 0.5, "sem": 0.01},
                **{k: {"mean": float(q[k]), "sem": abs(float(q[k])) / 3} for k in keys},
            }
        )
    sizes = np.array([r["size"] for r in v2])
    keep = np.array([not r["run"].endswith("/m1_1x_s3") for r in v2])
    ratios = [r["t_plus_SOL"]["mean"] for r in runs]
    without = pooled(l_com[keep])
    return {
        "study": "2026-12-24_m1-tplus-v2",
        "model": "M1",
        "system": "LiPF6 in EC:EMC 3:7 w:w",
        "T_K": 293.15,
        "c_mol_per_L": 0.9933,
        "estimator": {
            "skip_ps": 500.0,
            "blocks": 5,
            "fit_window_fraction": [0.1, 0.5],
            "charges": "formal",
            "pooling": "ratio of means over runs, jackknife over runs",
        },
        "provenance": {
            "ucmd_analysis_version": "synthetic",
            "ucmd_analysis_commit": None,
            "umbrella_commit": None,
        },
        "omega_minus": float(OMEGA[1]),
        "omega_0": float(OMEGA_0),
        "runs": runs,
        "pooled": {**pooled(l_com), "kappa_NE_S_per_m": entry(0.5, 0.01), "n_runs": 7},
        "variants": {
            "mean_of_ratios": {
                "t_plus_SOL": entry(np.mean(ratios), np.std(ratios, ddof=1) / 7**0.5)
            },
            "without_m1_1x_s3": {k: without[k] for k in ("t_plus_SOL", "kappa_S_per_m")},
        },
        "by_size": {
            s: {
                "t_plus_SOL": pooled(l_com[sizes == s])["t_plus_SOL"],
                "n_runs": int((sizes == s).sum()),
            }
            for s in ("1x", "2x", "8x")
        },
    }


@pytest.fixture
def data_copy(tmp_path, monkeypatch):
    """A copy of the committed data without the study's result, whatever the commit holds."""
    root = tmp_path / "data"
    shutil.copytree(snapshot.data_dir(), root)
    path = root / "snapshot" / "MANIFEST.json"
    listed = json.loads(path.read_text("utf-8"))
    listed["files"].pop(tr.TPLUS, None)
    listed["optional_absent"] = [tr.TPLUS]
    path.write_text(json.dumps(listed), "utf-8")
    (root / "snapshot" / tr.TPLUS).unlink(missing_ok=True)
    monkeypatch.setenv("UCMD_INVERSE_DATA", str(root))
    return root


@pytest.fixture
def install(data_copy):
    """Put a file in place of the study's result, listed with its hash."""

    def put(data: dict) -> None:
        raw = json.dumps(data).encode()
        target = data_copy / "snapshot" / tr.TPLUS
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        path = data_copy / "snapshot" / "MANIFEST.json"
        listed = json.loads(path.read_text("utf-8"))
        listed["files"][tr.TPLUS] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        listed["optional_absent"] = []
        path.write_text(json.dumps(listed), "utf-8")

    return put


def r1_of(result: dict) -> dict:
    return result["readings"]["R1"]


# --- the reading -------------------------------------------------------------------------------


def test_absent_result_is_named_and_r1_stays_open(data_copy) -> None:
    assert tr.model_onsager() is None
    result = tr.run()
    r1 = r1_of(result)
    assert (r1["outcome"], r1["evaluable"]) == ("not evaluable", False)
    assert r1["missing_input"] == tr.TPLUS
    assert "onsager" not in result["md_m1"]
    assert result["comparison_m1_1M_20C"]["g_plus"]["value"] is None


def test_listed_but_missing_result_raises(install, data_copy) -> None:
    install(study(0.6, 0.05))
    (data_copy / "snapshot" / tr.TPLUS).unlink()
    with pytest.raises(snapshot.SnapshotError, match="listed in the manifest but missing"):
        tr.run()


def test_r1_names_the_anion(install) -> None:
    install(study(0.6, 0.05))
    result = tr.run()
    r1 = r1_of(result)
    assert r1["outcome"] == "PF6- has the larger gap"
    # By hand: ln(0.16/0.84) - ln(0.6/0.4) = -1.658228 - 0.405465.
    assert r1["g_plus_minus_g_minus"]["value"] == pytest.approx(-2.063693, abs=1e-6)
    assert r1["sd_from_experiment"] == pytest.approx(0.1 / (0.16 * 0.84), rel=1e-9)
    assert r1["sd_from_md"] == pytest.approx(r1["t_plus_SOL_MD"]["sd"] / 0.24, rel=1e-9)
    assert not r1["robustness"]["outcome_changes"]
    assert "the same in every variant" in r1["robustness"]["statement"]
    assert "missing_input" not in r1

    m1 = result["comparison_m1_1M_20C"]
    # By hand, kappa 0.839791 measured and 0.347293 in V-2: ln(0.134367/0.208376) for Li+,
    # ln(0.705424/0.138917) for PF6-.
    assert m1["g_plus"]["value"] == pytest.approx(-0.438772, abs=1e-5)
    assert m1["g_minus"]["value"] == pytest.approx(1.624921, abs=1e-5)


def test_r1_names_the_cation(install) -> None:
    install(study(0.02, 0.01))
    result = tr.run()
    r1 = r1_of(result)
    assert r1["outcome"] == "Li+ has the larger gap"
    # By hand: ln(0.16/0.84) - ln(0.02/0.98) = -1.658228 + 3.891820.
    assert r1["g_plus_minus_g_minus"]["value"] == pytest.approx(2.233592, abs=1e-6)
    gaps = result["comparison_m1_1M_20C"]
    assert gaps["g_plus"]["value"] - gaps["g_minus"]["value"] == pytest.approx(2.233592, abs=1e-6)


def test_r1_not_resolved_and_its_reach(install) -> None:
    install(study(0.3, 0.15))
    r1 = r1_of(tr.run())
    assert (r1["outcome"], r1["evaluable"]) == ("not resolved", True)
    assert r1["t_plus_exp_minus_MD"]["value"] == pytest.approx(-0.14, abs=1e-9)
    # With this MD error no value of t+ could have named Li+; the output has to say so.
    assert r1["reach_with_this_MD_error"]["Li+_named_if_t_plus_MD_in"] is None
    assert r1["reach_with_this_MD_error"]["PF6-_named_if_t_plus_MD_in"][0] > 0.45


def test_reach_is_where_the_reading_changes() -> None:
    low, high = tr.r1_reach(0.16, 0.1, 0.01)["Li+_named_if_t_plus_MD_in"]
    assert 0 < low < high < 0.0413  # an error-free MD: below 0.0412
    outcomes = [tr.read_r1(0.16, 0.1, t, 0.01)["outcome"] for t in (low - 1e-3, low, high)]
    assert outcomes == ["not resolved", "Li+ has the larger gap", "Li+ has the larger gap"]
    assert tr.read_r1(0.16, 0.1, high + 1e-3, 0.01)["outcome"] == "not resolved"


@pytest.mark.parametrize(
    ("t_sol", "ion", "gone", "kept"),
    [(-0.05, "Li+", "g_plus", "g_minus"), (1.05, "PF6-", "g_minus", "g_plus")],
)
def test_no_logarithm_no_reading(install, t_sol, ion, gone, kept) -> None:
    install(study(t_sol, 0.05))
    result = tr.run()
    r1 = r1_of(result)
    assert (r1["outcome"], r1["evaluable"]) == ("not evaluable", False)
    assert r1["g_plus_minus_g_minus"] is None
    assert ion in r1["reason"]
    assert "missing_input" not in r1
    # What does exist is still reported.
    assert r1["t_plus_exp_minus_MD"]["value"] == pytest.approx(0.16 - t_sol, abs=1e-9)
    gaps = result["comparison_m1_1M_20C"]
    assert gaps[gone]["value"] is None
    assert math.isfinite(gaps[kept]["value"])
    json.dumps(result, allow_nan=False)


def test_variants_that_change_the_outcome_are_named(install) -> None:
    data = study(0.6, 0.05)
    data["variants"]["without_m1_1x_s3"]["t_plus_SOL"] = entry(0.25, 0.05)
    data["by_size"]["8x"]["t_plus_SOL"] = entry(-0.1, 0.05)
    install(data)
    r1 = r1_of(tr.run())
    assert r1["outcome"] == "PF6- has the larger gap"  # the pooled value stays the headline
    robust = r1["robustness"]
    assert robust["outcome_changes"]
    assert "without_m1_1x_s3: not resolved" in robust["statement"]
    assert "only_size_8x: not evaluable" in robust["statement"]
    assert "only_size_2x" not in robust["statement"]
    assert robust["variants"]["only_size_8x"]["md_degrees_of_freedom"] == 1


def test_the_other_reading_of_the_measured_band_is_kept_apart(install) -> None:
    """t₊ = 0.33: |g₊ − g₋| = 0.950 is 1.3 SD with the band ±0.1 as 1 SD, 2.4 SD as 2 SD."""
    install(study(0.33, 0.11))
    robust = r1_of(tr.run())["robustness"]
    assert not robust["outcome_changes"]
    band = robust["measured_band_as_2sd"]
    assert (band["outcome_changes"], band["outcome"]) == (True, "PF6- has the larger gap")


def test_two_sd_with_few_runs() -> None:
    # Tables of Student's t: P(|t| > 2) is 0.2952 for 1, 0.0924 for 6 degrees of freedom, 0.0455 for
    # the normal; the 5 % point for 6 is 2.4469.
    assert tr.student_beyond(2, 1) == pytest.approx(0.295167, abs=1e-6)
    assert tr.student_beyond(2, 6) == pytest.approx(0.092426, abs=1e-6)
    assert tr.student_beyond(2.446912, 6) == pytest.approx(0.05, abs=1e-6)
    assert tr.student_beyond(2, 1e9) == pytest.approx(0.0455003, abs=1e-6)
    equal = tr.two_sd_rule({"evaluable": True, "sd_from_md": 0.3, "sd_from_experiment": 0.3}, 7)
    assert equal["effective_degrees_of_freedom"] == pytest.approx(24)  # 6 (1 + 1)^2
    assert equal["relative_error_of_the_md_error"] == pytest.approx(0.288675, abs=1e-6)


# --- the comparison ----------------------------------------------------------------------------


def test_comparison_by_hand(install) -> None:
    """One M1 with round solvent-frame numbers, followed through to Đ_ij."""
    install(study(0.4, 0.05, l_pm_com=3e36))
    result = tr.run()
    rows = result["comparison_m1_1M_20C"]["onsager_against_targets"]
    lam = 0.3472933766475033 / E2  # mean kappa of V-2
    s_plus, s_minus = 0.4 * lam, 0.6 * lam
    # A11: J0_i = J_i + X with X = p J_+ + m J_-, so L0_+- = <J_+ J_-> + <(J_+ + J_-) X> + <X X>.
    p, m = OMEGA / OMEGA_0
    s_com = (OMEGA_0 * 0.4 + OMEGA[1]) * lam
    l_pp, l_mm, l_pm = s_com + 3e36, lam - s_com + 3e36, 3e36
    want_pm = (
        l_pm
        + p * l_pp
        + m * l_pm
        + p * l_pm
        + m * l_mm
        + (p * p * l_pp + 2 * p * m * l_pm + m * m * l_mm)
    )
    got = {k: rows[k]["M1"]["value"] for k in rows}
    assert got["L0_pm_SOL"] == pytest.approx(want_pm, rel=1e-9)
    assert got["L0_pp_SOL"] == pytest.approx(s_plus + want_pm, rel=1e-9)
    assert got["L0_mm_SOL"] == pytest.approx(s_minus + want_pm, rel=1e-9)
    assert got["sigma_plus"] == pytest.approx(0.4 * 0.3472933766, rel=1e-8)
    ratio = want_pm / math.sqrt((s_plus + want_pm) * (s_minus + want_pm))
    assert got["distinct_ratio_SOL"] == pytest.approx(ratio, rel=1e-9)
    # t+ = D+0/(D+0 + D-0), and 1/kappa = kT/(c_T e^2) (1/D+- + c0 t-/(c D-0)).
    d_p0, d_m0, d_pm = (got[f"D_SM_{k}"] for k in tr.SM_PAIRS)
    assert d_p0 / (d_p0 + d_m0) == pytest.approx(0.4, rel=1e-9)
    onsager = result["md_m1"]["onsager"]
    c, c0 = onsager["c_mol_per_L"], onsager["c0_mol_per_L"]
    kt_per_e2 = 1.380649e-23 * 293.15 / ((c0 + 2 * c) * 6.02214076e26 * E2)
    assert 1 / got["kappa"] == pytest.approx(
        kt_per_e2 * (1 / d_pm + c0 * 0.6 / (c * d_m0)), rel=1e-9
    )
    # M(PF6) = 144.96, one mole of EC:EMC 3:7 w:w weighs 1/(0.3/88.06 + 0.7/104.10) = 98.72 g.
    assert c0 == pytest.approx(0.9933 * OMEGA_0 / OMEGA[1] * 144.96 / 98.72, rel=1e-3)


def test_rows_hold_the_difference_and_both_errors(install) -> None:
    install(study(0.4, 0.05))
    result = tr.run()
    target = result["md_should_produce_1M_20C"]
    rows = result["comparison_m1_1M_20C"]["onsager_against_targets"]
    assert {"kappa", "t_plus_SOL", "sigma_plus", "L0_pm_SOL", "D_SM_plus_minus"} <= set(rows)
    for name, row in rows.items():
        if name.startswith("D_SM_"):
            assert "resolved" in row["M1"]
            continue
        diff = row["target_minus_M1"]
        assert diff["value"] == pytest.approx(row["target"]["value"] - row["M1"]["value"])
        assert diff["sd"] ** 2 == pytest.approx(row["target"]["sd"] ** 2 + row["M1"]["sd"] ** 2)
    assert rows["L0_pp_SOL"]["target"]["value"] == target["L0_pp_SOL"]["value"]


def test_errors_of_derived_quantities_are_the_jackknife(install) -> None:
    data = study(0.4, 0.05)
    install(data)
    model = tr.model_onsager()["results"]
    per_run = np.array(
        [[r[f"L_{n}_COM"]["mean"] for n in ("pp", "mm", "pm")] for r in data["runs"]]
    )
    loo = []
    for i in range(7):
        pp, mm, pm = np.delete(per_run, i, axis=0).mean(axis=0)
        sol = TO_SOL @ np.array([[pp, pm], [pm, mm]]) @ TO_SOL.T
        loo.append(sol[0, 1] / math.sqrt(sol[0, 0] * sol[1, 1]))
    want = math.sqrt(6 / 7 * sum((x - np.mean(loo)) ** 2 for x in loo))
    assert model["distinct_ratio_SOL"]["sd"] == pytest.approx(want, rel=1e-9)


def test_unphysical_l_leaves_out_stefan_maxwell_and_says_so(install) -> None:
    """L₊₋^COM far below zero makes L indefinite; t₊ and R1 do not need it to be definite."""
    install(study(0.6, 0.05, l_pm_com=-6e36))
    result = tr.run()
    assert "not positive definite" in result["md_m1"]["onsager"]["not_reported"]
    assert (
        "inverse_D_SM_plus_minus" not in result["comparison_m1_1M_20C"]["onsager_against_targets"]
    )
    assert r1_of(result)["outcome"] == "PF6- has the larger gap"


def test_present_result_is_sourced_strict_json(install) -> None:
    install(study(0.6, 0.05))
    result = cli.compute("transport")
    text = json.dumps(result, allow_nan=False)
    assert tr.TPLUS in result["uses_model"]
    assert text == json.dumps(cli.compute("transport"), allow_nan=False)
    used = {*result["uses_experiment"], *result["uses_model"], "iupac_atomic_weights", tr.TARGETS}

    def walk(node):
        if isinstance(node, dict):
            if "value" in node and "sources" in node:
                assert {"sd", "unit"} <= set(node)
                assert set(node["sources"]) <= used
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(result)


# --- refusals ----------------------------------------------------------------------------------


def swap_frames(d):
    for n in ("pp", "mm", "pm"):
        p = d["pooled"]
        p[f"L_{n}_COM"], p[f"L_{n}_SOL"] = p[f"L_{n}_SOL"], p[f"L_{n}_COM"]


def shift_sol_l(d):
    """κ and t₊ keep their values under a common shift of L; only the frame relation sees it."""
    for n in ("pp", "mm", "pm"):
        d["pooled"][f"L_{n}_SOL"]["value"] += 1e36


def flip_l_pm(d):
    for r in d["runs"]:
        r["L_pm_COM"]["mean"] *= -1
    for frame in ("COM", "SOL"):
        d["pooled"][f"L_pm_{frame}"]["value"] *= -1


def standard_deviation_for_se(d):
    for v in d["pooled"].values():
        if isinstance(v, dict):
            v["se"] *= 7**0.5


def other_kappa(d):
    """A run with 2 % more of every L: consistent in itself, but not the κ of V-2."""
    r = d["runs"][3]
    for key in ("L_pp_COM", "L_mm_COM", "L_pm_COM", "kappa_S_per_m"):
        r[key]["mean"] *= 1.02


def setter(*path, value):
    def edit(d):
        for key in path[:-1]:
            d = d[key]
        d[path[-1]] = value

    return edit


REFUSALS = [
    ("contract names", setter("model", value="M0")),
    ("contract names", setter("study", value="2026-11-28_box-size-1M")),
    ("contract names", setter("system", value="LiPF6 in EC:DMC")),
    ("contract names", setter("synthetic", value="made up for a test")),
    ("estimator", setter("estimator", "charges", value="scaled")),
    ("estimator", setter("estimator", "skip_ps", value=0.0)),
    ("contract numbers", setter("pooled", "t_plus_SOL", "value", value=float("nan"))),
    ("contract numbers", setter("pooled", "t_plus_SOL", "se", value=0.0)),
    ("contract numbers", setter("by_size", value={})),
    ("contract numbers", lambda d: d["pooled"].pop("L_pm_SOL")),
    ("provenance", setter("provenance", value=None)),
    ("temperature", setter("T_K", value=298.15)),
    ("concentration", setter("c_mol_per_L", value=1.05)),
    ("mass fractions", setter("omega_minus", value=0.0058)),
    ("kappa from L", flip_l_pm),
    ("kappa from L", setter("pooled", "kappa_S_per_m", "value", value=0.36)),
    ("t+ from L", swap_frames),
    ("t+ frames", setter("runs", 2, "t_plus_SOL", "mean", value=0.7)),
    ("L frames", shift_sol_l),
    ("partial conductivities", setter("pooled", "sigma_plus_SOL_S_per_m", "value", value=0.1)),
    ("runs", lambda d: d["runs"].pop()),
    ("runs", lambda d: d["runs"].reverse()),
    ("runs", setter("by_size", "2x", "n_runs", value=3)),
    ("kappa of V-2", other_kappa),
    ("kappa of V-2", setter("runs", 0, "kappa_v2_S_per_m", value=0.3)),
    ("kappa of V-2", setter("variants", "without_m1_1x_s3", "kappa_S_per_m", "value", value=0.35)),
    ("pooling", standard_deviation_for_se),
]


@pytest.fixture(scope="module")
def good_study() -> dict:
    return study(0.6, 0.05)


@pytest.mark.parametrize(("check", "damage"), REFUSALS)
def test_a_file_that_fails_a_check_is_refused_by_name(install, good_study, check, damage) -> None:
    data = copy.deepcopy(good_study)
    damage(data)
    install(data)
    with pytest.raises(ValueError, match=rf"refused, check '{check.replace('+', '[+]')}'"):
        tr.model_onsager()


def test_pooling_weighted_by_size_is_refused(install, good_study) -> None:
    """Weights by box size keep every relation inside the file; only the runs give them away."""
    data = copy.deepcopy(good_study)
    flat = [[r[f"L_{n}_COM"]["mean"] for n in ("pp", "pm", "pm", "mm")] for r in data["runs"]]
    m = np.array(flat).reshape(-1, 2, 2)
    weights = np.array([r["n_atoms"] for r in data["runs"]], dtype=float)
    mean = np.average(m, axis=0, weights=weights)
    for key, value in ratio_of_means(mean[None]).items():
        data["pooled"][key]["value"] = float(value)
    install(data)
    with pytest.raises(ValueError, match="refused, check 'pooling'"):
        tr.model_onsager()


def test_frame_transformation_against_the_matrix_form() -> None:
    com = np.array([[1.3, 0.4], [0.4, 2.8]])
    sol = TO_SOL @ com @ TO_SOL.T
    got = tr.sol_from_com(com[0, 0], com[1, 1], com[0, 1], *OMEGA)
    assert got == pytest.approx((sol[0, 0], sol[1, 1], sol[0, 1]), rel=1e-12)
