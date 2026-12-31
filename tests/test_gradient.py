"""Rules R8 and R9 of docs/design-i2.md, on made-up slopes; the study's own result is not used."""

import copy
import hashlib
import json
import math
import shutil
from statistics import NormalDist

import numpy as np
import pytest

from ucmd_inverse import gradient as gr
from ucmd_inverse import snapshot


def slope(rho: float, vap: float, relative: float = 0.05, correlation: float = 0.0) -> dict:
    s_rho, s_vap = relative * abs(rho) + 1e-4, relative * abs(vap) + 1e-4
    return {
        "dln_rho": {"value": rho, "se": s_rho},
        "dln_dh_vap": {"value": vap, "se": s_vap},
        "covariance": correlation * s_rho * s_vap,
        "correlation_V_dU": 0.5,
    }


def study(relative: float = 0.05, factor: float = 1.0) -> dict:
    """The study's file: all eps as in SC-7's map (times factor), sigma_H as a true single cause."""
    needed, explicit = gr.needed_change(), gr.map_slopes()
    known = snapshot.load(gr.MAP)["points"]
    points = {}
    for tag in gr.TAGS:
        g_rho, g_vap = (factor * explicit[tag][q]["value"] for q in gr.QUANTITIES)
        s = {k: slope(0.1, 0.1, relative) for k in gr.KNOBS}
        s |= {f"eps_{c}": slope(g_rho / 5, g_vap / 5, relative) for c in gr.CLASSES}
        s["sigma_H"] = slope(*(3 * needed[q]["value"] for q in gr.QUANTITIES), relative)
        for total, kind in (("all_eps", "eps_"), ("all_sigma", "sigma_")):
            sums = (sum(s[f"{kind}{c}"][q]["value"] for c in gr.CLASSES) for q in gr.QUANTITIES)
            s[total] = slope(*sums, relative)
        points[tag] = {"slopes": s, **{k: known[tag][k] for k in ("s_eps", "dh_vap_kjmol")}}
    return {
        "study": "2026-12-27_i2a-emc-gradient",
        "model": "M1",
        "system": "neat EMC",
        "T_K": 298.15,
        "molecules": 500,
        "units": "",
        "estimator": copy.deepcopy(gr.ESTIMATOR),
        "energy_check_sd": {str(k): 0.001 for k in range(12)},
        "provenance": {
            "umbrella_commit": None,
            "script_sha256": "0" * 64,
            "ucmd_analysis_version": "made up",
            "openmm_version": ["made up"],
            "inputs_sha256": {str(k): {} for k in range(12)},
        },
        "points": points,
    }


@pytest.fixture
def install(tmp_path, monkeypatch):
    """Put a made-up file into a copy of the data; None leaves it out."""
    root = tmp_path / "data"
    shutil.copytree(snapshot.data_dir(), root)
    monkeypatch.setenv("UCMD_INVERSE_DATA", str(root))

    def put(data: dict | None) -> None:
        path = root / "snapshot" / "MANIFEST.json"
        listed = json.loads(path.read_text("utf-8"))
        listed["files"].pop(gr.SLOPES, None)
        listed["optional_absent"] = [gr.SLOPES]
        if data is not None:
            raw = json.dumps(data).encode()
            target = root / "snapshot" / gr.SLOPES
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            entry = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            listed["files"][gr.SLOPES], listed["optional_absent"] = entry, []
        path.write_text(json.dumps(listed), "utf-8")

    return put


def test_without_the_study_nothing_is_read(install) -> None:
    install(None)
    readings = gr.run()["readings"]
    for rule in ("R8", "R9"):
        assert readings[rule] == {"outcome": "not evaluable", "missing_input": gr.SLOPES}


def test_map_slopes_are_those_of_the_design() -> None:
    """The table of design-i2.md section 5, and the derivative of numpy's own parabola."""
    text = (snapshot.data_dir().parent / "docs" / "design-i2.md").read_text("utf-8")
    slopes = gr.map_slopes()
    points = [snapshot.load(gr.MAP)["points"][t] for t in gr.TAGS]
    x = np.log([p["s_eps"] for p in points])
    for q, key, label in (
        ("dln_rho", "rho_g_cm3", "∂ln ρ/∂ln ε"),
        ("dln_dh_vap", "dh_vap_kjmol", "∂ln ΔH_vap/∂ln ε"),
    ):
        fit = np.polyder(np.poly1d(np.polyfit(x, np.log([p[key] for p in points]), 2)))
        for tag, at in zip(gr.TAGS, x, strict=True):
            assert slopes[tag][q]["value"] == pytest.approx(fit(at), rel=1e-9)
        cells = (f"{slopes[t][q]['value']:.3f} ± {slopes[t][q]['sd']:.3f}" for t in gr.TAGS)
        assert f"| {label} | {' | '.join(cells)} |" in text


def test_needed_change_is_that_of_the_design() -> None:
    needed = gr.needed_change()
    assert [round(needed[q]["value"], 3) for q in gr.QUANTITIES] == [-0.031, -0.299]
    assert needed["dln_dh_vap"]["sd"] == pytest.approx(1 / 40.5, rel=0.01)


@pytest.mark.parametrize(
    ("relative", "factor", "outcome"),
    [
        (0.05, 1.0, "agrees"),
        (0.05, 1.2, "agrees"),  # 3.3 SE, just inside the limit
        (0.05, 1.25, "disagrees"),  # 4 SE
        (0.05, 0.8, "disagrees"),
        (0.3, 1.0, "too noisy"),
        (0.3, 1.2, "too noisy"),
    ],
)
def test_r8(relative, factor, outcome) -> None:
    assert gr.rule_r8(study(relative, factor)["points"])["outcome"] == outcome


def test_limit_of_r8_gives_5_percent_with_errors_from_10_blocks() -> None:
    """Six comparisons, Student's t with 9 degrees of freedom; its density integrated here."""
    dof = gr.ESTIMATOR["liquid_blocks"] - 1
    norm = math.gamma((dof + 1) / 2) / (math.sqrt(dof * math.pi) * math.gamma(dof / 2))

    def six_two_sided_tails(limit: float) -> float:
        t = (np.arange(20000) + 0.5) * limit / 20000
        density = norm * (1 + t**2 / dof) ** (-(dof + 1) / 2)
        return 6 * (1 - 2 * float(density.mean()) * limit)

    assert six_two_sided_tails(gr.LIMIT_R8) == pytest.approx(0.05, abs=0.001)
    assert six_two_sided_tails(2.64) > 0.15  # the limit until 2026-12-27, meant to give 5 %
    assert f"{gr.LIMIT_R8} combined SE" in gr.rule_r8(study(0.05)["points"])["rule"]


def test_limit_of_r9_is_that_of_the_normal_distribution() -> None:
    assert pytest.approx(NormalDist().inv_cdf(1 - 0.05 / 28), abs=0.005) == gr.LIMIT_R9


def test_misfit_is_one_sd_in_repeats() -> None:
    """Slopes and targets drawn from their errors: the misfit of a true cause scatters by 1."""
    rng, needed = np.random.default_rng(1), gr.needed_change()
    d, e = (np.array([needed[q][k] for q in gr.QUANTITIES]) for k in ("value", "sd"))
    true, s = 3 * d, np.array([0.02, 0.09])
    cov = np.array([[s[0] ** 2, 0.6 * s[0] * s[1]], [0.6 * s[0] * s[1], s[1] ** 2]])
    z = []
    for _ in range(4000):
        g, t = rng.multivariate_normal(true, cov), rng.normal(d, e)
        knob = {q: {"value": g[k], "se": s[k]} for k, q in enumerate(gr.QUANTITIES)}
        change = {q: {"value": t[k], "sd": e[k]} for k, q in enumerate(gr.QUANTITIES)}
        z.append(gr.misfit(knob | {"covariance": cov[0, 1]}, change))
    assert np.std(z) == pytest.approx(1, abs=0.05)
    assert abs(np.mean(z)) < 0.05


def test_r9_names_the_knob_in_the_right_proportion() -> None:
    reading = gr.rule_r9(study(0.03)["points"], "agrees")
    assert reading["outcome"]["possible"] == ["sigma_H"]
    assert reading["knobs"]["all_eps"]["outcome"] == "ruled out as the only cause"
    assert "charge_scale" in reading["outcome"]["ruled out as the only cause"]
    assert sum(map(len, reading["outcome"].values())) == len(gr.KNOBS)


def test_r9_with_large_errors_resolves_nothing() -> None:
    """With 35 % errors the test would pass the slopes of all eps, which are known to be wrong."""
    knobs = gr.rule_r9(study(0.35)["points"], "agrees")["knobs"]
    assert knobs["sigma_H"]["outcome"] == "not resolved"
    assert knobs["all_eps"]["outcome"] == "not resolved"


def test_r9_needs_both_points() -> None:
    """Ruled out at eps x 1.00 but in proportion at x 0.85: not ruled out."""
    points = study(0.03)["points"]
    points["e100"]["slopes"]["sigma_H"] = slope(0.1, 0.4, 0.03)
    knob = gr.rule_r9(points, "agrees")["knobs"]["sigma_H"]
    assert abs(knob["misfit_in_se"]["e100"]) > 5 > 1 > abs(knob["misfit_in_se"]["e085"])
    assert knob["outcome"] == "possible"


@pytest.mark.parametrize("method", ["too noisy", "disagrees"])
def test_r9_is_silent_when_the_method_fails(method) -> None:
    reading = gr.rule_r9(study()["points"], method)
    assert reading["outcome"] == "not evaluated"
    assert "knobs" not in reading


def test_run_with_a_result(install) -> None:
    install(study(0.03))
    result = gr.run()
    assert result["readings"]["R8"]["outcome"] == "agrees"
    assert result["readings"]["R9"]["outcome"]["possible"] == ["sigma_H"]
    assert result["uses_model"] == [gr.MAP, gr.SLOPES]
    json.dumps(result, allow_nan=False)


def setter(*path, value):
    def edit(d):
        for key in path[:-1]:
            d = d[key]
        d[path[-1]] = value

    return edit


IN_KNOB = ("points", "e100", "slopes", "eps_H")


def lose_a_run(d):
    for part in (d["energy_check_sd"], d["provenance"]["inputs_sha256"]):
        part.pop("3")


@pytest.mark.parametrize(
    ("name", "damage"),
    [
        ("names", setter("model", value="M0")),
        ("names", setter("study", value="other")),
        ("names", setter("synthetic", value="yes")),
        ("estimator", setter("estimator", "skip_ps", value=0.0)),
        ("estimator", setter("estimator", "frames", "liquid", value=20)),
        ("provenance", setter("provenance", "script_sha256", value="")),
        ("provenance", lambda d: d["provenance"]["inputs_sha256"].pop("3")),
        ("energy check", lose_a_run),
        ("energy check", setter("energy_check_sd", "3", value=0.05)),
        ("energy check", setter("energy_check_sd", "3", value=float("nan"))),
        ("points", lambda d: d["points"].pop("e070")),
        ("points", setter("points", "e085", "dh_vap_kjmol", value=54.6)),
        ("knobs", lambda d: d["points"]["e100"]["slopes"].pop("eps_H")),
        ("numbers", setter(*IN_KNOB, "dln_rho", "value", value=float("nan"))),
        ("numbers", setter(*IN_KNOB, "dln_dh_vap", "se", value=0.0)),
        ("numbers", setter(*IN_KNOB, "covariance", value=1.0)),
        ("sums", setter("points", "e070", "slopes", "all_eps", "dln_rho", "value", value=0.9)),
    ],
)
def test_a_bad_file_is_refused_by_name(install, name, damage) -> None:
    data = copy.deepcopy(study())
    damage(data)
    install(data)
    with pytest.raises(ValueError, match=f"refused, check '{name}'"):
        gr.run()
