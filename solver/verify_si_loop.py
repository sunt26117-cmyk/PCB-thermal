"""Directed PCB mutual-inductance regression. Add --bldc for the real Gerbers.

No physical closure or receiver on the external harness is inferred here.
"""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import shapely as s

from signal_integrity import loop_inductance as loop


def fixture():
    # Two rectangular loops share a copper return rail. Reversing a complete
    # loop reverses both its outgoing and its return current distribution.
    nets = {}
    pins = {}
    for name, y in zip(("A", "B", "R"), (1., 3., 7.)):
        nets[name] = [s.box(1, y-.45, 19, y+.45)]
        pins[name] = [dict(id=name+str(i), x=x, y=y, layer=0)
                      for i, x in enumerate((2., 18.))]
    board = dict(width_mm=20., height_mm=8., nets=nets, pins=pins,
                 vias={k: [] for k in nets}, via_layers={k: [] for k in nets})

    def path(name):
        return dict(net=name, start=name+"0", end=name+"1", return_start="R1", return_end="R0")

    cfg = dict(source=path("A"), victim=path("B"), reference="R",
               assume_closure=True, mesh_mm=.5)
    return dict(cu=[35.], plate=20., thick=1.6), board, cfg


def reverse(row):
    return dict(row, start=row["end"], end=row["start"],
                return_start=row["return_end"], return_end=row["return_start"])


def validate(result):
    json.dumps(result, allow_nan=False)
    assert result["status"] == "estimated", result
    assert result["convergence"]["relative_change"] <= .25
    assert result["convergence"]["reciprocity_error_nH"] <= 1e-8
    study = result["closure_sensitivity"]
    assert study["heights_mm"] == [.5, 1., 1.5]
    positions = {(r["source_height_mm"], r["victim_height_mm"]): r for r in study["cases"]}
    assert len(positions) == len(study["cases"]) == 9
    nominal = positions[1., 1.]
    assert nominal["mutual_nH"] == result["mutual_nH"]
    assert nominal["closure_terms_nH"] == result["closure_terms_nH"]
    board = nominal["fine_nH"] - nominal["closure_terms_nH"]
    for case in study["cases"]:
        assert case["reciprocity_error_nH"] < 1e-8
        assert math.isclose(case["fine_nH"] - case["closure_terms_nH"], board, abs_tol=1e-10)
        assert (case["status"] == "estimated") == (case["mutual_nH"] is not None)
    for path in (result["source"], result["victim"]):
        assert path["closure_error_A_mm"] < 1e-4
        for part in ("outgoing", "return_path"):
            assert path[part]["kcl_error_A"] <= 1e-7
            assert path[part]["drive_mOhm"] > 0
    return result["mutual_nH"]


def analytic():
    # Two parallel current filaments, checked independently by Gauss quadrature.
    left = np.array([[0., 0., -.4, 2., 1., .1, 0.]])
    right = np.array([[0., 1., .3, 2.1, .5, .1, 1.]])
    p, w = np.polynomial.legendre.leggauss(48)
    dist = (.8 + 1.2*p[:, None]) - (1.2+.9*p[None, :])
    expected = .5 * 1.2 * .9 * (w @ (1./np.hypot(1., dist)) @ w)
    for sign in (1., -1.):
        m, link = loop._parallel(left, right)
        assert math.isclose(m, sign*expected, rel_tol=1e-12) and link == m
        right[0, [2, 3]] = right[0, [3, 2]]
    print("PASS finite parallel filaments, sign and external term")

    # Include two different board faces and a fixed barrel. Rebuild each
    # pair of vertical conductors directly, without using the sweep masks.
    def leads(height, x):
        return np.array([[x, 0., 0., 1.2, .3, .1, 0.],
                         [x, 2., 0., -.02-height, 1., .2, 1.],
                         [x, 3., 1.22+height, 1.2, 1., .2, 1.]])

    heights = np.array([[0., 1.2, -.02-h, 1.22+h] for h in loop._HEIGHTS])
    actual, external = loop._axial_sweep(leads(1., 0.), leads(1., 2.), heights)
    for i, ha in enumerate(loop._HEIGHTS):
        for j, hb in enumerate(loop._HEIGHTS):
            ref = loop._parallel(leads(ha, 0.), leads(hb, 2.))
            np.testing.assert_allclose([actual[i, j], external[i, j]], ref, rtol=0., atol=1e-13)
    print("PASS axial height sweep against nine independent assemblies")


def synthetic():
    d, board, cfg = fixture()
    src, dst = cfg["source"], cfg["victim"]

    def solve(a, b):
        result = loop.estimate(d, board, dict(cfg, source=a, victim=b))
        validate(result)
        return np.array([r["fine_nH"] for r in result["closure_sensitivity"]["cases"]]).reshape(3, 3)

    with patch.object(loop, "_path", wraps=loop._path) as path:
        m = solve(src, dst)
        assert path.call_count == 8  # Two meshes, two loops, two copper paths.
    assert m[1, 1] > 0 and np.ptp(m) > 1.
    for a, b, sign in ((dst, src, 1), (reverse(src), dst, -1),
                       (src, reverse(dst), -1), (reverse(src), reverse(dst), 1)):
        np.testing.assert_allclose(solve(a, b), sign*(m.T if a == dst else m), atol=1e-8, rtol=1e-8)
    print("PASS reciprocal and reversed complete loops", m[1, 1], "nH")

    def refused(**options):
        val = loop.estimate(d, board, dict(cfg, **options))
        assert val["status"] == "unavailable" and val["mutual_nH"] is None and val["warnings"], val
        json.dumps(val, allow_nan=False)
        return val["warnings"][-1]

    with patch.object(loop, "_evaluate", side_effect=AssertionError("unexpected solve")):
        for value in (False, None, "true", 1):
            refused(assume_closure=value)
        refused(reference="A")
        refused(victim=src)
        refused(source=dict(src, start="R0"))
        refused(source=dict(src, start="A1"))
        refused(mesh_mm=.01)
        with patch.object(loop.g.memory, "check_desktop_budget", return_value=(False, {})):
            assert "预算" in refused()
    def evaluation(matrix):
        return matrix, np.zeros_like(matrix), np.zeros_like(matrix), {}, {}

    base = np.full((3, 3), 2.)
    with patch.object(loop, "_evaluate", side_effect=[evaluation(base), evaluation(-base)]):
        assert "符号" in refused()
    # A sign change outside the nominal case is a diagnostic. A failed
    # variation cannot replace the original estimate or inflate its spread.
    coarse, fine = base.copy(), base.copy()
    coarse[0, 1] = fine[0, 1] = -1.
    fine[1, 2] = 20.
    coarse[2, 2] = fine[2, 2] = -1e-12
    with patch.object(loop, "_evaluate", side_effect=[evaluation(coarse), evaluation(fine)]):
        report = loop.estimate(d, board, cfg)
    assert report["mutual_nH"] == 2. and report["status"] == "estimated"
    study = report["closure_sensitivity"]
    assert study["resolved_count"] == 7 and study["sign_change"] and study["max_shift_nH"] == 3.
    assert sum(c["mutual_nH"] is None for c in study["cases"]) == 2
    assert any("变号" in w for w in report["warnings"])
    assert not loop._sensitivity(base, fine, base, base)[1]["sign_change"]
    print("PASS unconfirmed closure, invalid endpoints, budget and inconsistent signs rejected")


def overlapping_paths():
    # Parallel rails with only 0.7 mm of overlap along the current axis.
    # Tilting the balance between the end leads and the shared return changes M's sign.
    d, board, cfg = fixture()
    cfg["mesh_mm"] = .25
    board["pins"]["A"][1]["x"] = 10.
    board["pins"]["B"][0]["x"] = 9.3
    board["pins"]["R"].extend([dict(id="R2", x=10., y=7., layer=0),
                               dict(id="R3", x=9.3, y=7., layer=0)])
    cfg["source"]["return_start"] = "R2"
    cfg["victim"]["return_end"] = "R3"
    result = loop.estimate(d, board, cfg)
    m = validate(result)
    study = result["closure_sensitivity"]
    assert study["sign_change"] and m < 0
    case = next(c for c in study["cases"] if c["source_height_mm"] == .5 and c["victim_height_mm"] == 1.5)
    assert case["mutual_nH"] > 0 and case["coarse_nH"] > 0
    assert any("变号" in w for w in result["warnings"])
    print("PASS partial overlap changes polarity with closure height", m, case["mutual_nH"], "nH")


def series_paths():
    d, board, cfg = fixture()
    # Split the old B rail and place the resistor contacts on opposite banks.
    board["nets"]["B"] = [s.box(1., 2.55, 9.8, 3.45)]
    board["nets"]["E"] = [s.box(10.2, 2.55, 19., 3.45)]
    board["pins"]["B"][1].update(id="R7_1", x=9.5)
    board["pins"]["E"] = [dict(id="R7_2", x=10.5, y=3., layer=0),
                          dict(id="E1", x=18., y=3., layer=0)]
    board["vias"]["E"], board["via_layers"]["E"] = [], []
    bridge = dict(pad="R7_1", other_pad="R7_2", other_net="E")
    victim = dict(cfg["victim"], end="E1", bridge=bridge)
    request = dict(cfg, victim=victim)
    # A flag supplied in manual JSON cannot authorize a component-free hop.
    assert loop.estimate(d, board, dict(request, allow_bridge=True))["status"] == "unavailable"
    with patch.object(loop, "_path", wraps=loop._path) as path:
        report = loop.estimate(d, board, request, allow_bridge=True)
        mutual = validate(report)
        assert path.call_count == 10
    result = report["victim"]
    assert result["outgoing"]["net"] == "B" and result["outgoing_after"]["net"] == "E"
    assert result["outgoing_after"]["drive_mOhm"] > 0 and result["outgoing_after"]["kcl_error_A"] < 1e-7
    assert result["assumed_links"][-1] == dict(start="R7_1", end="R7_2", layer=0, span_mm=1.)
    reversed_victim = dict(reverse(victim), net="E", bridge=dict(pad="R7_2", other_pad="R7_1", other_net="B"))
    rev = loop.estimate(d, board, dict(cfg, victim=reversed_victim), allow_bridge=True)
    assert math.isclose(validate(rev), -mutual, abs_tol=1e-8)
    for change in (dict(end="B0"), dict(start="R7_1"), dict(end="R7_2"),
                   dict(bridge=dict(bridge, other_net="B")), dict(bridge=dict(bridge, pad="R7_2")),
                   dict(bridge=dict(bridge, other_pad=dict(layer=0, x=10.5, y=3.)))):
        bad = loop.estimate(d, board, dict(cfg, victim=dict(victim, **change)), allow_bridge=True)
        assert bad["status"] == "unavailable" and bad["mutual_nH"] is None and bad["warnings"]
    print("PASS two copper segments, explicit resistor link, closure and reversal", mutual, "nH")


def bldc():
    import engine
    from intake import archive
    path = Path(__file__).resolve().parents[1]/"fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip"
    d = archive(path.read_bytes())
    d.update(cu=[70, 35, 35, 70], gaps=[.1968, .9964, .1968], thick=1.6, plate=20)
    # Explicit trial paths only. The long return closure is deliberately
    # sensitive to harness assumptions and must be surfaced as such.
    cfg = dict(action="loop", reference="GND", assume_closure=True, mesh_mm=1., contact_mm=.35,
               source=dict(net="W", start="P7_1", end="Q6_4", return_start="R2_1", return_end="P4_2"),
               victim=dict(net="W_AD", start="U8_7", end="P8_1", return_start="C33_1", return_end="U8_4"))
    result = engine.run(dict(d, signal_integrity=cfg))["signal_integrity"]
    m = validate(result)
    assert result["action"] == "loop" and m > 0
    assert result["source"]["outgoing"]["barrels"] > 0
    assert abs(result["closure_terms_nH"]) > .5*abs(m)
    assert any("外部布线" in w for w in result["warnings"])
    study = result["closure_sensitivity"]
    cases = [r["mutual_nH"] for r in study["cases"] if r["mutual_nH"] is not None]
    assert len(cases) == 9 and min(cases) > 0 and not study["sign_change"]
    assert min(cases) < m < max(cases)
    print("BLDC height sensitivity, nH", min(cases), max(cases), "max shift", study["max_shift_nH"])
    print("PASS BLDC W and W_AD scenario", m, "nH, external terms", result["closure_terms_nH"],
          "nH, sensitivity", result["convergence"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bldc", action="store_true")
    args = parser.parse_args()
    analytic()
    synthetic()
    overlapping_paths()
    series_paths()
    if args.bldc:
        bldc()
