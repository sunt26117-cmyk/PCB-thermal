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


def synthetic():
    d, board, cfg = fixture()
    src, dst = cfg["source"], cfg["victim"]

    def solve(a, b):
        return validate(loop.estimate(d, board, dict(cfg, source=a, victim=b)))

    m = solve(src, dst)
    assert m > 0
    for a, b, sign in ((dst, src, 1), (reverse(src), dst, -1),
                       (src, reverse(dst), -1), (reverse(src), reverse(dst), 1)):
        assert math.isclose(solve(a, b), sign*m, abs_tol=1e-8, rel_tol=1e-8)
    print("PASS reciprocal and reversed complete loops", m, "nH")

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
    with patch.object(loop, "_evaluate", side_effect=[(2., 0., 0., {}, {}), (-2., 0., 0., {}, {})]):
        assert "符号" in refused()
    print("PASS unconfirmed closure, invalid endpoints, budget and inconsistent signs rejected")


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
    print("PASS BLDC W and W_AD scenario", m, "nH, external terms", result["closure_terms_nH"],
          "nH, sensitivity", result["convergence"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bldc", action="store_true")
    args = parser.parse_args()
    analytic()
    synthetic()
    if args.bldc:
        bldc()
