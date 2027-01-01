"""Independent electrostatic checks using named Gerber copper and a real BLDC board.

Run with the desktop environment. No thermal solve is invoked.
"""
import argparse
import json
import math
import os
from pathlib import Path

# Keep these CPU-only acceptance cases within a single BLAS/OpenMP worker.
for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[setting] = "1"

from intake import archive
from signal_integrity import geometry
from verify_si_geometry import EDGE


CFG = dict(aggressors=["U"], victims=["H_A"], reference="GND", er=4.2)
EPSILON_0 = 8.8541878128e-12
GERBER = "%FSLAX24Y24*%%MOMM*%"


def foil(name, elements):
    """Expose each conductor as an X2-named rectangular flash."""
    parts = [GERBER]
    for aperture, (_, _, _, width, height) in enumerate(elements, 10):
        parts.append(f"%ADD{aperture}R,{width:.5f}X{height:.5f}*%")
    for aperture, (net, x, y, _, _) in enumerate(elements, 10):
        parts.append(f"D{aperture}*%TO.N,{net}*%X{round(x*10000)}Y{round(y*10000)}D03*%TD*%")
    return dict(name=name, text="".join(parts)+"M02*")


def plates(*, three_layers=False, shield=False):
    # EDGE is 10 x 10 mm and offset from the file origin by (10,20) mm.
    top = [("U",15.,25.,6.,6.), ("GND",10.8,20.8,1.2,1.2)]
    files = [foil("top.GTL", top)]
    if three_layers:
        middle = [("REMOTE",10.8,20.8,1.2,1.2)]
        if shield:
            middle.append(("SCREEN",15.,25.,8.0,8.0))
        files.append(foil("inner.G2", middle))
    files.append(foil("bottom.GBL", [("H_A",15.,25.,6.,6.)]))
    gaps = [.18]*(len(files)-1)
    cu = [18]*len(files)
    return dict(files=files, edge=dict(text=EDGE), gaps=gaps, cu=cu,
                thick=sum(gaps)+sum(cu)/1000., plate=20.)


def board_for(data):
    board = geometry.build(data)
    assert {"U", "H_A", "GND"} <= board["nets"].keys(), board["warnings"]
    return board


def bldc_input():
    source = Path(__file__).resolve().parents[1]/"fixtures"/"gerber"/"Gerber_无刷驱动_2026-12-25.zip"
    data = archive(source.read_bytes())
    data.update(cu=[70,35,35,70], gaps=[.1968,.9964,.1968], plate=20, thick=1.6)
    return data


def cell(result, a="U", b="H_A"):
    rows = [r for r in result["cells"] if r["aggressor"]==a and r["victim"]==b]
    assert len(rows)==1, rows
    return rows[0]

def run(data, board, **changes):
    from signal_integrity.board_caps import extract
    out = extract(data, board, dict(CFG, **changes))
    json.dumps(out, allow_nan=False)
    assert isinstance(out["warnings"], list), out
    for row in out["cells"]:
        assert row["status"] in ("estimated", "unresolved"), row
        if row["status"] == "unresolved":
            assert row["cm_pF"] is None, row
        else:
            assert math.isfinite(row["cm_pF"]) and row["cm_pF"] >= 0, row
            assert math.isfinite(row["coarse_pF"]) and row["coarse_pF"] >= 0, row
    return out


def estimate(data, board, a="U", b="H_A", **changes):
    out = run(data, board, aggressors=[a], victims=[b], **changes)
    row = cell(out, a, b)
    assert row["status"] == "estimated", (row, out["warnings"])
    return row["cm_pF"]


def synthetic():
    d = plates()
    b = board_for(d)
    assert len(b["layers"]) == 2 and b["origin_mm"] == [10, 20]
    # A finite plate in an air box has fringing. The infinite-plate result
    # checks sign, units, layer spacing and magnitude, not the exact answer.
    area_m2 = 36e-6
    gap_m = d["gaps"][0] * 1e-3
    slab_pF = EPSILON_0 * CFG["er"] * area_m2 / gap_m * 1e12
    fine = estimate(d,b,pitch_mm=.20)
    reverse = estimate(d,b,"H_A","U",pitch_mm=.20)
    assert .8 < fine/slab_pF < 1.4, (fine,slab_pF)
    assert math.isclose(reverse,fine,rel_tol=.01,abs_tol=.001), (fine,reverse)
    air = estimate(d,b,pitch_mm=.20,er=1.0)
    assert 2.5 < fine/air < 4.5, (fine,air)
    print(f"Parallel plates slab={slab_pF:.6f} pF, finite={fine:.6f} pF, "
          f"reverse={reverse:.6f} pF, er=1 gives {air:.6f} pF")

    unshielded = plates(three_layers=True)
    screened = plates(three_layers=True, shield=True)
    no_guard = estimate(unshielded,board_for(unshielded),pitch_mm=.20)
    with_guard = estimate(screened,board_for(screened),pitch_mm=.20)
    assert with_guard < .3*no_guard, (with_guard,no_guard)
    print(f"Unselected intermediate copper at reference potential: "
          f"{no_guard:.6f} -> {with_guard:.6f} pF")


def single_layer_barrels():
    from signal_integrity import board_caps
    top = foil("top.GTL", [("U",13.5,25.,2.4,2.4), ("H_A",16.5,25.,2.4,2.4),
                           ("GND",15.,21.,8.,1.)])
    hits = "X14.0Y25.0\nX16.0Y25.0"
    slots = "\n".join(f"G00X{x}Y24.6\nM15\nG01X{x}Y25.4\nM16" for x in (14.,16.))
    for moves, plated in ((hits, True), (slots, True), (hits, False)):
        drill = dict(name="holes.drl", plated=plated,
                     text=f"M48\nMETRIC,LZ,0000.00000\nT01C0.80000\n%\nG90\nT01\n{moves}\nM30\n")
        d = dict(files=[top], edge=dict(text=EDGE), cu=[35], plate=20., thick=.7, drill=drill)
        b = board_for(d)
        out = run(d,b,pitch_mm=.1,margin_mm=1.)
        assert cell(out)["status"] == "estimated", cell(out)
        # Each wall fixes the top, mid-board and rear nodes, leaving air free.
        # The top electrode already includes some of the same wall pixels.
        dz, sheets, end = board_caps._layers([], d["thick"])
        for grid in out["meshes"]:
            mesh = board_caps._mesh(b, {"U":1, "H_A":2}, grid["pitch_mm"], 1., "GND")
            w, _, _, planes, wall, conflicts = mesh
            assert not conflicts and set(wall) == ({-1,1,2} if plated else {-1})
            fixed = ((planes[0]>=0) | (wall>=0)).sum() + (end-sheets[0])*(wall>=0).sum()
            expected = len(w)*(len(dz)+1) - fixed
            assert grid["unknowns"] == expected, (grid["unknowns"], expected)
        # An empty rear sheet across a 0.7 mm dielectric gives the same two
        # 0.35 mm slabs and should make no change to the electrostatic problem.
        ref = dict(d, files=[top,foil("bottom.GBL",[])], cu=[35,35], thick=.77, gaps=[.7])
        control = run(ref,board_for(ref),pitch_mm=.1,margin_mm=1.)
        assert cell(control)["status"] == "estimated", cell(control)
        for key in ("coarse_pF","fine_pF"):
            assert math.isclose(cell(out)[key],cell(control)[key],rel_tol=1e-8)
    print("Single-layer plated holes, slots and unplated holes agree with empty rear sheet")


def must_reject(data, board, *, cfg=None):
    from signal_integrity.board_caps import extract
    try:
        out = extract(data, board, CFG if cfg is None else cfg)
    except ValueError:
        return
    # Geometry can instead be reported unresolved. Require an explanation; a
    # finite zero or other numerical estimate would silently accept bad input.
    rows = out.get("cells", [])
    assert rows and all(row.get("status")=="unresolved" and row.get("cm_pF") is None
                        for row in rows), out
    assert out.get("warnings") or all(row.get("reason") for row in rows), out


def rejections():
    d = plates()
    b = board_for(d)
    for key in ("reference","er"):
        cfg = CFG.copy()
        del cfg[key]
        must_reject(d,b,cfg=cfg)
    for key,bad in (("er",float("nan")),("er",0.),("er",16.),("pitch_mm",.01),
                    ("reference","missing"),("reference","U"),("victims",["U"]),
                    ("aggressors",["missing"]),("victims",[])):
        must_reject(d,b,cfg=dict(CFG,**{key:bad}))
    must_reject(d,dict(b,nets={}))
    missing = {k:v for k,v in d.items() if k not in ("cu","gaps","thick")}
    must_reject(missing,b)
    # Two labelled 8-micrometre traces, 4 micrometres apart. At a 0.5-mm
    # pitch the requested sheet model cannot resolve their two potentials.
    pair = dict(d, files=[foil("thin.GTL",[("U",15.,25.,.008,4.),
                                           ("H_A",15.012,25.,.008,4.)]),
                          foil("ground.GBL",[("GND",15.,25.,8.,8.)])])
    pair_board = board_for(pair)
    exact_gap = pair_board["nets"]["U"][0].distance(pair_board["nets"]["H_A"][0])
    assert math.isclose(exact_gap,.004,abs_tol=1e-6)
    must_reject(pair,pair_board,cfg=dict(CFG,pitch_mm=.5))

    # Both broad tracks resolve individually, but their gap vanishes on both
    # grids. An area or two-pitch agreement check cannot detect this alone.
    for gap in (.004, .04, .08, 1.6):
        wide = dict(d, files=[
            foil("wide.GTL", [("U",14.-gap/2,25.,2.,4.), ("H_A",16.+gap/2,25.,2.,4.)]),
            foil("ground.GBL", [("GND",15.,25.,8.,8.)])])
        copper = board_for(wide)
        a, b = (copper["nets"][net][0] for net in ("U", "H_A"))
        assert math.isclose(a.distance(b), gap, abs_tol=1e-6)
        assert min(a.area,b.area) > 7.99
        if gap < .20:
            must_reject(wide, copper, cfg=dict(CFG, pitch_mm=.20))
        else:
            assert estimate(wide, copper, pitch_mm=.20) > 0, "resolved same-layer control"

    # The selected reference exists in the Gerber but neither field grid
    # samples it. Other grounded copper cannot stand in for that reference.
    tiny_ground = dict(d, files=[
        foil("top.GTL", [("U",15.,25.,6.,6.), ("GND",10.012,20.041,.008,.008),
                         ("REMOTE",19.,29.,1.2,1.2)]),
        foil("bottom.GBL", [("H_A",15.,25.,6.,6.)])])
    copper = board_for(tiny_ground)
    assert math.isclose(copper["nets"]["GND"][0].area, .008**2, rel_tol=1e-6)
    must_reject(tiny_ground, copper, cfg=dict(CFG, pitch_mm=.20))
    print("Invalid input, unresolved 4-80 um gaps and missing raster reference rejected or explicitly unresolved")


def real():
    d = bldc_input()
    b = board_for(d)
    assert len(b["layers"]) == 4 and len(b["nets"]) == 78
    out = run(d,b,pitch_mm=.50)
    row = cell(out)
    print("BLDC 100x100 mm, U to H_A at GND reference", json.dumps(row,ensure_ascii=True))
    print("BLDC warnings", json.dumps(out["warnings"],ensure_ascii=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bldc", action="store_true", help="Also exercise the budget-limited real Gerber board")
    args = parser.parse_args()
    synthetic()
    single_layer_barrels()
    rejections()
    if args.bldc:
        real()
    print("Board-capacitance checks passed.")
