"""Verification suite for 4d-1 Subtasks 1.1, 1.2, and 1.3:
- 1.1: Separate NPTH import, micro-offset drill dedup, multi-ring outlines/cutouts/slots/holes, unified valid region.
- 1.2: Zero cross-gap conduction (slots, mounting holes, concave notches), exact sidewall convection, area/C conservation, anchor check.
- 1.3: Strict 4-neighbor electrothermal topology consistency (diagonal touch, 1-px FR-4 gap, thermal relief spoke, antipad, 45-deg trace, via, concave/NPTH clip).
"""
import io
import math
import zipfile
import numpy as np

import engine
import intake
from pcbthermal import copper, fvm, geometry, model
from adaptive import assembly as adaptive_assembly, quadtree
from electrical.topology import Topology
from electrical.dc import Circuit


def _circle_ring(cx, cy, r, n=64, cw=True):
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    if cw:
        ang = -ang
    return np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])


def _make_4d1_gerber_zip():
    """Minimal offline Gerber + PTH + separate NPTH (no header tag) fixture with arc, notch, cutout, slot, and dup/near drills."""
    def mm(v):
        return int(round(v * 10000))

    # Outer 40x30 mm with bottom-right concave notch [24..34, 0..6] and top-right 4 mm radius arc corner (36, 30) -> (40, 26)
    edge = "\n".join([
        "%FSLAX44Y44*%",
        "%MOMM*%",
        "%ADD10C,0.1000*%",
        "D10*",
        f"X{mm(0)}Y{mm(0)}D02*",
        f"X{mm(24)}Y{mm(0)}D01*",
        f"X{mm(24)}Y{mm(6)}D01*",
        f"X{mm(34)}Y{mm(6)}D01*",
        f"X{mm(34)}Y{mm(0)}D01*",
        f"X{mm(40)}Y{mm(0)}D01*",
        f"X{mm(40)}Y{mm(26)}D01*",
        # Quarter-circle CCW arc from (40,26) to (36,30), center (36,26) -> I=-4, J=0
        "G75*",
        f"G03X{mm(36)}Y{mm(30)}I{mm(-4)}J{mm(0)}D01*",
        "G01*",
        f"X{mm(0)}Y{mm(30)}D01*",
        f"X{mm(0)}Y{mm(0)}D01*",
        # Internal 4x4 mm cutout [10..14, 12..16]
        f"X{mm(10)}Y{mm(12)}D02*",
        f"X{mm(14)}Y{mm(12)}D01*",
        f"X{mm(14)}Y{mm(16)}D01*",
        f"X{mm(10)}Y{mm(16)}D01*",
        f"X{mm(10)}Y{mm(12)}D01*",
        "M02*",
    ])
    cu = "\n".join([
        "%FSLAX44Y44*%",
        "%MOMM*%",
        "G36*",
        f"X{mm(0)}Y{mm(0)}D02*",
        f"X{mm(40)}Y{mm(0)}D01*",
        f"X{mm(40)}Y{mm(30)}D01*",
        f"X{mm(0)}Y{mm(30)}D01*",
        f"X{mm(0)}Y{mm(0)}D01*",
        "G37*",
        "M02*",
    ])
    # PTH: two real adjacent vias at (6, 15) and (6.5, 15) [0.5 mm apart],
    # plus exact dup of (6, 15) and micro-offset dup at (6.015, 15.0) with d=0.31 mm.
    pth = "\n".join([
        "M48",
        "METRIC,TZ",
        ";TYPE=PLATED",
        "T1C0.300",
        "T2C0.310",
        "%",
        "T1",
        "X6.000Y15.000",
        "X6.000Y15.000",
        "X6.500Y15.000",
        "T2",
        "X6.015Y15.000",
        "M30",
    ])
    # Separate NPTH file WITHOUT ';TYPE=NON_PLATED' header!
    # Includes: 3.2 mm mounting hole at (20, 22) + exact dup + 0.015 mm micro-offset dup;
    # redundant 2.0 mm NPTH strictly inside the [10..14, 12..16] Edge_Cuts cutout at (12, 14);
    # routed 6x1.2 mm slot from (18, 10) to (24, 10).
    npth = "\n".join([
        "M48",
        "METRIC,TZ",
        "T1C3.200",
        "T2C3.220",
        "T3C2.000",
        "T4C1.200",
        "%",
        "T1",
        "X20.000Y22.000",
        "X20.000Y22.000",
        "T2",
        "X20.015Y22.000",
        "T3",
        "X12.000Y14.000",
        "T4",
        "X18.000Y10.000G85X24.000Y10.000",
        "M30",
    ])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Edge_Cuts.gm1", edge)
        zf.writestr("F_Cu.gtl", cu)
        zf.writestr("B_Cu.gbl", cu)
        zf.writestr("Board-PTH.drl", pth)
        zf.writestr("Board-NPTH.drl", npth)
    return buf.getvalue()


def test_1_1_npth_dedup_and_rings():
    raw = _make_4d1_gerber_zip()
    got = intake.archive(raw)
    drill_entry = got["drill"]
    drill_names = [drill_entry["name"]] + [e["name"] for e in drill_entry.get("extra", [])]
    assert "Board-NPTH.drl" in drill_names, f"NPTH file dropped! drill_names={drill_names}"
    assert "Board-PTH.drl" in drill_names
    assert any("非金属化钻孔" in r for r in got["report"]), f"Missing NPTH note in report: {got['report']}"

    # Combined drills: check exact + micro-offset dedup and real adjacent preservation
    dnotes = []
    cu_layers = [engine.gerber.parse_layer(f["text"], f["name"]) for f in got["files"]]
    drills_list = intake.combined_drills(drill_entry, True, cu_layers, dnotes)
    all_holes = [(df, h) for df in drills_list for h in df.holes]
    pth_holes = [h for df, h in all_holes if not h.is_slot and (df.plated if h.plated is None else h.plated) is not False]
    npth_round = [h for df, h in all_holes if not h.is_slot and (df.plated if h.plated is None else h.plated) is False]
    npth_slots = [h for _, h in all_holes if h.is_slot]
    assert len(pth_holes) == 2, f"Expected 2 PTH vias (0.5mm apart preserved, exact+near merged), got {len(pth_holes)}"
    assert len(npth_round) == 2, f"Expected 2 NPTH round holes (20,22 + 12,14), got {len(npth_round)}"
    assert len(npth_slots) == 1, f"Expected 1 routed slot, got {len(npth_slots)}"
    assert any("微偏移" in n for n in dnotes), f"Missing micro-offset dedup note: {dnotes}"

    # Build problem via engine._mesh_rings & check area conservation across Board, FVM, Quadtree
    outline = engine.gerber.read_outline(got["edge"]["text"])
    box = outline.bbox
    rings = engine._mesh_rings(outline, drills_list, box)
    # Expected rings: outer + Edge_Cuts cutout + circular NPTH (20,22) + routed slot; redundant NPTH inside cutout skipped!
    assert len(rings) == 4, f"Expected 4 rings (outer + cutout + 1 circle + 1 slot), got {len(rings)}"

    w_mm = box[2] - box[0]
    h_mm = box[3] - box[1]
    board = model.Board(
        width=w_mm * 1e-3, height=h_mm * 1e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], h_top=10.0, h_bottom=10.0, h_side=10.0,
        outline=rings[0], mesh_rings=rings,
    )
    prob = model.Problem(board=board)
    prob.add_heater(layer=1, power=1.0, rect=(2.0, 20.0, 6.0, 24.0), name="H1")

    # Exact analytical area (mm²):
    # rect 40*30=1200 - notch 10*6=60 - rounded corner (4*4 - pi*4^2/4 = 16 - 4*pi)
    # - cutout 4*4=16 - NPTH circle pi*1.6^2 - stadium slot (6*1.2 + pi*0.6^2)
    area_exact_mm2 = (
        40.0 * 30.0
        - 10.0 * 6.0
        - (16.0 - 4.0 * math.pi)
        - 16.0
        - math.pi * 1.6 ** 2
        - (6.0 * 1.2 + math.pi * 0.6 ** 2)
    )
    board_area_mm2 = board.board_area() * 1e6
    nx, ny = 80, 60
    fvm_net = fvm.Network(prob, nx, ny)
    fvm_area_mm2 = float(fvm_net.cover.sum() * fvm_net.dx * fvm_net.dy * 1e6)
    qt_mesh = quadtree.build(prob, cell_mm=2.0, max_level=2, halo=2)
    qt_area_mm2 = float(qt_mesh.area.sum() * 1e6)

    for label, val in [("Board", board_area_mm2), ("FVM", fvm_area_mm2), ("Quadtree", qt_area_mm2)]:
        err = abs(val - area_exact_mm2) / area_exact_mm2
        assert err < 0.005, f"{label} area error too large: {val:.3f} vs {area_exact_mm2:.3f} mm² ({err*100:.2f}%)"

    print(f"[PASS] 1.1 NPTH/dedup/rings: exact={area_exact_mm2:.2f} mm², Board={board_area_mm2:.2f}, FVM={fvm_area_mm2:.2f}, QT={qt_area_mm2:.2f}")


def test_1_2_zero_cross_gap_and_sidewalls():
    # (a) Sub-cell narrow air slot (0.15 mm wide on 0.5 mm grid) splitting 20x10 mm board into 2 islands
    outer = np.array([[0.0, 0.0], [20e-3, 0.0], [20e-3, 10e-3], [0.0, 10e-3]])
    slot = np.array([[9.925e-3, -0.5e-3], [9.925e-3, 10.5e-3], [10.075e-3, 10.5e-3], [10.075e-3, -0.5e-3]])
    rings = (outer, slot)
    board = model.Board(
        width=20e-3, height=10e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], h_top=12.0, h_bottom=12.0, h_side=0.0,
        outline=outer, mesh_rings=rings,
    )
    prob = model.Problem(board=board)
    prob.add_zone(1, rect=(0.0, 0.0, 20.0, 10.0), fill=1.0)
    prob.add_zone(2, rect=(0.0, 0.0, 20.0, 10.0), fill=1.0)
    prob.add_heater(layer=1, power=2.0, rect=(2.0, 2.0, 6.0, 8.0), name="LEFT")

    # Regular FVM at 0.5 mm (> 3x wider than 0.15 mm slot!)
    fnet = fvm.Network(prob, 40, 20)
    theta_f = fvm.lu_factor(fnet.K).solve(fnet.Q.ravel()).reshape(fnet.nl, fnet.ny, fnet.nx)
    xc = (np.arange(40) + 0.5) * fnet.dx
    right_mask = xc > 10.1e-3
    right_rise_fvm = float(np.max(np.abs(theta_f[:, :, right_mask])))
    assert right_rise_fvm < 1e-11, f"FVM leaked heat across sub-cell air slot: max rise={right_rise_fvm} K"

    # Adaptive Quadtree at finest pitch 0.5 mm (> 3x wider than 0.15 mm slot!)
    qnet = adaptive_assembly.Network(prob, cell_mm=2.0, max_level=2, halo=2)
    qres = qnet.solve()
    q_right = qnet.mesh.centers[:, 0] > 10.1e-3
    right_rise_qt = float(np.max(np.abs(qres.temperature[:, q_right] - board.ambient)))
    assert right_rise_qt < 1e-11, f"Quadtree leaked heat across sub-cell air slot: max rise={right_rise_qt} K"

    # Verify zero faces cross x=10mm in quadtree
    fi, fj, _ = qnet.mesh.faces.T
    cx = qnet.mesh.centers[:, 0]
    crossed = ((cx[fi] < 10e-3) & (cx[fj] > 10e-3)) | ((cx[fi] > 10e-3) & (cx[fj] < 10e-3))
    assert not np.any(crossed), f"Quadtree kept {int(crossed.sum())} faces crossing air slot!"

    # (b) Concave narrow notch [9.9..10.1, 0..10] leaving only bottom bridge? No, cut from top y=2..10, bridge at y=0..2
    notch_outer = np.array([
        [0.0, 0.0], [20e-3, 0.0], [20e-3, 10e-3], [10.1e-3, 10e-3],
        [10.1e-3, 2e-3], [9.9e-3, 2e-3], [9.9e-3, 10e-3], [0.0, 10e-3],
    ])
    b_notch = model.Board(
        width=20e-3, height=10e-3, layers=1, thickness=1.6e-3,
        copper_thickness=[35e-6], h_top=10.0, h_bottom=10.0, h_side=0.0,
        outline=notch_outer, mesh_rings=(notch_outer,),
    )
    p_notch = model.Problem(board=b_notch)
    p_notch.add_heater(layer=1, power=1.0, rect=(2.0, 5.0, 6.0, 8.0), name="H")
    qm_notch = quadtree.build(p_notch, cell_mm=2.0, max_level=2, halo=2)
    nfi, nfj, _ = qm_notch.faces.T
    ncx, ncy = qm_notch.centers[:, 0], qm_notch.centers[:, 1]
    across_notch = (
        (((ncx[nfi] < 10e-3) & (ncx[nfj] > 10e-3)) | ((ncx[nfi] > 10e-3) & (ncx[nfj] < 10e-3)))
        & (ncy[nfi] > 2.5e-3) & (ncy[nfj] > 2.5e-3)
    )
    assert not np.any(across_notch), f"Quadtree kept {int(across_notch.sum())} faces across concave notch!"

    # (c) Circular NPTH hole sidewall perimeter + heat capacity conservation (no staircase +27% inflation!)
    outer30 = np.array([[0.0, 0.0], [30e-3, 0.0], [30e-3, 30e-3], [0.0, 30e-3]])
    hole6 = _circle_ring(15e-3, 15e-3, 3e-3, n=64, cw=True)
    b_circ = model.Board(
        width=30e-3, height=30e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], h_top=0.0, h_bottom=0.0, h_side=50.0,
        outline=outer30, mesh_rings=(outer30, hole6),
    )
    p_circ = model.Problem(board=b_circ)
    p_circ.add_heater(layer=1, power=1.0, rect=(2.0, 2.0, 8.0, 8.0), name="H")

    exact_perim = 120e-3 + 2.0 * math.pi * 3e-3
    exact_area = 900e-6 - math.pi * (3e-3) ** 2
    f_circ = fvm.Network(p_circ, 60, 60)
    f_perim = float(f_circ._edge_lengths().sum())
    q_circ = adaptive_assembly.Network(p_circ, cell_mm=2.0, max_level=2, halo=2)
    q_perim = float(q_circ.mesh.edge_length.sum())
    assert abs(f_perim - exact_perim) / exact_perim < 0.01, f"FVM perimeter off: {f_perim*1e3:.3f} vs {exact_perim*1e3:.3f} mm"
    assert abs(q_perim - exact_perim) / exact_perim < 0.01, f"QT perimeter off: {q_perim*1e3:.3f} vs {exact_perim*1e3:.3f} mm"
    # Energy conservation with sidewall-only cooling
    q_circ_res = q_circ.solve()
    bal_err = abs(float(q_circ_res.boundary_W.sum()) - 1.0)
    assert bal_err < 1e-10, f"Sidewall-only energy balance error: {bal_err}"
    # Heat capacity conservation (pure FR-4, 0% copper)
    mat = b_circ.materials
    expected_C = exact_area * b_circ.thickness * mat.rho_fr4 * mat.cp_fr4
    f_C = float(f_circ.C.sum())
    q_C = float(q_circ.C.sum())
    assert abs(f_C - expected_C) / expected_C < 0.005, f"FVM C off: {f_C} vs {expected_C}"
    assert abs(q_C - expected_C) / expected_C < 0.005, f"QT C off: {q_C} vs {expected_C}"

    # (d) Unanchored disconnected component check
    b_unanch = model.Board(
        width=20e-3, height=10e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], h_top=0.0, h_bottom=0.0, h_side=0.0,
        outline=outer, mesh_rings=rings,
    )
    p_unanch = model.Problem(board=b_unanch)
    p_unanch.add_heater(layer=1, power=1.0, rect=(2.0, 2.0, 6.0, 8.0), name="LEFT")
    p_unanch.add_heatsink(layer=1, h_extra=50.0, rect=(1.0, 1.0, 8.0, 9.0), name="SINK_L")
    raised = False
    try:
        adaptive_assembly.Network(p_unanch, cell_mm=2.0, max_level=2, halo=2)
    except ValueError:
        raised = True
    assert raised, "Adaptive did not reject unanchored disconnected island!"

    print(f"[PASS] 1.2 zero cross-gap (FVM={right_rise_fvm:.1e}K, QT={right_rise_qt:.1e}K), perim FVM={f_perim*1e3:.2f}/QT={q_perim*1e3:.2f}/exact={exact_perim*1e3:.2f} mm")


def test_1_3_four_neighbor_electrothermal_consistency():
    # Synthetic 2-layer board 10x10 mm at 0.1 mm native pixel pitch (100x100 pixels)
    ny, nx = 100, 100
    pix_mm = 0.1
    top = np.zeros((ny, nx), dtype=np.uint8)
    bot = np.zeros((ny, nx), dtype=np.uint8)

    # Note: raster row 0 is top (y = 10 mm), row 99 is bottom (y = 0 mm).
    # Helper to paint rectangle in y-up pixel coords [x0..x1), [y0..y1)
    def paint(arr, x0, x1, y0, y1, val=255):
        arr[ny - y1:ny - y0, x0:x1] = val

    # Case 1: Diagonal pixel contact at (x=15, y=15) vs (x=16, y=16)
    paint(top, 5, 16, 5, 16)
    paint(top, 16, 26, 16, 26)

    # Case 2: 1-pixel FR-4 gap at x=40 separating [30..40) and [41..50), y=[5..15)
    paint(top, 30, 40, 5, 15)
    paint(top, 41, 50, 5, 15)

    # Case 3: Thermal relief pad + antipad + 1-px spoke at x=[60..85], y=[5..25]
    paint(top, 60, 85, 5, 25)       # Outer copper plane
    paint(top, 67, 78, 10, 20, 0)   # Antipad clearance
    paint(top, 70, 75, 13, 17, 255) # Inner thermal pad
    paint(top, 75, 78, 15, 16, 255) # 1-pixel wide thermal relief spoke!

    # Case 4: Dense antipad on Top around via at (20, 60) [2.0 mm, 6.0 mm], connected on Bottom only
    paint(top, 10, 30, 50, 70)
    paint(top, 15, 26, 55, 66, 0)   # Antipad isolates Top plane from via (x=20,y=60, r=2 px)
    paint(bot, 10, 30, 50, 70)      # Solid Bottom plane touches via barrel
    # Second via at (27, 60) connects Top <-> Bottom outside antipad? No, place via at (12, 60) for Bot-only test.

    # Case 5: 45-degree diagonal trace (width 4 px) from (40, 40) to (80, 80) on Top
    for t in range(40, 80):
        paint(top, t - 1, t + 3, t - 1, t + 3)

    # Case 6: Concave outer notch + NPTH hole cutting through copper pour on Bottom [50..90, 5..35]
    # Outer has concave notch [65..75, 0..3] (y=0..3 mm -> y_px 0..30? Put notch at top [60..70, 8.5..10.0 mm])
    paint(bot, 50, 90, 80, 98)  # Painted straight across the concave notch [65..75, 85..100]

    outer = np.array([
        [0.0, 0.0], [10e-3, 0.0], [10e-3, 10e-3], [7.5e-3, 10e-3],
        [7.5e-3, 7.8e-3], [6.5e-3, 7.8e-3], [6.5e-3, 10e-3], [0.0, 10e-3],
    ])
    npth_hole = _circle_ring(2.0e-3, 8.5e-3, 0.4e-3, n=48, cw=True)
    paint(bot, 10, 30, 80, 90)  # Copper across NPTH hole at (2.0, 8.5) mm

    imported = model.ImportedCopper(
        pix_mm, True,
        [
            dict(name="Top", role="top", index=0, mask=copper.pack_coverage(top), thickness_um=35.0),
            dict(name="Bot", role="bottom", index=1, mask=copper.pack_coverage(bot), thickness_um=35.0),
        ],
        "faces",
    )
    board = model.Board(
        width=10e-3, height=10e-3, layers=2, thickness=1.6e-3,
        copper_thickness=[35e-6, 35e-6], h_top=10.0, h_bottom=10.0, h_side=10.0,
        outline=outer, mesh_rings=(outer, npth_hole),
    )
    prob = model.Problem(board=board, imported=imported)
    # Plated via at (2.0, 6.0) mm, d=0.4 mm (inside Top antipad, connected to Bot)
    prob.add_via(2.0, 6.0, 0.4)

    topo = Topology(prob, {"non_plated": [(2.0, 8.5, 0.8)]}, {"pixel_mm": pix_mm})

    # (i) Diagonal corner touch must NOT connect
    diag_blocked = False
    try:
        topo.select([
            {"layer": 1, "x_mm": 1.0, "y_mm": 1.0, "w_mm": 0.4, "h_mm": 0.4},
            {"layer": 1, "x_mm": 2.0, "y_mm": 2.0, "w_mm": 0.4, "h_mm": 0.4},
        ])
    except ValueError as e:
        diag_blocked = "未导通" in str(e)
    assert diag_blocked, "Diagonal pixel touch erroneously conducted!"

    # (ii) 1-pixel FR-4 gap must NOT connect
    gap_blocked = False
    try:
        topo.select([
            {"layer": 1, "x_mm": 3.5, "y_mm": 1.0, "w_mm": 0.4, "h_mm": 0.4},
            {"layer": 1, "x_mm": 4.5, "y_mm": 1.0, "w_mm": 0.4, "h_mm": 0.4},
        ])
    except ValueError as e:
        gap_blocked = "未导通" in str(e)
    assert gap_blocked, "1-pixel FR-4 gap erroneously conducted!"

    # (iii) Thermal relief 1-px spoke MUST connect
    mask_spoke, _, _ = topo.select([
        {"layer": 1, "x_mm": 7.25, "y_mm": 1.5, "w_mm": 0.3, "h_mm": 0.3},
        {"layer": 1, "x_mm": 8.2, "y_mm": 1.5, "w_mm": 0.3, "h_mm": 0.3},
    ])
    assert mask_spoke[0].sum() > 200, "Thermal relief 1-px spoke failed to connect!"

    # (iv) Antipad on Top isolates Top plane from via; Bottom plane connects to via
    antipad_ok = False
    try:
        topo.select([
            {"layer": 1, "x_mm": 1.2, "y_mm": 6.0, "w_mm": 0.3, "h_mm": 0.3},
            {"layer": 2, "x_mm": 1.2, "y_mm": 6.0, "w_mm": 0.3, "h_mm": 0.3},
        ])
    except ValueError as e:
        antipad_ok = "未导通" in str(e)
    assert antipad_ok, "Top antipad failed to isolate Top plane from via!"

    # (v) Concave outer notch clips copper on Bottom so left [5.5, 9.0] and right [8.2, 9.0] are NOT connected across air notch
    notch_clipped = False
    try:
        topo.select([
            {"layer": 2, "x_mm": 5.5, "y_mm": 9.0, "w_mm": 0.4, "h_mm": 0.4},
            {"layer": 2, "x_mm": 8.2, "y_mm": 9.0, "w_mm": 0.4, "h_mm": 0.4},
        ])
    except ValueError as e:
        notch_clipped = "未导通" in str(e)
    assert notch_clipped, "Concave outer notch was not clipped in electrical Topology!"

    # (vi) NPTH hole at (2.0, 8.5) cleared copper inside hole
    ix_h = int(np.abs(topo.x - 2.0).argmin())
    iy_h = int(np.abs(topo.y - 8.5).argmin())
    assert topo.labels[1, iy_h, ix_h] == 0, "Copper inside NPTH hole was not cleared in Topology!"

    # (vii) 45-deg diagonal trace: solve DC + project onto BOTH regular FVM and adaptive quadtree!
    cfg_trace = {
        "cell_mm": 0.2,
        "ports": [
            {"name": "IN", "layer": 1, "x_mm": 4.2, "y_mm": 4.2, "w_mm": 0.3, "h_mm": 0.3},
            {"name": "OUT", "layer": 1, "x_mm": 7.7, "y_mm": 7.7, "w_mm": 0.3, "h_mm": 0.3},
        ],
    }
    circuit = Circuit(topo, cfg_trace)
    sol = circuit.solve(5.0, 25.0)
    assert sol["power_W"] > 0 and sol["kcl_error_A"] < 1e-10

    f_net = fvm.Network(prob, 50, 50)
    circuit.map_to_heat(f_net)
    qf, wf = circuit.load(5.0, np.zeros(f_net.K.shape[0]), 25.0)
    assert abs(qf.sum() - wf) < 1e-11

    q_net = adaptive_assembly.Network(prob, cell_mm=0.8, max_level=3, halo=2)
    circuit.map_to_heat(q_net)
    qq, wq = circuit.load(5.0, np.zeros(q_net.K.shape[0]), 25.0)
    assert abs(qq.sum() - wq) < 1e-11

    # Verify adaptive mesh resolved 1-px FR-4 gap at x=4.05 mm to size==1 with copper=False
    gap_cells = np.flatnonzero(
        (q_net.mesh.centers[:, 0] > 4.0e-3) & (q_net.mesh.centers[:, 0] < 4.1e-3) &
        (q_net.mesh.centers[:, 1] > 0.6e-3) & (q_net.mesh.centers[:, 1] < 1.4e-3)
    )
    assert gap_cells.size > 0, "Missing leaves in 1-pixel FR-4 gap"
    assert np.all(q_net.mesh.size[gap_cells] == 1), "1-pixel FR-4 gap not refined to finest level"
    assert not np.any(q_net.mesh.copper[0, gap_cells]), "1-pixel FR-4 gap falsely marked as copper!"

    print(f"[PASS] 1.3 4-neighbor consistency: diag/gap/spoke/antipad/notch/NPTH/45deg (P={wq:.4f}W, KCL={sol['kcl_error_A']:.1e}A)")


if __name__ == "__main__":
    test_1_1_npth_dedup_and_rings()
    test_1_2_zero_cross_gap_and_sidewalls()
    test_1_3_four_neighbor_electrothermal_consistency()
    print("ALL 4D-1 (1.1-1.3) CHECKS PASSED")
