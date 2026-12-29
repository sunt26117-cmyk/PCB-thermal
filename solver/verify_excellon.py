"""Offline import checks for Excellon drill hits, tool-centre arcs and slot openings."""
from io import BytesIO
import math
from zipfile import ZipFile

import numpy as np

import engine
import intake
from electrical.topology import Topology
from pcbthermal import copper, geometry, gerber
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber


def mill(moves, plating="Plated", diameter=".400"):
    return (f"; Format : 3.3 / Absolute / MM / Leading\n; Contents: Thru / Mill / {plating}\n"
            f"M48\nMETRIC,TZ\nFMAT,2\nICI,OFF\nT03C{diameter}\nT04C.080\n%\nM71\nG90\n"
            f"G93X0Y0\nT03\n{moves}\nM17\nT00\nM30\n")


def board(text):
    buf = BytesIO()
    foil = _wrap_gerber([_gerber_rect(0, 0, 20, 15)])
    with ZipFile(buf, 'w') as z:
        z.writestr('front.gtl', foil)
        z.writestr('back.gbl', foil)
        z.writestr('board.gko', _make_outline_gerber([(0, 0), (20, 0), (20, 15), (0, 15)]))
        z.writestr('mill.ncd', text)
    d = _base_payload(cu=[35, 35], cell=1.)
    d.update(intake.archive(buf.getvalue()), rasterMM=.025)
    art = {}
    p, _ = engine.board(d, artwork=art)
    return d, p, art


def closed_mills():
    text = mill("G00X7000Y5000\nM15\nG03X5000Y7000A2000\nX3000Y5000A2000\n"
                "X5000Y3000A2000\nX7000Y5000A2000\nM16\n"
                "G00X13000\nM15\nG02I-1000J0\nM16\n"
                "G00X10000Y11000\nM15\nG01X11000\nX9000\nM16\nT04\nX16000Y10000")
    d, p, art = board(text)
    assert d['drill']['plated'] is True
    np.testing.assert_allclose([(v.x*1e3, v.y*1e3, v.diameter*1e3) for v in p.vias],
                               [(5, 5, 4.4), (12, 5, 2.4), (16, 10, .08)], atol=1e-12)
    assert len(p.board.mesh_rings) == 2
    np.testing.assert_allclose(np.ptp(p.board.mesh_rings[1], axis=0)*1e3, [2.4, .4])
    topo = Topology(p, art, dict(pixel_mm=.025))
    assert len(topo.rims) == 3 and all(rim[0].size for rim in topo.rims)
    text = text.replace(' / Plated', ' / Non-Plated')
    d, p, art = board(text)
    assert d['drill']['plated'] is False and not p.vias and len(art['non_plated']) == 3
    assert len(p.board.mesh_rings) == 5
    print("Xpedition: modal A, I/J, G00 with inherited Y, 80 um drill, retraced slot, PTH and NPTH OK")


def open_arcs():
    import shapely
    from signal_integrity.geometry_artwork import artwork
    # Two semicircles have the same endpoints. Their union must leave the centre intact.
    text = mill("G00X8000Y6000\nM15\nG03X4000A2000\nM16\n"
                "G00X4000\nM15\nG02X8000A2000\nM16\n"  # exact reverse, imported once
                "G00X8000\nM15\nG02X4000A2000", "NonPlated", ".800")
    d, p, _ = board(text)
    assert not p.vias and len(p.board.mesh_rings) == 3
    xy = np.array([[6, 8], [6, 4], [6, 6], [6, 9]], dtype=float)
    expected = np.array([False, False, True, True])
    inside = geometry.points_in_rings(*(xy.T * .001), p.board.mesh_rings)
    np.testing.assert_array_equal(inside, expected)
    source = copper.CopperSource.of(p)
    for layer in source.layers:
        mask = source.raster(layer)
        cols, rows = (xy/.025).astype(int).T
        np.testing.assert_array_equal(mask[-1-rows, cols] > 0, expected)
    d['drill']['text'] = mill('G00X8000Y6000\nM15\nG03X4000I-2000J0', 'Non-Plated', '.800')
    cut = artwork(d, [])[-1]
    np.testing.assert_array_equal(shapely.contains_xy(cut, *xy.T), [True, False, False, False])
    assert abs(cut.area - (.8 * math.pi * 2 + math.pi * .4**2)) < .01
    print("Open arcs: opposing paths retained, thermal openings, copper and SI match")


def formats_and_guards():
    inch = "M48\nINCH,TZ,00.0000\nT1C.02\n%\nT1\nG00X1000Y0\nM15\nG02X-1000A1000\nX1000A1000\nM16\nM30"
    h, = gerber.read_drill(inch).holes
    np.testing.assert_allclose([h.x, h.y, h.diameter], [0, 0, 5.588], atol=1e-12)
    h, = gerber.read_drill(mill('G00X7.0Y6.0\nM15\nG03X6.0Y7.0A-1.0')).holes
    assert h.is_slot and max(y for x, y in h.path) > 7.99
    h, = gerber.read_drill(mill('G00X5707Y5707\nM15\nG03X4293A1000\nY4293A1000\nX5707A1000\nY5707A1000')).holes
    np.testing.assert_allclose([h.x, h.y, h.diameter], [5., 5., 2.4], atol=1e-12)
    holes = gerber.read_drill(mill('X9000Y9000\nG00X8000Y6000\nM15\nG03F100\nX4000A2000\nR2000X8000')).holes
    assert len(holes) == 2 and not holes[1].is_slot and holes[1].diameter == 4.4
    for body in ['G41', 'G42', 'G02X6000Y7000A1000', 'G00X0Y0\nG03X4000A1000',
                 'G00X0Y0\nG03X4000I1000', 'G00X0Y0\nG03X2000A1000I1000',
                 'G00X0Y0\nG03X2000A1000\nX0', 'G00X0Y0\nG03X2000A1000A2000']:
        try:
            gerber.read_drill(mill(body), 'bad.ncd')
        except gerber.GerberError as exc:
            assert 'bad.ncd' in str(exc) and '行' in str(exc), exc
        else:
            raise AssertionError(body)
    print("Units, major arc and invalid arcs OK")


if __name__ == '__main__':
    closed_mills()
    open_arcs()
    formats_and_guards()
