"""Offline regressions for distributed PTH slots and double-sided Joule loads."""
import numpy as np

import engine
from electrical.dc import Circuit
from electrical.topology import Topology
from verify_excellon import mill
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber


def fixture(plated=True):
    d = _base_payload(width=10, height=8, cu=[35, 35], cell=.5, run_mode='steady')
    foil = _wrap_gerber([_gerber_rect(0, 0, 10, 8)])
    mill_text = mill("G00X4000Y4000\nM15\nG01X6000", "Plated" if plated else "Non-Plated", ".800")
    d.update(files=[dict(name=name, text=foil) for name in ('front.gtl', 'back.gbl')],
             edge=dict(name='board.gko', text=_make_outline_gerber([(0, 0), (10, 0), (10, 8), (0, 8)])),
             drill=dict(name='mill.ncd', text=mill_text), pth=plated, rasterMM=.05, fields=False,
             electrical=dict(enabled=True, action='coupled', pixel_mm=.05, cell_mm=.2,
                             current_A=4., maps=False, transient_backend='cpu',
                             ports=[dict(layer=i, x_mm=x, y_mm=4., w_mm=.4, h_mm=.4)
                                    for i, x in ((1, 1.), (2, 9.))]))
    return d


def circuit(d):
    art = {}
    p, _ = engine.board(d, artwork=art)
    cfg = d['electrical']
    return Circuit(Topology(p, art, cfg), cfg)


def expect_error(fn, message):
    try:
        fn()
    except ValueError as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f'Expected rejection: {message}')


def test_dc():
    from pcbthermal.fvm import Network
    from signal_integrity.geometry_artwork import artwork

    d = fixture()
    c = circuit(d)
    assert len(c.slot_walls) == 1 and not c.barrels
    wall = c.slot_walls[0]
    assert wall.ids.shape[0] == 2 and wall.ids.shape[1] > 200
    mask, _, via_ids = c.topology.select([dict(layer=1, x_mm=5., y_mm=4.)], point=True)
    assert not via_ids and np.array_equal(mask, c.mask)
    assert c.topology.describe(mask, via_ids)['slot_indices'] == [0]
    # Two parallel strips and one circular annulus. Every axial section
    # belongs to exactly one wall branch, independent of the segment count.
    area = .025*(2*2 + np.pi*(.8 - .025))
    np.testing.assert_allclose(c.area[wall.axial].sum(), area, rtol=1e-12)
    np.testing.assert_allclose(c.r0[wall.axial] @ c.area[wall.axial] / wall.ids.shape[1],
                               c.rho*(1.6 - .035), rtol=1e-12)
    sol = c.solve(4., 25.)
    net = Network(c.topology.problem, 20, 16)
    c.map_to_heat(net)
    m = c.mapping
    np.testing.assert_allclose(m.T @ np.ones(m.shape[0]), 1., atol=1e-12, rtol=0.)
    assert abs(sum(m @ sol['heat']) - sol['power_W']) < 1e-12
    # Independent thermal field on each layer and on opposite slot sides.
    field = np.arange(m.shape[0], dtype=float)
    sampled = (m.T @ field)[wall.ids]
    xy = wall.contacts.xy
    assert np.unique(sampled[0]).size > 6
    np.testing.assert_array_equal(sampled[1]-sampled[0], net.ny*net.nx)
    assert sampled[0, xy[:, 1] < .00361].mean() < sampled[0, xy[:, 1] > .00439].mean()
    assert np.all(net.active.ravel()[sampled[0].astype(int)])
    e = c.report(4., 25., maps=True)
    assert e['kcl_error_A'] < 1e-8 and e['power_error_W'] < 1e-12
    assert not e['vias'] and not e['via_top10'] and not e['network']['via_indices']
    row, = e['plated_slots']
    np.testing.assert_allclose(row['axial_A'], [4.], atol=1e-8)
    assert all(row[q] > 0. for q in ('contact_W', 'axial_W', 'tangential_W'))
    np.testing.assert_allclose(sum(row[q] for q in ('contact_W', 'axial_W', 'tangential_W')),
                               row['copper_W'], rtol=1.e-12)
    assert row['copper_W'] < e['copper_W']
    assert c.solve(4., 85.)['power_W'] > e['copper_W']
    _, _, holes, openings, _ = artwork(d, [])
    assert len(holes) == len(openings) == 1 and holes[0].plated and holes[0].is_slot
    np.testing.assert_allclose(openings[0].bounds, (3.6, 3.6, 6.4, 4.4), atol=1.e-12)
    print(f"Slot DC: {row['segments']} segments, axial {row['axial_A'][0]:.8f} A, "
          f"wall {row['copper_W']:.9g} W, total {e['copper_W']:.9g} W, KCL {e['kcl_error_A']:.3g} A")


def test_isolation():
    # Neither an NPTH opening nor an absent drill ties two copper planes.
    expect_error(lambda: circuit(fixture(False)), '未导通')
    d = fixture()
    d['drill'] = None
    expect_error(lambda: circuit(d), '未导通')
    # A sub-pixel antipad must keep the slot disconnected, despite having
    # copper centres only 0.025 mm away from the opening.
    d = fixture()
    clear = _wrap_gerber([_gerber_rect(0, 0, 10, 8), '%LPC*%', _gerber_rect(3.59, 3.59, 6.41, 4.41)])
    d['files'][1]['text'] = clear
    expect_error(lambda: circuit(d), '未导通')
    d['files'][1]['text'] = _wrap_gerber([_gerber_rect(4.999, 0., 5.001, 4.1)])
    expect_error(lambda: circuit(d), '接触无法解析')
    d = fixture()
    d['files'].insert(1, dict(name='inner.gbr', text=clear))
    d['cu'] = [35, 18, 35]
    d['electrical']['ports'][1]['layer'] = 3
    c = circuit(d)
    assert not c.mask[1].any() and not (c.slot_walls[0].contacts.pixels[0] == 1).any()
    np.testing.assert_allclose(c.report(4., 25., False)['plated_slots'][0]['axial_A'], [4., 4.], atol=1e-8)
    # A wall exactly through raster centres, and an off-grid circular cap.
    # Both must preserve the complete perimeter of a continuous copper plane.
    for y, diameter in ((4000, '.250'), (4015, '.800')):
        d = fixture()
        d['drill']['text'] = mill(f'G00X4000Y{y}\nM15\nG01X6000', 'Plated', diameter)
        wall, = circuit(d).slot_walls
        assert len(wall.contacts.segment) == wall.ids.size
    # A single-sided board conducts between two separated contacts along
    # the slot, through a finite circumferential path with no axial current.
    d = fixture()
    d['cu'] = [35]
    d['files'] = d['files'][:1]
    d['files'][0]['text'] = _wrap_gerber([_gerber_rect(0, 0, 4.9, 8), _gerber_rect(5.1, 0, 10, 8)])
    d['electrical']['ports'][1]['layer'] = 1
    row, = circuit(d).report(4., 25., False)['plated_slots']
    assert not row['axial_A'] and row['tangential_W'] > 0.
    d = fixture()
    d['drill']['text'] = mill('G00X7000Y4000\nM15\nG03X3000A2000', 'Plated', '.800')
    row, = circuit(d).report(4., 25., False)['plated_slots']
    assert row['perimeter_mm'] > 14.
    np.testing.assert_allclose(row['axial_A'], [4.], atol=1e-8)
    print('Slot topology: NPTH, no hole, subpixel clearance, antipad, one-layer and arc OK')


def test_multinet():
    from electrical.multinet import build_circuit
    d = fixture()
    d['drill']['text'] = mill('G00X4000Y4000\nM15\nG01X6000\nM16\n'
                              'G00X4000Y6500\nM15\nG01X6000', 'Plated', '.800')
    for f in d['files']:
        f['text'] = _wrap_gerber([_gerber_rect(0, 0, 10, 5), _gerber_rect(0, 5.5, 10, 8)])
    cfg = d['electrical']
    cfg['additional_networks'] = [dict(name='B', current_A=3.,
                                       ports=[dict(p, y_mm=6.5) for p in cfg['ports']])]
    c = build_circuit(circuit(d).topology, cfg)
    e = c.report(4., 25., True)
    assert not e['vias'] and e['network']['slot_indices'] == [0, 1]
    np.testing.assert_allclose([row['axial_A'][0] for row in e['plated_slots']], [4., 3.], atol=1e-8)
    cfg['additional_networks'][0]['ports'] = cfg['ports']
    expect_error(lambda: build_circuit(c.topology, cfg), '同一连通网络')
    print('Slot networks: independent 4 A and 3 A routes, duplicate network rejected')


def test_coupled():
    for mode in ('steady', 'pulse'):
        peaks = []
        for adaptive in (False, True):
            d = fixture()
            d.update(runMode=mode, heat=.02, steps=4)
            if adaptive:
                d['electrical'].update(thermal_mode='smart', adaptive_mesh=dict(
                    enabled=True, max_level=1, max_extra_level=1, solver='cg'))
            # Also exercise circular barrel condensation and distributed
            # slot projection together, including the thermal feedback.
            if mode == 'pulse':
                d['drill']['text'] = mill('G00X4000Y4000\nM15\nG01X6000\nM16\n'
                                          'G05\nX8000Y2000', 'Plated', '.800')
            e = engine.run(d)['electrical']
            assert e['thermal_mesh'] == ('quadtree' if adaptive else 'board')
            slot, = e['plated_slots']
            axial, = slot['axial_A']
            if mode == 'pulse':
                assert e['substeps_accepted'] > 0
                via, = e['vias']
                via_amps, = via['segments_A']
                assert 0 < via_amps < 4. and 0 < axial < 4.
                axial += via_amps
            else:
                assert not e['vias']
            assert abs(axial-4.) < 1e-8
            assert e['kcl_error_A'] < 1e-8 and e['power_error_W'] < 1e-12
            error = abs(e['copper_W']-e['projected_W'])
            assert error < 1e-12
            peaks.append(e['peak_C'])
            print(f"{mode} {e['thermal_mesh']}: {e['peak_C']:.5f} C, "
                  f"Cu {e['copper_W']:.9g} W, projected error {error:.2g} W")
        assert abs(peaks[0]-peaks[1]) < .5


if __name__ == '__main__':
    test_dc()
    test_isolation()
    test_multinet()
    test_coupled()
