"""Small CPU regressions for driven, massless barrels. Run python -B solver/verify_loaded_via.py."""
import json
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from numpy.testing import assert_allclose

import engine
from electrical.barrel import BarrelModel, axial_profile, reduce_well
from pcbthermal.viawell import kron_barrel
from verify_submodel import _base_payload


GAP = np.array([.013, .031, .019])          # axial W/K
SEG = np.array([.008, .004, .002])          # distributed W
RIM = np.array([.0009, 0., .0003, 0.])     # wall share of contact losses
SINK = np.array([.043, .018, .051, .032])
SHEET = np.array([.022, .015, .038, .009])


def explicit(well, rim):
    """Independent network with four sheet nodes, four wall nodes and three midpoints.

    Split each uniformly heated span in two. Quarter loads at both ends and a
    half load in the middle reproduce the exact parabolic midpoint. Identify
    ideal contacts as one node, independently of the production penalty.
    """
    k = np.zeros((11, 11))
    k[:4, :4] = np.diag(SINK)
    q = np.r_[SHEET, rim, SEG / 2]
    ids = np.arange(len(k))

    def edge(a, b, conductance):
        k[a, a] += conductance
        k[b, b] += conductance
        k[a, b] -= conductance
        k[b, a] -= conductance

    for i, w in enumerate(well):
        if np.isinf(w):
            ids[i+4] = i
        else:
            edge(i, i+4, w)
    for i, g in enumerate(GAP):
        edge(i+4, i+8, 2*g)
        edge(i+8, i+5, 2*g)
        q[i+4:i+6] += SEG[i]/4
    tie = np.eye(len(k))[ids][:, np.unique(ids)]
    t = tie @ np.linalg.solve(tie.T @ k @ tie, tie.T @ q)
    assert_allclose(SINK @ t[:4], q.sum(), rtol=1e-12)
    return t[:4], t[4:8], t[8:]


def check_condensation():
    worst = 0.
    for contacts in ([1153., 0., 1160., 0.], [.03, .07, .021, .1],
                     [0., .055, 0., 0.], [np.inf, 0., .03, np.inf], [np.inf]*4):
        well = np.array(contacts)
        rim = RIM * (well > 0)
        ref_board, ref_wall, ref_mid = explicit(well, rim)
        qb = rim + .5*(np.r_[SEG, 0.] + np.r_[0., SEG])
        h, p = reduce_well(GAP, well)
        g = kron_barrel(GAP, well)
        deposited = p.T @ qb
        assert np.all(deposited[well == 0] == 0)
        assert np.all(p >= 0)
        assert_allclose(deposited.sum(), qb.sum(), rtol=1e-13)
        board = np.linalg.solve(np.diag(g.sum(axis=1) + SINK) - g, SHEET + deposited)
        wall = h @ qb + p @ board
        mid, mean, _, _ = axial_profile(wall, SEG, GAP)
        # Simpson integration is exact on the quadratic temperature profile.
        ref_mean = (ref_wall[:-1] + 4*ref_mid + ref_wall[1:])/6
        for actual, expected in ((board, ref_board), (wall, ref_wall),
                                 (mid, ref_mid), (mean, ref_mean)):
            assert_allclose(actual, expected, rtol=0., atol=2e-10)
            worst = max(worst, float(np.max(abs(actual-expected))))
    assert not kron_barrel(GAP, np.zeros(4)).any()
    with np.testing.assert_raises(ValueError):
        reduce_well(GAP, np.zeros(4))
    print('Explicit vs condensed, maximum error K', worst)


def check_profile():
    # Rising and falling endpoints, interior maxima, a clamped maximum and a cold span.
    wall = np.array([[20., 21., 19., 22.], [30., 30., 29., 29.]])
    rise = np.array([[4., 8., 0.], [8., 1., 0.]])
    mid, mean, peak, pos = axial_profile(wall, rise*GAP, GAP)
    s = np.linspace(0., 1., 257)
    samples = ((1-s)*wall[:, :-1, None] + s*wall[:, 1:, None]
               + .5*rise[..., None]*s*(1-s))
    assert_allclose(mid, samples[..., 128], atol=1e-12)
    assert_allclose(mean, (samples[..., 0]+4*mid+samples[..., -1])/6, atol=1e-12)
    assert_allclose(peak, samples.max(axis=-1), atol=1e-12)
    assert_allclose(pos, [[.75, .25, 1.], [.5, 0., 0.]], atol=1e-12)


def check_footprint():
    """Known nonuniform board field with two different pixels on the same leaf."""
    via = SimpleNamespace(x=.001, y=.002, diameter=.0004)
    well = np.array([.03, 0., .051, 0.])
    cells, weights = np.array([0, 2, 2, 3]), np.array([.1, .2, .4, .3])
    record = ((cells, None, weights), GAP, well, [1., 0., 1., 0.])
    net = SimpleNamespace(mesh=SimpleNamespace(size=np.array([1, 1, 2, 1])),
                          links=SimpleNamespace(via_records={1: record}),
                          problem=SimpleNamespace(vias=[None, via]))
    # The unselected via has index zero. Keep the old centre sample on leaf 1.
    old = sp.csr_matrix((np.ones(5), ([0, 1, 5, 9, 13], np.arange(5))), shape=(16, 5))
    circuit = SimpleNamespace(mapping=old, barrels=[(1, via, np.arange(1, 5))],
                              foil_count=1, first_barrel=2, size=5)
    model = BarrelModel(circuit, net)
    field = np.array([[1., 5., 2., 3.], [9., 7., 12., 1.],
                      [7., 2., 4., 9.], [5., 3., 1., 2.]])
    footprint = np.array([.1, 0., .6, .3])
    ts = field @ footprint
    qb = RIM + .5*(np.r_[SEG, 0.] + np.r_[0., SEG])
    # Independent tridiagonal wall balance, with the sheet temperature prescribed.
    y = np.diag(well + np.r_[GAP, 0.] + np.r_[0., GAP]) - np.diag(GAP, 1) - np.diag(GAP, -1)
    passive = np.linalg.solve(y, well*ts)
    loaded = np.linalg.solve(y, well*ts + qb)
    sheet_load = well*np.linalg.solve(y, qb)
    m = circuit.mapping
    assert_allclose(m[:, 0].toarray(), old[:, 0].toarray())
    assert_allclose(m.T @ np.ones(16), 1., atol=1e-13)
    projected = m[:, 1:] @ qb
    assert_allclose(projected.reshape(4, 4), np.outer(sheet_load, footprint), atol=1e-14)
    assert_allclose(projected.sum(), qb.sum(), atol=1e-14)
    assert_allclose(field.ravel() @ projected, passive @ qb, atol=1e-14)
    base = m.T @ field.ravel() + 25.
    assert_allclose(base[1:], passive + 25., atol=1e-12)
    sol = dict(heat=np.r_[RIM.sum(), qb], loss=np.r_[2*RIM[RIM > 0], SEG])
    out, = model.report(circuit, sol, base, dict(state=field.ravel(), ambient=25., sample_s=.1))
    assert_allclose(out['board_layer_C'], field[:, 1] + 25.)
    assert_allclose(out['barrel_layer_C'], loaded + 25., atol=1e-12)
    assert out['sample_s'] == .1
    print('Unequal leaf temperatures, load conservation and reciprocity OK')


def check_engine(mode, alpha):
    d = _base_payload(width=12, height=8, cu=[35]*4, cell=1., heat=.12, cool=.04, steps=4)
    d['fields'] = False
    d['electrical'] = dict(
        enabled=True, action='coupled', thermal_mode=mode, maps=False,
        current_A=4., pixel_mm=.1, cell_mm=.2, alpha_per_K=alpha,
        rects=[dict(layer=k, x_mm=6, y_mm=4, w_mm=12, h_mm=2) for k in (1, 3)],
        ports=[dict(layer=k, x_mm=x, y_mm=4, w_mm=.2, h_mm=2) for k, x in ((1, .1), (3, 11.9))],
        via_arrays=[dict(nx=1, ny=1, x_mm=6, y_mm=4, w_mm=1, h_mm=1, diameter_mm=.4)])
    result = engine.run(d)
    e = result['electrical']
    json.dumps(e, allow_nan=False)
    assert e['resolved'] and e['thermal_mesh'] == ('quadtree' if mode == 'smart' else 'board')
    assert e['kcl_error_A'] < 1e-8 and e['power_error_W'] < 1e-9
    assert result['transient_balance_W'] < 1e-8
    assert_allclose(e['projected_W'], e['copper_W'], atol=1e-12, rtol=0.)
    assert_allclose(e['copper_W'], 4*e['drop_mV']/1000, atol=1e-9, rtol=0.)
    row, = e['vias']
    assert_allclose([e['sample_s'], row['sample_s']], d['heat'], atol=1e-12)
    assert_allclose(row['segments_A'], [4., 4., 0.], rtol=0., atol=1e-8)
    assert row['layer_C'] == row['board_layer_C'] and row['rim_contact'] == [1., 0., 1., 0.]
    wall = np.array(row['barrel_layer_C'])
    assert wall[1] > row['layer_C'][1] + .1
    area = np.pi*25e-6*(.4e-3 - 25e-6)
    dielectric = (1.6e-3 - 4*35e-6)/3
    # Electrical nodes are at copper midplanes. Thermal conductance uses the
    # effective barrel length including half the mean foil thickness.
    r0 = 1.724e-8*(dielectric + 35e-6)/area
    g = 398.*area/(dielectric + 17.5e-6)
    watts = np.array(row['segment_W'])
    mean = np.array(row['barrel_mean_C'])
    assert_allclose(watts, np.square(row['segments_A'])*r0*(1+alpha*(mean-20)), rtol=2e-9, atol=1e-13)
    assert_allclose(watts.sum(), row['copper_W'], rtol=1e-12)
    assert_allclose(g*(2*wall[1]-wall[0]-wall[2]), .5*watts[:2].sum(), atol=1e-12)
    assert_allclose(wall[2], wall[3], atol=1e-10)
    mid = np.array(row['barrel_mid_C'])
    assert_allclose(mid, (wall[1:]+wall[:-1])/2 + watts/(8*g), atol=1e-10)
    assert_allclose(mean, (wall[:-1] + 4*mid + wall[1:])/6, atol=1e-10)
    peak = max(row['barrel_peak_C'])
    assert peak > max(wall) and peak > max(mid)
    assert e['diagnostics']['via_groups'][0]['peak_C'] == round(peak, 2)
    print(mode, 'alpha', alpha, 'nodes', result['nodes'], 'wall peak C', peak, 'via W', watts.sum())


if __name__ == '__main__':
    check_condensation()
    check_profile()
    check_footprint()
    check_engine('smart', .00393)
    check_engine('board', .00393)
    check_engine('smart', 0.)
