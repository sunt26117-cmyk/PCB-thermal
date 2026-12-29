"""Synthetic ECU acceptance checks. Run with python -B solver/verify_ecu_thermal.py.

Uses explicit box solids and the thermal API, without a STEP reader. Dimensions
are mm in the request, heat-network coefficients are SI, and board probes are
temperature rises while ECU part temperatures are absolute Celsius.
"""
from copy import deepcopy
import json
import math

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import spsolve

import engine
import submodel
from ecu_mesh import layout
from ecu_thermal import Wall, laplacian
from thermal_ports import extend
from verify_adaptive import report
from verify_boundaries import NONLINEAR, boundary_payload
from verify_submodel import _base_payload


def box(pid, role, bounds, k=200., rho=2700., cp=900.):
    x, y, z, X, Y, Z = bounds
    a, b, c = X-x, Y-y, Z-z
    vertices = [v for h in (z, Z) for i, j in ((x, y), (X, y), (X, Y), (x, Y))
                for v in (i, j, h)]
    indices = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7]
    for i in range(4):
        j = (i+1) % 4
        indices.extend((i, j, j+4, i, j+4, i+4))
    return dict(id=pid, name='Case '+pid, role=role, bounds=bounds,
                vertices=vertices, indices=indices, volume_mm3=a*b*c,
                area_mm2=2*(a*b+b*c+c*a), wall_mm=2., k=k, rho=rho, cp=cp)


def housing():
    return dict(enabled=True, sha256='ab'*32, bounds=[-6, -7, -5, 26, 17, 5],
                offset_mm=[0., 0., 0.], rotation_deg=0,
                inside=6., outside=10., air_cm3=4., pitch_mm=4.,
                seam_W_K=0., base_W_K=0.,
                parts=[box('P1', 'top', [-6, -7, 3, 26, 17, 5], .25, 1200., 1300.),
                       box('P2', 'bottom', [-6, -7, -5, 26, 17, -3])])


def tray():
    """Bottom with integral side walls rising past the PCB, open toward +Z."""
    outer = box('P2', 'bottom', [-6, -7, -5, 26, 17, 3])
    void = box('cut', 'reference', [-4, -5, -3, 24, 15, 3])
    # Drop both top faces, reverse the cavity, bridge the two upper rims.
    outside = np.asarray(outer['indices']).reshape(-1, 3)
    inside = np.asarray(void['indices']).reshape(-1, 3)
    indices = np.vstack((outside[:2], outside[4:], inside[:2, ::-1]+8,
                         inside[4:, ::-1]+8)).ravel().tolist()
    for i in range(4, 8):
        j = 4+(i+1) % 4
        indices.extend((i, j, j+8, i, j+8, i+8))
    return dict(outer, indices=indices, vertices=outer['vertices']+void['vertices'],
                volume_mm3=32*24*8-28*20*6, area_mm2=2*32*24+112*8+96*6)


def payload(**kwargs):
    d = _base_payload(width=20, height=10, cu=[35, 35], cell=2.,
                      run_mode='steady', heat=5., cool=1., steps=16)
    d.update(environment=dict(mode='ecu'), ecu=housing(),
             sources=[['Q', 1, 8., 4., 4., 4., .1]],
             probes=[['T', 1, 8., 4., 4., 4.]],
             pads=[[1, 8.2, 4.1, 3.6, 2.25, 2000.],
                   [2, 8.2, 4.1, 3.6, 2.25, 1600.]])
    d.update(kwargs)
    return d


def checked(d):
    r = engine.run(d)
    ecu = r['ecu']
    json.dumps(ecu, allow_nan=False)
    assert ecu['model'] and ecu['nodes'] > 4
    assert ecu['air_C'] > d['ambient']
    # Picard accepts a relative 0.1% power residual on the relaxed state.
    watts = r['power_W'][0]
    tolerance = max(1.e-8, .001*watts) if r['nonlinearMode'] else 1.e-8
    assert abs(ecu['balance_W']) <= tolerance and abs(r['balance']) <= tolerance
    parts = {p['id']: p for p in ecu['parts']}
    active = [p for p in d['ecu']['parts'] if p['role'] != 'reference']
    assert set(parts) == {p['id'] for p in active}
    for p in active:
        out = parts[p['id']]
        grams = p['volume_mm3']*p['rho']*1.e-6
        np.testing.assert_allclose([out['mass_g'], out['capacity_J_K']],
                                   [grams, grams*p['cp']*.001], atol=1.e-8)
        assert out['role'] == p['role'] and out['name'] == p['name']
        assert out['peak_C'] >= out['mean_C'] >= d['ambient']
    external = sum(p['ambient_W'] for p in parts.values())
    np.testing.assert_allclose(abs(external-watts), ecu['balance_W'], atol=1.e-11, rtol=0.)
    if r.get('boundary_flux'):
        flux = r['boundary_flux'][0][0]
        board = sum(flux[k] for k in ('top_W', 'bottom_W', 'side_W', 'heatsink_W'))
        np.testing.assert_allclose(board, external, atol=.0003, rtol=0.)
        np.testing.assert_allclose(sum(c['heat_W'] for c in ecu['contacts']),
                                   flux['heatsink_W'], atol=.0001, rtol=0.)
    if d['runMode'] == 'pulse':
        assert r['transient_balance_W'] < 1.e-8
        np.testing.assert_allclose(ecu['end_time_s'], d['heat']+d['cool'])
        assert d['ambient'] < ecu['end']['air_C'] < ecu['air_C']
    return r


def network(d):
    ctx = engine.prepare(d)
    info = ctx['info']
    net = ctx['net']
    # Same linearized board films at t=0, including both TIM masks.
    initial = np.full((len(d['cu']), net.ny, net.nx), d['ambient'])
    engine.apply_nonlinear_state(net, ctx['base_state'], initial, d)
    K, C, Q, ground, ids, border = extend(net, d, ctx['Q_unit_board'].copy(), info)
    aux = dict(zip(info['aux_names'], ids))
    assert (K-K.T).max() < 1.e-12 and np.all(C > 0)
    np.testing.assert_allclose(K @ np.ones(len(C)), ground, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(Q.sum(axis=0), 1., atol=1.e-12, rtol=0.)
    assert 0 < border <= len(aux) and aux['Air'] == len(C)-1
    n = net.C.size
    assert not ground[:n].any() and not ground[aux['Air']]
    return ctx, K, C, Q[:, 0]*d['sources'][0][-1], ground, aux


def isolated_lid():
    # One 120 x 115 x 2 mm plastic plate, adiabatic sides. No PCB or air
    # coupling. The only heat sink is the external film at h_out = 10 W/m²K.
    # Reference peaks use an independent cosine-series solution of the
    # two-layer finite-volume stencil under a central 8 x 8 mm, 0.1 W load.
    d = payload()
    board = engine.board(d)[0].board
    cfg = d['ecu']
    cfg['parts'][0] = box('P1', 'top', [-50, -52.5, 3, 70, 62.5, 5], .25, 1200., 1300.)
    for pitch, peak in ((5., 34.7880998551), (1.25, 38.8206917489)):
        cfg['pitch_mm'] = pitch
        edges = []
        lid = Wall(layout(d, board)[0], 0, edges, cfg)
        g = np.zeros(len(lid.cap))
        g[lid.outer] = lid.ext
        K = laplacian(len(g), edges) + sparse.diags(g)
        Q = np.zeros((len(g), 2))
        Q[lid.inner, 0] = .1/len(lid.inner)
        dx, dy = (np.diff(np.clip((np.arange(n+1)-n/2)*pitch, -4., 4.))
                  for n in lid.shape)
        Q[lid.inner, 1] = .1*np.outer(dy, dx).ravel()/64.
        rise = spsolve(K.tocsc(), Q)
        np.testing.assert_allclose(g @ rise, .1, atol=1.e-11, rtol=0.)
        uniform = .1*(1/10.+.0015/.25)/(.120*.115)
        np.testing.assert_allclose(rise[lid.inner, 0], uniform, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(rise[lid.inner, 1].max(), peak, atol=1.e-8, rtol=0.)
        report('ECU isolated', pitch_mm=pitch, peak_cell_K=float(rise[lid.inner, 1].max()))


def static_contacts():
    d = payload()
    r = checked(d)
    ctx, K, C, Q, g, aux = network(d)
    n, air = ctx['net'].C.size, aux['Air']
    np.testing.assert_allclose(C[air], 4.e-6*1200.)
    np.testing.assert_allclose(C[n:air].sum(), 1536.e-9*(1200*1300+2700*900))
    for wall in ctx['net'].ecu.parts:
        np.testing.assert_allclose(wall.open.sum(), (32*24-8.1)*1.e-6)
    g_board = (d['top']+d['bottom'])*(20*10-8.1)*1.e-6+ctx['net'].g_side.sum()
    np.testing.assert_allclose(-K[:n, air].sum(), g_board, rtol=1.e-12)
    # TIM and the distance to the first wall cell centre are in series.
    expected_g = 3.6*2.25*1.e-6/(1/np.array([2000., 1600.])+.0005/np.array([.25, 200.]))
    # Recover contact flux independently from the assembled off-diagonal entries.
    rise = spsolve(K.tocsc(), Q)
    np.testing.assert_allclose(g @ rise, .1, atol=1.e-10)
    np.testing.assert_allclose(r['ecu']['air_C'], d['ambient']+rise[air], atol=1.e-7)
    by_id = {c['part_id']: c for c in r['ecu']['contacts']}
    assert set(by_id) == {'P1', 'P2'}
    m = ctx['nx']*ctx['ny']
    for j, pid in enumerate(('P1', 'P2')):
        contact = by_id[pid]
        assert contact['block_index'] is None
        np.testing.assert_allclose(contact['wall_heat_W'], contact['heat_W'], atol=1.e-12)
        assert contact['side'] == ('top', 'bottom')[j]
        np.testing.assert_allclose(contact['area_mm2'], 3.6*2.25, atol=1.e-9)
        links = -K[j*m:(j+1)*m, n:air].tocoo()
        np.testing.assert_allclose(links.sum(), expected_g[j], rtol=1.e-12)
        watts = links.data @ (rise[j*m+links.row]-rise[n+links.col])
        np.testing.assert_allclose(contact['heat_W'], watts, atol=1.e-8)
    # A 1 mm TIM at k=2, 10 x 10 mm, is 5 K/W. Halving the area doubles R.
    for w in (10., 5.):
        d = payload(pads=[[1, 10., 5., w, 10., 2000.]])
        ctx, matrix, _, _, _, aux = network(d)
        G = -matrix[:ctx['net'].C.size, ctx['net'].C.size:aux['Air']].sum()
        tim_resistance = 1./G - .0005/(.25*w*10*1.e-6)
        np.testing.assert_allclose(2.*tim_resistance, 100./w, atol=1.e-10)
    report('ECU static', nodes=r['ecu']['nodes'], air_C=r['ecu']['air_C'],
           contacts=r['ecu']['contacts'], balance_W=r['balance'])


def reverse_flow():
    # The conductive lid redistributes heat toward the far pad, which is
    # cooled from underneath through a second contact and a mounted base.
    d = payload(sources=[['Q', 1, 4., 5., 4., 4., .1]],
                pads=[[1, 4., 5., 4., 4., 3500.], [1, 16., 5., 4., 4., 3500.],
                      [2, 16., 5., 4., 4., 3500.]])
    d['ecu']['parts'][0]['k'] = 200.
    d['ecu']['base_W_K'] = .5
    r = checked(d)
    upper = [c['heat_W'] for c in r['ecu']['contacts'] if c['side'] == 'top']
    assert min(upper) < -.01 and max(upper) > .01
    report('ECU backflow', top_pad_W=upper)


def steady():
    d = payload()
    base = checked(d)
    d['sources'][0][-1] *= 2
    twice = checked(d)
    np.testing.assert_allclose(twice['steady'], 2*np.array(base['steady']), atol=1.e-8)
    for p, q in zip(base['ecu']['parts'], twice['ecu']['parts']):
        np.testing.assert_allclose(q['peak_C']-25., 2*(p['peak_C']-25.), atol=1.e-7)
    d = payload()
    d['ecu']['parts'][0]['k'] = 200.
    metal = checked(d)
    assert metal['steady'][0][0] < base['steady'][0][0]
    d['ecu'].update(base_W_K=.25, seam_W_K=.5)
    mounted = checked(d)
    assert mounted['steady'][0][0] < metal['steady'][0][0]
    d = payload(pads=[])
    no_pad = checked(d)
    assert not no_pad['ecu']['contacts'] and no_pad['steady'][0][0] > base['steady'][0][0]
    d['ecu']['parts'].append(box('P3', 'side', [-6, -7, -3, -4, 17, 3]))
    side = checked(d)
    d['ecu']['parts'].append(box('P4', 'reference', [0, 0, -.8, 20, 10, .8]))
    reference = checked(d)
    np.testing.assert_allclose(side['steady'], reference['steady'], atol=1.e-9)
    d = payload()
    d['ecu']['parts'][1] = tray()
    checked(d)
    ctx, _, C, _, _, aux = network(d)
    np.testing.assert_allclose(C[ctx['net'].C.size:aux['Air']].sum(),
                               (1536*1200*1300 + 2784*2700*900)*1.e-9)
    report('ECU steady', mixed_K=base['steady'][0][0], metal_K=metal['steady'][0][0],
           mounted_K=mounted['steady'][0][0], no_pad_K=no_pad['steady'][0][0])


def pulse():
    d = payload(runMode='pulse')
    r = checked(d)
    ctx, K, C, Q, ground, aux = network(d)
    # Continuous-time modal solution of C*dT/dt + K*T = Q. No stepping or LU.
    lam, U = eigh(K.toarray(), np.diag(C))
    assert lam[0] > 0
    modal = (U.T @ Q)*(-np.expm1(-lam*d['heat']))/lam
    W = ctx['W_board']
    expected = [(W @ (U @ (modal*np.exp(-lam*t)))[:W.shape[1]])[0] for t in (0., d['cool'])]
    hot = int(np.argmin(abs(np.array(r['t'])-d['heat'])))
    actual = [r['z'][i][0][0] for i in (hot, -1)]
    np.testing.assert_allclose(actual, expected, atol=.001, rtol=0.)
    end = U @ (modal*np.exp(-lam*d['cool']))
    emitted = sum(p['ambient_W'] for p in r['ecu']['end']['parts'])
    np.testing.assert_allclose(emitted, ground @ end, atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(r['ecu']['end']['air_C'], d['ambient']+end[aux['Air']], atol=.001)
    for p in d['ecu']['parts']:
        p['cp'] *= 2.
    slower = checked(d)
    np.testing.assert_allclose(slower['steady'], r['steady'], atol=1.e-9)
    assert slower['z'][hot][0][0] < actual[0]-.001
    report('ECU pulse', heat_end_K=actual[0], cool_end_K=actual[1],
           exact_K=expected, double_cp_K=slower['z'][hot][0][0],
           balance_W=r['transient_balance_W'])


def dynamic_block():
    block = dict(dynamic=True, name='A', mass_g=2., cp=900., r_sink_K_W=5.,
                 pads=[[2, 8.4, 4.1, 5., 5., 2000.]])
    d = payload(pads=[], heatsinkBlocks=[block], packages={'Q': [[2., .01]]})
    r = checked(d)
    ctx, K, C, Q, g, aux = network(d)
    sink = aux['HS_A']
    assert Q[aux['Tj_Q']] == .1 and g[sink] == 0.
    np.testing.assert_allclose(C[sink], 1.8)
    np.testing.assert_allclose(-K[sink, :ctx['net'].C.size].sum(), .05)
    np.testing.assert_allclose(K[sink, sink], .05+1/(5.+.0005/(200.*25.e-6)))
    assert r['ecu']['contacts'][0]['part_id'] == 'P2'
    report('ECU block', contact_W=r['ecu']['contacts'][0]['heat_W'])


def shared_block():
    # One pad per face lets us recover each branch independently from K.
    block = dict(dynamic=True, name='Shared', mass_g=2., cp=900., r_sink_K_W=5.,
                 pads=[[1, 8., 4., 4., 4., 2000.], [2, 15., 6., 4., 3., 1200.]])
    d = payload(runMode='pulse', pads=[], heatsinkBlocks=[block])
    result = checked(d)['ecu']
    ctx, K, C, Q, _, aux = network(d)
    sink = aux['HS_Shared']
    cells = ctx['nx']*ctx['ny']
    lam, U = eigh(K.toarray(), np.diag(C))
    modal = (U.T @ Q)/lam
    end = U @ (modal*(-np.expm1(-lam*d['heat']))*np.exp(-lam*d['cool']))
    for record, rise, tol in [(result, spsolve(K, Q), 1.e-9), (result['end'], end, 2.e-5)]:
        pads = {c['part_id']: c for c in record['contacts']}
        assert len(record['contacts']) == len(pads) == 2
        storage = 0.
        for layer, wall in enumerate(ctx['net'].ecu.parts):
            c = pads[wall.part.id]
            assert type(c['block_index']) is int and c['block_index'] == 0
            ids = layer*cells + np.arange(cells)
            board_g = -K[ids, sink].toarray().ravel()
            wall_g = -K[wall.inner, sink].toarray().ravel()
            area = np.prod(block['pads'][layer][3:5])*1.e-6
            np.testing.assert_allclose(board_g.sum(), area*block['pads'][layer][5])
            np.testing.assert_allclose(wall_g.sum(), area/(5.*28.e-6 + .0005/wall.part.k))
            incoming = board_g @ (rise[ids]-rise[sink])
            outgoing = wall_g @ (rise[sink]-rise[wall.inner])
            np.testing.assert_allclose([c['heat_W'], c['wall_heat_W']], [incoming, outgoing],
                                       atol=tol, rtol=0.)
            storage += c['heat_W'] - c['wall_heat_W']
        if record is result:
            np.testing.assert_allclose(storage, 0., atol=1.e-9)
        else:
            assert abs(storage) > 1.e-4
            np.testing.assert_allclose(storage, -(K @ end)[sink], atol=4*tol, rtol=0.)
    report('ECU shared block', end_storage_W=storage, contacts=result['end']['contacts'])


def radiating_edges():
    # Zero prescribed side convection leaves radiation as the sole edge path.
    flows = []
    for tree in (False, True):
        d = boundary_payload(tree, 'steady', environment=dict(mode='ecu'), ecu=housing(),
                             side=0., nonlinear=dict(NONLINEAR, autoNaturalConv=False),
                             pads=[[1, 9.25, 5., 3., 3., 300.]])
        r = checked(d)
        assert r['electrical']['thermal_mesh'] == ('quadtree' if tree else 'board')
        assert r['nonlinear_log']['eff_h']['h_side_eff'] > 0.
        flows.append(r['boundary_flux'][0][0]['side_W'])
        assert flows[-1] > 0.
    np.testing.assert_allclose(*flows, atol=.00015, rtol=.1)
    report('ECU radiating edges', regular_W=flows[0], quadtree_W=flows[1])


def registration():
    base = checked(payload())
    d = payload()
    # Apply the inverse of a 90-degree turn followed by (30, -4, 2) mm.
    d['ecu'].update(rotation_deg=90, offset_mm=[30., -4., 2.], bounds=[-3, 4, -7, 21, 36, 3])
    for p in d['ecu']['parts']:
        x, y, z = np.asarray(p['vertices']).reshape(-1, 3).T
        points = np.column_stack((y+4, 30-x, z-2))
        p.update(vertices=points.ravel().tolist(),
                 bounds=np.r_[points.min(0), points.max(0)].tolist())
    rotated = checked(d)
    np.testing.assert_allclose(rotated['steady'], base['steady'], atol=1.e-8)
    for key, value in [('offset_mm', [70., 0., 0.]), ('offset_mm', [0., 0., 4.]),
                       ('rotation_deg', float('inf')), ('tilt_x_deg', None),
                       ('tilt_y_deg', float('nan')), ('pitch_mm', 0.)]:
        invalid = payload()
        invalid['ecu'][key] = value
        with np.testing.assert_raises(ValueError):
            engine.run(invalid)
    for key, value in [('k', 0.), ('rho', -1.), ('role', 'bottom'), ('id', 'P2'),
                       ('shift_mm', [1, 2]), ('shift_mm', [0, 0, -4])]:
        invalid = payload()
        invalid['ecu']['parts'][0][key] = value
        with np.testing.assert_raises(ValueError):
            engine.run(invalid)
    invalid = payload()
    invalid['heatsinkBlocks'] = [dict(dynamic=True, pads=deepcopy(invalid['pads']))]
    with np.testing.assert_raises(ValueError):
        engine.run(invalid)
    for kwargs in (dict(mode='unit'), dict(focus=1), dict(cu=[35], pads=[])):
        with np.testing.assert_raises_regex(ValueError, 'ECU'):
            engine.run(payload(**kwargs))
    with np.testing.assert_raises_regex(ValueError, 'ECU'):
        submodel.run_submodel_ui(payload())
    report('ECU registration', rotated_K=rotated['steady'][0][0])


def reoriented_plates():
    from scipy.spatial.transform import Rotation
    base = payload()
    board = engine.board(base)[0].board
    expected = layout(base, board)
    for x, y, z in [(90, 0, -90), (180, 0, 0), (0, 90, 180), (0, 180, 0), (23, 90, 113)]:
        # Back-transform the same plates, with distinct assembly-local shifts.
        d = payload()
        rot = np.rint(Rotation.from_euler('xyz', [x, y, z], degrees=True).as_matrix())
        offset = [12, -4, 2]
        d['ecu'].update(tilt_x_deg=x, tilt_y_deg=y, rotation_deg=z, offset_mm=offset)
        for p, shift in zip(d['ecu']['parts'], ([2, -1, 3], [-1, 4, 0])):
            points = (np.array(p['vertices']).reshape(-1, 3)-offset) @ rot - shift
            p.update(shift_mm=shift, vertices=points.ravel().tolist(),
                     bounds=np.r_[points.min(0), points.max(0)].tolist())
        for actual, ref in zip(layout(d, board), expected):
            assert actual.axes is None
            np.testing.assert_array_equal([actual.low, actual.high], [ref.low, ref.high])
    np.testing.assert_allclose(checked(d)['steady'], checked(base)['steady'], atol=1.e-8)
    for x, y in [(1., 0.), (0., 89.99999), (90., 45.)]:
        d['ecu'].update(tilt_x_deg=x, tilt_y_deg=y)
        with np.testing.assert_raises_regex(ValueError, '平行'):
            layout(d, board)


def oblique_contacts():
    d = payload(pads=[[1, 10., 5., 6., 6., 2000.]])
    # Rotate around (10, 5) so the 6 mm square is centred at a tile vertex.
    d['ecu'].update(rotation_deg=-315, offset_mm=[10-5/math.sqrt(2), 5-15/math.sqrt(2), 0.])
    result = checked(d)
    ctx, K, _, _, _, _ = network(d)
    wall = ctx['net'].ecu.parts[0]
    # The diamond crosses each outer grid line by 3*sqrt(2)-4 mm, leaving
    # eight small right triangles. Verify individual areas and conductances.
    triangle = .5*(3*math.sqrt(2)-4)**2
    expected = np.zeros((6, 8))
    expected[1:5, 3:5] = expected[2:4, 2:6] = triangle
    expected[2:4, 3:5] = 9-2*triangle
    np.testing.assert_allclose((wall.area-wall.open)*1.e6, expected.ravel(), atol=1.e-11)
    links = -K[:ctx['net'].C.size, wall.inner]
    np.testing.assert_allclose(np.asarray(links.sum(axis=0)).ravel(),
                               expected.ravel()*1.e-6/(1/2000.+.0005/.25), atol=1.e-14)
    np.testing.assert_array_equal(wall.project(np.array([[12, 5], [10, 7], [8, 5], [10, 3]])),
                                  wall.inner[[20, 28, 27, 19]])
    # The shifted AABB still surrounds the board, but one corner lies outside
    # the real footprint. Reject even without a contact near the corner.
    d['ecu']['parts'][0]['shift_mm'] = [0, 2, 0]
    with np.testing.assert_raises_regex(ValueError, '覆盖板框'):
        layout(d, ctx['net'].problem.board)
    report('ECU oblique', tiles=int(np.count_nonzero(expected)), balance_W=result['balance'])


def seam_continuity():
    from scipy.spatial.transform import Rotation
    # Unequal aspect ratios make a wrong starting corner change the pairings.
    # Compare every seam conductance at fixed physical locations on both lids.
    for x, y in [(0, 0), (180, 0), (0, 180), (90, 0), (0, -90)]:
        d = payload()
        cfg = d['ecu']
        cfg['parts'][1] = box('P2', 'bottom', [-2, -14, -5, 22, 24, -3])
        cfg.update(tilt_x_deg=x, tilt_y_deg=y, seam_W_K=1., offset_mm=[10, 5, 0])
        rot = np.rint(Rotation.from_euler('xyz', [x, y, 0], degrees=True).as_matrix())
        for p in cfg['parts']:
            points = (np.array(p['vertices']).reshape(-1, 3)-cfg['offset_mm']) @ rot
            p.update(vertices=points.ravel().tolist(), bounds=np.r_[points.min(0), points.max(0)].tolist())
        for z in (0, 90, 180, 270):
            for dz in (0., -1.e-7, 1.e-7):
                cfg['rotation_deg'] = z+dz
                ctx, K, *_ = network(d)
                walls = ctx['net'].ecu.parts
                if not dz:
                    centers = [w.grid[0]+(np.indices(w.shape).reshape(2, -1).T+.5)*w.delta for w in walls]
                a, b = [w.project(xy) for w, xy in zip(walls, centers)]
                seam = -K[a, :][:, b].toarray()
                if not dz:
                    reference = seam
                    np.testing.assert_allclose(seam.sum(), 1., atol=1.e-12)
                else:
                    np.testing.assert_allclose(seam, reference, atol=1.e-12, rtol=0.)
    report('ECU seam continuity', poses=60)


def coupled():
    for mode in ('steady', 'pulse'):
        samples = []
        for tree in (False, True):
            d = boundary_payload(tree, mode, environment=dict(mode='ecu'), ecu=housing(),
                                 pads=[[1, 9.25, 5., 3., 3., 300.]])
            if mode == 'steady':
                d['nonlinear'] = dict(NONLINEAR)
            r = checked(d)
            e = r['electrical']
            assert e['resolved'] and e['thermal_mesh'] == ('quadtree' if tree else 'board')
            if mode == 'steady':
                assert r['nonlinear_log']['eff_h']['h_rad_top'] > 0
            samples.append(e['peak_C'])
        np.testing.assert_allclose(*samples, atol=1., rtol=0.)
        report('ECU '+mode, regular_C=samples[0], quadtree_C=samples[1])
    d = boundary_payload(True, 'steady', environment=dict(mode='ecu'), ecu=housing(),
                         sources=[['Q', 1, 10, 5, 20, 10, .01]])
    r = checked(d)
    assert r['electrical']['thermal_mesh'] == 'full_fine'
    report('ECU fallback', reason=r['electrical']['adaptive_mesh']['reason'])


if __name__ == '__main__':
    isolated_lid()
    static_contacts()
    reverse_flow()
    steady()
    pulse()
    dynamic_block()
    shared_block()
    radiating_edges()
    registration()
    reoriented_plates()
    oblique_contacts()
    seam_continuity()
    coupled()
