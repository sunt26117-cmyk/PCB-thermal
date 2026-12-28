"""End-to-end comparison of load-aware and default thermal grids on two DC nets.

Run with python -B solver/verify_load_focus.py. The Gerbers are rasterized by
the normal import path. No native CPU library or external board is required.
"""
import json
import os

if __name__ == '__main__':
    # Avoid BLAS thread startup on every small CG dot product.
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

import engine
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber


def fixture(focus):
    width, height = 28.8, 14.4
    d = _base_payload(width=width, height=height, cu=(35, 35), cell=2.,
                      run_mode='pulse', heat=.35, cool=0., steps=4)
    rails = [_gerber_rect(.9, y-.9, 9.9, y+.9) for y in (3., 11.4)]
    # Each 0.15 mm slit separates two disconnected islands within a 0.6 mm
    # base cell. Their outer edges also request ordinary level-one splits.
    islands = []
    for x in (13.2, 18., 22.8, 26.4):
        islands.extend([_gerber_rect(x-1.05, 1.05, x+.15, 13.35),
                        _gerber_rect(x+.3, 1.05, x+1.35, 13.35)])
    # Q1 lies on the main rail. Q2 and Far are both outside the 4.8 mm
    # power buffer, on the conducting backplane below two different slits.
    pads = [['P1', 1, 4.8, 3., 1.2, 1.2], ['P2', 2, 18., 10.8, 1.2, 1.2]]
    d.update(fields=False, rasterMM=.15,
             edge=dict(name='board.gko', text=_make_outline_gerber(
                 [(0, 0), (width, 0), (width, height), (0, height)])),
             files=[dict(name='top.gtl', text=_wrap_gerber(rails + islands)),
                    dict(name='bottom.gbl', text=_wrap_gerber([_gerber_rect(0, 0, width, height)]))],
             sources=[[f'Q{i}', *pad[1:], watts] for i, (pad, watts) in
                      enumerate(zip(pads, (.04, .07)), 1)],
             probes=pads + [['Far', 2, 22.95, 6.6, .6, .6]],
             packages={'Q1': [[.7, .005], [1.8, .01]], 'Q2': [[1.2, .006], [1., .015]]})

    def ports(y):
        return [dict(layer=1, x_mm=x, y_mm=y, w_mm=.6, h_mm=1.2) for x in (1.5, 9.3)]

    d['electrical'] = dict(
        enabled=True, action='coupled', thermal_mode='smart', transient_backend='cpu',
        pixel_mm=.15, cell_mm=.3, alpha_per_K=.00393, maps=False,
        current_A=4., ports=ports(3.),
        additional_networks=[dict(name='Aux', current_A=1.5, ports=ports(11.4))],
        adaptive_mesh=dict(enabled=True, max_level=1, max_extra_level=2,
                           solver='cg', load_focus=focus))
    return d


def run(focus):
    d = fixture(focus)
    r = engine.run(d)
    e = r['electrical']
    meta = e['adaptive_mesh']
    plan = meta.get('load_focus', {})
    nodes = e['performance']['thermal_nodes']
    nets = e['networks']
    print(json.dumps(dict(
        focus=focus, plan=plan, board_nodes=nodes, engine_s=e['performance']['total_s'],
        port_cells={p['name']: p['cells'] for p in r['ports']},
        current_A=[n['current_A'] for n in nets], copper_W=[n['copper_W'] for n in nets],
        drop_mV=[n['max_drop_mV'] for n in nets], peak_C=e['peak_C'],
        pad_and_far_end_K=r['z'][-1][0], junction_end_K=r['aux'][-1][0],
        steady_probe_K=r['steady'][0], transient_balance_W=r['transient_balance_W']),
        allow_nan=False), flush=True)
    assert e['thermal_mesh'] == 'quadtree' and meta['solver'] == 'cg'
    assert 0 < nodes < 50_000 and meta['candidate_nodes'] == nodes
    assert plan.get('active', False) is focus, plan
    if focus:
        assert (plan['networks'], plan['sources'], plan['probes']) == (2, 2, 3)
        assert plan['relaxed_level_1'] > 0 and plan['relaxed_level_2'] > 0
    np.testing.assert_allclose(meta['minimum_pitch_mm'], [.15, .15], atol=1e-12, rtol=0)
    assert e['resolved'] and not e['exceeded'] and e['first_exceeded'] is None
    assert abs(e['sample_s'] - d['heat']) < 1e-12
    assert abs(r['transient_balance_W']) < 1e-8
    assert e['kcl_error_A'] < 1e-7 and e['power_error_W'] < 1e-9
    assert [n['current_A'] for n in nets] == [4., 1.5]
    for n in nets:
        amps = n['current_A']
        np.testing.assert_allclose([p['current_A'] for p in n['ports']], [amps, -amps],
                                   atol=1e-7, rtol=0)
        assert n['copper_W'] > 0 and n['max_drop_mV'] > 0
        np.testing.assert_allclose(n['projected_W'], n['copper_W'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(sum(n['copper_W'] for n in nets), e['projected_W'],
                               atol=1e-12, rtol=0)
    assert r['aux_names'] == ['Tj_Q1', 'Tj_Q2']
    # Each two-stage Cauer device has its own dissipated power and pad.
    tj_minus_pad = np.subtract(r['aux_steady'][0], r['steady'][0][:2])
    np.testing.assert_allclose(tj_minus_pad, [.04 * 2.5, .07 * 2.2], atol=1e-4, rtol=0)
    assert r['z'][-1][0][2] > .001  # A measurable remote response during the pulse.
    return r


def test_load_focus():
    base, candidate = run(False), run(True)
    a, b = base['electrical'], candidate['electrical']
    assert b['performance']['thermal_nodes'] < a['performance']['thermal_nodes']
    np.testing.assert_allclose(base['t'], candidate['t'], atol=1e-12, rtol=0)
    errors = {key: float(np.max(np.abs(np.subtract(base[key], candidate[key]))))
              for key in ('steady', 'aux_steady', 'z', 'aux')}
    errors.update({key: abs(a[key] - b[key]) for key in ('peak_C', 'board_peak_C')})
    print('Max absolute errors (K)', json.dumps(errors, allow_nan=False), flush=True)
    assert max(errors.values()) <= .01
    assert a['thermal_hotspot']['kind'] == b['thermal_hotspot']['kind'] == 'junction'
    assert a['thermal_hotspot']['name'] == b['thermal_hotspot']['name'] == 'Q1'
    for old, new in zip(a['networks'], b['networks']):
        assert (old['nodes'], old['branches']) == (new['nodes'], new['branches'])
        np.testing.assert_allclose(new['max_drop_mV'], old['max_drop_mV'], rtol=.001, atol=0)
        np.testing.assert_allclose(new['copper_W'], old['copper_W'], rtol=.005, atol=0)
    # A probe over the remote slit must retain its original integration cells,
    # even though it has no power of its own and is far from either rail.
    for key in ('name', 'role', 'area_mm2', 'cells'):
        assert [p[key] for p in base['ports']] == [p[key] for p in candidate['ports']], key

    # Exceed the supported 4 x 0.6 mm hotspot buffer. These uniform rails
    # have no hotspot seeds, so the original grid should be exactly restored.
    oversized = fixture(True)
    oversized['electrical']['adaptive_mesh']['refine_radius_mm'] = 2.5
    fallback = engine.run(oversized)['electrical']
    meta = fallback['adaptive_mesh']
    assert not meta['load_focus']['active'] and meta['load_focus']['reason']
    assert meta['hotspot_seeds'] == 0 and fallback['resolved']
    assert fallback['performance']['thermal_nodes'] == a['performance']['thermal_nodes']
    np.testing.assert_allclose(fallback['peak_C'], a['peak_C'], atol=1e-8, rtol=0)
    print('Oversized buffer restored original grid', meta['candidate_nodes'], flush=True)


if __name__ == '__main__':
    test_load_focus()
    print('PASS load-focused quadtree with two rails, two packages and a remote probe')
