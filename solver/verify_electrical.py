"""Run with python -B solver/verify_electrical.py. No external board files needed."""
import base64
import json
import numpy as np
import engine
import submodel
import verify_submodel as v


def fixture():
    d = v._base_payload(width=20, height=10, cu=[35,35], cell=1,
                        run_mode='steady', heat=2, cool=2, steps=4)
    e = d['electrical'] = dict(
        enabled=True, action='dc', current_A=10, pixel_mm=.1, cell_mm=.2, alpha_per_K=0,
        rects=[dict(layer=1, x_mm=10, y_mm=5, w_mm=20, h_mm=2)],
        ports=[dict(layer=1, x_mm=x, y_mm=5, w_mm=.1, h_mm=2) for x in (.05,19.95)],
        maps=False)
    return d, e


def run(d):
    r = engine.run(d)['electrical']
    json.dumps(r, allow_nan=False)
    return r


def rejects(d, reason):
    try:
        run(d)
    except ValueError as exc:
        assert reason in str(exc), exc
        return
    raise AssertionError(reason)


def strip():
    d, e = fixture()
    preview = np.array(engine.run(d, preview=True)['fill'])
    assert preview[0].sum() == 40*255 and preview[1].sum() == 0
    e['maps'] = True
    r = run(d)
    R = 1.724e-8*.0199/(.002*35e-6)
    np.testing.assert_allclose(r['effective_mOhm'], 1000*R, rtol=1e-8)
    assert r['kcl_error_A'] < 1e-8 and r['power_error_W'] < 1e-9
    net = r['network']
    mask = np.unpackbits(np.frombuffer(base64.b64decode(net['mask_bits_le']), 'u1'), bitorder='little')
    assert mask.sum() == net['pixel_count'] == 4000
    j = np.frombuffer(base64.b64decode(r['fields']['J_A_mm2']), '<f4')
    np.testing.assert_allclose(j, 10/(2*.035), rtol=1e-5)
    e.update(current_A=20, cell_mm=.1)
    np.testing.assert_allclose(run(d)['copper_W'], 4*r['copper_W'])
    e['ports'][1] = e['ports'][0]
    rejects(d, '重叠')


def returns():
    d, e = fixture()
    p, q = e['ports']
    e['ports'] = [p, dict(q, y_mm=4.5, h_mm=1, share=.25),
                  dict(q, y_mm=5.5, h_mm=1, share=.75)]
    for mode, expected in [('shared', [10,-5,-5]), ('split', [10,-2.5,-7.5])]:
        e['return_mode'] = mode
        r = run(d)
        np.testing.assert_allclose([p['current_A'] for p in r['ports']], expected)
        assert ('drop_mV' in r) == (mode == 'shared')
    e['ports'][1]['share'] = .5
    rejects(d, '份额')


def barrels():
    d, e = fixture()
    d['cu'] = [35]*4
    e['rects'] = [dict(e['rects'][0], layer=k, h_mm=10) for k in (1,4)]
    e['ports'][1]['layer'] = 4
    rejects(d, '未导通')
    e['via_arrays'] = [dict(nx=1, ny=2, x_mm=10, y_mm=5, w_mm=2, h_mm=4, diameter_mm=.4)]
    r = run(d)
    assert len(r['via_top10']) == 2
    for via in r['vias']:
        np.testing.assert_allclose(via['segments_A'], [5]*3, atol=1e-7)
        np.testing.assert_allclose(via['peak_A_mm2'], 5/(np.pi*.025*(.4-.025)))
    e.update(action='pick', ports=[dict(layer=1, x_mm=10, y_mm=4)])
    assert run(d)['network']['via_indices'] == [0,1]


def gerber():
    d, e = fixture()
    del e['rects']
    def foil(name, *regions):
        return dict(name=name, text=v._wrap_gerber([v._gerber_rect(*row) for row in regions]))
    d.update(edge=dict(name='edge.gko', text=v._make_outline_gerber([(0,0),(20,0),(20,10),(0,10)])),
             files=[foil('t.gtl', (0,4,9.8,6), (10.2,4,20,6)), foil('b.gbl', (0,4,20,6))],
             drill=dict(name='d.drl', text=v._make_excellon([(4,5),(16,5)])), pth=False)
    rejects(d, '未导通')
    d['pth'] = True
    np.testing.assert_allclose(sorted(row['segments_A'][0] for row in run(d)['vias']), [-10,10])
    d['files'][1] = foil('b.gbl', (0,4,15,6))
    rejects(d, '未导通')


def thermal():
    d, e = fixture()
    e.update(action='coupled', current_A=5)
    fixed = run(d)
    e.update(alpha_per_K=.00393)
    hot = run(d)
    assert hot['resolved'] and hot['peak_C'] > fixed['peak_C']
    np.testing.assert_allclose(hot['copper_W'], hot['projected_W'])
    d.update(runMode='pulse', heat=2, cool=2, steps=8)
    pulse = run(d)
    assert pulse['sample_s'] == 2 and pulse['history'][-1][1:] == [0,0]
    assert pulse['max_drop_mV'] >= pulse['drop_mV']-1e-8
    d['heat'] = 20
    assert pulse['peak_C'] < run(d)['peak_C'] < hot['peak_C']
    d.update(runMode='steady', sources=[['Q1',1,10,5,2,2,.2]], packages={'Q1': [[2,.05]]})
    e.update(tj_limits_C={'Q1':30})
    r = submodel.run_submodel_ui(d)['electrical']
    assert r['thermal_mesh'] == 'full_fine' and r['first_exceeded']['kind'] == 'junction'


def limits():
    d, e = fixture()
    e.update(action='ampacity', drop_limit_mV=24.50542857, search=dict(tolerance_A=.05))
    for mode in ('steady', 'pulse'):
        d['runMode'] = mode
        a = run(d)['ampacity']
        assert a['status'] == 'bracketed' and a['lower_A'] <= 5 <= a['upper_A']+1e-7
        assert a['upper_A']-a['allowable_A'] <= .05
        assert a['first_exceeded']['constraint'] == 'drop'
    e.pop('drop_limit_mV')
    e.update(alpha_per_K=.00393, rise_limit_K=3)
    a = run(d)['ampacity']
    assert a['status'] == 'bracketed' and a['margin_A'] == a['lower_A']-10
    e['search']['max_A'] = .1
    a = run(d)['ampacity']
    assert a['status'] == 'ceiling_reached' and a['allowable_A'] is None
    d.update(sources=[['Q1',1,10,5,2,2,1]])
    assert run(d)['ampacity']['status'] == 'background_exceeded'


def thermal_bounds():
    d, e = fixture()
    e.update(action='ampacity', alpha_per_K=.00393, rise_limit_K=20, search=dict(tolerance_A=.1))
    bounds = []
    for mode, heat in [('steady',2), ('pulse',2), ('pulse',20)]:
        d.update(runMode=mode, heat=heat)
        a = run(d)['ampacity']
        assert a['status'] == 'bracketed' and a['first_exceeded']['constraint'] == 'temperature'
        bounds.append((a['lower_A'], a['upper_A']))
    steady, short, long = bounds
    assert steady[1] < long[0] and long[1] < short[0]
    d.update(runMode='steady', nonlinear=dict(enabled=True, maxIter=1))
    a = run(d)['ampacity']
    assert a['status'] == 'undetermined' and a['allowable_A'] is None


def pulse_verdict():
    d, _ = fixture()
    del d['electrical']
    d.update(runMode='pulse', sources=[['Q1',1,10,5,2,2,1]], nonlinear=dict(enabled=True,tLimitC=80))
    d['probes'] = [['P',1,10,5,2,2]]
    linear = engine.run(d)
    assert linear['steady'][0][0]+25 > 80 > linear['peak_ref_C']
    d['nonlinear']['copperK'] = dict(enabled=True)
    r = engine.run(d)
    assert r['nonlinear_log']['steady_reference']['peak_C'] > 80 > r['peak_ref_C']
    assert r['peak_ref_C'] == round(r['transient_board_peak_C'], 3)
    assert r['transient_board_peak_s'] == 2 and r['verdict'] == 'pass'


def event_locator_v01_v02_v03():
    # V01: Uniform full-copper 2L board with uniform heating -> 1st-order RC analytic T(t)
    d = v._base_payload(width=12, height=12, cu=(35, 35), cell=2,
                        h_top=200, h_bottom=200, h_side=0,
                        run_mode='pulse', heat=8, cool=2, steps=4)
    d['sources'] = [['A', 1, 6, 6, 12, 12, 1.0], ['B', 2, 6, 6, 12, 12, 1.0]]
    d['electrical'] = dict(
        enabled=True, action='coupled', current_A=0.05, pixel_mm=0.2, cell_mm=0.4,
        alpha_per_K=0.0, rise_limit_K=15.0, event_locator='high',
        rects=[dict(layer=1, x_mm=6, y_mm=6, w_mm=12, h_mm=12),
               dict(layer=2, x_mm=6, y_mm=6, w_mm=12, h_mm=12)],
        ports=[dict(layer=1, x_mm=0.2, y_mm=6, w_mm=0.4, h_mm=12),
               dict(layer=1, x_mm=11.8, y_mm=6, w_mm=0.4, h_mm=12)],
        maps=False,
    )
    net = submodel._prepare_global_network(d)['net']
    cap = float(net.C.sum())
    g_amb = 2.0 * 200.0 * (0.012 ** 2)
    r_v01 = run(d)
    p_tot = 2.0 + r_v01['copper_W']
    t_exact = -(cap / g_amb) * np.log(1.0 - (15.0 * g_amb) / p_tot)
    fe = r_v01['first_exceeded']
    assert fe is not None and fe['constraint'] == 'temperature'
    assert fe['method'] == 'brentq_rollback'
    assert fe['bracket_s'][0] <= fe['time_s'] <= fe['bracket_s'][1]
    assert (fe['bracket_s'][1] - fe['bracket_s'][0]) <= 0.02
    # Coarse outer steps (steps=4 over 8s) still locate crossing well within CN time-discretization error
    assert abs(fe['time_s'] - t_exact) < 0.08, (fe['time_s'], t_exact)
    assert r_v01['substeps_accepted'] >= 4

    # V02: Multi-source hotspot switching (Q_fast has low thermal capacitance & tighter Tj limit so it crosses first,
    # even though Q_heavy reaches a much higher board/junction temperature by step end)
    d2, e2 = fixture()
    d2.update(runMode='pulse', heat=4.0, cool=0.5, steps=4,
              sources=[['Q_fast', 1, 5, 5, 2, 2, 0.8], ['Q_heavy', 1, 15, 5, 2, 2, 2.5]],
              packages={'Q_fast': [[12.0, 0.01]], 'Q_heavy': [[15.0, 0.25]]})
    e2.update(action='coupled', current_A=2.0, alpha_per_K=0.00393,
              tj_limits_C={'Q_fast': 34.0, 'Q_heavy': 55.0}, event_locator='engineering')
    r_v02 = run(d2)
    fe2 = r_v02['first_exceeded']
    assert fe2 is not None and fe2['kind'] == 'junction' and fe2['name'] == 'Q_fast', fe2
    assert fe2['method'] == 'brentq_rollback'
    assert fe2['bracket_s'][0] <= fe2['time_s'] <= fe2['bracket_s'][1]
    assert abs(fe2['temperature_C'] - 34.0) < 0.25, fe2

    # V03: Coarse-step pulse with event_locator='engineering' tightens bracket strictly below outer step dt
    d3, e3 = fixture()
    d3.update(runMode='pulse', heat=4.0, cool=1.0, steps=4)
    e3.update(action='coupled', current_A=12.0, alpha_per_K=0.00393, rise_limit_K=15.0,
              event_locator='engineering')
    r_v03 = run(d3)
    fe3 = r_v03['first_exceeded']
    assert fe3 is not None and fe3['constraint'] == 'temperature'
    assert fe3['method'] == 'brentq_rollback'
    assert (fe3['bracket_s'][1] - fe3['bracket_s'][0]) <= 0.005, fe3
    assert abs(fe3['temperature_C'] - (25.0 + 15.0)) < 0.25, fe3


def diagnostics_d01_to_d04():
    """Task B: verify all 4 automatic bottleneck classes using pure NumPy + SciPy."""
    # D01: Copper necking (8 mm wide bars joined by a 1.6 mm narrow bridge)
    d1 = v._base_payload(width=32, height=16, cu=(35, 35), cell=2.0, run_mode='steady')
    d1['electrical'] = dict(
        enabled=True, action='dc', current_A=20.0, pixel_mm=0.2, cell_mm=0.4,
        rects=[
            dict(layer=1, x_mm=7.0, y_mm=8.0, w_mm=12.0, h_mm=8.0),
            dict(layer=1, x_mm=16.0, y_mm=8.0, w_mm=6.0, h_mm=1.6),
            dict(layer=1, x_mm=25.0, y_mm=8.0, w_mm=12.0, h_mm=8.0),
        ],
        ports=[
            dict(name='IN', layer=1, x_mm=2.0, y_mm=8.0, w_mm=1.6, h_mm=7.6),
            dict(name='OUT', layer=1, x_mm=30.0, y_mm=8.0, w_mm=1.6, h_mm=7.6),
        ],
    )
    r1 = run(d1)
    diag1 = r1['diagnostics']
    necks = [f for f in diag1['findings'] if f['category'] == 'copper_necking']
    assert necks, diag1
    n0 = necks[0]
    assert 12.0 <= n0['x_mm'] <= 20.0, n0
    assert 1.0 <= n0['metrics']['effective_width_mm'] <= 2.3, n0['metrics']
    assert n0['metrics']['baseline_width_mm'] >= 6.0, n0['metrics']

    # D02: Via bottleneck (overloaded L1->L2 via pair carrying 25 A)
    d2 = v._base_payload(width=32, height=16, cu=(35, 35), cell=2.0, run_mode='steady')
    d2['electrical'] = dict(
        enabled=True, action='dc', current_A=25.0, pixel_mm=0.2, cell_mm=0.4,
        rects=[
            dict(layer=1, x_mm=10.0, y_mm=8.0, w_mm=18.0, h_mm=6.0),
            dict(layer=2, x_mm=22.0, y_mm=8.0, w_mm=18.0, h_mm=6.0),
        ],
        via_arrays=[dict(x_mm=16.0, y_mm=8.0, w_mm=3.0, h_mm=4.0, nx=2, ny=1, diameter_mm=0.5)],
        ports=[
            dict(name='IN', layer=1, x_mm=2.0, y_mm=8.0, w_mm=1.6, h_mm=5.6),
            dict(name='OUT', layer=2, x_mm=30.0, y_mm=8.0, w_mm=1.6, h_mm=5.6),
        ],
    )
    r2 = run(d2)
    diag2 = r2['diagnostics']
    v_finds = [f for f in diag2['findings'] if f['category'] == 'via_bottleneck']
    assert v_finds, diag2
    assert v_finds[0]['metrics']['peak_via_J_A_mm2'] > 80.0, v_finds[0]['metrics']
    assert v_finds[0]['metrics']['recommended_add_vias'] >= 2, v_finds[0]['metrics']

    # D03: Current crowding at a 90-degree inner L-bend corner
    d3 = v._base_payload(width=28, height=28, cu=(35, 35), cell=2.0, run_mode='steady')
    d3['electrical'] = dict(
        enabled=True, action='dc', current_A=25.0, pixel_mm=0.2, cell_mm=0.4,
        rects=[
            dict(layer=1, x_mm=11.0, y_mm=7.0, w_mm=18.0, h_mm=6.0),
            dict(layer=1, x_mm=17.0, y_mm=15.0, w_mm=6.0, h_mm=18.0),
        ],
        ports=[
            dict(name='IN', layer=1, x_mm=2.8, y_mm=7.0, w_mm=1.2, h_mm=5.6),
            dict(name='OUT', layer=1, x_mm=17.0, y_mm=23.2, w_mm=5.6, h_mm=1.2),
        ],
    )
    r3 = run(d3)
    diag3 = r3['diagnostics']
    crowds = [f for f in diag3['findings'] if f['category'] == 'current_crowding']
    assert crowds, diag3
    assert crowds[0]['metrics']['crowding_ratio'] >= 1.5, crowds[0]['metrics']

    # D04: Thermal dissipation bottleneck in coupled mode (high-power MOS next to low-J wide copper)
    d4 = v._base_payload(width=32, height=20, cu=(35, 35), cell=2.0, run_mode='steady')
    d4['sources'] = [['Q_hot', 1, 16.0, 10.0, 4.0, 4.0, 4.5]]
    d4['electrical'] = dict(
        enabled=True, action='coupled', current_A=3.0, pixel_mm=0.2, cell_mm=0.4,
        rise_limit_K=40.0,
        rects=[dict(layer=1, x_mm=16.0, y_mm=10.0, w_mm=24.0, h_mm=8.0)],
        ports=[
            dict(name='IN', layer=1, x_mm=5.0, y_mm=10.0, w_mm=1.6, h_mm=7.6),
            dict(name='OUT', layer=1, x_mm=27.0, y_mm=10.0, w_mm=1.6, h_mm=7.6),
        ],
    )
    r4 = run(d4)
    diag4 = r4['diagnostics']
    therms = [f for f in diag4['findings'] if f['category'] == 'thermal_bottleneck']
    assert therms, diag4
    assert 'Q_hot' in therms[0]['metrics']['nearby_sources'], therms[0]['metrics']


if __name__ == '__main__':
    for case in (strip, returns, barrels, gerber, thermal, limits, thermal_bounds, pulse_verdict,
                 event_locator_v01_v02_v03, diagnostics_d01_to_d04):
        case()
        print('PASS', case.__name__)
