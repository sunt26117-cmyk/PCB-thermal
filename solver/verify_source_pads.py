"""Small black-box regressions. Run python -B solver/verify_source_pads.py.

Only the normal engine and submodel entry points are exercised. The references
use ordinary rectangular sources, independent pad probes and energy balances.
"""
import numpy as np
from numpy.testing import assert_allclose

import engine
import submodel
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber


def fixture():
    d = _base_payload(width=24, height=16, cu=[35, 35], cell=1, heat=.12, cool=.06, steps=4)
    d.update(fields=False, sources=[['Q1', 1, 14, 9, 6, 4, .5]],
             probes=[['A', 1, 12, 8, 2, 2], ['B', 1, 16, 10, 1, 2], ['Gap', 1, 14, 9, 1, 1]],
             sourcePads={'Q1': [dict(dx=-2, dy=-1, w=2, h=2), dict(dx=2, dy=1, w=1, h=2)]})
    return d


def check_port(result, layer, areas, shares, mode='power'):
    port, = [p for p in result['ports'] if p['name'] == 'Q1' and p['role'] == 'source']
    assert port['layer'] == layer and port['copperOnly'] and port['pad_mode'] == mode
    rows = port['pad_shares']
    assert_allclose([v['area_mm2'] for v in rows], areas, atol=1e-10, rtol=0)
    assert_allclose([v['share'] for v in rows], shares, atol=1e-10, rtol=0)
    assert_allclose(sum(v['share'] for v in rows), 1., atol=1e-12, rtol=0)
    return rows


def compare_outputs(actual, ref):
    for key in ('steady', 't', 'z', 'power_W', 'transient_board_peak_C'):
        assert_allclose(actual[key], ref[key], atol=1e-9, rtol=0, err_msg=key)
    assert abs(actual['balance']) < 1e-9 and actual['transient_balance_W'] < 1e-9


def uniform_and_split():
    # Two adjacent pads tile the original rectangle. The board response,
    # including thermal storage and cooling, should be identical.
    d = fixture()
    d['sourcePads']['Q1'] = [dict(dx=x, dy=0, w=3, h=4) for x in (-1.5, 1.5)]
    tiled = engine.run(d)
    check_port(tiled, 1, [12, 12], [.5, .5])
    del d['sourcePads']
    compare_outputs(tiled, engine.run(d))

    # Independent finite-volume reference with separate powers on each pad.
    for manual, shares in ((False, [2/3, 1/3]), (True, [.25, .75])):
        d = fixture()
        if manual:
            for pad, weight in zip(d['sourcePads']['Q1'], (3, 9)):
                pad['weight'] = weight
        result = engine.run(d)
        check_port(result, 1, [4, 2], shares)
        del d['sourcePads']
        d['sources'] = [[*p, .5*f] for p, f in zip(d['probes'][:2], shares)]
        compare_outputs(result, engine.run(d))
        # On the first small step the gap must stay colder than either pad.
        a, b, gap = result['z'][1][0]
        assert min(a, b) > gap
        if manual:
            assert b > a

    # One unit-response column per device. Move the original device to L2
    # without changing the offsets, leaving an ordinary heater in column 0.
    d = fixture()
    d['sources'][0][1:4] = [2, 10, 7]
    d['sources'].insert(0, ['Other', 1, 2, 2, 2, 2, .03])
    d['probes'] = [['A', 2, 8, 6, 2, 2], ['B', 2, 12, 8, 1, 2], ['Opposite', 1, 12, 8, 1, 2]]
    for pad, weight in zip(d['sourcePads']['Q1'], (0, 7)):
        pad['weight'] = weight
    moved = engine.run(d)
    row, = check_port(moved, 2, [2], [1])
    assert row['index'] == 2 and (row['x_mm'], row['y_mm']) == (12., 8.)
    cold, hot, opposite = moved['z'][1][0]
    assert hot > max(cold, opposite)
    unit = engine.run(dict(d, mode='unit'))
    assert_allclose(unit['power_W'], [1., 1.], atol=1e-12, rtol=0)
    assert_allclose(np.array([.03, .5]) @ unit['steady'], moved['steady'][0], atol=1e-9, rtol=0)
    assert_allclose(np.array([.03, .5]) @ np.asarray(unit['z']), np.asarray(moved['z'])[:, 0],
                    atol=1e-9, rtol=0)
    del d['sourcePads']
    d['sources'][1] = ['Q1', 2, 12, 8, 1, 2, .5]
    compare_outputs(moved, engine.run(d))
    print('Uniform, area, manual, layer move, zero weight and unit columns passed')


def check_ladder(result, shares, watts, resistance, capacity=None):
    # For unequal pad temperatures, the weights distribute terminal
    # conductance. The total resistance is observable directly from Tj.
    j = result['aux_names'].index('Tj_Q1')
    board = np.asarray(result['steady'][0])[:2]
    tj = result['aux_steady'][0][j]
    assert abs(board[0]-board[1]) > 1e-5
    assert_allclose(tj - board @ shares, watts*resistance, atol=2e-8, rtol=0)
    if capacity is None:
        return
    t = np.asarray(result['t'])
    tj = np.asarray(result['aux'])[:, 0, j]
    pad = np.asarray(result['z'])[:, 0, :2] @ shares
    flow = (tj-pad)/resistance
    stored = capacity*np.diff(tj)/np.diff(t)
    # Only full Crank-Nicolson intervals have both endpoints in the output.
    # The first interval of each phase consists of two implicit half steps.
    full = (t[:-1] > 0) & (abs(t[:-1]-.12) > 1e-10)
    power = watts*(t[:-1] < .12)
    assert np.any(full & (power > 0)) and np.any(full & (power == 0))
    assert_allclose((stored + .5*(flow[:-1]+flow[1:]))[full], power[full], atol=1e-9, rtol=0)
    assert result['transient_balance_W'] < 1e-9


def ladders():
    d = fixture()
    d.update(packages={'Q1': [[2.5, .03]]},
             submodel=dict(margin_mm=2., fine_cell_mm=.5, target_names=['Q1'], bidirectional_power=False))
    # Reindex when the first source remains outside the fine window.
    d['sources'].insert(0, ['Other', 2, 2, 2, 2, 2, .02])
    d['sourcePads']['Other'] = [dict(dx=0, dy=0, w=2, h=2)]
    for run in (engine.run, submodel.run_submodel_ui):
        result = run(d)
        check_port(result, 1, [4, 2], [2/3, 1/3], 'conductance')
        check_ladder(result, [2/3, 1/3], .5, 2.5, .03)
        if run is submodel.run_submodel_ui:
            win = result['submodel']['window']
            assert win['in_source_indices'] == [1] and win['sub_x0'] > 0 and win['sub_y0'] > 0
            assert win['in_probe_indices'] == [0, 1, 2]
        two = run(dict(d, runMode='steady', packages={'Q1': [[.7, .02], [1.8, .03]]}))
        check_ladder(two, [2/3, 1/3], .5, 2.5)
    print('Cauer steady resistance, transient capacitance and shifted submodel passed')


def gerber():
    def foil(name, *rects):
        return dict(name=name, text=_wrap_gerber([_gerber_rect(*r) for r in rects]))
    d = fixture()
    d.update(edge=dict(name='edge.gko', text=_make_outline_gerber([(0, 0), (24, 0), (24, 16), (0, 16)])),
             files=[foil('top.gtl', (0, 7, 11.5, 9), (15.5, 9, 24, 11)), foil('bot.gbl', (0, 0, 24, 16))],
             rasterMM=.1, copperOnly=True, submodel=dict(margin_mm=2., fine_cell_mm=.5))
    return d


def check_gerber():
    # The first pad covers 4 mm², but only 1 mm² is copper on L1.
    d = gerber()
    d['sources'][0][1] = 2
    check_port(engine.run(d), 2, [4, 2], [2/3, 1/3])
    d['sources'][0][1] = 1
    d['probes'][0] = ['A', 1, 11.25, 8, .5, 2]
    d['packages'] = {'Q1': [[2.5, .03]]}
    for run in (engine.run, submodel.run_submodel_ui):
        result = run(d)
        check_port(result, 1, [1, 2], [1/3, 2/3], 'conductance')
        check_ladder(result, [1/3, 2/3], .5, 2.5, .03)
    del d['packages']['Q1']
    d.update(runMode='steady', electrical=dict(
        enabled=True, action='coupled', thermal_mode='smart', current_A=.5,
        alpha_per_K=0., maps=False, pixel_mm=.1, cell_mm=.4,
        ports=[dict(layer=2, x_mm=x, y_mm=8, w_mm=.4, h_mm=1) for x in (3, 21)]))
    result = engine.run(d)
    assert result['electrical']['thermal_mesh'] == 'quadtree'
    check_port(result, 1, [1, 2], [1/3, 2/3])
    # Compare a plain source against the explicit pad on exactly the same
    # rectangle. 0.13 of 0.38 mm is copper, regardless of leaf averages.
    rect = dict(d, sources=[['Q1', 1, 11.56, 8, .38, 1., .5]], sourcePads={})
    plain = engine.run(rect)
    port = plain['ports'][0]
    assert port['copperOnly'] and abs(port['fill']-.13/.38) < 1e-10, port
    explicit = engine.run(dict(rect, sourcePads={'Q1':[dict(dx=0,dy=0,w=.38,h=1.)]}))
    assert_allclose(plain['steady'], explicit['steady'], rtol=0, atol=1e-9)
    rect['sources'][0][2] = 11.75
    empty = engine.run(rect)
    assert not empty['ports'][0]['copperOnly'] and empty['ports'][0]['warnings']
    assert abs(empty['balance']) < 1e-8
    rect['sources'][0][2:5] = [11.895, 8, .8]
    trace = engine.run(rect)
    trace_port = trace['ports'][0]
    assert not trace_port['copperOnly'] and '0.625%' in trace_port['warnings'][0]
    assert_allclose(trace['steady'], engine.run(dict(rect,copperOnly=False))['steady'],
                    atol=1e-9,rtol=0)
    assert not engine.run(dict(rect,electrical={}))['ports'][0]['copperOnly']
    rect['sources'][0][2] = 11.89
    assert engine.run(rect)['ports'][0]['copperOnly']
    # This pad is on the bare half of a partially copper-filled coarse cell.
    d['sourcePads']['Q1'][0] = dict(dx=-2.25, dy=-1, w=.2, h=1)
    d['copperOnly'] = False
    for case in (d, dict(d, electrical={})):
        with np.testing.assert_raises_regex(ValueError, '未命中有效铜面'):
            engine.run(case)
    print('Gerber layer selection, partial copper, local raster and empty contact rejection passed')


def active(mode):
    d = _base_payload(width=20, height=12, cu=[35]*4, cell=1., run_mode='steady')
    d.update(fields=False, sources=[['Q1', 2, 10, 6, 6, 2, .1]],
             probes=[['A', 2, 8, 6, 2, 2], ['B', 2, 12, 6, 1, 2], ['Gap', 2, 10, 6, 1, 1]],
             sourcePads={'Q1': [dict(dx=-2, dy=0, w=2, h=2), dict(dx=2, dy=0, w=1, h=2)]},
             packages={'Q1': [[2.5, .03]]}, nonlinear=dict(enabled=True, relax=1., tolT=1e-6, tolP=1e-7, maxIter=60))
    d['electrical'] = dict(
        enabled=True, action='coupled', thermal_mode=mode, current_A=.5,
        pixel_mm=.1, cell_mm=.2, alpha_per_K=0., maps=False,
        rects=[dict(layer=k, x_mm=x, y_mm=6, w_mm=w, h_mm=2)
               for k, x, w in ((1, 10, 20), (3, 10, 20), (2, 8, 2), (2, 12, 1))],
        ports=[dict(layer=k, x_mm=x, y_mm=6, w_mm=.2, h_mm=2) for k, x in ((1, .1), (3, 19.9))],
        via_arrays=[dict(nx=1, ny=1, x_mm=10, y_mm=6, w_mm=1, h_mm=1, diameter_mm=.4)])
    return d


def shared_leaf():
    for mode in ('board', 'smart'):
        d = active(mode)
        result = engine.run(d)
        e = result['electrical']
        assert e['resolved'] and e['thermal_mesh'] == ('quadtree' if mode == 'smart' else 'board')
        # The envelope contains the via, but its L2 rim is in the copper gap.
        assert e['vias'][0]['rim_contact'] == [1., 0., 1., 0.]
        check_port(result, 2, [4, 2], [2/3, 1/3], 'conductance')
        check_ladder(result, [2/3, 1/3], .1, 2.5)
        assert min(result['steady'][0][:2]) > result['steady'][0][2]
        # First two disjoint pads share a leaf and must accumulate there.
        d['sourcePads']['Q1'] = [dict(dx=x-10, dy=-.94, w=.02, h=.02, weight=v)
                                for x, v in ((7.02, 1), (7.07, 2), (12.02, 3))]
        d['probes'] = [['A', 2, 7.02, 5.06, .02, .02], ['B', 2, 12.02, 5.06, .02, .02]]
        result = engine.run(d)
        check_port(result, 2, [.0004]*3, [1/6, 2/6, .5], 'conductance')
        check_ladder(result, [.5, .5], .1, 2.5)
        # With unequal x/y cell sizes, the copper still begins at y=5 mm.
        d['height'] = 12.4
        d['sourcePads']['Q1'] = [dict(dx=x, dy=-.94, w=.1, h=.08) for x in (-2, 2)]
        check_port(engine.run(d), 2, [.008, .008], [.5, .5], 'conductance')
    print('Regular and adaptive via rim, shared leaf and nonsquare cells passed')


def drilled_pads():
    # A 0.4 mm drill with 25 µm plating has an open radius of 0.175 mm.
    # In the Gerber example the copper ends on the centreline of the hole.
    for mode in ('board', 'smart'):
        for raster in (False, True):
            if raster:
                d = gerber()
                d.update(runMode='steady', vias=[[11.5, 8, .4]], sources=[['Q1', 1, 11.5, 8, 2, 2, .05]],
                         electrical=dict(enabled=True, action='coupled', thermal_mode=mode,
                                         current_A=.1, alpha_per_K=0., maps=False, pixel_mm=.1, cell_mm=.4,
                                         ports=[dict(layer=2, x_mm=x, y_mm=8, w_mm=.4, h_mm=1)
                                                for x in (3, 21)]))
            else:
                d = active(mode)
                d['sources'][0][1] = 1
                d['packages'] = {}
            d['sourcePads'] = {'Q1': [dict(dx=0, dy=0, w=.1, h=.1)]}
            with np.testing.assert_raises_regex(ValueError, '未命中有效铜面'):
                engine.run(d)
            d['sourcePads']['Q1'][0].update(w=1., h=1.)
            result = engine.run(d)
            assert result['electrical']['thermal_mesh'] == ('quadtree' if mode == 'smart' else 'board')
            row, = result['ports'][0]['pad_shares']
            fraction = .5 if raster else 1.
            # A 128-sided polygon underestimates this circular opening by 3.87e-5 mm².
            assert_allclose(row['area_mm2'], fraction*(1 - np.pi*.175**2), atol=4e-5*fraction, rtol=0)
            if raster:
                d['vias'][0].append(True)
                check_port(engine.run(d), 1, [.5], [1.])
    print('Open bore, clipped aperture, empty core rejection and copper-filled via passed')


def invalid():
    d = fixture()
    a, b = d['sourcePads']['Q1']
    for pads in ([], [a, dict(a, dx=-1.9)], [dict(a, dx=-3)], [dict(a, w=0)],
                 [dict(a, weight=1), b], [dict(a, weight=0)], [dict(a, weight=-1)],
                 [dict(a, weight=float('nan'))], [dict(b, dy=float('inf'))]):
        with np.testing.assert_raises_regex(ValueError, '焊盘'):
            engine.run(dict(d, sourcePads={'Q1': pads}))
    with np.testing.assert_raises_regex(ValueError, '焊盘'):
        engine.run(dict(d, sourcePads={'Unknown': [a]}))


if __name__ == '__main__':
    uniform_and_split()
    ladders()
    check_gerber()
    invalid()
    shared_leaf()
    drilled_pads()
    print('Multiple source pads passed')
