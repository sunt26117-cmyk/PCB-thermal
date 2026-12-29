"""Offline regressions for fixed-load P(T), including the full thermal feedback loop."""
import json
import numpy as np
import engine
import submodel
from physics_nonlinear import eval_component_powers
from verify_adaptive import coupled_payload
from verify_scheduled_power import payload


def model(points, node='Junction'):
    return dict(kind='power_table', enabled=True, tempNode=node, tRef=25., powerTable=points)


def evaluate():
    rows = [['Q', 1, 0, 0, 1, 1, 8.], ['R', 1, 0, 0, 1, 1, 0.]]
    tables = {'Q': model([[25, .6], [85, .8], [125, 1.1]]),
              'R': model([[20, .04], [50, .01], [60, 0]], 'Pad')}

    def at(t, schedule=None):
        return eval_component_powers(rows, tables, np.array([20., 40., t, 110.]),
                                     np.array([[1., .25], [0., .75]]), {'Tj_Q': 2, 'Tj_R': 3},
                                     25., scheduled_W=schedule)
    powers, temp, warnings = at(100.)
    np.testing.assert_allclose(temp, [100., 35.])
    np.testing.assert_allclose(powers, [.9125, .025])
    assert not warnings
    for t, p, clamped in [(-40, .6, True), (25, .6, False), (85, .8, False),
                          (125, 1.1, False), (160, 1.1, True)]:
        watts, _, warnings = at(t)
        assert watts[0] == p and bool(warnings) == clamped
    np.testing.assert_allclose(at(100., [1.2, 0.])[0], [1.825, 0.])
    np.testing.assert_allclose(at(100., [0., 0.])[0], [0., 0.])
    print('PASS knots, weighted pad, junction, zero, endpoint hold, absolute stages')


def check_input():
    data = payload(.1, mode='steady')
    for bad in (None, [[25,1]], [[0,1],[0,2]], [[10,1],[5,2]], [[0,1],[5]],
                [[0,1],[1,np.inf]], [[0,-1],[20,1]], [[0,1],[20,5001]], [['0','1'],[25,1]]):
        data['nonlinear']['powerModels']['Q'] = model(bad)
        try:
            engine.run(data)
        except ValueError as exc:
            assert '温度功耗表' in str(exc), exc
        else:
            raise AssertionError(bad)
    data['nonlinear']['powerModels']['Q'] = model([[0,.1],[10,.11]])
    out = engine.run(data)
    row = out['nonlinear_log']['table_feedback']['Q']
    assert row['node'] == 'Pad' and row['clamped'] and row['power_W'] == .11
    assert any('焊盘加权' in msg for msg in out['notes'])
    assert any('端点功耗' in msg for msg in out['notes'])
    print('PASS malformed tables, junction fallback and range warnings')


def fixed_point():
    # Measure the constant linear network once at unit power. Then solve its
    # intersection with the second branch P(T)=0.11+0.0006*(T-50) analytically.
    data = payload(1., nonlinear=False, mode='steady')
    data['packages'] = {'Q': [[20., .05]]}
    # Use identical surface films: the legacy linear path includes half-foil
    # face resistance. With no active model this is still a single linear solve.
    legacy_theta = engine.run(data)['aux_steady'][0][0]
    data['nonlinear'].update(enabled=True, powerModels={})
    theta = engine.run(data)['aux_steady'][0][0]
    print('1 W linear network, half-foil film difference K', legacy_theta-theta)
    ref = (.11 + .0006*(data['ambient']-50.)) / (1.-.0006*theta)
    expected = data['ambient'] + ref*theta
    assert 50. < expected < 150.
    data['nonlinear'].update(enabled=True, tolT=1.e-7, tolP=1.e-9, maxIter=150,
                             powerModels={'Q': model([[25,.10],[50,.11],[150,.17]])})
    for base in (0., .8):
        data['sources'][0][6] = base
        result = engine.run(data)
        log = result['nonlinear_log']
        row = log['table_feedback']['Q']
        assert log['converged'] and row['node'] == 'Junction' and not row['clamped']
        assert abs(row['power_W'] - ref) < 1.e-9
        assert abs(row['temperature_C'] - expected) < 2.e-7
        assert abs(result['aux_steady'][0][0]+data['ambient']-expected) < 2.e-7
        assert abs(result['balance']) < 1.e-8
    print('PASS steady analytical intersection', row, 'iterations', log['iterations'],
          'error K', abs(row['temperature_C'] - expected), 'balance W', result['balance'])
    data['submodel'] = dict(margin_mm=2., fine_cell_mm=.5, bidirectional_power=True)
    local = submodel.run_submodel_ui(data)['nonlinear_log']['table_feedback']['Q']
    assert abs(local['power_W'] - (.11+.0006*(local['temperature_C']-50.))) < 1.e-12
    print('PASS local submodel', local)


def transient_submodels():
    for mode in ('pulse', 'multistage', 'periodic'):
        data = payload(.1, mode=mode)
        data.update(heat=.2, cool=.1, packages={'Q': [[20., .05]]},
                    periodic=dict(period_s=.1, cycles=2, duty_pct=50., peak_scale=1., valley_scale=0.),
                    submodel=dict(margin_mm=2., fine_cell_mm=.5, bidirectional_power=True))
        data['nonlinear']['powerModels']['Q'] = model([[25,.1],[50,.11],[150,.17]])
        data['multistage'][1]['powers']['Q'] = .2
        peak = submodel.run_submodel_ui(data)['nonlinear_log']['table_peaks']['Q']
        factor = 2. if mode == 'multistage' else 1.
        assert 25. < peak['temperature_C'] < 50.
        expected = factor * (.1 + .0004*(peak['temperature_C']-25.))
        assert abs(peak['power_W'] - expected) < 1.e-10
        print('PASS local', mode, peak)


def electrothermal(adaptive):
    data, electrical = coupled_payload(adaptive)
    table = [[25,.03],[35,.031],[70,.044]]
    data.update(fields=False, recordPowerHistory=True,
                nonlinear=dict(enabled=True, powerModels={'Q':model(table)}))
    result = engine.run(data)
    log = result['nonlinear_log']
    mesh = result['electrical']['thermal_mesh']
    assert mesh == ('quadtree' if adaptive else 'board')
    assert log['converged'] and len(log['final_powers_W']) == 2
    row = log['table_feedback']['Q']
    assert abs(row['power_W'] - np.interp(row['temperature_C'], *zip(*table))) < 1.e-12
    assert abs(sum(log['final_powers_W']) - result['power_W'][0]) < 1.1e-5
    data['runMode'] = 'pulse'
    tr = engine.run(data)['nonlinear_log']
    applied = np.array(tr['step_powers_W'])[:, 0]
    assert tr['converged'] and applied[-1] == 0. and .03 < applied.max() < row['power_W']
    peak = tr['transient']['table_peaks']['Q']
    assert 0 < peak['sample_s'] <= data['heat'] and peak['power_W'] >= applied.max()
    assert abs(peak['power_W'] - np.interp(peak['temperature_C'], *zip(*table))) < 1.e-12
    data['runMode'] = 'steady'
    electrical.update(action='ampacity', search=dict(max_A=8., tolerance_A=.1))
    bounds = engine.run(data)['electrical']['ampacity']
    assert bounds['status'] == 'bracketed'
    rows = [trial['table_feedback']['Q'] for trial in bounds['trials']]
    assert max(r['power_W'] for r in rows) > rows[0]['power_W'] > .03
    for r in rows:
        assert abs(r['power_W'] - np.interp(r['temperature_C'], *zip(*table))) < 1.e-12
    json.dumps(bounds, allow_nan=False)
    print('PASS', mesh, 'steady', row, 'peak pulse W', applied.max(), 'ampacity trials', len(rows))


if __name__ == '__main__':
    evaluate()
    check_input()
    fixed_point()
    transient_submodels()
    electrothermal(False)
    electrothermal(True)
