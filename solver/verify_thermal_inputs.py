"""Desktop thermal inputs, exercised through both production thermal networks."""
import numpy as np

import engine
from physics_nonlinear import eval_component_powers
from verify_adaptive import coupled_payload, solve
from verify_electrical import fixture


def heat_capacity(adaptive):
    data, _ = coupled_payload(adaptive, 'pulse')
    data.update(packages={}, sources=[], heat=.1, cool=0., fields=False)

    def run():
        r, _, net, _ = solve(data)
        assert hasattr(net, 'mesh') == adaptive
        assert r['electrical']['resolved']
        return (net.C.sum(), r['transient_board_peak_C'],
                r['nonlinear_log']['steady_reference']['peak_C'])

    a = run()
    data.update(cpCu=500., rhoCu=9000.)
    b = run()
    copper_m3 = 20.e-3 * 2.e-3 * 35.e-6
    np.testing.assert_allclose(b[0]-a[0], copper_m3*(9000*500-8960*385), rtol=1.e-10)
    assert b[1] < a[1]
    np.testing.assert_allclose(b[2], a[2], atol=1.e-9, rtol=0.)
    print('quadtree' if adaptive else 'regular', 'capacity, pulse, steady', a, b)
    return a[0], b[0]


def feedback():
    q = [['Q', 1, 10, 5, 1, 1, .2]]
    model = dict(kind='mos_split', pCond=.14, pSw=.06, tRef=0., tempNode='Junction')
    def check(aux):
        return eval_component_powers(q, {'Q': model}, np.array([50., 120.]),
                                     np.ones((1, 1)), aux, 25.)

    p, t, warnings = check({})
    assert '焊盘' in warnings[0] and t[0] == 50.
    np.testing.assert_allclose(p, [.14*1.2+.06])
    model['krTable'] = [[150., 2.5], [0., 1.]]
    p, t, warnings = check({'Tj_Q': 1})
    assert not warnings and t[0] == 120.
    np.testing.assert_allclose(p, [.14*2.2+.06])
    model['krTable'] = [[25., 1.], [100., 1.5]]
    warnings = check({'Tj_Q': 1})[-1]
    assert any('外推' in w for w in warnings) and any('基准' in w for w in warnings)

    d, e = fixture()
    e.update(action='coupled', current_A=1.)
    d.update(sources=q, nonlinear=dict(enabled=True, powerModels={'Q': model}))
    for points in ([[25, 1]], [[20, 1], [20, 2]], [[25, 1], [80, 0]],
                   [[25, 1], [80, np.inf]], [[25, 1], [30]]):
        model['krTable'] = points
        try:
            engine.run(d)
        except ValueError as exc:
            assert '倍率表' in str(exc), exc
        else:
            raise AssertionError(points)
    model['krTable'] = []
    assert any('焊盘加权温度' in w for w in engine.run(d)['notes'])
    # Cold pulse outside the table, with a sustained reference in range.
    del d['electrical']
    d.update(runMode='pulse', heat=.01, cool=0, packages={'Q': [[20., .05]]})
    model.update(pCond=.20, pSw=0., krTable=[[50., 1.], [160., 1.5]], tRef=50.)
    r = engine.run(d)
    log = r['nonlinear_log']
    assert 50. < log['steady_reference']['peak_C'] < 160. and log['peak_C'] < 50.
    assert sum('外推' in w for w in log['transient']['power_warnings']) == 1
    assert sum('外推' in w for w in r['notes']) == 1
    print('PASS power model fallback, zero Tref, extrapolation and validation')


if __name__ == '__main__':
    feedback()
    np.testing.assert_allclose(heat_capacity(False), heat_capacity(True), rtol=1.e-12)
