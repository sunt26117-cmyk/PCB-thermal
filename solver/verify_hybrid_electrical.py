"""Analytical local DC checks. Run python -B solver/verify_hybrid_electrical.py."""
import numpy as np
from shapely import MultiPolygon, box

from electrical.hybrid import build_electric


def strip():
    # Two parallel strips around a slot ending inside the ideal electrodes.
    # The second island touches only a corner and must stay out of the solve.
    foil = box(0, 0, 10, 3).difference(box(.25, .8, 9.75, 1.2))
    copper = MultiPolygon([foil, box(10, 3, 11, 4)])
    source = box(-1, -1, .6, 3)
    sink = box(9.4, -1, 11, 3)
    net = build_electric(copper, .5, source, sink, origin=(.13, .07))
    assert len(net.mesh.tri) and len(net.mesh.quad)
    np.testing.assert_allclose(net.op.areas.sum(), foil.area, rtol=1e-10)
    x = net.mesh.xy[:, 0]
    centre_x = net.op.mean @ x
    active = (centre_x > .6) & (centre_x < 9.4)
    for current, temp in ((10., 20.), (-5., 85.), (0., 20.)):
        sol = net.solve(current, temp)
        rho = 1.724e-8 * (1 + .00393 * (temp - 20.))
        resistance = rho / 35e-6 * 8.8 / 2.6
        np.testing.assert_allclose(sol.resistance_ohm, resistance, rtol=1e-9)
        np.testing.assert_allclose(sol.drop_V, current * resistance, rtol=1e-9)
        np.testing.assert_allclose(sol.voltage_V, current * resistance * np.clip((9.4-x)/8.8, 0, 1),
                                   rtol=1e-9, atol=1e-13)
        np.testing.assert_allclose(sol.power_W, active * net.op.areas * current**2 * resistance / (8.8*2.6),
                                   rtol=1e-8, atol=1e-15)
        assert sol.kcl_error_A < 1e-8 and sol.power_error_W < 1e-10


def series():
    # At the midline (a mesh edge) the sheet resistivity doubles.
    net = build_electric(box(0, 0, 10, 2), .5, box(0, 0, 1, 2), box(9, 0, 10, 2),
                         thickness_um=70., rho=2.e-8, alpha=.01, reference_C=25.)
    hot = (net.op.mean @ net.mesh.xy[:, 0]) > 5.
    sol = net.solve(3., np.where(hot, 125., 25.))
    r = 2.e-8 / 70e-6 * 4. / 2.
    np.testing.assert_allclose(sol.resistance_ohm, 3*r, rtol=1e-10)
    np.testing.assert_allclose([sol.power_W[~hot].sum(), sol.power_W[hot].sum()],
                               [9*r, 18*r], rtol=1e-10)
    with np.testing.assert_raises(ValueError):
        net.solve(1., -100.)


def topology():
    a = box(0, 0, 2, 2)
    source = box(0, 0, .25, 2)
    for b in (box(2, 2, 4, 4), box(2.001, 0, 4, 2)):
        with np.testing.assert_raises_regex(ValueError, 'disconnected'):
            build_electric(MultiPolygon([a, b]), .5, source, b)
        with np.testing.assert_raises_regex(ValueError, 'multiple'):
            build_electric(MultiPolygon([a, b]), .5, source, box(1, 1, 3, 3))
    with np.testing.assert_raises_regex(ValueError, 'no area'):
        build_electric(a, .5, source, box(2, 1, 3, 2))
    with np.testing.assert_raises_regex(ValueError, 'overlap'):
        build_electric(a, .5, source, box(.2, 0, 1, 2))


if __name__ == '__main__':
    strip()
    series()
    topology()
    print('Hybrid DC sheet checks passed')
