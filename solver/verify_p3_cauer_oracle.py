"""Small independent thermal oracles for P3 single-pad Cauer coupling.

Run with python -B solver/verify_p3_cauer_oracle.py. Pulses below exercise
the linear stepper directly, without implying a waveform mode in the GUI.
"""
from contextlib import contextmanager
from dataclasses import replace
from math import exp, sqrt

import numpy as np
from numpy.testing import assert_allclose
import scipy.sparse as sp

from adaptive.independent_package import coupled
from adaptive.mixed_backend import Backend
from adaptive.nonmatching_block import BlockSolve
from adaptive.nonmatching_direct import IndependentHeat


@contextmanager
def stepper(model, coarse=None):
    backend = Backend('direct')
    solver = BlockSolve(model, backend, coarse)
    try:
        yield solver.solve
        assert not backend.stats['thermal']['fallbacks']
    finally:
        solver.close()
        backend.close()


def board():
    # Two controls per layer. Lateral links are 2, 3 W/K, vertical links
    # 0.4, 0.6 W/K. Each face has its own positive ambient conductance.
    K = np.array([[2.9, -2., -.4, 0.],
                  [-2., 2.8, 0., -.6],
                  [-.4, 0., 3.7, -3.],
                  [0., -.6, -3., 4.]])
    return IndependentHeat(
        meshes=(None, None), K=sp.csr_matrix(K), C=np.array([.5, .6, .7, .8]),
        g=np.array([.5, .2, .3, .4]), power=np.zeros(4), offsets=np.array([0, 2, 4]),
        overlap_pairs=(), via_capacity=0., slot_capacity=0.,
        maps=(sp.eye(2), sp.eye(2)),
        control_xy=(np.array([[0., 0.], [1., 0.]]), np.array([[0., 1.], [1., 1.]])),
        source_maps=((0, 0, sp.csr_matrix([[.25, .75]])),))


def exact_step(t, stages):
    """Unit step junction rise relative to an isothermal pad, initially cold."""
    r, c = stages[0]
    if len(stages) == 1:
        return r*(1-exp(-t/(r*c)))
    # C1*T1' = 1 - (T1-T2)/R1, C2*T2' = (T1-T2)/R1 - T2/R2.
    # Positive decay rates solve s^2 - trace*s + determinant = 0.
    # The two residues follow from T1(0)=0, T1'(0)=1/C1.
    r2, c2 = stages[1]
    trace = 1/(r*c) + (1/r+1/r2)/c2
    det = 1/(r*c*r2*c2)
    fast = (trace+sqrt(trace**2-4*det))/2
    slow = det/fast
    a = (1/c - slow*(r+r2))/(fast-slow)
    return (r+r2) - a*exp(-fast*t) - (r+r2-a)*exp(-slow*t)


def fixed_pad(stages):
    watts = 1.7
    full = coupled(board(), ((0, 'Q', stages),), [watts])
    # Clamp all copper temperatures to zero rise by eliminating their rows
    # and columns. The final parallel links now reject heat to this sink.
    m = len(stages)
    pad = replace(full, K=full.K[4:, 4:], C=full.C[4:], power=full.power[4:],
                  offsets=np.array([0, m]), g=np.eye(m)[-1]/stages[-1][0])
    errors = []
    with stepper(pad) as solve:
        steady, _ = solve(pad.power)
        assert_allclose(steady, [watts*sum(r for r, _ in stages[i:]) for i in range(m)])
        for n in (16, 32, 64, 128):
            # Rectangular pulse for 0.5 s then 0.5 s zero power. The exact
            # response is the difference of two shifted unit steps.
            dt = .5/n
            previous = np.zeros(m)
            worst = 0.
            for k in range(1, 2*n+1):
                t = k*dt
                power = pad.power if k <= n else np.zeros(m)
                rise, info = solve(power, dt=dt, previous=previous)
                assert info['matrix_reused'] == (k > 1)
                target = watts*(exact_step(t, stages)-exact_step(max(0., t-.5), stages))
                worst = max(worst, abs(rise[0]-target))
                previous = rise
            errors.append(worst)
    ratios = np.array(errors[:-1])/errors[1:]
    assert np.all((ratios > 1.8) & (ratios < 2.1)), ratios
    print('Fixed pad', m, 'stages, max pulse errors K', errors, 'ratios', ratios)


def multiple_contacts():
    # Q1 on upper copper, unencapsulated heater on lower copper, Q2 on lower
    # copper. Deliberately permute map order relative to device order.
    base = board()
    maps = ((1, 2, sp.csr_matrix([[.6, .4]])),
            (1, 1, sp.csr_matrix([[.2, .8]])), *base.source_maps)
    packages = ((0, 'Q1', ((.5, .15), (2., .25))), (2, 'Q2', ((.25, .09),)))
    model = coupled(replace(base, source_maps=maps), packages, [1.2, .5, .7])
    # Hand-written, independent dense conductance matrix. Q1 terminal
    # branches 0.125 and 0.375 W/K, Q2 branches 2.4 and 1.6 W/K.
    K = np.array([[3.025, -2., -.4, 0., 0., -.125, 0.],
                  [-2., 3.175, 0., -.6, 0., -.375, 0.],
                  [-.4, 0., 6.1, -3., 0., 0., -2.4],
                  [0., -.6, -3., 5.6, 0., 0., -1.6],
                  [0., 0., 0., 0., 2., -2., 0.],
                  [-.125, -.375, 0., 0., -2., 2.5, 0.],
                  [0., 0., -2.4, -1.6, 0., 0., 4.]])
    C = np.array([.5, .6, .7, .8, .15, .25, .09])
    q = np.array([0., 0., .1, .4, 1.2, 0., .7])
    assert_allclose(model.K.toarray(), K, atol=1.e-14, rtol=0.)
    assert_allclose(model.C, C)
    assert_allclose(model.power, q)
    assert_allclose(model.g, [.5, .2, .3, .4, 0., 0., 0.])
    # Rebuilding the load for a warm time step must inject each watt once.
    B = np.zeros((7, 3))
    for layer, source, op in model.source_maps:
        a, b = model.offsets[layer:layer+2]
        B[a:b, source] = op.toarray()[0]
    assert_allclose(B @ [1.2, .5, .7], q)
    assert_allclose(B.sum(axis=0), 1.)
    with stepper(model, coarse=2.) as solve:
        truth = np.linalg.solve(K, q)
        for scale in (0., 1., 2., 1.):
            rise, _ = solve(scale*q)
            assert_allclose(rise, scale*truth, atol=1.e-10)
            assert_allclose(model.reconstruct(rise), scale*truth[:4], atol=1.e-10)
        # The Q2 load is off here. Its junction still warms from the board.
        dt = .125
        expected = previous = np.zeros(7)
        energy = 0.
        for k in range(16):
            power = q.copy()
            power[-1] = 0.
            if k >= 8:
                power[:] = 0.
            expected = np.linalg.solve(K+np.diag(C/dt), power+C*expected/dt)
            previous, _ = solve(power, dt=dt, previous=previous)
            assert_allclose(previous, expected, rtol=1.e-9, atol=1.e-11)
            energy += dt*(power.sum()-np.dot([.5, .2, .3, .4], previous[:4]))
            assert_allclose(C @ previous, energy, rtol=1.e-9, atol=1.e-11)
            assert previous[-1] > 0.
    print('PASS weighted two-layer matrix, mixed sources, passive junction and energy')


if __name__ == '__main__':
    fixed_pad(((2., .25),))
    fixed_pad(((1., .25), (2., .5)))
    multiple_contacts()
