"""Independent P3 multistage checks through engine.run on two full copper foils.

Run with python -B solver/verify_p3_power_oracle.py. The analytic and dense
models use physical dimensions only. Neither reads assembled solver matrices,
source maps, accepted time steps or solver energy totals to generate targets.
"""
import numpy as np
from numpy.testing import assert_allclose

import engine
from verify_p3_enclosure_oracle import fixture, matrix


def request(edges, watts, steps, packaged=False):
    d = fixture('plastic' if packaged else 'bare', dynamic=packaged)
    if packaged:
        d['packages'] = {'Q': [[.625, .031], [1.5, .12]]}
        d['heatsinkBlocks'][0].update(tim_k=2., tim_thick_mm=1., tim_contact_r=125.)
    else:
        d.update(pads=[], top=1000., bottom=1000.)
    # Nominal zero cannot be used as a scale divisor. Reverse the key order
    # relative to the source list. Large final values must never be applied.
    d['sources'][0][-1] = 0.
    d['sources'].append(['B', 2, 6, 4, 12, 8, 0.])
    assert len(watts) + 1 == len(edges)
    rows = [dict(t=float(t), powers=dict(B=float(b), Q=float(q)))
            for t, (q, b) in zip(edges, [*watts, (791., 983.)])]
    d.update(runMode='multistage', multistage=rows, steps=steps)
    return d


def solve(edges, watts, steps, packaged=False):
    d = request(edges, watts, steps, packaged)
    # Subdivide each physical interval independently, including every edge.
    t = np.r_[0., np.concatenate([np.linspace(a, b, steps+1)[1:]
                                  for a, b in zip(edges, edges[1:])])]
    # Avoid cancelling nearly equal absolute timestamps around narrow pulses.
    dt = np.repeat(np.diff(edges)/steps, steps)
    applied = np.repeat(watts, steps, axis=0)
    energy = np.diff(edges) @ watts
    mean = energy / edges[-1]
    supplied = np.cumsum(applied.sum(axis=1) * dt)
    r = engine.run(d)
    p = r['independent_thermal']
    assert r['runMode'] == 'multistage' and p['active'] and not p['fallback']
    assert r['residual_W'] < 1.e-7 and p['max_residual'] <= 1.e-7
    assert_allclose(r['t'], t, atol=2.e-15, rtol=2.e-15)
    assert_allclose(r['power_W'], [mean.sum()], rtol=1.e-12)
    s = p['schedule']
    assert (s['interpolation'], s['reference'], s['initial']) == ('left_hold', 'time_mean', 'ambient')
    assert s['names'] == ['Q', 'B']
    assert_allclose(s['mean_W'], mean, rtol=1.e-12)
    assert_allclose(s['energy_J'], energy, rtol=1.e-12)
    assert_allclose(s['total_J'], energy.sum(), rtol=1.e-12)
    assert_allclose([row['source_W'] for row in s['steps']], applied, atol=0., rtol=0.)
    assert_allclose([row['input_J'] for row in s['steps']], supplied, rtol=1.e-12)
    records = p['solves']
    assert len(records) == len(t) and not records[0]['assembly_reused']
    assert all(row['assembly_reused'] for row in records[1:])
    assert_allclose([row['watts'] for row in records], np.r_[mean.sum(), applied.sum(axis=1)])
    assert_allclose([row['dt_s'] for row in records[1:]], dt, atol=0., rtol=2.e-15)
    for prev, row in zip(records, records[1:]):
        assert row['matrix_reused'] == (prev['dt_s'] == row['dt_s'])
    return r, t, applied, mean


def audit_energy(r, stored, rejected):
    rows = r['independent_thermal']['schedule']['steps']
    assert_allclose([row['stored_J'] for row in rows], stored, rtol=2.e-7, atol=1.e-10)
    assert_allclose([row['rejected_J'] for row in rows], rejected, rtol=2.e-7, atol=1.e-10)
    assert_allclose(stored + rejected, [row['input_J'] for row in rows],
                    rtol=2.e-7, atol=1.e-10)


# Equal loads on identical faces, adiabatic edges. Symmetry gives zero
# inter-layer flux, so each side obeys C*dT/dt + G*T = P(t) exactly.
AREA = 96.e-6
C = AREA * (35.e-6*8960*385 + .5*.93e-3*1850*1100)
G = AREA / (1./1000 + 35.e-6/(2*398))
TAU = C / G


def scalar(edges, powers, steps):
    r, t, applied, mean = solve(edges, [(p, p) for p in powers], steps)
    assert_allclose(r['steady'][0], mean/G, atol=1.e-9)
    trace = np.asarray(r['z'])[:, 0]
    # Exact discrete recurrence with C, G taken from the material stack.
    theta = [0.]
    dt = np.repeat(np.diff(edges)/steps, steps)
    for w, h in zip(applied[:, 0], dt):
        theta.append((C*theta[-1] + h*w)/(C + h*G))
    assert_allclose(trace, np.column_stack([theta, theta]), rtol=1.e-8, atol=1.e-11)
    both = trace[1:].sum(axis=1)
    audit_energy(r, C*both, np.cumsum(dt*G*both))
    return t, trace[:, 0]


def convergence():
    # Continuous response to a delayed unit step. For the ramp test refine
    # both the left-held input and the integrator, never assume PWL input.
    def step(t):
        return -np.expm1(-np.maximum(t, 0.)/TAU)/G

    errors = []
    for n in (8, 16, 32):
        t, rise = scalar([0., 1.], [.1], n)
        e_step = np.max(abs(rise - .1*step(t)))
        t, rise = scalar([0., .125, .625, 1.5], [0., .2, 0.], n)
        exact = .2*(step(t-.125) - step(t-.625))
        e_pulse = np.max(abs(rise - exact))
        assert np.all(np.diff(rise[2*n:]) < 0.)
        pulse_edges = rise[::n]
        edges = np.linspace(0., 1., n+1)
        t, rise = scalar(edges, .15*edges[:-1], 4)
        exact = .15/G*(t + TAU*np.expm1(-t/TAU))
        e_ramp = np.max(abs(rise - exact))
        errors.append([e_step, e_pulse, e_ramp])
    ratios = np.array(errors[:-1])/errors[1:]
    assert np.all((ratios > 1.8) & (ratios < 2.2)), ratios
    print('PASS step, delayed pulse, ZOH ramp max errors K', np.array(errors))

    # Same materials, geometry and timing in the older FVM route. It uses
    # Crank-Nicolson with geometric substeps and a slightly different film
    # resistance. Only compare shared event times, never array indices.
    edges = [0., .125, .625, 1.5]
    d = request(edges, [(0., 0.), (.2, .2), (0., 0.)], 32)
    d.pop('independent_thermal')
    old = engine.run(d)
    ids = [np.flatnonzero(np.isclose(old['t'], t, atol=1.e-12, rtol=0.)).item() for t in edges]
    reference = np.asarray(old['z'])[ids, 0, 0]
    assert_allclose(pulse_edges, reference, rtol=.01, atol=1.e-9)
    print('PASS P3 vs FVM same-input event rises K', pulse_edges, reference)


def cold_and_narrow():
    _, zero = scalar([0., .1, .35], [0., 0.], 4)
    assert not np.any(zero)
    start, width = .125, 1.e-6
    edges = [0., start, start+width, 1.]
    t, rise = scalar(edges, [0., 1000., 0.], 4)
    assert t[8] == edges[2] and np.argmax(rise) == 8
    assert_allclose(2*C*rise[8], .002, rtol=1.e-6)
    assert 0. < rise[-1] < rise[8]
    print('PASS cold, 1 us pulse, both faces stored J', 2*C*rise[8])
    # Recover a much smaller difference on a warm board. When the absolute
    # mass term dwarfs the applied power, a relative residual alone can hide
    # the entire incremental response. Use an exactly representable width.
    width = 2.**-30
    edges = [0., start, start+width, 1.]
    _, heated = scalar(edges, [.1, .1, 0.], 4)
    _, idle = scalar(edges, [.1, 0., 0.], 4)
    delta = heated[8] - idle[8]
    assert_allclose(delta, .1*width/C, rtol=2.e-6, atol=0.)
    print('PASS warm pulse incremental rise K', delta)


def network():
    # Union of independent Q and B switch times. The two sources have an
    # overlap, an idle interval, different amplitudes and a common cool-down.
    edges = [0., .03125, .125, .1875, .3125, .4375, .875]
    loads = np.array([[.3, 0.], [.3, .15], [0., .15], [0., 0.], [.13, 0.], [0., 0.]])
    d = request(edges, loads, 8, packaged=True)
    # Reuse the enclosure fixture's independent dimensional calculation.
    # Node 2 is now the INNER package node. Append the real junction and
    # stamp the new .625 K/W link. The bare source loads foil 1 directly.
    names, caps, K = matrix(d)
    caps = np.r_[caps, .031]
    K = np.pad(K, (0, 1))
    link = np.eye(len(caps))[2] - np.eye(len(caps))[-1]
    K += np.outer(link, link)/.625
    B = np.eye(len(caps))[:, [-1, 1]]
    visible = [0, 1, -1, 3, 4, 5, 6]
    traces = []
    for watts in (loads, loads*[1., 0.], loads*[0., 1.]):
        r, t, applied, mean = solve(edges, watts, 8, packaged=True)
        assert r['aux_names'] == names and r['has_cauer_tj']
        assert_allclose(r['independent_thermal']['capacity_J_K'], caps.sum())
        steady = np.linalg.solve(K, B @ mean)
        assert_allclose(np.r_[r['steady'][0], r['aux_steady'][0]],
                        steady[visible], rtol=2.e-7, atol=1.e-8)
        states = [np.zeros_like(caps)]
        for w, h in zip(applied, np.diff(t)):
            states.append(np.linalg.solve(np.diag(caps) + h*K, caps*states[-1] + h*(B @ w)))
        states = np.asarray(states)
        trace = np.c_[np.array(r['z'])[:, 0], np.array(r['aux'])[:, 0]]
        assert_allclose(trace, states[:, visible], rtol=2.e-7, atol=1.e-9)
        # Only the exterior shell rejects to ambient. Independent of K's
        # summation, this also catches treating TIM transfer as lost heat.
        external = .015 + 10*2*(20*16+20*9+16*9)*1.e-6
        audit_energy(r, states[1:] @ caps, np.cumsum(external*states[1:, 6]*np.diff(t)))
        traces.append(trace)
    assert_allclose(traces[0], traces[1]+traces[2], rtol=2.e-7, atol=1.e-9)
    print('PASS 8-node dense BE, two-stage Cauer, TIM, plastic shell, superposition')


if __name__ == '__main__':
    convergence()
    cold_and_narrow()
    network()
