"""P3 job reuse: tiny synthetic Gerbers, direct solves and warm replay.

Run with PCB_THERMAL_NATIVE_64BIT=1 on the desktop Python runtime. The
reference uses the production cold assembly and independent sparse solves.
Use --bench alone for three uninstrumented cold/warm timing pairs.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

import engine
from adaptive import job_cache
from adaptive.nonmatching_session import IndependentSession
from pcbthermal import fvm
from verify_p3_enclosure_oracle import fixture
from verify_submodel import _gerber_rect, _make_excellon, _wrap_gerber


def board(enclosed=False):
    d = fixture('metal' if enclosed else 'bare', dynamic=enclosed)
    d.update(fields=True, steps=4, heat=1.,
             sources=[['Q', 1, 3., 4., 2., 2., .25], ['R', 2, 9., 4., 2., 2., .125]])
    if enclosed:
        d['packages'] = {'Q': [[1.5, .12], [.8, .06]]}
        d['heatsinkBlocks'][0].update(tim_k=2., tim_thick_mm=1., tim_contact_r=125.)
    else:
        d['pads'] = []
    return d


def load(d, q, r):
    case = deepcopy(d)
    case['sources'][0][-1], case['sources'][1][-1] = q, r
    return case


def schedule(d, rows):
    return dict(d, runMode='multistage', multistage=[
        dict(t=t, powers={'R': r, 'Q': q}) for t, q, r in rows])


def inputs(d):
    """Compute the expected (step, total watts) from the source record alone."""
    n = d['steps']
    if d['runMode'] == 'multistage':
        rows = d['multistage']
        slices = [(b['t']-a['t'], sum(a['powers'].values())) for a, b in zip(rows, rows[1:])]
        steady = sum(t*p for t, p in slices)/rows[-1]['t']
    else:
        steady = sum(row[-1] for row in d['sources'])
        slices = [] if d['runMode'] == 'steady' else [(d['heat'], steady)]
    return [(None, steady)]+[(t/n, p) for t, p in slices for _ in range(n)]


def run(d, scope=None):
    """Observe actual hidden control temperatures without retaining the live model."""
    original = IndependentSession.solve
    states, expected = [], inputs(d)
    before = deepcopy(d)
    direct = None
    net_joules = 0.

    def capture(session, *args, **kwargs):
        nonlocal direct, net_joules
        step = original(session, *args, **kwargs)
        m = session.model
        dt, total = expected[len(states)]
        assert step.stats['dt_s'] == dt
        assert_allclose(m.power.sum(), total, atol=1.e-12, rtol=1.e-10)
        if dt is None:
            assert_allclose(m.g @ step.rise, total, atol=1.e-8)
        else:
            net_joules += dt*(total - m.g @ step.rise)
            assert_allclose(m.C @ step.rise, net_joules, atol=1.e-8, rtol=1.e-8)
        if scope is None:
            # Fresh K, C and loads. Factor the entire coupled system independently
            # of the production block solver, with no steady-state initial seed.
            if dt is None:
                target = spsolve(m.K.copy(), m.power.copy())
                direct = np.zeros_like(m.C)
            else:
                mass = m.C/dt
                direct = spsolve(m.K+diags(mass), m.power+mass*direct)
                target = direct
            assert_allclose(step.rise, target, rtol=2.e-7, atol=1.e-8)
        states.append((step.rise.copy(), m.power.copy(), net_joules))
        return step

    with patch.object(IndependentSession, 'solve', capture):
        with job_cache.job(scope) if scope is not None else nullcontext():
            r = engine.run(d)
    assert d == before and len(states) == len(expected)
    stats = r['independent_thermal']
    assert stats['active'] and not stats['fallback']
    assert stats['max_residual'] < 1.e-7 and stats['peak_energy_error_J'] < 1.e-7
    if r['t']:
        assert_allclose(r['z'][0], 0.)
        assert_allclose(r['aux'][0], 0.)
    assert stats['display_mesh']['available']
    pixels = np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4').copy()
    assert pixels.size == len(expected)*r['layers']*r['ny']*r['nx']
    return r, states, pixels


def compare(reference, replay):
    cold, expected, images = reference
    warm, actual, frames = replay
    a, b = (r['independent_thermal'] for r in (cold, warm))
    for key in ('backend', 'layer_controls', 'layer_vertices', 'contacts', 'via_count', 'slots'):
        assert a.get(key) == b.get(key), key
    hashes = [[x['sha256'] for x in r['display_mesh']['layers']] for r in (a, b)]
    assert hashes[0] == hashes[1]
    for key in ('ports', 'aux_names', 't', 'moment_times_s', 'nodes', 'fields_meta', 'runMode'):
        assert cold[key] == warm[key], key
    for key in ('shell', 'heatsink_paths'):
        assert cold.get(key) == warm.get(key), key
    for key in ('steady', 'aux_steady', 'z', 'aux', 'power_W', 'peak_ref_C'):
        assert_allclose(cold[key], warm[key], rtol=1.e-9, atol=1.e-10, err_msg=key)
    for key in ('capacity_J_K', 'frame_peak_C'):
        assert_allclose(a[key], b[key], rtol=1.e-9, atol=1.e-10)
    assert len(expected) == len(actual)
    for ref, got in zip(expected, actual):
        for x, y in zip(ref, got):
            assert_allclose(x, y, rtol=1.e-9, atol=1.e-10)
    assert_allclose(images, frames, equal_nan=True, rtol=2.e-7, atol=1.e-8)
    for key, group in [('steps', 'schedule'), ('boundary_frames', None)]:
        x, y = [(r.get(group, {}) if group else r).get(key, []) for r in (a, b)]
        assert len(x) == len(y)
        for left, right in zip(x, y):
            for name in left:
                assert_allclose(left[name], right[name], rtol=1.e-9, atol=1.e-10)


def cases():
    # Expected cross-request hits: mesh/assembly, transient factor.
    d = board()
    yield 'first', d, False, False
    yield 'same', d, True, True
    d = load(d, .125, .25)  # same total, different injection vector
    yield 'power swap', d, True, True
    d = dict(d, ambient=42.)
    yield 'ambient', d, True, True
    d = dict(d, heat=2., steps=8)
    yield 'duration, unchanged dt', d, True, True
    d = dict(d, steps=4)
    yield 'new dt', d, True, False
    d = dict(d, heat=float(np.nextafter(2., 3.)))
    yield 'one-ULP dt change', d, True, False
    d = dict(d, runMode='steady')
    yield 'steady', d, True, False
    yield 'steady repeat', d, True, False
    d = load(d, 0., .25)
    yield 'bare turn off', d, False, False
    d = load(d, .125, .25)
    yield 'bare turn on', d, False, False
    d = deepcopy(d)
    d['sources'][0][2] += 1.
    yield 'moved source', d, False, False
    d = dict(d, bottom=47.)
    yield 'convection', d, False, False
    d = dict(d, kcu=370.)
    yield 'conductivity', d, False, False
    d = dict(d, cpCu=410.)
    yield 'capacity', d, False, False
    d = dict(d, cu=[70, 35], gaps=[.895])
    yield 'stack', d, False, False
    d = dict(d, independent_thermal=dict(pitch_mm=.8))
    yield 'pitch', d, False, False
    d = deepcopy(d)
    d['files'][0]['text'] = _wrap_gerber([_gerber_rect(0, 0, 10, 8)])
    yield 'same name, different artwork', d, False, False
    for x in (6., 7.):
        d = dict(d, pth=True, drill=dict(name='hole.drl', plated=True, text=_make_excellon([(x, 2.)])))
        yield f'drill x={x}', d, False, False

    d = board(True)
    yield 'Cauer + enclosure', d, False, False
    yield 'passive Cauer', load(d, 0., .125), True, True
    yield 'all zero', load(d, 0., 0.), True, False
    yield 'reactivated', d, True, True
    d = dict(d, packages={'Q': [[1.5, .12], [.8, .08]]})
    yield 'package C', d, False, False
    d = dict(d, packages={'Q': [[1.6, .12], [.8, .08]]})
    yield 'package R', d, False, False
    d = dict(d, environment=dict(d['environment'], outside=12.))
    yield 'shell loss', d, False, False
    d = deepcopy(d)
    block = d['heatsinkBlocks'][0]
    block['tim_contact_r'] = 500.
    for pad in block['pads']:
        pad[-1] = 1000.
    yield 'TIM resistance', d, False, False
    d = deepcopy(d)
    d['heatsinkBlocks'][0]['pads'][0][3] = 3.
    yield 'contact area', d, False, False
    d = schedule(d, [(0., .5, .25), (.5, 0., 0.), (1., 0., 0.)])
    yield 'Cauer P(t)', d, False, False
    yield 'Cauer P(t) power swap', schedule(d, [(0., .25, .5), (.5, 0., 0.), (1., 0., 0.)]), True, True

    # Each step uses the left endpoint. The large final row contributes no energy.
    d = schedule(board(), [(0., .5, 0.), (.25, 0., 0.), (.75, 50., 50.)])
    yield 'left-held Q only', d, False, False
    d = schedule(d, [(0., 0., .5), (.5, 0., 0.), (1., 50., 50.)])
    yield 'left-held R only', d, True, True
    d = schedule(d, [(0., 0., .5), (.0625, .25, .25), (.25, 50., 50.)])
    yield 'new P(t) time grid', d, True, False
    yield 'identical final and first dt', schedule(d, [(0., .5, .5), (.1875, 0., 0.),
                                                        (.375, 50., 50.)]), True, True


def check_flags(replay, reused, transient, retained=True):
    stats = replay[0]['independent_thermal']
    job = stats['job_cache']
    assert isinstance(job['reason'], str) and job['reason']
    assert (job['retained_bytes'] > 0) == retained
    # With no heat input there is no CG iteration and no numeric solve.
    steady_hit = reused and replay[0]['power_W'][0] > 0
    for key, expected in dict(mesh_reused=reused, assembly_reused=reused,
                              steady_factor_reused=steady_hit, transient_factor_reused=transient,
                              factor_reused=steady_hit or transient, retained=retained).items():
        assert job[key] is expected, (key, expected, job)
    steady, *steps = stats['solves']
    assert steady['cross_job_factor_reused'] == steady_hit
    assert any(step['cross_job_factor_reused'] for step in steps) == transient
    if steps:
        assert steps[0]['cross_job_factor_reused'] == transient
    if transient:
        assert steps[0]['numeric_builds'] == 0
    if steady_hit:
        assert steady['numeric_builds'] == 0


def lifecycle(d, reference):
    job_cache.clear()

    def verify(hit, scope='A', retained=True):
        solved = run(d, scope)
        compare(reference, solved)
        check_flags(solved, hit, hit, retained)

    verify(False)
    verify(True)

    # Same scope on a different owner must start cold. The calls themselves
    # are serialized, like the worker, because the display buffer is global.
    def other_owner():
        try:
            verify(False)
            verify(True)
        finally:
            job_cache.clear()

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(other_owner).result()
    verify(True)
    verify(False, 'B')
    verify(False)
    with patch.object(fvm, 'PARDISO_MIN_DOF', fvm.PARDISO_MIN_DOF+1):
        verify(False)
    verify(False)
    with patch('adaptive.job_cache.limit_bytes', return_value=0):
        verify(False, retained=False)
    verify(False)
    from pcbthermal.pressure import release_optional_caches
    release_optional_caches()
    verify(False)
    # The model fits but a second independent direct factor would not.
    for mib, both in ((38, True), (36, False)):
        job_cache.clear()
        cap = mib << 20
        with patch('adaptive.job_cache.limit_bytes', return_value=cap):
            assert job_cache._fits(cap) and not job_cache._fits(cap+1)
            for hit in (False, True):
                solved = run(d, 'A')
                compare(reference, solved)
                c = solved[0]['independent_thermal']['job_cache']
                print('budget', cap, {k: c[k] for k in ('retained_bytes', 'mesh_reused',
                      'assembly_reused', 'steady_factor_reused', 'transient_factor_reused', 'numeric_builds')})
                assert c['retained'] and 0 < c['retained_bytes'] <= cap, c
                assert c['mesh_reused'] == c['assembly_reused'] == hit, c
                if both:
                    check_flags(solved, hit, hit)
                else:
                    assert not c['factor_reused'] and not c['steady_factor_reused'], c
                    assert not c['transient_factor_reused'] and c['numeric_builds'] == 4, c
    job_cache.clear()
    verify(False)
    for bad in (-1., float('nan')):
        try:
            with job_cache.job('A'):
                engine.run(load(d, bad, .25))
        except ValueError:
            assert engine.LAST_FIELD_BYTES is None
        else:
            raise AssertionError('invalid heat input accepted')
        verify(False)
    for exc in (InterruptedError, RuntimeError):
        with patch('adaptive.independent_board.progress.update', side_effect=exc('stop')):
            try:
                run(d, 'A')
            except exc as err:
                assert str(err) == 'stop' and engine.LAST_FIELD_BYTES is None
            else:
                raise AssertionError('interrupted job returned a result')
        verify(False)
        verify(True)
    job_cache.clear()
    verify(False)
    verify(False, '', retained=False)
    verify(False)
    disabled = run(dict(d, submodel=dict(reuse_cache=False)), 'A')
    compare(reference, disabled)
    check_flags(disabled, False, False, False)
    verify(False)
    cold = run(d)
    compare(reference, cold)
    assert not cold[0]['independent_thermal']['solves'][0]['assembly_reused']
    verify(False)
    print('PASS owner/project/backend switches, memory eviction, cancellation, failure, clear and restart')


def isolation():
    d = board(True)
    ref = run(deepcopy(d))
    first = run(d, 'A')[0]
    # Mutate the caller's original objects, then submit a pristine copy. Neither
    # a retained assembly nor a new result may contain data owned by the caller.
    d['environment']['outside'] *= 2
    d['heatsinkBlocks'][0]['mass_g'] *= 2
    first['ports'][0]['warnings'].append('edited')
    first['shell']['grams'] = -1
    first['heatsink_paths'].clear()
    replay = run(board(True), 'A')
    compare(ref, replay)
    check_flags(replay, True, True)
    print('PASS no alias to mutable input or output')


def bench():
    d = board(True)
    traces = []
    print('cycle warm nodes backend wall_ms geometry_incl_mesh_ms assembly_ms mesh_ms factor_ms solve_ms',
          'builds rss_end_B retained_est_B energy_error_J')
    for i in range(3):
        job_cache.clear()
        for hit in (False, True):
            start = perf_counter()
            with job_cache.job('bench'):
                r = engine.run(d)
            wall = perf_counter()-start
            s = r['independent_thermal']
            c = s['job_cache']
            for key in ('mesh_reused', 'assembly_reused', 'steady_factor_reused', 'transient_factor_reused'):
                assert c[key] == hit
            mesh = sum(x['mesh_s'] for x in s['solves'])
            times = wall, c['geometry_s'], c['assembly_s'], mesh, c['factor_s'], c['solve_s']
            print(i, hit, r['nodes'], s['backend'], *(round(t*1000, 3) for t in times),
                  c['numeric_builds'], c['rss_end_bytes'], c['retained_bytes'], s['peak_energy_error_J'])
            trace = [np.array(r[k]).ravel() for k in ('aux', 'aux_steady', 'z', 'steady')]
            traces.append(np.concatenate(trace+[np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4')]))
            assert_allclose(traces[-1], traces[0], rtol=1.e-9, atol=1.e-10)
    print('max exported temperature difference K', np.max(np.abs(np.array(traces)-traces[0])))


def main():
    jobs = list(cases())
    job_cache.clear()
    try:
        if '--bench' in sys.argv:
            return bench()
        references = [run(d) for _, d, _, _ in jobs]
        for (name, d, reused, transient), reference in zip(jobs, references):
            replay = run(d, 'A')
            compare(reference, replay)
            check_flags(replay, reused, transient)
            print('PASS', name)
        lifecycle(jobs[0][1], references[0])
        isolation()
    finally:
        job_cache.clear()


if __name__ == '__main__':
    main()
