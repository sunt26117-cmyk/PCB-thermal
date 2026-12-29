"""Adaptive acceptance suite. Run with python -B solver/verify_adaptive.py."""
import json
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

import engine
from adaptive.assembly import Network, conductance_matrix
from electrical.dc import Circuit
from pcbthermal.model import Problem
from verify_electrical import fixture
from verify_submodel import _base_payload


def report(case, **values):
    print(case, json.dumps(values, allow_nan=False), flush=True)


def v08():
    problem = Problem.new(24, 16, 2)
    problem.add_zone(1, rect=(2, 6, 22, 10))
    problem.add_heater(1, 2, rect=(10, 7, 12, 9))
    net = Network(problem, cell_mm=4, max_level=3)
    mesh, matrix = net.mesh, net.K
    coarse, fine, axis = mesh.faces[net.hanging].T
    assert len(np.unique(mesh.size[fine])) >= 2
    assert np.all(mesh.size[coarse] == 2*mesh.size[fine])
    offdiag = np.asarray(abs(matrix).sum(axis=1)).ravel()-matrix.diagonal()
    margin = float(np.min(matrix.diagonal()-offdiag))
    row_norm = float(np.asarray(abs(matrix).sum(axis=1)).max())
    diff = float(np.asarray(abs(matrix-matrix.T).sum(axis=1)).max())/row_norm
    assert diff <= 1e-12 and margin >= -1e-12
    # Positive minimum ground implies a positive eigenvalue lower bound.
    ground = float(net.g.min())
    assert ground > 0
    try:
        conductance_matrix(np.array([0]), np.array([1]), np.ones(1), np.array([1., 0., 0.]))
    except ValueError as exc:
        assert 'Unanchored' in str(exc)
    else:
        raise AssertionError('Unanchored component was accepted')
    constant = np.ones(net.C.size)
    np.testing.assert_allclose(matrix @ constant, net.g.ravel(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(net.correction_flux(constant), 0., atol=1e-12, rtol=0)
    result = net.solve()
    local = 0.
    balance_error = 0.
    cells = len(mesh.size)
    # Remove one complete coarse face from the flux ledger. Reconstruct the
    # missing outflow at each endpoint independently by local heat balance.
    required = (net.Q-result.boundary_W).ravel()
    faces = mesh.faces[net.hanging]
    side = np.sign(mesh.origin[fine, axis]-mesh.origin[coarse, axis])
    for face, direction in set(zip(map(tuple, faces[:, (0, 2)]), side)):
        selected = np.flatnonzero((faces[:, 0] == face[0]) & (axis == face[1]) & (side == direction))
        assert len(selected) == 2
        for layer in range(net.C.shape[0]):
            edges = layer*len(mesh.faces)+net.hanging[selected]
            parent = layer*cells+face[0]
            children = layer*cells+fine[selected]
            retained = result.flux.copy()
            retained[edges] = 0.
            missing = required-net.divergence(retained)
            balance_error = max(balance_error, abs(missing[parent]+missing[children].sum()))
            isolated = np.zeros_like(result.flux)
            isolated[edges] = result.flux[edges]
            outgoing = net.divergence(isolated)
            assert np.count_nonzero(outgoing) <= 3
            np.testing.assert_allclose(outgoing[children], -result.flux[edges], atol=0, rtol=0)
            local = max(local, abs(outgoing[parent]+outgoing[children].sum()))
    error = abs(result.boundary_W.sum()-net.Q.sum())/net.Q.sum()
    assert error <= 1e-10 and local == 0. and balance_error < 1e-10
    report('V08', relative_energy=float(error), local_W=local, cell_balance_W=float(balance_error), symmetry=diff,
           dominance_margin=margin, minimum_ground_W_K=ground, hanging_subfaces=len(coarse))


def v09():
    problem = Problem.new(24, 16, 2)
    problem.board.h_top = problem.board.h_bottom = 0.
    exact = lambda x, y: 23.+400*x-230*y
    net = Network(problem, cell_mm=4, max_level=3,
                  refine=[(.006, .006), (.016, .011)],
                  side_temperature=lambda axis, sign, x, y: exact(x, y))
    result = net.solve(atol_W=1e-15, rtol=1e-14)
    error = result.temperature-exact(*net.mesh.centers.T)
    maximum = float(abs(error).max())
    assert maximum <= 1e-8
    report('V09', maximum_K=maximum, rmse_K=float(np.sqrt(np.mean(error**2))),
           iterations=len(result.residual_W)-1, residual_W=result.residual_W)


def gap():
    problem = Problem.new(16, 12, 2)
    problem.add_zone(1, rect=(1, 2, 7, 10))
    problem.add_zone(1, rect=(7.5, 2, 15, 10))
    net = Network(problem, cell_mm=4, max_level=3)
    i, j, axis = net.mesh.faces.T
    x, y = net.mesh.centers.T
    crosses = (axis == 0) & (np.minimum(x[i], x[j]) < .007) & (np.maximum(x[i], x[j]) > .007)
    crosses &= (y[i] > .003) & (y[i] < .009)
    assert crosses.any()
    i, j = i[crosses], j[crosses]
    assert np.all(net.mesh.size[i] == 1) and np.all(net.mesh.size[j] == 1)
    b = problem.board
    resin = b.layer_laminate()[0][0]
    expected = b.copper_thickness[0]*net.mesh.pitch[1]/(
        .5*net.mesh.pitch[0]*(1/b.materials.k_copper+1/resin))
    actual = net.links.foil[0, crosses]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=0)
    report('Gap', faces=len(i), conductance_W_K=float(actual.max()),
           relative_error=float(abs(actual/expected-1).max()))


def coupled_payload(adaptive, mode='steady', layers=2, cell=.25):
    data, electrical = fixture()
    data.update(cu=[35]*layers, cell=cell*4 if adaptive else cell,
                runMode=mode, steps=4, heat=.5, cool=.2,
                probes=[['S', 1, 10, 5, 1, 1]], sources=[['Q', 1, 10, 5, 1, 1, .03]],
                packages={'Q': [[2., .01]]})
    electrical.update(action='coupled', adaptive_mesh=dict(enabled=adaptive),
                      event_locator='fast', alpha_per_K=.00393, current_A=4., rise_limit_K=15.,
                      search=dict(max_A=10, tolerance_A=.002))
    return data, electrical


def solve(data, display=None):
    # Use a common display grid in both solves without changing the thermal DOFs.
    original = engine.prepare
    context = {}

    def prepare(*args, **kwargs):
        ctx = original(*args, **kwargs)
        if 'net' in ctx:
            context.update(ctx)
            net = ctx['net']
            if hasattr(net, 'mesh') and display is not None:
                net.ny, net.nx = display
                ctx.update(nx=net.nx, ny=net.ny)
                ctx['info'].update(nx=net.nx, ny=net.ny)
        return ctx

    start = perf_counter()
    try:
        engine.prepare = prepare
        result = engine.run(data)
    finally:
        engine.prepare = original
    elapsed = perf_counter()-start
    fields = None
    if result.get('fields_meta'):
        m = result['fields_meta']
        fields = np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4').reshape(
            m['moments'], m['cases'], m['layers'], m['ny'], m['nx'])
    net = context['net']
    return result, fields, net, elapsed


def comparisons():
    for mode, case in [('steady', 'V10'), ('pulse', 'V11')]:
        ref, test = [solve(coupled_payload(on, mode)[0], (40, 80)) for on in (False, True)]
        ref_r, ref_field, ref_net, ref_s = ref
        test_r, test_field, test_net, test_s = test
        ref_e, test_e = ref_r['electrical'], test_r['electrical']
        assert ref_e['resolved'] and test_e['resolved']
        assert test_e['thermal_mesh'] == 'quadtree'
        assert ref_field.shape == test_field.shape
        error = abs(ref_field-test_field)
        # Reconstructing inside a leaf must preserve its integral and constants.
        operator = test_net.display
        np.testing.assert_allclose(np.asarray(operator.sum(axis=1)), 1., atol=1e-12, rtol=0.)
        volumes = np.asarray(operator.sum(axis=0)).ravel() * (.25e-3)**2
        np.testing.assert_allclose(volumes, test_net.mesh.area, rtol=1e-12, atol=1e-20)
        if mode == 'pulse':
            error = error[1:]  # Frame zero is the continuous steady reference.
        hotspot = abs(ref_e['peak_C']-test_e['peak_C'])
        assert error.max() <= 1 and hotspot <= 1
        np.testing.assert_allclose(test_net.C.sum(), ref_net.C.sum(), rtol=1e-13)
        metrics = dict(maximum_K=float(error.max()), p95_K=float(np.percentile(error, 95)),
                       hotspot_K=hotspot, capacity_J_K=float(test_net.C.sum()),
                       reference_nodes=len(ref_net.K.diagonal()), adaptive_nodes=test_net.C.size,
                       coverage=test_e['adaptive_mesh']['refined_coverage'],
                       ref_s=ref_s, adaptive_s=test_s, speedup=ref_s/test_s)
        if mode == 'pulse':
            finer, _, net, _ = solve(dict(coupled_payload(True, mode)[0], steps=8, fields=False))
            finest, _, _, _ = solve(dict(coupled_payload(True, mode)[0], steps=16, fields=False))
            peaks = [r['electrical']['peak_C'] for r in (test_r, finer, finest)]
            assert abs(peaks[1]-peaks[2]) <= abs(peaks[0]-peaks[1])+1e-9
            balance = test_r['nonlinear_log']['transient']['max_balance_W']
            assert balance <= 1e-10
            dt = .125
            transient = net.K + conductance_matrix(np.array([], dtype=int), np.array([], dtype=int),
                                                   np.array([]), net.C.ravel()/dt)
            assert (transient-transient.T).nnz == 0
            metrics.update(peaks_C=peaks, balance_W=balance)
        report(case, **metrics)


def v12():
    amps = []
    for adaptive in (False, True):
        data, electrical = coupled_payload(adaptive)
        electrical['action'] = 'ampacity'
        amps.append(engine.run(data)['electrical']['ampacity']['allowable_A'])
    relative = abs(amps[1]/amps[0]-1)
    assert relative <= .02
    report('V12', reference_A=amps[0], adaptive_A=amps[1], relative_error=relative)


def v13():
    data, electrical = coupled_payload(True, layers=4)
    electrical.update(current_A=2., rects=[dict(electrical['rects'][0], layer=k, h_mm=10)
                                            for k in (1, 4)])
    electrical['ports'][1]['layer'] = 4
    electrical['via_arrays'] = [dict(nx=1, ny=2, x_mm=10, y_mm=5, w_mm=2, h_mm=4, diameter_mm=.4)]
    original = Circuit.map_to_heat
    column_error = []

    def map_checked(circuit, net):
        original(circuit, net)
        matrix = circuit.mapping
        column_error.append(float(abs(np.asarray(matrix.sum(axis=0))-1).max()))
        np.testing.assert_allclose(matrix.T @ np.ones(matrix.shape[0]), 1., atol=1e-12, rtol=0)

    with patch.object(Circuit, 'map_to_heat', map_checked):
        result, field, _, _ = solve(data, (40, 80))
    r = result['electrical']
    error = abs(r['projected_W']-r['copper_W'])
    assert r['resolved'] and len(r['vias']) == 2 and error <= 1e-12
    assert len(column_error) == 1 and column_error[0] <= 1e-12
    reference, ref_field, _, _ = solve(dict(data, cell=.25, electrical=dict(
        electrical, adaptive_mesh=dict(enabled=False))))
    ref_electrical = reference['electrical']
    error_field = abs(field-ref_field)
    drop_error = abs(r['drop_mV']/ref_electrical['drop_mV']-1)
    resistance_error = abs(r['effective_mOhm']/ref_electrical['effective_mOhm']-1)
    assert error_field.max() <= 1. and max(drop_error, resistance_error) <= .01
    electrical.update(event_locator='engineering', rise_limit_K=.02)
    transient = engine.run(dict(data, runMode='pulse', fields=False))
    pulse = transient['electrical']
    event = pulse['first_exceeded']
    assert pulse['resolved'] and event and 0 < event['time_s'] < data['heat']
    assert abs(pulse['copper_W']-pulse['projected_W']) <= 1e-12
    report('V13', projection_error_W=error, column_error=column_error[0], vias=len(r['vias']),
           event_s=event['time_s'], max_K=float(error_field.max()),
           p95_K=float(np.percentile(error_field, 95)),
           peak_error_K=abs(r['peak_C']-ref_electrical['peak_C']),
           relative_drop_error=drop_error, relative_resistance_error=resistance_error)


def v14():
    for coverage in ('low', 'medium', 'high'):
        data, electrical = coupled_payload(True, layers=1 if coverage == 'low' else 4)
        if coverage == 'low':
            data['height'] = 20.
        if coverage == 'high':
            data.update(packages={}, sources=[['Q', 1, 10, 5, 20, 10, .01]])
        result, _, net, elapsed = solve(data)
        r = result['electrical']
        expected = 'full_fine' if coverage == 'high' else 'quadtree'
        assert r['resolved'] and r['thermal_mesh'] == expected
        meta = r['adaptive_mesh']
        ref, _, ref_net, ref_s = solve(dict(data, cell=.25, electrical=dict(
            electrical, adaptive_mesh=dict(enabled=False))))
        peak_error = abs(ref['electrical']['peak_C']-r['peak_C'])
        assert peak_error <= 1.
        if coverage == 'medium':
            cfg = dict(electrical['adaptive_mesh'], solver='cg')
            cg, _, _, _ = solve(dict(data, electrical=dict(electrical, adaptive_mesh=cfg)))
            assert cg['electrical']['adaptive_mesh']['solver'] == 'cg'
            np.testing.assert_allclose(cg['electrical']['peak_C'], r['peak_C'], atol=1e-7, rtol=0.)
        report('V14', scenario=coverage, mode=expected, reason=meta['reason'],
               coverage=meta['refined_coverage'], dof_ratio=meta['dof_ratio'],
               nodes=net.C.size, reference_nodes=ref_net.C.size, peak_error_K=peak_error,
               time_s=elapsed, reference_s=ref_s, speedup=ref_s/elapsed)


def v15(mode):
    adaptive = mode == 'quadtree'
    data = _base_payload(width=160, height=120, cell=4 if adaptive else 1,
                         run_mode='steady', cu=[35]*4)
    data.update(sources=[['Q', 1, 80, 60, 4, 4, .025]], fields=False)
    data['electrical'] = dict(
        enabled=True, action='coupled', current_A=2., pixel_mm=.2, cell_mm=1.6,
        maps=False, rise_limit_K=15., adaptive_mesh=dict(enabled=adaptive),
        rects=[dict(layer=1, x_mm=x, y_mm=60, w_mm=w, h_mm=h)
               for x, w, h in ((50, 60, 8), (80, 20, 3), (110, 60, 8))],
        ports=[dict(layer=1, x_mm=x, y_mm=60, w_mm=1.6, h_mm=7.2) for x in (21, 139)],
    )
    result, _, net, elapsed = solve(data)
    r = result['electrical']
    assert r['resolved']
    if adaptive:
        assert r['thermal_mesh'] == 'quadtree' and r['adaptive_mesh']['dof_ratio'] <= .5
    metrics = dict(mode=mode, time_s=elapsed, nodes=net.C.size, peak_C=r['peak_C'],
                   drop_mV=r['drop_mV'], copper_W=r['copper_W'], diagnostics=len(r['diagnostics']['findings']))
    if adaptive:
        metrics['coverage'] = r['adaptive_mesh']['refined_coverage']
    if sys.platform != 'emscripten':
        from pcbthermal import memory
        peak = memory.peak_rss_bytes()
        if peak is None:
            try:
                import psutil
                info = psutil.Process().memory_info()
                peak = float(getattr(info, 'peak_wset', info.rss))
            except Exception:
                peak = None
        if peak is not None:
            metrics['peak_RSS_MiB'] = peak / 1024**2
    report('V15', **metrics)


def verify_short_step():
    from unittest.mock import patch
    from types import SimpleNamespace
    import scipy.sparse as sp
    from adaptive import coupled
    from nonlinear_step import PicardStepper
    from pcbthermal import memory

    n = 100000
    a = sp.eye(n, format='csr') * 2.
    rhs = np.ones(n)
    initial = np.full(n, .1)
    step = SimpleNamespace(net=SimpleNamespace(mesh=True, iterative=True),
                           _cache_adaptive_matrix=True, _probing=False, _probe_cpu=None, factor=None,
                           log=dict(factorizations=0, factor_retries=0))

    def solve(dt):
        y = PicardStepper._cpu_solve(step, a, rhs, 0, (dt, .5), None, initial)
        np.testing.assert_allclose(y, .5, atol=1e-12, rtol=0)

    real_cg = coupled.cg
    limits = []
    def fail_trial(matrix, b, **kw):
        limits.append(kw['maxiter'])
        np.testing.assert_array_equal(kw['x0'], initial)
        if kw['maxiter'] == 40:
            kw['callback'](kw['x0'])
            return kw['x0'], 40
        return real_cg(matrix, b, **kw)

    with patch.object(memory, 'check_desktop_budget', return_value=(False, {})) as guard:
        solve(.001)
        assert step.factor.short_step and not guard.called
        with patch.object(coupled, 'cg', fail_trial):
            solve(.001)
            solve(.001)
        assert limits == [40, 5000, 5000] and guard.call_count == 1
        assert step.factor.cg_info['fallback'] == 'budget' and not step.factor.short_step
        assert step.factor.cg_iterations == 4 and step.factor.cg_residual < 1e-10
        solve(.00101)
        assert not step.factor.short_step
        step._probing = True
        solve(.0001)
        assert not step.factor.short_step
    print('short-step CG threshold, retry and probe isolation OK')


def verify_adaptive_cache():
    from unittest.mock import patch
    from adaptive.projection import _raster_overlap
    from nonlinear_step import PicardStepper
    import engine

    rng = np.random.default_rng(812)
    mask = rng.integers(0, 256, (301, 307), dtype=np.uint8)
    p = .00015
    height = 300.7*p
    low = rng.uniform(-2, 305, (500, 2))*p
    high = low + rng.uniform(.1, 12, (500, 2))*p
    low[0], high[0] = 0., 310*p  # oversized window crosses batch boundary
    out = np.empty(len(low))
    _raster_overlap(mask, low, high, height, p, out)
    xs, ys = np.arange(mask.shape[1])*p, np.arange(mask.shape[0])*p
    for i, ((x, y), (u, v)) in enumerate(zip(low, high)):
        dx = np.maximum(0., np.minimum(xs+p, u)-np.maximum(xs, x))
        dy = np.maximum(0., np.minimum(ys+p, height-y)-np.maximum(ys, height-v))
        assert abs(out[i] - dy @ mask @ dx / 255.) < 1e-16

    original = PicardStepper.__init__
    def uncached(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._cache_adaptive_matrix = False

    def pulse(dynamic=False):
        d, e = coupled_payload(True, 'pulse')
        e['adaptive_mesh']['solver'] = 'cg'
        if dynamic:
            d['nonlinear'] = dict(enabled=True, autoNaturalConv=True)
        result = engine.run(d)
        return result, result['electrical']['performance']['trials'][0]

    with patch.object(PicardStepper, '__init__', uncached):
        ref, before = pulse()
    actual, after = pulse()
    assert after['matrix_reuses'] > 0 and after['matrix_builds'] < before['matrix_builds']
    assert after['fixed_flux_reuses'] > 0 and not before['fixed_flux_reuses']
    assert after['event_probes'] and not after['acceleration']['gpu_calls']
    for key in ('t', 'z', 'transient_balance_W', 'transient_board_peak_C', 'transient_board_peak_s'):
        np.testing.assert_allclose(actual[key], ref[key], rtol=0, atol=1e-9)
    assert actual['electrical']['first_exceeded'] == ref['electrical']['first_exceeded']
    dynamic = pulse(True)[1]
    assert not dynamic['matrix_reuses'] and not dynamic['fixed_flux_reuses']
    print('adaptive projection and cache OK', before['matrix_builds'], after['matrix_builds'])


if __name__ == '__main__':
    if len(sys.argv) == 2:
        assert sys.argv[1] in ('quadtree', 'full_fine')
        v15(sys.argv[1])
    else:
        v08()
        v09()
        gap()
        comparisons()
        v12()
        v13()
        v14()
        if sys.platform != 'emscripten':
            verify_adaptive_cache()
            verify_short_step()
