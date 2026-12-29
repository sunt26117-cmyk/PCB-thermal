"""Layer-average copper assembly checks. Use --bench for an isolated timing comparison."""
import argparse
from statistics import median
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from adaptive.boundaries import Boundary, FrozenFactor
from adaptive.coupled import CGNotConverged, CoupledNetwork
from adaptive.materials import CopperLaw
from adaptive.quadtree import build
from nonlinear_step import PicardStepper, _copper_stage
from pcbthermal import memory
from verify_adaptive import report, solve
from verify_electrical import fixture
from verify_stage2a_topology import _gray_bridge_raw, _raw_problem
from verify_submodel import _gerber_rect, _make_excellon, _make_outline_gerber, _wrap_gerber


COPPER = dict(enabled=True, level=1, kRef=398., aK=-.13, tRef=25.)


def compare_links():
    raw = _gray_bridge_raw(160)
    solid = np.full_like(raw, 255)
    p = _raw_problem(raw, layers=[raw, solid, solid, solid])
    p.board.mesh_rings = (
        np.array([[0, 0], [8, 0], [8, 4], [0, 4]]) * 1e-3,
        np.array([[2.07, 1.07], [2.07, 2.54], [2.22, 2.54], [2.22, 1.07]]) * 1e-3)
    m = build(p, cell_mm=3.2, max_level=2, allow_coarse_raster=True)
    net = CoupledNetwork(p, m, True, m.shape)
    links = net.links
    assert len(m.omitted_faces) and len(net.hanging) and len(net.C) > p.board.layers
    assert np.any(links.foil_copper[:, m.face_aperture < 1.] > 0.)
    assert np.any(links.foil_copper[0] == 0.)
    nominal = links.foil.copy()
    ref = CopperLaw(net, COPPER)
    fast = CopperLaw(net, COPPER, scale_raster=True)
    assert ref.raster_k0 is None and fast.raster_k0 == p.board.materials.k_copper != COPPER['kRef']
    cold = CopperLaw(net, dict(COPPER, kRef=fast.raster_k0, tRef=net.ambient), scale_raster=True)
    assert cold.update(np.zeros(net.C.size))[0].nnz == 0
    worst = 0.
    # Positive and negative increments, both clips, distinct layer means,
    # repeated cold state and auxiliary temperatures outside the copper rows.
    for rise in (np.zeros(net.C.size), np.full(net.C.size, 90.),
                 np.linspace(-800., 3200., net.C.size + 3), np.zeros(net.C.size)):
        expected, h0 = ref.update(rise)
        actual, h = fast.update(rise)
        worst = max(worst, float(abs(expected-actual).max()), float(np.max(abs(h-h0))))
        assert worst < 1e-15 and (actual-actual.T).nnz == 0
        assert abs(actual.sum(axis=1)).max() < 1e-15
        assert actual[net.board_size:].nnz == 0
        ids = net.hanging + np.arange(net.nl)[:, None]*len(m.faces)
        offdiag = (net.K + actual)[net.start[ids.ravel()], net.end[ids.ravel()]]
        np.testing.assert_allclose(np.asarray(offdiag).ravel(), -h.ravel(), rtol=0., atol=1e-15)
    np.testing.assert_array_equal(links.foil, nominal)
    report('raster links', hanging_faces=len(net.hanging), max_delta_W_K=worst)
    return net


def check_fallbacks(net):
    def check(cfg=COPPER):
        normal = CopperLaw(net, cfg)
        guarded = CopperLaw(net, cfg, scale_raster=True)
        assert guarded.raster_k0 is None
        rise = np.linspace(5., 60., net.C.size)
        d, h = normal.update(rise)
        d1, h1 = guarded.update(rise)
        assert (d1-d).nnz == 0
        np.testing.assert_array_equal(h, h1)

    check(dict(COPPER, level=2))
    entries = net.links.exact_width_faces
    with patch.object(net.links, 'exact_width_faces', entries[:-1]):
        check()
    # Same face count but an ambiguous mapping.
    layer, ids, *geometry = entries[-1]
    duplicate = ids.copy()
    duplicate[0] = duplicate[1]
    with patch.object(net.links, 'exact_width_faces', entries[:-1]+((layer, duplicate, *geometry),)):
        check()
    with patch.object(net.links, 'foil_copper', None):
        check()
    with patch.object(net.mesh, 'raster_topology', None):
        check()
    with patch.object(net.mesh.raster_topology, 'source_layers', (0, 1, 2)):
        check()
    with patch.object(np, 'arange', side_effect=MemoryError):
        assert CopperLaw(net, COPPER, scale_raster=True).raster_k0 is None
    d = pulse_case()
    for changes in (dict(variable_copper_amg=False), dict(fast_pulse_cpu=False),
                    dict(auto_time_step=True), dict(transient_backend='gpu')):
        data = dict(d, electrical=dict(d['electrical'], **changes))
        assert Boundary(net, data, []).law.raster_k0 is None
    print('local, incomplete, duplicate, missing channel, memory and route fallbacks passed')


def pulse_case():
    data, el = fixture()
    del el['rects']

    def foil(name, *rects):
        return dict(name=name, text=_wrap_gerber([_gerber_rect(*r) for r in rects]))

    outline = _make_outline_gerber([(0, 0), (20, 0), (20, 10), (0, 10)])
    data.update(edge=dict(name='edge.gko', text=outline),
                files=[foil('t.gtl', (0, 4, 9.8, 6), (10.2, 4, 20, 6)), foil('b.gbl', (0, 4, 20, 6))],
                drill=dict(name='d.drl', text=_make_excellon([(4, 5), (15.6, 5.1)])), pth=True,
                kcu=385., runMode='pulse', heat=.02, cool=.005, steps=4, fields=True,
                nonlinear=dict(enabled=True, copperK=dict(COPPER)), probes=[['P', 1, 8., 5., 1., 1.]])
    el.update(action='coupled', thermal_mode='smart', transient_backend='cpu', fast_pulse_cpu=True,
              variable_copper_amg=True, current_A=8., alpha_per_K=.00393,
              adaptive_mesh=dict(enabled=True, solver='cg'), rise_limit_K=.4, event_locator='high')
    return data


def check_pulse():
    with patch.object(CopperLaw, '_raster_k0', return_value=None):
        base, fields, original, _ = solve(pulse_case())
    result, current, net, _ = solve(pulse_case())
    assert original.boundary.law.raster_k0 is None and net.boundary.law.raster_k0 == 385.
    assert net.iterative and net.hanging.size and net.links.vias[2].size
    compare_pulses(base, fields, result, current)
    assert not result['nonlinear_log']['transient'].get('warm_starts')  # Small Jacobi path.


def compare_pulses(base, fields, result, current):
    np.testing.assert_array_equal(result['t'], base['t'])
    np.testing.assert_allclose(result['z'], base['z'], rtol=0., atol=1e-9)
    np.testing.assert_allclose(current, fields, rtol=0., atol=2e-6)
    a, b = base['electrical'], result['electrical']
    for r, e in ((base, a), (result, b)):
        assert e['resolved'] and e['exceeded'] and r['transient_balance_W'] < 1e-8
        assert e['first_exceeded']['method'] == 'brentq_rollback'
        assert abs(e['copper_W']-e['projected_W']) < 1e-10
    for key in ('peak_C', 'copper_W', 'max_drop_mV', 'history'):
        np.testing.assert_allclose(a[key], b[key], atol=1e-8, rtol=0.)
    for key in ('constraint', 'layer', 'x_mm', 'y_mm'):
        assert a['first_exceeded'][key] == b['first_exceeded'][key]
    dt = abs(a['first_exceeded']['time_s']-b['first_exceeded']['time_s'])
    assert dt < 1e-9
    report('two-via pulse', nodes=b['adaptive_mesh']['candidate_nodes'], peak_delta_K=abs(a['peak_C']-b['peak_C']),
           crossing_delta_s=dt, max_field_delta_K=float(np.max(abs(current-fields))))


def amg_pulse(warm, inject=False, *, allow_history=True):
    """Exercise actual PyAMG below 100k nodes, keeping its memory guard."""
    cg, init = FrozenFactor._cg_once, PicardStepper.__init__
    assemble, cpu = PicardStepper._assemble, PicardStepper._cpu_solve
    take, probe, advance = PicardStepper._take_seed, PicardStepper.probe_step, PicardStepper.advance
    budget, screen = memory.check_desktop_budget, PicardStepper._copper_seed
    pending = []
    correction = None
    correction_failed = correction_retried = False
    probes = main = 0
    failed = retried = poisoned = probed_seed = False

    def checked_budget(stage, required, **kw):
        if stage == 'copper_history' and not allow_history:
            return False, {}
        return budget(stage, required, **kw)

    def checked_screen(self, matrix, rhs, history, iteration, initial):
        nonlocal correction
        assert not self._probing and len(history) <= 2
        trial = screen(self, matrix, rhs, history, iteration, initial)
        if trial is not None and trial is not initial:
            assert history and allow_history
            assert np.linalg.norm(rhs-matrix@trial, 1) < np.linalg.norm(rhs-matrix@initial, 1)
            if iteration == 2:
                correction = initial
        return trial

    def configure(self, *args, **kw):
        if not warm:
            kw['allow_warm_start'] = False
        init(self, *args, **kw)
        assert self._warm_copper and self._warm_enabled == warm
        assert not self._cache_adaptive_matrix and not self._cache_stage

    def small_amg(self, matrix, rhs, initial, *, trial):
        assert not trial
        if not self.cg_info:
            self._setup_amg(matrix)
        assert self.preconditioner is not None, self.cg_info
        return cg(self, matrix, rhs, initial, trial=trial)

    def assembled(self, state, *args):
        values = assemble(self, state, *args)
        # Independent, unscaled reference at this Picard temperature.
        delta, _ = CopperLaw(self.net, COPPER).update(state)
        expected = self.system[0] + delta
        assert abs(expected-values[0]).max() < 1e-15 and not pending
        pending.append((expected, values[1]))
        return values

    def checked_probe(self, *args, **kw):
        nonlocal probes
        probes += 1
        seed, factor, key, log = self._warm, self.factor, self.factor_scale, self.log
        history = self._copper_history
        result = probe(self, *args, **kw)
        assert self._copper_history is history
        assert self._warm is seed and self.factor is factor and self.factor_scale is key
        assert self.log is log and self._stage is None and not pending
        return result

    def checked_advance(self, before, start, dt, scale, *args, **kw):
        nonlocal probed_seed
        if inject and not probed_seed and self._warm is not None:
            # Normal event probes run before the next seed is stored. Also probe
            # between two advances while a live increment is waiting for reuse.
            saved = self._warm
            increment = saved[3].copy()
            self.probe_step(before, start, dt/2, scale)
            np.testing.assert_array_equal(self._warm[3], increment)
            for mismatch in ((start, np.nextafter(dt, np.inf), scale, .5), (start, dt, scale, 1.),
                             (start, dt, 0., .5), (start+dt, dt, scale, .5)):
                assert take(self, *mismatch, True) is None
                self._warm = saved
            probed_seed = True
        return advance(self, before, start, dt, scale, *args, **kw)

    def seed(self, start, dt, scale, weight, eligible):
        nonlocal poisoned
        assert not self._probing
        saved = self._warm
        initial = take(self, start, dt, scale, weight, eligible)
        if initial is not None:
            end, last_scale, key, increment = saved
            assert eligible and weight == .5 and start == end and scale == last_scale
            assert key is self.factor_scale and key == (dt, weight) and initial is increment
            if inject and not poisoned:
                poisoned = True
                return np.full_like(initial, 1.e8)  # Must fail the current residual screen.
        return initial

    def checked_cpu(self, matrix, rhs, border, key, signature, initial):
        nonlocal failed, retried, main, correction_failed, correction_retried
        assert self._stage is None
        k, c = pending[0]
        dt, weight = key
        assert abs(matrix - (sp.diags(c/dt) + weight*k)).max() < 1e-15
        if self._probing:
            assert not self.log.get('warm_starts') and not self.log.get('warm_corrections')
        elif inject and not failed and self.log.get('warm_starts'):
            assert initial is not None and np.any(initial)
            assert np.linalg.norm(rhs-matrix@initial, 1) < np.linalg.norm(rhs, 1)
            failed = True
            with patch.object(FrozenFactor, 'solve', side_effect=CGNotConverged('failed warm solve')):
                return cpu(self, matrix, rhs, border, key, signature, initial)
        elif failed and not retried:
            assert initial is None
            retried = True
        elif inject and not correction_failed and correction is not None:
            correction_failed = True
            with patch.object(FrozenFactor, 'solve', side_effect=CGNotConverged('failed correction')):
                return cpu(self, matrix, rhs, border, key, signature, initial)
        elif correction_failed and not correction_retried:
            np.testing.assert_array_equal(initial, correction)
            correction_retried = True
        pending.clear()
        main += int(not self._probing)
        x = cpu(self, matrix, rhs, border, key, signature, initial)
        assert np.linalg.norm(rhs-matrix@x) <= 1.e-10*(1.+np.linalg.norm(rhs))
        return x

    np.random.seed(0)
    with patch.object(FrozenFactor, '_cg_once', small_amg), patch.object(PicardStepper, '__init__', configure), \
            patch.object(PicardStepper, '_assemble', assembled), patch.object(PicardStepper, '_cpu_solve', checked_cpu), \
            patch.object(PicardStepper, '_take_seed', seed), patch.object(PicardStepper, 'probe_step', checked_probe), \
            patch.object(PicardStepper, 'advance', checked_advance), patch.object(PicardStepper, '_copper_seed', checked_screen), \
            patch.object(memory, 'check_desktop_budget', checked_budget):
        result, fields, _, _ = solve(pulse_case())
    log = result['nonlinear_log']['transient']
    assert not pending and probes and log['matrix_builds'] == main == log['iterations']
    assert not log.get('matrix_reuses') and log['cg_max_residual_W'] < 1.e-9
    assert bool(log.get('warm_starts')) == warm and failed == retried == poisoned == probed_seed == inject
    assert correction_failed == correction_retried == inject
    assert log.get('warm_retries', 0) == 2*int(inject) and log.get('warm_skips', 0) >= int(inject)
    assert bool(log.get('warm_corrections')) == (warm and allow_history)
    if not inject:
        assert bool(log.get('warm_predictions')) == (warm and allow_history)
    report('PyAMG', warm=warm, injected=inject, probes=probes, matrix_builds=main,
           starts=log.get('warm_starts', 0), predictions=log.get('warm_predictions', 0),
           corrections=log.get('warm_corrections', 0), cg_iterations=log['cg_iterations'],
           residual_W=log['cg_max_residual_W'])
    return result, fields


def benchmark():
    y, x = np.indices((96, 144))
    stripes = np.where(x % 16 < 13, 255, 0)
    solid = np.full_like(stripes, 255)
    p = _raw_problem(stripes, layers=[stripes, solid, np.where(y % 20 < 16, 255, 0), solid])
    m = build(p, cell_mm=.8, max_level=2, max_extra_level=0)
    net = CoupledNetwork(p, m, True, m.shape)
    laws = [CopperLaw(net, COPPER, scale_raster=flag) for flag in (False, True)]
    assert laws[1].raster_k0 is not None
    samples = [[], []]
    stages = [[], []]
    c = net.C.ravel()
    for i in range(16):
        rise = np.linspace(i, i+40, net.C.size)
        outputs = []
        for index in (i % 2, 1-i % 2):
            start = perf_counter()
            pair = laws[index].update(rise)
            elapsed = perf_counter()-start
            if i >= 4:
                samples[index].append(elapsed)
            outputs.append(pair)
        (d, h), (d0, h0) = outputs
        assert abs(d-d0).max() < 1e-15 and np.max(abs(h-h0)) < 1e-15
        k = (net.K + d).tocsc()
        saved = k.copy()
        dt, weight = .005, (.5 if i % 2 else 1.)
        matrices = []
        for index in (i % 2, 1-i % 2):
            start = process_time()
            if index:
                matrix = _copper_stage(k, c, dt, weight)
            else:
                matrix = (sp.diags(c/dt) + weight*k).tocsr()
            elapsed = process_time()-start
            if i >= 4:
                stages[index].append(elapsed)
            matrices.append(matrix)
        assert (k-saved).nnz == (matrices[0]-matrices[1]).nnz == 0
        assert all(a.has_canonical_format and a.format == 'csr' for a in matrices)
        del outputs, pair, d, h, d0, h0, k, saved, matrix, matrices
    ref, fast = map(median, samples)
    report('CopperLaw.update only', nodes=net.C.size, samples=len(samples[0]),
           reference_median_s=ref, scaled_median_s=fast, speedup=ref/fast)
    ref, fast = map(median, stages)
    report('Transient matrix only', nodes=net.C.size, samples=len(stages[0]),
           reference_cpu_median_s=ref, csr_cpu_median_s=fast, speedup=ref/fast)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bench', action='store_true')
    args = parser.parse_args()
    check_fallbacks(compare_links())
    check_pulse()
    cold = amg_pulse(False)
    previous = amg_pulse(True, allow_history=False)
    predicted = amg_pulse(True)
    compare_pulses(*cold, *previous)
    compare_pulses(*cold, *predicted)
    a, b = (r[0]['nonlinear_log']['transient'] for r in (previous, predicted))
    assert a['matrix_builds'] == b['matrix_builds'] and a['cg_iterations'] > b['cg_iterations']
    compare_pulses(*cold, *amg_pulse(True, inject=True))
    if args.bench:
        benchmark()
