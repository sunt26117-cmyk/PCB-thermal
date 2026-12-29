"""Exercise the opt-in quadtree GPU path. Default tests use host emulation.

--native requires a real Windows x64 CUDA 12.9/cuDSS installation and rejects
any main-step fallback. Add --board for the 637,882-node guarded BLDC case.
"""
import argparse
from contextlib import contextmanager, ExitStack
import ctypes as ct
import gc
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

import engine
import progress
from electrical import cudss_backend as gpu, transient_backend as policy
from nonlinear_step import PicardStepper, _copper_stage
from pcbthermal import memory


class HostSlot(gpu.Slot):
    """Exercise the production pattern check and value uploads with a host solver."""
    def __init__(self, stats):
        self.stats = stats
        super().__init__(NS(stats=stats, cu=self, ds=None, monitor=NS(guard=lambda *a: None),
                            check_device=lambda: None))
        self.setups = 0
        self.closed = False
        self.preconditioner = None

    def setup(self, upper):
        self.setups += 1
        assert self.setups == 1
        self.triangle = upper.copy()
        self.pb, self.px, self.values = object(), object(), object()

    def copy(self, ptr, arr):
        if ptr is self.values:
            self.triangle.data[:] = arr
        else:
            assert ptr is self.pb
            self.rhs = arr.copy()

    def phase(self, phase):
        if phase in (4, 8):
            assert (phase == 4) == (self.prev is None)
            self.operator = self.triangle + sp.triu(self.triangle, k=1).T
            return
        assert phase == 1008
        a = self.operator
        if a.nnz == len(self.rhs):
            self.answer = self.rhs / a.diagonal()
            return
        # A small CPU multigrid hierarchy for the steady operator, and a
        # separate one after the first transition to a mass-dominated step.
        diagonal = a.diagonal()
        if self.preconditioner is None or np.max(diagonal/self.scale) > 3:
            from pyamg import ruge_stuben_solver
            self.scale = diagonal
            self.preconditioner = ruge_stuben_solver(a, max_coarse=32).aspreconditioner()
        self.answer, code = cg(a, self.rhs, M=self.preconditioner,
                               rtol=1e-13, atol=1e-16, maxiter=1000)
        assert code == 0

    def cudaMemcpy(self, dest, source, nbytes, direction):
        assert direction == 2 and source is self.px and nbytes.value == self.answer.nbytes
        ct.memmove(dest, self.answer.ctypes.data, nbytes.value)
        return 0

    def solve(self, matrix, rhs, probe):
        assert not self.closed and not probe
        result = super().solve(matrix, rhs, self.stats['main'])
        assert (self.operator != matrix).nnz == 0, 'stale numerical values'
        return result

    def close(self):
        self.closed = True
        super().close()


@contextmanager
def emulate(factory=HostSlot):
    # Keep the real memory checks and never change the global platform.
    with patch.object(policy, 'sys', NS(platform='win32')), \
            patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_DISABLE_GPU='0'), \
            patch.object(policy, '_session', side_effect=factory) as create:
        yield create


def request(**changes):
    cfg = dict(action='coupled', thermal_mode='smart', transient_backend='gpu',
               quadtree_gpu=True, quadtree_gpu_extended=True)
    cfg.update(changes)
    return dict(electrical=cfg, runMode='pulse', ambient=25.,
                nonlinear=dict(copperK=dict(enabled=True, level=1)))


class NativeFallback(Exception):
    """The verifier stopped after GPU cleanup, before recomputing this equation."""


@contextmanager
def stop_on_gpu_fallback():
    # Only the verification process opts in. Let the production policy reject
    # the solve and release the session before interrupting its caller.
    original = policy.TransientBackend.try_gpu

    def checked(backend, matrix, rhs, border, probe, **kwargs):
        inspect = not probe and backend.extended
        if inspect:
            before = int(memory.process_rss_bytes())
        result = original(backend, matrix, rhs, border, probe, **kwargs)
        if inspect:
            after = int(memory.process_rss_bytes())
            stats = backend.stats
            # Snapshots bound net change only. The process high-water mark
            # includes all assembly stages, including work outside cuDSS.
            if 'fallback' in stats:
                stats['peak_process_rss_bytes'] = memory.peak_rss_bytes()
                raise NativeFallback(stats)
            if result is not None:
                field = 'initial' if stats['gpu_calls'] == 1 else 'subsequent'
                samples = stats.setdefault('host_rss_samples', {})
                previous = samples.get(field)
                if previous is None or after-before > previous['delta_bytes']:
                    samples[field] = dict(call=stats['gpu_calls'], before_bytes=before,
                                          after_bytes=after, delta_bytes=after-before)
        return result

    with patch.object(policy.TransientBackend, 'try_gpu', checked):
        yield


def check_stop_on_gpu_fallback():
    matrix, rhs = sp.eye(100000, format='csr'), np.ones(100000)
    with emulate() as create:
        backend = policy.TransientBackend(request(), True, quadtree=True)
        with stop_on_gpu_fallback():
            assert backend.try_gpu(matrix, rhs, 0, True) is None
            np.testing.assert_array_equal(backend.try_gpu(matrix, rhs, 0, False), rhs)
            slot = backend.session
            with patch.object(slot, 'guard', side_effect=gpu.NoRoom('insufficient VRAM headroom')):
                try:
                    backend.try_gpu(matrix, rhs, 0, False)
                except NativeFallback as exc:
                    assert 'insufficient VRAM headroom' in exc.args[0]['fallback']
                    assert exc.args[0]['host_rss_samples']['initial']['call'] == 1
                    assert 'subsequent' not in exc.args[0]['host_rss_samples']
                else:
                    raise AssertionError('GPU fallback failed to stop verification')
            assert slot.closed and backend.session is None
        assert backend.try_gpu(matrix, rhs, 0, False) is None and create.call_count == 1
    print('PASS optional stop after GPU fallback, preserving independent probes and cleanup')


def check_routes():
    def admitted(*, variable=False, local=False, observer=None, iterative=True, **changes):
        data = request(**changes)
        if local:
            data['nonlinear']['copperK']['level'] = 2
        net = NS(mesh=True, iterative=iterative, K=NS(shape=(637882,)*2),
                 boundary=NS(variable=variable, law=NS(local=local)))
        with patch.object(engine, '_solve_prepared') as solve:
            engine.solve_prepared(data, dict(net=net, joule=object()), observer)
            return solve.call_args.args[3] is not None

    with emulate() as create:
        assert admitted()
        assert not admitted(variable=True)
        assert not admitted(local=True)
        assert not admitted(observer=object())
        assert not admitted(iterative=False)
        assert not admitted(quadtree_gpu_extended=False)
        assert not admitted(quadtree_gpu_extended=1)
        assert not admitted(action='ampacity')
        assert not admitted(thermal_mode='region')
        assert not admitted(transient_backend='auto')
        create.assert_not_called()


def check_admission():
    with emulate() as create:
        for settings in (dict(quadtree_gpu_extended=False), dict(quadtree_gpu_extended='true'),
                         dict(quadtree_gpu=False), dict(thermal_mode='region'), dict(action='ampacity'),
                         dict(transient_backend='auto')):
            backend = policy.TransientBackend(request(**settings), True, quadtree=True)
            assert backend.max_nodes == 500000 and not backend.enabled
            assert backend.try_gpu(NS(shape=(500001,)*2, nnz=500001), None, 0, False) is None
        for n, nnz, border in ((99999, 99999, 0), (700001, 700001, 0), (637882, 6000001, 0),
                               (637882, 0, 0), (637882, 4451486, 1)):
            backend = policy.TransientBackend(request(), True, quadtree=True)
            assert backend.max_nodes == 700000
            assert backend.try_gpu(NS(shape=(n, n), nnz=nnz), None, border, False) is None
            assert 'fallback' in backend.stats
        d = request()
        d['nonlinear']['copperK']['level'] = 2
        assert not policy.TransientBackend(d, True, quadtree=True).enabled
        a = sp.eye(100000, format='csr')
        b = np.ones(100000)
        backend = policy.TransientBackend(request(), True, quadtree=True)
        snapshot = dict(available_bytes=256000000, rss_bytes=120000000, budget_bytes=204800000)
        with patch.object(memory, 'check_desktop_budget', return_value=(False, snapshot)) as guard:
            assert backend.try_gpu(a, b, 0, False) is None
            assert backend.stats['fallback'] == 'quadtree_host_budget'
            assert guard.call_args.args[1] > 512*2**20 + 160*(a.nnz+len(b))
            rejected = dict(snapshot, required_bytes=guard.call_args.args[1], accepted_gpu_calls=0)
            assert backend.stats['host_rejection'] == rejected
            assert backend.try_gpu(a, b, 0, False) is None and guard.call_count == 1
            assert backend.stats['host_rejection'] == rejected
        create.assert_not_called()
    with emulate() as create:
        d = request()
        d['nonlinear']['copperK']['enabled'] = False
        a = sp.eye(700000, format='csr')
        b = np.ones(700000)
        backend = policy.TransientBackend(d, True, quadtree=True)
        np.testing.assert_array_equal(backend.try_gpu(a, b, 0, False), b)
        assert not backend.stats['variable_copper']
        # A loss of headroom between two accepted-size solves closes the slot.
        slot = backend.session
        with patch.object(slot, 'guard', side_effect=gpu.NoRoom('insufficient VRAM headroom')):
            assert backend.try_gpu(a, b, 0, False) is None
        assert slot.closed and 'NoRoom' in backend.stats['fallback']
        assert backend.try_gpu(a, b, 0, False) is None and create.call_count == 1
        del a, b, slot
    with emulate() as create:
        n = 637882
        backend = policy.TransientBackend(request(), True, quadtree=True)
        a = sp.eye(n, format='csr')
        b = np.ones(n)
        np.testing.assert_array_equal(backend.try_gpu(a, b, 0, False), b)
        slot = backend.session
        assert backend.try_gpu(a, b, 0, True) is None and backend.session is slot
        # Same caller-owned object, different numerical values. Then change
        # only the right-hand side and require exact numeric factor reuse.
        a.data[::2] *= 2.
        for rhs in (b, -b):
            np.testing.assert_array_equal(backend.try_gpu(a, rhs, 0, False), rhs/a.diagonal())
        main = backend.stats['main']
        assert (main['factors'], main['refactors'], main['reuse']) == (2, 1, 1)
        changed = a + sp.csr_matrix(([-.1, -.1], ([0, 1], [1, 0])), shape=a.shape)
        assert backend.try_gpu(changed, b, 0, False) is None
        assert 'pattern changed' in backend.stats['fallback'] and slot.closed
        assert backend.try_gpu(a, b, 0, False) is None and create.call_count == 1
    print('PASS admission, 637882-row numerical updates, probe isolation and pattern fallback', flush=True)


def check_wrong_result():
    n = 100000
    a = sp.eye(n, format='csr')
    b = np.ones(n)
    net = NS(mesh=True, iterative=True, K=a, boundary=NS(variable=False, law=NS(local=False)))
    d = request(fast_pulse_cpu=True)
    ctx = dict(net=net, joule=object())
    rejected = NS(solve=lambda *args: np.zeros(n), close=lambda: None)

    def run(data, context, observer, backend, auto_time, native_stats):
        assert backend.extended and native_stats is backend.cpu_fallback is None
        with PicardStepper(net, None, data, None, {}, joule=ctx['joule'], tree_backend=backend) as stepper:
            for _ in range(2):
                value = stepper._solve(a, b, 0, (.01, .5), None, None)
                np.testing.assert_allclose(value, b, rtol=0., atol=1e-10)
        assert 'residual rejected' in backend.stats['fallback']
        assert backend.stats['cpu_calls'] == 2 and not backend.stats['gpu_calls']

    with emulate(lambda _: rejected) as create, patch.object(engine, '_solve_prepared', run):
        engine.solve_prepared(d, ctx)
        create.assert_called_once()
    print('PASS invalid GPU vector discarded and both solves completed on CPU', flush=True)


def check_live_fallback():
    """A historical mix of CPU/GPU calls must not mask a permanent fallback."""
    n = 100000
    a, b = sp.eye(n, format='csr'), np.ones(n)
    net = NS(mesh=True, iterative=True, K=a, boundary=NS(variable=False, law=NS(local=False)))
    data = request()
    for lost in (False, True):
        events = []
        with emulate(), progress.progress_scope(events.append):
            backend = policy.TransientBackend(data, True, quadtree=True)
            try:
                with PicardStepper(net, None, data, None, {}, joule=object(), tree_backend=backend) as stepper:
                    args = (a, b, 0, (.01, .5), None, None)
                    stepper._solve(*args)
                    assert events[-1]['actual_backend'] == 'gpu'
                    events.clear()
                    if lost:
                        with patch.object(backend.session, 'guard', side_effect=RuntimeError('device lost')):
                            for _ in range(2):
                                stepper._solve(*args)
                        assert not backend.enabled and backend.session is None
                        assert (backend.stats['gpu_calls'], backend.stats['cpu_calls']) == (1, 2)
                        assert events and all(e['actual_backend'] == 'cpu' for e in events)
                        assert all(e['adaptive_solver'] != 'gpu' for e in events)
                        assert 'device lost' in events[-1]['fallback_reason']
                    else:
                        stepper._probing = True
                        stepper._solve(*args)
                        assert backend.enabled and events[-1]['actual_backend'] == 'mixed'
                    assert backend.stats['actual'] == 'mixed'
            finally:
                backend.close()
    print('PASS live CPU after GPU loss, mixed history and isolated probe status', flush=True)


@contextmanager
def check_temperature_updates():
    """Independently form C/dt + w*K(T) at each live Picard stage."""
    assemble, solve = PicardStepper._assemble, PicardStepper._solve
    pending = previous = last_key = None
    changes = probes = 0

    def assembled(stepper, *args):
        nonlocal pending
        values = assemble(stepper, *args)
        assert pending is None
        pending = values[:2]
        return values

    def checked(stepper, matrix, rhs, border, key, signature, initial):
        nonlocal pending, previous, last_key, changes, probes
        k, c = pending
        pending = None
        dt, weight = key
        assert stepper._stage is None and not stepper._cache_adaptive_matrix
        assert (matrix != sp.diags(c/dt) + weight*k).nnz == 0
        if stepper._probing:
            probes += 1
        else:
            if key == last_key and (previous != matrix).nnz:
                changes += 1
            previous, last_key = matrix, key
        return solve(stepper, matrix, rhs, border, key, signature, initial)

    with patch.object(PicardStepper, '_assemble', assembled), patch.object(PicardStepper, '_solve', checked):
        yield
    assert changes > 0 and probes > 0 and pending is None
    print('PASS same-step K(T) changes', changes, 'and independent CPU probe solves', probes, flush=True)


def replay_snapshot(folder):
    """Compare two time steps on an optional, already assembled BLDC snapshot."""
    k = sp.load_npz(folder / 'K.npz')
    with np.load(folder / 'arrays.npz', allow_pickle=False) as data:
        c, b = data['C'].ravel(), data['b']
    assert k.shape == (637882, 637882) and k.nnz == 4451486 and len(c) == len(b) == k.shape[0]
    d = request()
    d['nonlinear']['copperK']['enabled'] = False
    with emulate():
        backend = policy.TransientBackend(d, True, quadtree=True)
        try:
            for dt in (.0005, .001):
                matrix = _copper_stage(k, c, dt, .5)
                tested = backend.try_gpu(matrix, b, 0, False)
                assert tested is not None, backend.stats
                reference, code = cg(matrix, b, atol=1e-16, rtol=1e-13,
                                     M=sp.diags(1./matrix.diagonal()), maxiter=2000)
                assert code == 0
                np.testing.assert_allclose(reference, tested, rtol=0., atol=1e-7)
                print('CPU matrix replay', dt, 's, max increment delta K', float(abs(reference-tested).max()))
            assert backend.stats['main']['refactors'] == 1
            print('CPU matrix replay', backend.stats['main'])
        finally:
            backend.close()


def fixture(board, use_gpu):
    if board:
        from benchmark_bldc_pulse import fingerprint, reconstructed
        from verify_stage4_v24 import BOARD
        from verify_v24_accuracy import BOARD_SHA
        assert fingerprint(BOARD) == BOARD_SHA, 'Unexpected BLDC fixture checksum'
        d = reconstructed()
        d['electrical']['adaptive_mesh']['load_focus'] = True
    else:
        from verify_adaptive_memory import payload
        d = payload(NS(board=False, cg=True, cell=1.6))
        d['nonlinear'] = dict(enabled=True, copperK=dict(enabled=True, level=1, kRef=398., aK=-.13, tRef=25.))
        d['electrical'].update(rise_limit_K=.02, event_locator='high')
    d['fields'] = True
    d['electrical'].update(thermal_mode='smart', transient_backend='gpu' if use_gpu else 'cpu',
                           quadtree_gpu=use_gpu, quadtree_gpu_extended=use_gpu,
                           fast_pulse_cpu=False, variable_copper_amg=False)
    return d


def pulse(board, use_gpu, measurements=None, experiments=None):
    data = fixture(board, use_gpu)
    if use_gpu and experiments:
        data['electrical'].update(experiments)
    if measurements is None:
        result = engine.run(data)
    else:
        from benchmark_bldc_pulse import Profile
        profile = Profile()
        with ExitStack() as stack:
            profile.install(stack)
            result = profile.run(data)
        measurements.update(wall_s=profile.elapsed, cpu_s=sum(profile.cpu.values()),
                            exclusive_wall_s=dict(profile.wall), meshes=profile.meshes,
                            process_peak_rss_bytes=memory.peak_rss_bytes())
    el = result['electrical']
    assert el['resolved'] and el['thermal_mesh'] == 'quadtree'
    assert el['adaptive_mesh']['candidate_nodes'] == (637882 if board else 109662)
    if board:
        assert el['adaptive_mesh']['load_focus']['active'] is True
    assert result['transient_balance_W'] < 1e-8 and abs(el['projected_W']-el['copper_W']) < 1e-9
    trial = el['performance']['trials'][0]
    assert trial['matrix_builds'] == trial['transient_iterations'] and not trial['matrix_reuses']
    if use_gpu:
        stats = trial['acceleration']
        if 'fallback' in stats or 'cleanup_error' in stats:
            print(json.dumps(dict(status='fallback' if 'fallback' in stats else 'failed',
                                  acceleration=stats), allow_nan=False), flush=True)
        assert 'fallback' not in stats and 'cleanup_error' not in stats, stats
        assert stats['experimental_extended'] and stats['variable_copper']
        assert stats['gpu_calls'] == trial['steady_iterations'] + trial['transient_iterations']
        assert stats['main']['refactors'] > 0 and stats['main']['max_l1_W'] < 1e-10
        assert stats['main']['max_balance_W'] < 1e-10 and stats['main']['max_scaled_residual'] < 1e-10
        assert not stats['probe']['factors'] and not stats['probe']['reuse']
        if not board:
            assert trial['event_probes'] > 0 and stats['actual'] == 'mixed'
        if experiments:
            if experiments.get('quadtree_amgx'):
                assert stats['gpu_solver'] == 'amgx' and stats['amgx_mode'] == 'dDDI'
                assert stats['amgx_reuse'] == experiments['amgx_reuse']
                assert stats['main']['iterations'] > 0
            if experiments.get('cache_gpu_symmetry'):
                assert stats['main'].get('symmetry_hits', 0) > 0
            if experiments.get('cudss_refine_reuse'):
                assert bool(stats['main'].get('refinement_accepted')) == board
            if experiments.get('reuse_thermal_pattern'):
                # The 109,662-row event case has a separate powered device.
                p = result['nonlinear_log']['transient']['pattern_reuse']
                assert p['active'] == board and (board or p['fallback'] == 'unsupported_pulse')
    return result, np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4').copy()


def diagnose_gpu(board):
    """Inspect a real device independently. Never label this run a paired pass."""
    from verify_gpu_devices import verify_vram_stats
    measurements = {}
    result, field = pulse(board, True, measurements)
    assert field.size and np.isfinite(field).all()
    electrical = result['electrical']
    stats = result['nonlinear_log']['transient']['acceleration']
    verify_vram_stats(stats)
    print(json.dumps(dict(status='diagnostic_only', paired=False, path='native',
                          nodes=electrical['adaptive_mesh']['candidate_nodes'],
                          measurements=measurements, acceleration=stats,
                          balance_W=result['transient_balance_W'],
                          electrical={key: electrical[key] for key in (
                              'peak_C', 'max_drop_mV', 'copper_W', 'projected_W',
                              'exceeded', 'first_exceeded', 'substeps_accepted')}), allow_nan=False))


def compare(native=False, board=False, experiments=None):
    cpu, device = {}, {}
    base, ref = pulse(board, False, cpu if native else None)
    gc.collect()
    if native:
        from verify_gpu_devices import verify_vram_stats
        current, fields = pulse(board, True, device, experiments)
        verify_vram_stats(current['nonlinear_log']['transient']['acceleration'])
        assert cpu['meshes'] and cpu['meshes'] == device['meshes']
    else:
        events = []
        with emulate() as create, check_temperature_updates(), progress.progress_scope(events.append):
            current, fields = pulse(board, True)
            create.assert_called_once()
        first_gpu = next(i for i, e in enumerate(events) if e['actual_backend'] == 'gpu')
        assert all(e['adaptive_solver'] != 'gpu' for e in events[:first_gpu])
    old, new = base['electrical'], current['electrical']
    assert old['adaptive_mesh']['overlay'] == new['adaptive_mesh']['overlay']
    assert old['exceeded'] == new['exceeded'] and old['substeps_accepted'] == new['substeps_accepted']
    assert bool(old['first_exceeded']) == bool(new['first_exceeded'])
    if old['first_exceeded']:
        for key in ('constraint', 'layer', 'x_mm', 'y_mm', 'method'):
            assert old['first_exceeded'][key] == new['first_exceeded'][key]
        assert abs(old['first_exceeded']['time_s']-new['first_exceeded']['time_s']) < 1e-7
    for key in ('peak_C', 'max_drop_mV', 'copper_W', 'history'):
        np.testing.assert_allclose(old[key], new[key], rtol=0, atol=1e-7)
    np.testing.assert_allclose(base['t'], current['t'], rtol=0, atol=1e-10)
    np.testing.assert_allclose(base['z'], current['z'], rtol=0, atol=1e-6)
    assert ref.size and np.all(np.isfinite(ref)) and np.all(np.isfinite(fields))
    np.testing.assert_allclose(ref, fields, rtol=0, atol=1e-5)
    for row, values in ((cpu, old), (device, new)):
        row.update({key: values[key] for key in ('peak_C', 'max_drop_mV', 'copper_W', 'projected_W',
                                                 'exceeded', 'first_exceeded', 'substeps_accepted')})
    print(json.dumps(dict(path='native' if native else 'CPU emulation', nodes=new['adaptive_mesh']['candidate_nodes'],
                          cpu=cpu, candidate=device, status='passed',
                          drop_delta_mV=abs(new['max_drop_mV']-old['max_drop_mV']),
                          copper_delta_W=abs(new['copper_W']-old['copper_W']),
                          peak_delta_K=abs(new['peak_C']-old['peak_C']),
                          field_delta_K=float(np.max(abs(fields-ref))),
                          balance_W=current['transient_balance_W'],
                          acceleration=current['nonlinear_log']['transient']['acceleration']), allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--board', action='store_true')
    route = parser.add_mutually_exclusive_group()
    route.add_argument('--amgx', choices=('rebuild', 'resetup'))
    route.add_argument('--refine', action='store_true')
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--pattern', action='store_true')
    parser.add_argument('--gpu-only', action='store_true',
                        help='Native diagnostic only. Skip CPU reference and stop on GPU fallback')
    parser.add_argument('--stop-on-gpu-fallback', action='store_true',
                        help='Stop native validation before a rejected main solve is repeated on CPU')
    parser.add_argument('--snapshot', type=Path, help='CPU replay only: directory with BLDC K.npz and arrays.npz')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Verification requires Python assertions')
    if args.gpu_only and not args.native:
        parser.error('--gpu-only requires --native')
    if args.stop_on_gpu_fallback and not args.native:
        parser.error('--stop-on-gpu-fallback requires --native')
    experiments = {}
    if args.amgx:
        experiments.update(quadtree_amgx=True, amgx_reuse=args.amgx)
    if args.refine:
        experiments.update(cudss_refine_reuse=True)
    if args.mirror:
        experiments.update(cache_gpu_symmetry=True)
    if args.pattern:
        experiments.update(reuse_thermal_pattern=True)
    if experiments and (not args.native or args.gpu_only):
        parser.error('Backend experiments require a paired --native comparison')
    if args.native:
        if args.snapshot:
            parser.error('--snapshot is a separate CPU emulation test')
        if (sys.platform != 'win32' or ct.sizeof(ct.c_void_p) != 8
                or os.getenv('PCB_THERMAL_NATIVE_64BIT') != '1' or os.getenv('PCB_THERMAL_DISABLE_GPU') == '1'):
            parser.error('requires enabled Windows x64 native GPU backend')
        if args.amgx:
            from electrical import amgx_backend
            amgx_backend.libraries()
        else:
            gpu.libraries()
    else:
        if args.board:
            parser.error('--board requires --native')
        if args.snapshot:
            replay_snapshot(args.snapshot)
            sys.exit(0)
        check_routes()
        check_admission()
        check_wrong_result()
        check_live_fallback()
        check_stop_on_gpu_fallback()
    try:
        with ExitStack() as stack:
            if args.stop_on_gpu_fallback or args.gpu_only:
                stack.enter_context(stop_on_gpu_fallback())
            if args.gpu_only:
                diagnose_gpu(args.board)
            else:
                compare(args.native, args.board, experiments)
    except NativeFallback as exc:
        print(json.dumps(dict(status='fallback', stopped_before_cpu_retry=True,
                              acceleration=exc.args[0]), allow_nan=False), flush=True)
        sys.exit(2)
