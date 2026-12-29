"""One fresh-process CPU pulse measurement, with exclusive stage timings.

Run with desktop Python. Use --smoke for the tiny case, or --request to replay
an archived input.json from the beginning. Keep the generated .fields.npz
beside its JSON when using --baseline for numerical acceptance.
Use --baseline old.json --compare-only new.json --report comparison.json
to check two finished measurements without repeating the thermal solves.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes
from hashlib import sha256
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np
import psutil
import scipy

import engine
import intake
import progress
from adaptive import boundaries, coupled, materials, native_amg, quadtree, recovery
from adaptive_time import ThermalClock
from electrical import coupling
from electrical.dc import Circuit
from electrical.events import ExceedanceTracker
from nonlinear_step import PicardStepper
from pcbthermal import fvm, memory, native_raster
from stage_archive import fingerprint


def reconstructed():
    """Handoff VIN case, with explicit choices for missing UI settings."""
    from verify_stage4_v24 import BOARD, ports
    from verify_submodel import _base_payload
    # Do not call fixture() here. It would warm the Gerber import cache.
    d = _base_payload(width=100, height=100, cu=[35]*4, cell=2., heat=5., steps=12)
    d.update(intake.archive(BOARD.read_bytes()), rasterMM=.15, fields=True,
             nonlinear=dict(enabled=True, copperK=dict(enabled=True, level=1,
                                                       kRef=398., aK=-.13, tRef=25.)))
    d['electrical'] = dict(enabled=True, action='coupled', thermal_mode='smart',
                           current_A=8., pixel_mm=.15, cell_mm=2., ports=ports('VIN'),
                           alpha_per_K=.00393, transient_backend='cpu', fast_pulse_cpu=True,
                           variable_copper_amg=True, maps=True,
                           adaptive_mesh=dict(solver='cg', max_level=1, max_extra_level=2))
    return d


def smoke():
    from verify_adaptive import coupled_payload
    d, e = coupled_payload(True, 'pulse')
    d['fields'] = True
    e.update(thermal_mode='smart', transient_backend='cpu', fast_pulse_cpu=True,
             event_locator='high', rise_limit_K=.5)
    e['adaptive_mesh']['solver'] = 'cg'
    return d


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                             separators=(',', ':')).encode()).hexdigest()


def mesh_fingerprint(net):
    mesh = net.mesh
    arrays = {}
    for name in ('pitch', 'origin', 'size', 'faces', 'cover', 'edge_length', 'face_aperture'):
        if (value := getattr(mesh, name)) is not None:
            value = np.ascontiguousarray(value)
            arrays[name] = (value.shape, value.dtype.str, sha256(value).hexdigest())
    return digest(dict(shape=mesh.shape, grid=[net.ny, net.nx], layers=net.C.shape,
                       arrays=arrays))


def cpu_model():
    if sys.platform == 'linux':
        try:
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                key, _, value = line.partition(':')
                if key.strip() == 'model name' and value.strip():
                    return value.strip()
        except OSError:
            pass
    elif sys.platform == 'win32':
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def thread_configuration():
    try:
        affinity = sorted(psutil.Process().cpu_affinity())
    except (AttributeError, NotImplementedError, psutil.Error):
        affinity = None
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        pools = None
    else:
        pools = sorted({(p['internal_api'], p['prefix'], p['version'] or '', p['num_threads'])
                        for p in threadpool_info()})
    return dict(affinity=affinity, logical_cpus=os.cpu_count(),
                pools=[list(pool) for pool in pools] if pools is not None else None,
                environment={key: os.environ[key] for key in (
                    'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'MKL_DYNAMIC', 'BLIS_NUM_THREADS',
                    'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OMP_DYNAMIC', 'OMP_PROC_BIND', 'OMP_PLACES',
                ) if key in os.environ})


def read_request(path):
    raw = path.read_bytes()
    manifest = path.with_name('manifest.json')
    if path.name == 'input.json' and manifest.is_file():
        if sha256(raw).hexdigest() != json.loads(manifest.read_bytes())['input_sha256']:
            raise ValueError('Archive input checksum mismatch')
    d = json.loads(raw)
    cfg = d['electrical']
    if not (d.get('runMode') == 'pulse' and cfg.get('enabled')
            and cfg.get('action', 'coupled') == 'coupled' and cfg.get('thermal_mode') == 'smart'
            and cfg.get('transient_backend', 'cpu') == 'cpu' and not cfg.get('quadtree_gpu')):
        raise ValueError('Expected a smart coupled CPU pulse')
    return d


def bind_native(stack, directory, threads):
    """Opt-in equivalent of the frozen app's two DLL entry points, for Windows CI only."""
    if not directory:
        return {}
    if sys.platform != 'win32' or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError('Native benchmark needs Windows x64')
    files = {name: (directory/name).resolve(strict=True)
             for name in ('amg_cpu.dll', 'raster_cpu.dll')}
    lib = native_amg._bind(ctypes.CDLL(str(files['amg_cpu.dll']), winmode=0x1100))
    raster = ctypes.CDLL(str(files['raster_cpu.dll']), winmode=0x1100)
    stack.enter_context(patch.object(native_amg, '_load_library', lambda: lib))
    stack.enter_context(patch.object(native_raster, 'desktop_kernels',
                                     lambda: native_raster.RasterKernels(raster, threads)))
    # Keep all production admission, residual and fallback checks. Change
    # the requested team size only at the native solver boundary.
    solve = engine._solve_prepared

    def configured(d, context, observer, tree_backend, auto_time, native_stats=None):
        if native_stats is not None:
            native_stats['threads'] = threads
        return solve(d, context, observer, tree_backend, auto_time, native_stats)

    stack.enter_context(patch.object(engine, '_solve_prepared', configured))
    return dict(requested_threads=threads, sha256={k: fingerprint(p) for k, p in files.items()})


class Profile:
    """Scope timers to one synchronous run. Nested scopes never double-count."""
    def __init__(self):
        self.wall, self.cpu, self.calls = Counter(), Counter(), Counter()
        self.phase, self.job, self.scope = 'prepare', 'other', ''
        self.meshes = []
        self.runs = []
        self.fields = {}
        self.field_layouts = []
        self.accepted = []
        self.rejected = 0
        self.rejected_s = 0.

    def tick(self):
        wall, cpu = perf_counter(), process_time()
        key = (self.scope or self.phase) + '.' + self.job
        self.wall[key] += wall - self.last_wall
        self.cpu[key] += cpu - self.last_cpu
        self.last_wall, self.last_cpu = wall, cpu

    def install(self, stack):
        enter = progress.enter_phase

        def phase(*ids, **kw):
            self.tick()
            self.phase = {'pre_steady': 'steady', 'steady_picard': 'steady',
                          'transient': 'main', 'pack': 'pack', 'report': 'report',
                          'thermal_mesh': 'prepare', 'mesh': 'prepare'}.get(ids[0], self.phase)
            return enter(*ids, **kw)

        stack.enter_context(patch.object(progress, 'enter_phase', phase))
        run = coupling._run_electrical_impl

        def pass_through(*args, **kw):
            # A load-focus recheck starts again at board import.
            self.tick()
            self.phase = 'prepare'
            self.accepted = []
            result = run(*args, **kw)
            self.runs.append(result['electrical']['performance'].copy())
            key = str(len(self.runs) - 1)
            self.fields['time_' + key] = np.asarray(result['t'], dtype=float)
            self.fields['accepted_' + key] = np.asarray(self.accepted, dtype=float)
            self.fields['probes_' + key] = np.asarray(result['z'], dtype=float)
            self.fields['aux_' + key] = np.asarray(result['aux'], dtype=float)
            layout = result.get('fields_meta')
            self.field_layouts.append(dict(layout=layout, labels=result.get('moment_labels'),
                                           times_s=result.get('moment_times_s'),
                                           aux_names=result.get('aux_names')))
            if layout and engine.LAST_FIELD_BYTES:
                shape = tuple(layout[k] for k in ('moments', 'cases', 'layers', 'ny', 'nx'))
                self.fields['display_' + key] = np.frombuffer(
                    engine.LAST_FIELD_BYTES, dtype=layout['dtype']).reshape(shape)
            return result

        stack.enter_context(patch.object(coupling, '_run_electrical_impl', pass_through))

        def watch(owner, name, job, scope=None):
            fn = getattr(owner, name)

            def timed(*args, **kw):
                self.tick()
                old = self.job, self.scope
                self.job, self.scope = job, scope or self.scope
                self.calls[(self.scope or self.phase) + '.' + job] += 1
                try:
                    return fn(*args, **kw)
                finally:
                    self.tick()
                    self.job, self.scope = old

            stack.enter_context(patch.object(owner, name, timed))

        watch(quadtree, '_build_at_level', 'leaves')
        watch(quadtree, '_balance', 'balance')
        watch(coupled, 'build', 'tree_checks')
        watch(coupled, 'exact_regular_dof', 'reference_dof')
        watch(coupled.CoupledNetwork, '__init__', 'thermal_assembly')
        watch(Circuit, 'map_to_heat', 'map')
        watch(Circuit, 'load', 'dc_load')
        watch(Circuit, 'probe_drop', 'dc_drop')
        watch(Circuit, 'report', 'electrical_report')
        on_accept = ExceedanceTracker.on_accept

        def accepted(tracker, stepper, before, after, t0, dt, scale, weight, *args, **kw):
            self.accepted.append((t0, dt, scale, weight))
            return on_accept(tracker, stepper, before, after, t0, dt, scale, weight, *args, **kw)

        stack.enter_context(patch.object(ExceedanceTracker, 'on_accept', accepted))
        watch(ExceedanceTracker, 'on_accept', 'events', 'event')
        watch(PicardStepper, 'probe_step', 'step', 'probe')
        watch(PicardStepper, '_assemble', 'assemble')
        watch(PicardStepper, '_pattern_system', 'pattern')
        watch(boundaries.Boundary, 'system', 'boundary')
        watch(materials.CopperLaw, 'update', 'copper_k')
        watch(boundaries.FrozenFactor, 'solve', 'linear')
        watch(boundaries.FrozenFactor, '_setup_amg', 'amg_setup')
        watch(native_amg.FixedAMG, '__init__', 'native_setup')
        watch(fvm, 'lu_factor', 'factor')
        watch(recovery, 'display_field', 'resample')
        original = engine.solve_prepared

        def solve(data, context, *args, **kw):
            net = context['net']
            mesh = getattr(net, 'mesh', None)
            if mesh is not None:
                self.meshes.append(dict(leaves=len(mesh.size), faces=len(mesh.faces),
                                        nodes=net.K.shape[0], nnz=net.K.nnz,
                                        topology_sha256=mesh_fingerprint(net),
                                        solver='cg' if net.iterative else 'direct',
                                        extra_level=mesh.extra_level,
                                        copper_scale=getattr(net.boundary.law, 'raster_k0', None) is not None))
            return original(data, context, *args, **kw)

        stack.enter_context(patch.object(engine, 'solve_prepared', solve))
        summary = coupling.JouleLoad.summary

        def summarize(load, result):
            if load.powered_state is not None:
                self.fields['powered_' + str(len(self.runs))] = load.powered_state
            return summary(load, result)

        stack.enter_context(patch.object(coupling.JouleLoad, 'summary', summarize))
        attempt = ThermalClock._attempt

        def trial(*args, **kw):
            start = perf_counter()
            result = attempt(*args, **kw)
            if result[0] is None:
                self.rejected += 1
                self.rejected_s += perf_counter() - start
            return result

        stack.enter_context(patch.object(ThermalClock, '_attempt', trial))

    def run(self, data):
        self.last_wall, self.last_cpu = perf_counter(), process_time()
        t0 = self.last_wall
        result = engine.run(data)
        self.tick()
        self.elapsed = self.last_wall - t0
        if abs(sum(self.wall.values()) - self.elapsed) > 1e-7:
            raise RuntimeError('Phase timer accounting mismatch')
        return result


def measure(data, native_dir=None, threads=8, *, fields_path, diagnostics=False):
    profile = Profile()
    with ExitStack() as stack:
        native = bind_native(stack, native_dir, threads)
        profile.install(stack)
        np.random.seed(0)  # Reproducible PyAMG hierarchy in a fresh worker.
        r = profile.run(data)
    wall, cpu = profile.elapsed, sum(profile.cpu.values())
    rss = memory.peak_rss_bytes()
    committed = getattr(psutil.Process().memory_info(), 'peak_pagefile', None)
    e = r['electrical']
    grid = e.get('adaptive_mesh') or {}
    t = r['nonlinear_log']['transient']
    metrics = {k: e.get(k) for k in ('resolved', 'peak_C', 'first_exceeded', 'max_drop_mV',
                                      'copper_W', 'kcl_error_A', 'projected_W', 'power_error_W',
                                      'thermal_mesh', 'sample_s', 'substeps_accepted')}
    metrics.update({k: e.get(k) for k in ('exceeded', 'board_peak_C', 'margin_K')})
    metrics.update(balance_W=r['transient_balance_W'], max_step_balance_W=t['max_balance_W'])
    with fields_path.open('xb') as out:
        np.savez(out, **profile.fields)
    auto = t.get('auto_time_step', {})
    detail = dict(transient=t, history=e.get('history')) if diagnostics else {}
    return dict(**detail, wall_s=wall, cpu_s=cpu, mean_active_cores=cpu/wall,
                peak_rss_bytes=rss, peak_commit_bytes=committed,
                exclusive_wall_s=dict(profile.wall), exclusive_cpu_s=dict(profile.cpu),
                calls=dict(profile.calls), rejected_attempts=profile.rejected,
                rejected_inclusive_s=profile.rejected_s, auto_time_step=auto,
                meshes=profile.meshes, metrics=metrics, runs=profile.runs,
                refinement={key: grid.get(key) for key in
                            ('load_focus', 'hotspot_seeds', 'refined_coverage', 'dof_ratio',
                             'base_fine_cell_mm', 'minimum_pitch_mm', 'reason')},
                backend=actual_backend(profile.runs), native=native,
                steady_preconditioner=r.get('cg_preconditioner'),
                field_layouts=profile.field_layouts,
                field_data=dict(file=fields_path.name, sha256=fingerprint(fields_path)),
                warm_starts=t.get('warm_starts', 0),
                warm_predictions=t.get('warm_predictions', 0),
                warm_corrections=t.get('warm_corrections', 0),
                warm_skips=t.get('warm_skips', 0), warm_retries=t.get('warm_retries', 0),
                fields_requested=data.get('fields') is not False,
                fields_bytes=len(engine.LAST_FIELD_BYTES or b''),
                fields_sha256=sha256(engine.LAST_FIELD_BYTES).hexdigest() if engine.LAST_FIELD_BYTES else None,
                cg_iterations=t.get('cg_iterations'), cg_residual_W=t.get('cg_max_residual_W'),
                stage_archive=r.get('stage_archive'))


def check_record(archive):
    if not archive or archive.get('warnings') or not archive.get('path'):
        return False
    root = Path(archive['path'])
    info = json.loads((root/'manifest.json').read_bytes())
    return (info['complete'] and not info['warnings'] and 'results' in info['stages']
            and info['input_sha256'] == fingerprint(root/'input.json')
            and all(Path(name).name == name and fingerprint(root/name) == expected
                    for stage in info['stages'].values() for name, expected in stage['files'].items()))


def check_backend(report):
    # The aggregate native counter includes steady work. Require transient
    # calls in every pass, including a possible load-focus recheck.
    threads = report['native']['requested_threads']
    for run in report['runs']:
        raster = run['raster_cpu']
        if (any(key.endswith('fallback') for key in raster)
                or any(raster.get(stage, {}).get('threads') != [threads]
                       for stage in ('islands', 'widths')) or not run['trials']):
            return False
        for trial in run['trials']:
            stats = trial.get('native_amg') or {}
            if (stats.get('calls', 0) <= stats.get('steady_calls', 0) or stats.get('fallback')
                    or stats.get('memory_pauses') or stats.get('diagonal_calls')
                    or stats.get('threads') != threads):
                return False
    return bool(report['runs'])


def actual_backend(runs, *, comparison_platform=''):
    """Compare which paths ran while allowing changes in iteration counts."""
    paths = []
    for run in runs:
        trials = []
        for trial in run['trials']:
            accel = trial.get('acceleration') or {}
            native = trial.get('native_amg') or {}
            steady = native.get('steady_calls', 0)
            fallback = native.get('fallback')
            # The DLL loader now accepts non-frozen Windows processes. On Linux
            # both exact diagnostics describe the same unavailable CPU backend.
            # Keep the original text in measurements, normalise only for pairing.
            if (comparison_platform.startswith('Linux-') and not steady
                    and native.get('calls') == 0 and fallback == 'native Windows x64 EXE required'):
                fallback = 'native Windows x64 required'
            trials.append(dict(requested=accel.get('requested'), actual=accel.get('actual'),
                               gpu=bool(accel.get('gpu_calls')), cpu=bool(accel.get('cpu_calls')),
                               native_steady=bool(steady), native_transient=native.get('calls', 0) > steady,
                               native_diagonal=bool(native.get('diagonal_calls')),
                               native_fallback=fallback,
                               native_paused=bool(native.get('memory_pauses'))))
        raster = {key: value.get('threads') if isinstance(value, dict) else value
                  for key, value in run['raster_cpu'].items()}
        paths.append(dict(thermal_mesh=run['thermal_mesh'], raster=raster, trials=trials))
    return paths


# Numerical equivalence for one fixed request and mesh. These are absolute
# tolerances in the reported units, including large/small Joule powers.
METRIC_LIMITS = dict(peak_C=1e-4, board_peak_C=1e-4, margin_K=1e-4,
                     max_drop_mV=1e-4, copper_W=1e-6, projected_W=1e-6,
                     kcl_error_A=1e-6, power_error_W=1e-6, balance_W=1e-6,
                     max_step_balance_W=1e-6, sample_s=1e-9)
CONSERVATION_LIMITS = ('kcl_error_A', 'power_error_W', 'balance_W', 'max_step_balance_W')
FIELD_LIMIT_K = 1e-4


def compare_fields(before, after, before_path, after_path, issues):
    def open_fields(report, report_path):
        name = report['field_data']['file']
        if Path(name).name != name:
            raise ValueError('Field data must be beside its JSON report')
        path = report_path.with_name(name)
        if not path.is_file() or fingerprint(path) != report['field_data']['sha256']:
            raise ValueError(f'Missing or invalid field data for {report_path.name}')
        return np.load(path, allow_pickle=False)

    differences = {}
    with open_fields(before, before_path) as old, open_fields(after, after_path) as new:
        required = {f'{name}_{i}' for i in range(len(after['runs']))
                    for name in ('powered', 'time', 'accepted', 'probes', 'aux')}
        if not required.issubset(old.files) or set(old.files) != set(new.files):
            issues.append('Different field or time series entries')
            return differences
        for key in sorted(new.files):
            a, b = old[key], new[key]
            if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
                issues.append(f'Different shape or non-finite values in {key}')
                continue
            if not a.size:
                if key.startswith(('powered_', 'time_', 'accepted_')):
                    issues.append(f'No samples in {key}')
                continue
            delta = np.abs(np.subtract(b, a, dtype=np.float64))
            limit = 1e-9 if key.startswith(('time_', 'accepted_')) else FIELD_LIMIT_K
            stats = dict(samples=delta.size, max_abs=float(delta.max()), limit=limit)
            if not key.startswith(('time_', 'accepted_')):
                stats.update(p95_abs=float(np.quantile(delta, .95)),
                             rms=float(np.linalg.norm(delta.ravel()) / math.sqrt(delta.size)),
                             max_index=list(map(int, np.unravel_index(delta.argmax(), delta.shape))))
            differences[key] = stats
            if stats['max_abs'] > limit:
                issues.append(f'{key} exceeds its absolute tolerance')
    return differences


def compare(before, after, before_path, after_path):
    """Verify that a timing ratio paired two equivalent CPU solves."""
    report = dict(baseline_source_sha256=before.get('source_sha256'),
                  status='incompatible', passed=False, issues=[],
                  identical_field_bytes=before.get('fields_sha256') == after.get('fields_sha256')
                  if before.get('fields_bytes') and after.get('fields_bytes')
                  and before.get('fields_sha256') and after.get('fields_sha256') else None)
    issues = report['issues']
    missing_evidence = []
    same = ('run_sha256', 'platform', 'python', 'numpy', 'scipy', 'pyamg', 'pardiso', 'native')
    issues.extend(f'Different {key}' for key in same
                  if key not in before or before[key] != after.get(key))
    for key in ('cpu', 'thread_configuration'):
        if not before.get(key):
            missing_evidence.append(f'Baseline lacks {key}')
        elif before[key] != after.get(key):
            issues.append(f'Different {key}')
    if any(r.get('status') != 'measured' for r in (before, after)):
        issues.append('Both runs must have measured status')
    if issues:
        return report

    a, b = before['metrics'], after['metrics']
    if a['thermal_mesh'] != b['thermal_mesh']:
        issues.append('Different thermal mesh modes')
    if (actual_backend(before['runs'], comparison_platform=before['platform'])
            != actual_backend(after['runs'], comparison_platform=after['platform'])):
        issues.append('Different actual CPU, native AMG or raster backends')
    if 'steady_preconditioner' in before and 'steady_preconditioner' in after:
        def preconditioner_path(measurement):
            info = measurement.get('steady_preconditioner') or {}
            return info.get('method'), info.get('fallback')
        if preconditioner_path(before) != preconditioner_path(after):
            issues.append('Different steady preconditioner methods or fallback paths')
    if not before['runs'] or len(before['runs']) != len(after['runs']):
        issues.append('Different solve or recheck count')
    if not before['meshes'] or len(before['meshes']) != len(after['meshes']):
        issues.append('Different mesh count')
    for i, (m, n) in enumerate(zip(before['meshes'], after['meshes'])):
        keys = ('leaves', 'faces', 'nodes', 'nnz', 'extra_level', 'topology_sha256', 'solver')
        issues.extend(f'Different meshes[{i}].{key}' for key in keys
                      if key in m and m[key] != n.get(key))
    if issues:
        return report

    return compare_results(before, after, before_path, after_path, report, missing_evidence)


def compare_results(before, after, before_path, after_path, report, missing_evidence):
    """Compare physical outputs only after the caller has checked run identity."""
    issues = report['issues']
    a, b = before['metrics'], after['metrics']
    report.update(absolute_delta={}, metric_limits=METRIC_LIMITS)
    if a['substeps_accepted'] != b['substeps_accepted']:
        issues.append('Different accepted substep counts')
    if 'exceeded' in a and a['exceeded'] != b['exceeded']:
        issues.append('Limit verdict changed')
    for key, limit in METRIC_LIMITS.items():
        if key not in a and key in ('board_peak_C', 'margin_K') and not before.get('field_data'):
            continue
        x, y = a.get(key), b.get(key)
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y)):
            issues.append(f'{key} is missing or non-finite')
            continue
        diff = abs(y - x)
        report['absolute_delta'][key] = diff
        if diff > limit:
            issues.append(f'{key} difference exceeds {limit}')
        if key in CONSERVATION_LIMITS and max(abs(x), abs(y)) > limit:
            issues.append(f'{key} exceeds {limit} in at least one run')
    # Equal power readings across versions cannot detect a systematic loss
    # between the electrical network and the thermal right-hand side.
    if all(k in report['absolute_delta'] for k in ('copper_W', 'projected_W')):
        report['projection_errors_W'] = [abs(m['projected_W'] - m['copper_W']) for m in (a, b)]
        if max(report['projection_errors_W']) > 1e-12:
            issues.append('Joule power projection error exceeds 1e-12 W')
    e1, e2 = a['first_exceeded'], b['first_exceeded']
    if bool(e1) != bool(e2) or (e1 and any(e1.get(k) != e2.get(k)
                                          for k in ('constraint', 'kind', 'name'))):
        issues.append('First limit crossing changed')
    elif e1 and e1['time_s'] is not None and e2['time_s'] is not None:
        delta = abs(e1['time_s'] - e2['time_s'])
        limit = max(e1.get('time_tol_s', 1e-4), e2.get('time_tol_s', 1e-4))
        report.update(first_exceeded_limit_s=limit)
        report['absolute_delta']['first_exceeded_s'] = delta
        if delta > limit:
            issues.append(f'First limit crossing moved by more than {limit} s')
    elif e1 and e1['time_s'] != e2['time_s']:
        issues.append('First limit crossing changed between timed and steady')

    if any(not m.get('topology_sha256') or not m.get('solver') for m in before['meshes']):
        missing_evidence.append('Baseline lacks mesh topology and solver evidence')
    if not before.get('field_data') or not after.get('field_data'):
        missing_evidence.append('Numeric full-field data required from both reports')
    elif before.get('field_layouts') != after.get('field_layouts'):
        issues.append('Different field layout, frames or auxiliary temperature labels')
    else:
        try:
            report['field_differences'] = compare_fields(before, after, before_path, after_path, issues)
        except (OSError, ValueError) as exc:
            missing_evidence.append(str(exc))

    if issues or missing_evidence:
        report['status'] = 'failed' if issues else 'unverified'
        issues.extend(missing_evidence)
        return report
    return dict(report, status='passed', passed=True, wall_ratio=before['wall_s']/after['wall_s'],
                cpu_ratio=before['cpu_s']/after['cpu_s'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--request', type=Path, help='Local input.json from stage archive')
    source.add_argument('--smoke', action='store_true')
    source.add_argument('--compare-only', type=Path, metavar='CANDIDATE',
                        help='Compare an existing measurement with --baseline and skip solving')
    parser.add_argument('--load-focus', action='store_true', help='Enable load focus in the reconstructed case')
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, help='Verify a paired timed JSON and its field data')
    parser.add_argument('--record', action='store_true', help='Also write a private stage archive')
    parser.add_argument('--native-dir', type=Path, help='Trusted local directory of Windows x64 DLLs')
    parser.add_argument('--threads', type=int, choices=(4, 8))
    args = parser.parse_args()
    if args.threads and not args.native_dir:
        parser.error('--threads requires --native-dir')
    if args.load_focus and (args.request or args.smoke):
        parser.error('--load-focus requires the reconstructed case')
    if args.record and args.baseline:
        parser.error('Archive I/O is excluded from paired timings')
    fields_path = args.report.with_name(args.report.name + '.fields.npz')
    if args.report.exists() or fields_path.exists():
        parser.error('Use a new report path and field data path')
    if args.compare_only:
        if not args.baseline or args.native_dir or args.load_focus:
            parser.error('--compare-only requires --baseline and no solver options')
        result = compare(json.loads(args.baseline.read_bytes()),
                         json.loads(args.compare_only.read_bytes()), args.baseline, args.compare_only)
        result.update(baseline=args.baseline.name, candidate=args.compare_only.name)
        with args.report.open('x', encoding='utf8') as out:
            json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write('\n')
        print(result['status'], *result['issues'], sep='\n')
        return 0 if result['passed'] else 2
    report = dict(case='request' if args.request else 'smoke' if args.smoke else 'reconstructed',
                  platform=platform.platform(), cpu=cpu_model(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, pardiso=bool(fvm.USE_PARDISO),
                  recorded=args.record, status='unverified')
    try:
        try:
            report['pyamg'] = metadata.version('pyamg')
        except metadata.PackageNotFoundError:
            report['pyamg'] = None
        report['thread_configuration'] = thread_configuration()
        root = Path(__file__).resolve().parent
        report['source_sha256'] = digest({p.relative_to(root).as_posix(): fingerprint(p)
                                          for p in sorted(root.rglob('*.py'))})
        d = read_request(args.request) if args.request else smoke() if args.smoke else reconstructed()
        cfg = d['electrical']
        if args.load_focus:
            cfg['adaptive_mesh']['load_focus'] = True
            report['load_focus_requested'] = True
        report.update(request_sha256=digest(d), current_A=cfg['current_A'],
                      duration_s=d['heat'], steps=d['steps'])
        # No UI wait or archive I/O in timed comparisons.
        cfg['pause_after_mesh'] = False
        cfg['save_stage_data'] = args.record
        report['run_sha256'] = digest(d)
        baseline = json.loads(args.baseline.read_bytes()) if args.baseline else None
        if args.baseline and baseline.get('run_sha256') != report['run_sha256']:
            report['comparison'] = dict(status='incompatible', passed=False,
                                        issues=['Different run_sha256'],
                                        baseline_source_sha256=baseline.get('source_sha256'))
            print('comparison\nincompatible\nDifferent run_sha256')
            return 2
        report.update(measure(d, args.native_dir, args.threads or 8, fields_path=fields_path))
        m = report['metrics']
        if (m['resolved'] and m['thermal_mesh'] == 'quadtree'
                and (not args.native_dir or check_backend(report))
                and (not args.load_focus or (report['refinement']['load_focus'] or {}).get('active') is True)
                and (not args.record or check_record(report['stage_archive']))
                and (not report['fields_requested'] or report['fields_bytes'])):
            report['status'] = 'recorded' if args.record else 'measured'
        if args.baseline:
            comparison = compare(baseline, report, args.baseline, args.report)
            report['comparison'] = comparison
            if not comparison['passed']:
                report['status'] = 'unverified'
    except Exception as exc:
        report['status'] = 'unverified'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        body = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        with args.report.open('x', encoding='utf8') as out:
            out.write(body + '\n')
    print(report['status'], report['case'], report['meshes'], report['metrics'],
          f"{report['wall_s']:.3f} s", args.report)
    if args.baseline:
        print('comparison', report['comparison']['status'], *report['comparison']['issues'], sep='\n')
    return 2 if report['status'] == 'unverified' else 0


if __name__ == '__main__':
    sys.exit(main())
