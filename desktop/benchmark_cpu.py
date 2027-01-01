"""Measure desktop CPU scaling with fresh workers and independent numerical checks.

Default: an analytic 100,000-node thermal grid, both direct and iterative routes.
Use --large-pulse to verify the desktop 2/4/8-thread transient CPU kernels.
Use --pulse for the long BLDC VIN test or --smoke to check the pulse harness.
Only native Windows x64 runs can produce Windows scaling ratios.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import verify_hardware as hw
else:
    import verify_hardware as hw

ROOT = hw.DESKTOP if (hw.DESKTOP/'solver').is_dir() else hw.DESKTOP.parent
sys.path.insert(0, str(ROOT/'solver'))
from pcbthermal.cpu_policy import cpu_profile, native_library_path


WINDOWS = sys.platform == 'win32' and ctypes.sizeof(ctypes.c_void_p) == 8 and sysconfig.get_platform() == 'win-amd64'
TEAMS = (1, 2, 4, 8)
RESIDUAL_LIMIT = 1e-10
LARGE_ROWS, LARGE_NNZ = 869_664, 6_013_702
# Product dt*weight controls the production preconditioner reuse window.
LARGE_STEPS = ((.001, .5, 'short'), (.01, .5, 'setup'), (.02, .5, 'reuse'),
               (.005, 1., 'reuse'), (.0025, 1., 'reuse'), (.021, .5, 'setup'))


def runtime_environment():
    """A Windows Python executable also runs under Wine. Check the system DLL."""
    if not WINDOWS:
        return 'portable'
    try:
        ntdll = ctypes.WinDLL('ntdll.dll', winmode=0x800)
        # Check the export without executing it. Only ERROR_PROC_NOT_FOUND
        # distinguishes a missing Wine symbol from a failed Windows API probe.
        lookup = ctypes.WinDLL('kernel32.dll', winmode=0x800, use_last_error=True).GetProcAddress
        lookup.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lookup.restype = ctypes.c_void_p
        ctypes.set_last_error(0)
        if lookup(ntdll._handle, b'wine_get_version'):
            return 'wine'
        if ctypes.get_last_error() == 127:
            return 'windows'
    except (AttributeError, OSError, ValueError, TypeError, ctypes.ArgumentError):
        pass
    return 'unknown'


ENVIRONMENT = runtime_environment()


def configure_runtime(stack, args):
    """Resolve optional DLLs before importing numerical packages in this worker."""
    runtime = None
    reason = 'Windows x64 required'
    if WINDOWS:
        os.environ['PCB_THERMAL_NATIVE_64BIT'] = '1'
        root = None if getattr(sys, 'frozen', False) else args.amgcl_dir or os.environ.get('PCB_THERMAL_AMGCL_ROOT')
        if root:
            os.environ['PCB_THERMAL_AMGCL_ROOT'] = str(hw.local_directory(root))
        reason = 'Pardiso disabled by environment'
        if os.environ.get('PCB_THERMAL_DISABLE_PARDISO') != '1':
            runtime = hw.mkl_runtime()
            reason = 'No trusted MKL runtime found'
    if runtime:
        stack.enter_context(os.add_dll_directory(str(runtime.parent)))
        os.environ['PYPARDISO_MKL_RT'] = str(runtime)
        reason = 'Pardiso import failed'
    else:
        # Keep the self-check's trust policy. Do not search third-party DLL paths.
        stack.enter_context(patch.dict(sys.modules, pypardiso=None))
    return runtime, reason


def direct_backend(fvm, factor):
    return 'MKL-Pardiso' if isinstance(factor, fvm._PardisoFactor) else 'SuperLU'


def matrix_sample(route, row, bench):
    """Same SPD thermal operator and manufactured solution for both production routes."""
    import numpy as np
    from adaptive.boundaries import FrozenFactor
    from verify_stage4_v25 import _spd_grid_matrix

    fvm, memory = bench.fvm, bench.memory
    nx, ny = 400, 250
    n = nx*ny
    estimate = memory.estimate_bytes('fvm', n, n, isolated_fvm=True) if route == 'direct' else 0
    required = max(estimate, memory.process_rss_bytes() + (128 << 20))
    ok, row['host_budget'] = memory.check_desktop_budget('cpu_benchmark', required)
    hw.require(ok, 'Insufficient memory budget for the thermal grid')
    matrix = _spd_grid_matrix(nx, ny, diag_scale=.1)
    y, x = np.indices((ny, nx))
    exact = (20. + 3.*np.cos(x*.01) + 2.*np.sin(y*.02)).ravel()
    rhs = matrix @ exact
    row.update(nodes=n, nnz=int(matrix.nnz))

    # Time setup, one solve and cleanup together. Verification is outside.
    cpu, wall = process_time(), perf_counter()
    if route == 'direct':
        factor = fvm.lu_factor(matrix)
        try:
            result = factor.solve(rhs)
            row['backend'] = direct_backend(fvm, factor)
        finally:
            fvm._close_factor(factor)
        if row['backend'] != 'MKL-Pardiso':
            row['fallback'] = row['mkl_unavailable'] or 'Pardiso factor rejected'
    else:
        factor = FrozenFactor(SimpleNamespace(iterative=True), 0)
        try:
            stats = bench.engine._native_cpu_stats({}) if WINDOWS else None
            factor.native_stats = stats
            result = factor.solve(matrix, rhs, None)
            row.update(backend=factor.cg_info['method'], native=stats, cg_iterations=factor.cg_iterations,
                       fallback=stats.get('fallback') if stats else 'Windows x64 required',
                       preconditioner_fallback=factor.cg_info.get('fallback'))
        finally:
            factor.close()
    row.update(wall_s=perf_counter()-wall, cpu_s=process_time()-cpu)
    row.update(hw.verify_solution(matrix, rhs, result, exact), peak_C=float(result.max()+25.))


def verify_large_native(stats, team):
    """Only measured PCG work counts. A serial retry must fail the self-check."""
    hw.require(team in (2, 4, 8) and stats.get('large_board') is True
               and stats.get('step_reuse') is True, 'Large pulse CPU route not selected')
    for key in ('fallback', 'memory_pauses', 'short_retries', 'short_unavailable',
                'diagonal_calls', 'chebyshev_fallback'):
        hw.require(not stats.get(key), f'Large pulse fallback: {key}={stats.get(key)}')
    expected = dict(threads=team, team_source='preconditioner', min_observed_threads=team,
                    amg_threads=team, short_threads=team, team_samples=6, amg_samples=5,
                    short_samples=1, calls=5, short_calls=1, setups=2, chebyshev_setups=2,
                    reused_time_steps=3)
    for key, value in expected.items():
        hw.require(stats.get(key) == value, f'Expected {key}={value}, observed {stats.get(key)}')


def large_sequence(row, bench, conductance):
    """Manufactured fixed thermal network. Time only the linear solves and cleanup."""
    import numpy as np
    from scipy import sparse
    from adaptive.coupled import JacobiCG
    from nonlinear_step import PicardStepper

    n, team = conductance.shape[0], row['threads']
    mass = np.linspace(.001, .004, n)
    mode = np.sin(np.arange(n)*.031)
    seed = np.zeros(n)
    stages = row['stages'] = []
    data = dict(runMode='pulse', ambient=25., nonlinear={}, electrical=dict(
        action='coupled', thermal_mode='smart', transient_backend='cpu',
        auto_time_step=True, large_board_cpu=True))
    # Only the linear stage is exercised. Its RHS comes from the analytic field.
    def load(matrix, index):
        exact = .1 + (.03 + index*.001)*mode
        return matrix @ exact, exact

    net = SimpleNamespace(mesh=True, iterative=True, K=conductance,
                          boundary=SimpleNamespace(law=None, variable=False))
    stats = None
    elapsed = used = 0.
    with ExitStack() as stack:
        if team > 1:
            stats = row['native'] = bench.engine._large_pulse_stats(data, dict(net=net, joule=load), None)
            hw.require(stats and not stats.get('fallback') and stats['threads'] == team,
                       'Large pulse admission failed or thread budget changed')
            stepper = stack.enter_context(PicardStepper(net, None, data, None, {}, joule=load))
            stepper.log['native_amg'] = stats
        for index, (dt, weight, phase) in enumerate(LARGE_STEPS):
            matrix = (sparse.diags(mass/dt) + weight*conductance).tocsr()
            rhs, exact = load(matrix, index)
            stage = dict(dt_s=dt, weight=weight, phase=phase if stats else 'reference')
            if stats:
                prior = stats.copy()
                iterations = stepper.log.get('cg_iterations', 0)
            cpu, wall = process_time(), perf_counter()
            if stats:
                seed = stepper._cpu_solve(matrix, rhs, 0, (dt, weight), None, seed)
            else:
                factor = JacobiCG(matrix)
                seed = factor.solve(rhs, initial=seed)
                stage['cg_iterations'] = factor.iterations
                del factor
            stage.update(wall_s=perf_counter()-wall, cpu_s=process_time()-cpu)
            elapsed += stage['wall_s']
            used += stage['cpu_s']
            stages.append(stage)
            stage.update(hw.verify_solution(matrix, rhs, seed, exact))
            if stats:
                stage.update(observed_threads=stats.get('actual_threads'),
                             cg_iterations=stepper.log['cg_iterations'] - iterations)
                counter = {'short': 'short_calls', 'setup': 'setups', 'reuse': 'reused_time_steps'}[phase]
                hw.require(stats.get(counter, 0) == prior.get(counter, 0)+1
                           and stats.get('team_samples', 0) == prior.get('team_samples', 0)+1
                           and stage['observed_threads'] == team,
                           f'Stage {index+1} lacks verified {team}T {phase} work')
            del matrix
        cpu, wall = process_time(), perf_counter()
    row.update(wall_s=elapsed+(perf_counter()-wall), cpu_s=used+(process_time()-cpu),
               cg_iterations=sum(s['cg_iterations'] for s in stages),
               max_error_K=max(s['max_error_K'] for s in stages),
               residual_scaled=max(s['residual_scaled'] for s in stages))
    if stats:
        verify_large_native(stats, team)
    row['backend'] = 'amgcl+short_omp' if stats else 'scipy-jacobi'


def large_sample(row, bench):
    from scipy import sparse
    from adaptive import native_amg

    team = row['threads']
    row.update(nodes=LARGE_ROWS, nnz=LARGE_NNZ)
    if team > 1:
        hw.require(WINDOWS and row['dll_sha256'].get('amg_cpu.dll'), 'Windows x64 and amg_cpu.dll required')
        lib = native_amg._load_library()
        hw.require(all(hasattr(lib, name) for name in ('solve_current', 'solve_diagonal_short', 'last_kernel_threads')),
                   'The installed AMGCL library lacks large pulse support')
    # Bound CSR construction, stage matrices and vectors before allocation.
    # Native setup and reuse independently recheck the current process RSS.
    required = bench.memory.process_rss_bytes() + 96*LARGE_NNZ + 192*LARGE_ROWS
    if team > 1:
        required += 200*LARGE_NNZ + 256*LARGE_ROWS
    ok, row['host_budget'] = bench.memory.check_desktop_budget('large_cpu_benchmark', required)
    hw.require(ok, 'Insufficient memory budget for the large thermal operator')
    # Symmetric, strictly diagonally dominant seven-band graph. No artwork.
    k = sparse.diags([-.20, -.10, -.15, 1., -.15, -.10, -.20],
                     [-36636, -336, -1, 0, 1, 336, 36636], shape=(LARGE_ROWS, LARGE_ROWS), format='csr')
    hw.require(k.nnz == LARGE_NNZ and native_amg.supported_size(k, large=True)
               and not native_amg.supported_size(k), 'Unexpected large thermal matrix')
    large_sequence(row, bench, k)


def pulse_input(args, bench):
    if args.smoke:
        data = bench.smoke()
    elif args.request:
        data = bench.read_request(args.request)
    else:
        import verify_stage4_v24 as fixture
        from verify_v24_accuracy import BOARD_SHA
        board = args.board or fixture.BOARD
        hw.require(board.is_file(), 'BLDC fixture missing. Pass --board PATH or --request INPUT_JSON')
        hw.require(bench.fingerprint(board) == BOARD_SHA, 'Unexpected BLDC fixture checksum')
        with patch.object(fixture, 'BOARD', board):
            data = bench.reconstructed()
        if args.load_focus:
            data['electrical']['adaptive_mesh']['load_focus'] = True
    # Replay the archived solver choices verbatim, without changing the source
    # object. Only the UI pause and a second archive write are inappropriate here.
    return dict(data, electrical=dict(data['electrical'], pause_after_mesh=False, save_stage_data=False))


def pulse_topology(sample):
    """Remove only the backend choice. A pair of incomplete records is not evidence."""
    runs = sample.get('runs')
    meshes, layouts = sample.get('meshes'), sample.get('field_layouts')
    hw.require(sample.get('input_sha256') and type(sample.get('fields_requested')) is bool,
               'Missing pulse input or fields_requested')
    hw.require(runs and meshes and layouts and len(runs) == len(layouts) == len(meshes),
               'Missing pulse mesh or field layout')
    for mesh in meshes:
        sha = mesh.get('topology_sha256')
        hw.require(isinstance(sha, str) and len(sha) == 64 and all(c in '0123456789abcdef' for c in sha)
                   and mesh.get('solver') in ('direct', 'cg') and type(mesh.get('copper_scale')) is bool
                   and all(type(mesh.get(k)) is int and mesh[k] >= 0
                           for k in ('leaves', 'nodes', 'faces', 'nnz', 'extra_level'))
                   and mesh['nodes'] >= mesh['leaves'] > 0 and mesh['nnz'] >= mesh['nodes'],
                   'Missing or invalid pulse mesh evidence')
    for fields in layouts:
        hw.require({'layout', 'labels', 'times_s', 'aux_names'} <= fields.keys(), 'Missing field layout keys')
        layout = fields['layout']
        if layout is not None or sample['fields_requested']:
            hw.require(layout and layout.get('dtype') == 'float32'
                       and all(type(layout.get(k)) is int and layout[k] > 0
                               for k in ('moments', 'cases', 'layers', 'ny', 'nx')), 'Missing display field layout')
    return [{key: value for key, value in mesh.items() if key != 'solver'} for mesh in meshes]


def compare_pulse(bench, row, path, reference):
    """Varying CPU backends are deliberate here. Compare physics on identical meshes."""
    old = row if path == reference else json.loads(reference.read_bytes())
    hw.require(bench.digest(pulse_topology(old)) == bench.digest(pulse_topology(row)), 'Different pulse meshes')
    for key in ('input_sha256', 'fields_requested', 'field_layouts'):
        hw.require(bench.digest(old[key]) == bench.digest(row[key]), f'Different pulse {key}')
    row['reference_mesh_solvers'] = [mesh['solver'] for mesh in old['meshes']]
    row['solver_changed'] = row['reference_mesh_solvers'] != [mesh['solver'] for mesh in row['meshes']]
    a, b = old['metrics'], row['metrics']
    for key in ('substeps_accepted', 'exceeded'):
        hw.require(a[key] == b[key], f'Changed {key}')
    for key, limit in bench.METRIC_LIMITS.items():
        hw.require(abs(a[key]-b[key]) <= limit, f'Changed {key} beyond {limit}')
        if key in bench.CONSERVATION_LIMITS:
            hw.require(abs(b[key]) <= limit, f'{key} exceeds {limit}')
    hw.require(abs(b['copper_W']-b['projected_W']) <= 1e-12, 'Joule projection failed')
    e, f = a['first_exceeded'] or {}, b['first_exceeded'] or {}
    hw.require(bool(e) == bool(f) and all(e.get(k) == f.get(k) for k in ('constraint', 'kind', 'name')),
               'Changed first crossing')
    if e.get('time_s') is not None and f.get('time_s') is not None:
        hw.require(abs(e['time_s']-f['time_s']) <= max(e.get('time_tol_s', 1e-4), f.get('time_tol_s', 1e-4)),
                   'First crossing moved outside its tolerance')
    else:
        hw.require(e.get('time_s') == f.get('time_s'), 'Missing first crossing time')
    issues = []
    differences = bench.compare_fields(old, row, reference, path, issues)
    hw.require(not issues, ', '.join(issues))
    for i, fields in enumerate(row['field_layouts']):
        if fields['layout'] is not None:
            size = math.prod(fields['layout'][k] for k in ('moments', 'cases', 'layers', 'ny', 'nx'))
            hw.require(differences.get(f'display_{i}', {}).get('samples') == size, f'Invalid display_{i} field')
    row['max_error_K'] = max(d['max_abs'] for k, d in differences.items()
                             if not k.startswith(('time_', 'accepted_')))
    row['field_differences'] = differences


def pulse_method(factor, previous_short_calls):
    # Short OpenMP solves leave cg_info untouched, even when it still
    # contains a method from a previous, longer time step.
    if (factor.native_stats or {}).get('short_calls', 0) > previous_short_calls:
        return 'short_omp'
    default = 'jacobi' if factor.net.iterative or factor.budget_fallback == 'cg' else 'direct'
    return factor.cg_info.get('method') or default


def pulse_sample(args, row, bench):
    import numpy as np
    from adaptive.boundaries import FrozenFactor

    data = pulse_input(args, bench)
    row['input_sha256'] = bench.digest(data)
    row['large_board_cpu'] = data['electrical'].get('large_board_cpu')
    methods, direct = Counter(), Counter()
    failures = set()
    raw_solve, raw_lu = FrozenFactor.solve, bench.fvm.lu_factor
    residual, extra = 0., 0.

    def observed(self, matrix, rhs, *a, **kw):
        nonlocal residual, extra
        short = (self.native_stats or {}).get('short_calls', 0)
        solution = raw_solve(self, matrix, rhs, *a, **kw)
        start = perf_counter()
        methods[pulse_method(self, short)] += 1
        if self.cg_info.get('fallback'):
            failures.add('preconditioner: ' + self.cg_info['fallback'])
        if self.budget_fallback:
            failures.add('direct_budget')
        hw.require(solution.shape == rhs.shape, 'Unexpected thermal solve shape')
        delta = matrix @ solution - rhs
        value = float(np.linalg.norm(delta)/(1+np.linalg.norm(rhs)))
        hw.require(math.isfinite(value) and value <= RESIDUAL_LIMIT, f'Rejected residual {value}')
        residual = max(residual, value)
        extra += perf_counter()-start
        return solution

    def lu(*a, **kw):
        factor = raw_lu(*a, **kw)
        direct[direct_backend(bench.fvm, factor)] += 1
        return factor

    path = args.output.with_suffix('.npz')
    with patch.object(FrozenFactor, 'solve', observed), patch.object(bench.fvm, 'lu_factor', lu):
        sample = bench.measure(data, fields_path=path)
    metrics = sample['metrics']
    hw.require(methods and sample['meshes'] and metrics['resolved'] and metrics['thermal_mesh'] == 'quadtree',
               'Pulse did not complete a quadtree solve')
    if args.load_focus:
        hw.require((sample['refinement']['load_focus'] or {}).get('active') is True,
                   'Requested load focus was not active')
    hw.require(not sample['fields_requested'] or sample['fields_bytes'], 'No display fields')
    if bench.fvm.pardiso_stats()['fallbacks']:
        failures.add('pardiso_rejected')
    for run in sample['runs']:
        for trial in run['trials']:
            native = trial.get('native_amg') or {}
            if native.get('fallback'):
                failures.add(native['fallback'])
            if native.get('memory_pauses'):
                failures.add('memory_paused')
            hw.require(not (trial.get('acceleration') or {}).get('gpu_calls'), 'Unexpected GPU work')
    row.update({k: sample[k] for k in ('metrics', 'runs', 'meshes', 'field_data', 'field_layouts', 'fields_requested',
                                       'exclusive_wall_s', 'exclusive_cpu_s', 'calls', 'refinement',
                                       'wall_s', 'cpu_s', 'cg_iterations', 'cg_residual_W')})
    row.update(backend='+'.join(sorted(methods)), thermal_calls=methods, direct_calls=direct,
               fallback=', '.join(sorted(failures)) or None, residual_scaled=residual,
               residual_check_s=extra, peak_C=metrics['peak_C'], nodes=sample['meshes'][0]['nodes'])
    # The first sample checks its own absolute gates, checksums and finite fields too.
    baseline = args.output.parent/'0.json'
    compare_pulse(bench, row, args.output, baseline)


def mkl_sweep_limits(runtime, expected):
    """Check the PARDISO domain and OpenMP nesting inside the measured worker."""
    from threadpoolctl import threadpool_info

    hw.require(runtime is not None, 'No verified MKL runtime')
    # Use the documented by-value C ABI; the all-uppercase and lowercase
    # Fortran exports of this function take their argument by reference.
    get_limit = ctypes.CDLL(str(runtime)).MKL_Domain_Get_Max_Threads
    get_limit.argtypes = [ctypes.c_int]
    get_limit.restype = ctypes.c_int
    domain_limit = get_limit(4)  # MKL_DOMAIN_PARDISO in mkl_service.h
    levels = [ctypes.CDLL(pool['filepath']).omp_get_max_active_levels()
              for pool in threadpool_info() if pool['prefix'] == 'libiomp']
    hw.require(domain_limit == expected and levels == [1], 'Unexpected PARDISO thread or OpenMP nesting limit')
    return dict(pardiso_thread_limit=domain_limit, intel_omp_max_active_levels=levels)


def worker(args):
    row = dict(status='failed', route=args.worker, threads=int(os.environ['PCB_THERMAL_CPU_THREADS']),
               runtime_environment=ENVIRONMENT)
    try:
        with ExitStack() as stack:
            runtime, reason = configure_runtime(stack, args)
            import benchmark_bldc_pulse as bench

            profile = cpu_profile()
            hw.require(profile['threads'] == row['threads'], 'CPU budget shrank before worker started')
            fvm = bench.fvm
            stack.enter_context(fvm.mkl_threads(profile['threads']))
            hashes = {runtime.name: bench.fingerprint(runtime)} if runtime else {}
            for name in ('amg_cpu.dll', 'raster_cpu.dll'):
                try:
                    hashes[name] = bench.fingerprint(native_library_path(name))
                except OSError:
                    pass  # The solver records whether it needed a fallback.
            row.update(cpu_profile=profile, cpu_model=bench.cpu_model(),
                       thread_configuration=bench.thread_configuration(), dll_sha256=hashes,
                       mkl_file=runtime.name if runtime else None,
                       mkl_unavailable=None if fvm.USE_PARDISO else reason)
            if 'PCB_THERMAL_BENCH_START_S' in os.environ:
                row.update(mkl_sweep_limits(runtime, row['threads']))
                # perf_counter is shared across processes on supported Windows Python.
                row['startup_to_workload_s'] = perf_counter() - float(os.environ['PCB_THERMAL_BENCH_START_S'])
            if args.worker == 'mixed_pcb2':
                from verify_mixed_pcb2 import measure
                hw.require(fvm.USE_PARDISO and args.board, 'PCB2 benchmark needs MKL and a board')
                sample = measure(args.board, backend='mkl', copper_level=1)
                for kind in ('thermal', 'electric'):
                    domain = sample['backend'][kind]
                    hw.require(domain['calls'] > 0 and domain['calls_by_backend'] == {'pardiso': domain['calls']}
                               and not domain['fallbacks'],
                               f'{kind} did not complete the mixed MKL route')
                row.update(backend='MKL-Pardiso', pcb2=sample, wall_s=sample['elapsed_s'],
                           cpu_s=sample['cpu_s'], board_sha256=bench.fingerprint(args.board))
            elif args.worker == 'pulse':
                pulse_sample(args, row, bench)
            elif args.worker == 'large_pulse':
                large_sample(row, bench)
            else:
                matrix_sample(args.worker, row, bench)
            if 'PCB_THERMAL_BENCH_START_S' in os.environ:
                row['pardiso_phases'] = fvm.pardiso_phase_stats()
            row.update(pardiso=fvm.pardiso_stats(), mkl_pool_limit=fvm.current_mkl_threads(),
                       peak_rss_bytes=bench.memory.peak_rss_bytes(),
                       mean_active_cores=row['cpu_s']/row['wall_s'], status='passed')
            if row['backend'] == 'MKL-Pardiso':
                hw.require(row['pardiso']['numerical_runs'] > 0, 'No Pardiso factorization recorded')
                hw.require(row['mkl_pool_limit'] in (None, row['threads']), 'Unexpected MKL pool limit')
            if args.worker == 'iterative' and row['backend'] == 'amgcl':
                native = row['native']
                hw.require(native['calls'] and native['threads'] == row['threads'], 'No matching AMGCL call')
    except Exception as exc:
        row.update(status='failed', error=hw.exception_message(exc))
    body = json.dumps(row, allow_nan=False)
    with args.output.open('x', encoding='utf8') as output:
        output.write(body)
    return int(row['status'] != 'passed')


def launch(args, folder, number, route, team):
    path = folder/f'{number}.json'
    env = dict(os.environ, PCB_THERMAL_DISABLE_GPU='1', MKL_DYNAMIC='FALSE', OMP_DYNAMIC='FALSE')
    for key in ('PCB_THERMAL_CPU_THREADS', 'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'MKL_NUM_THREADS',
                'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'):
        env[key] = str(team)
    if getattr(sys, 'frozen', False):
        cmd = [sys.executable, '--cpu-check']
    else:
        cmd = [sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve())]
    cmd.extend(['--worker', route, '--output', str(path), '--report', str(args.report)])
    if args.pulse:
        cmd.append('--pulse')
    if args.smoke:
        cmd.append('--smoke')
    if route == 'large_pulse':
        cmd.append('--large-pulse')
    if args.load_focus:
        cmd.append('--load-focus')
    for key in ('board', 'request', 'amgcl_dir'):
        if value := getattr(args, key):
            cmd.extend(['--'+key.replace('_', '-'), str(value)])
    # A hung driver or OpenMP runtime must not stall a desktop self-check.
    # Full board replays have a separate, user-selected workload duration.
    try:
        completed = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   timeout=180 if route != 'pulse' else None)
    except subprocess.TimeoutExpired:
        return dict(status='failed', route=route, threads=team, error='CPU grid worker exceeded 180 s')
    try:
        row = json.loads(path.read_bytes())
    except (OSError, ValueError):
        row = dict(route=route, threads=team)
    if completed.returncode or row.get('status') != 'passed':
        row['status'] = 'failed'
        row.setdefault('error', f'Worker exited {completed.returncode}. {completed.stdout[-800:].decode("utf8", "replace")}')
    if 'field_data' in row:
        row['field_sha256'] = row.pop('field_data')['sha256']
        if number:
            path.with_suffix('.npz').unlink(missing_ok=True)
    return row


def scaling_exclusion(row):
    """Missing evidence excludes a timing ratio without discarding a valid solve."""
    if ENVIRONMENT != 'windows' or row.get('runtime_environment') != 'windows':
        return 'native Windows x64 unverified'
    if not row.get('thread_configuration', {}).get('affinity'):
        return 'unknown CPU affinity'
    if row['route'] == 'direct':
        if row.get('mkl_pool_limit') != row['threads']:
            return 'unverified MKL thread limit'
        dll = row.get('mkl_file')
    else:
        dll = 'amg_cpu.dll'
    if not dll or not row.get('dll_sha256', {}).get(dll):
        return 'missing solver DLL fingerprint'
    return None


def pulse_evidence(rows):
    """Exclude the steady prelude, and never infer active teams from thread caps."""
    samples, observed = 0, []
    for row in rows:
        for run in row['runs']:
            for trial in run['trials']:
                stats = trial.get('native_amg') or {}
                count = stats.get('main_team_samples', 0)
                used = stats.get('main_min_observed_threads')
                if stats.get('team_source') == 'preconditioner' and count > 0 and used:
                    samples += count
                    observed.append(used)
                else:
                    observed.append(None)
    changed = any(r['solver_changed'] for r in rows)
    return dict(mesh_solvers=[m['solver'] for m in rows[0]['meshes']],
                reference_mesh_solvers=rows[0]['reference_mesh_solvers'], solver_changed=changed,
                scaling_excluded='pulse solver changed' if changed else 'mixed pulse workload',
                main_team_samples=samples, main_unsampled_trials=observed.count(None),
                main_min_observed_threads=min(observed) if observed and all(observed) else None)


def summarize(samples, repeats):
    groups = {}
    for row in samples:
        groups.setdefault((row['route'], row['threads']), []).append(row)
    table = []
    anchors = {}
    for (route, team), rows in sorted(groups.items()):
        complete = len(rows) == repeats and all(r['status'] == 'passed' for r in rows)
        config = {(r.get('backend'), tuple(sorted(r.get('direct_calls', {}))),
                   tuple(m.get('solver') for m in r.get('meshes', [])),
                   tuple(sorted(r.get('dll_sha256', {}).items())),
                   tuple(r.get('thread_configuration', {}).get('affinity') or ())) for r in rows}
        stable = complete and len(config) == 1
        entry = dict(route=route, threads=team, backend=rows[0]['backend'] if stable else 'inconsistent',
                     status='passed' if stable else 'failed', samples=len(rows))
        if stable:
            times = [r['wall_s'] for r in rows]
            entry.update(median_s=median(times), min_s=min(times), max_s=max(times),
                         max_error_K=max(r['max_error_K'] for r in rows),
                         max_residual_scaled=max(r['residual_scaled'] for r in rows),
                         mean_active_cores_median=median(r['mean_active_cores'] for r in rows),
                         fallback=sorted({r['fallback'] for r in rows if r.get('fallback')}))
            if all(r.get('peak_rss_bytes') is not None for r in rows):
                entry['max_peak_rss_bytes'] = max(r['peak_rss_bytes'] for r in rows)
            if route == 'large_pulse' and team > 1:
                entry['min_observed_threads'] = min((r.get('native') or {}).get('min_observed_threads', 0) for r in rows)
            if route == 'pulse':
                entry.update(pulse_evidence(rows))
            # Do not attribute backend changes, mixed pulse work or a fallback to scaling.
            if not entry['fallback'] and entry['backend'] in ('MKL-Pardiso', 'amgcl') and route in ('direct', 'iterative'):
                first = 1 if route == 'direct' else 4
                key = next(iter(config))
                excluded = next(filter(None, map(scaling_exclusion, rows)), None)
                if excluded:
                    entry['scaling_excluded'] = excluded
                elif team == first:
                    anchors[key] = entry['median_s']
                elif key in anchors:
                    entry.update(reference_threads=first, speedup=anchors[key]/entry['median_s'])
                else:
                    entry['scaling_excluded'] = f'no matching {first}T reference'
        table.append(entry)
    return table


def large_pulse_verdict(report):
    """Return a reason if the whole Windows exercise cannot be certified."""
    if report['status'] != 'passed':
        return 'One or more large-pulse samples failed or used inconsistent backends'
    if ENVIRONMENT != 'windows' or any(r.get('runtime_environment') != 'windows' for r in report['samples']):
        return 'Native Windows x64 not verified'
    teams = report['teams']
    if 2 not in teams:
        return 'At least two available CPU threads required'
    if 1 not in teams or Counter(r['threads'] for r in report['samples']) != Counter(teams * report['repeats']):
        return 'Incomplete set of pulse samples'
    for r in report['samples']:
        team = r['threads']
        if (r.get('route') != 'large_pulse' or r.get('nodes') != LARGE_ROWS or r.get('nnz') != LARGE_NNZ
                or len(r.get('stages', [])) != len(LARGE_STEPS) or r.get('fallback')):
            return 'Unexpected large pulse workload or fallback'
        if team == 1:
            if r['backend'] != 'scipy-jacobi' or r.get('native'):
                return 'Expected single-thread SciPy reference'
        else:
            if r['backend'] != 'amgcl+short_omp' or not r.get('dll_sha256', {}).get('amg_cpu.dll'):
                return 'Missing native large-pulse solver or DLL fingerprint'
            try:
                verify_large_native(r.get('native') or {}, team)
            except RuntimeError as exc:
                return str(exc)
        for stage, (dt, weight, phase) in zip(r['stages'], LARGE_STEPS):
            if (stage.get('dt_s') != dt or stage.get('weight') != weight
                    or stage.get('phase') != (phase if team > 1 else 'reference')
                    or (team > 1 and stage.get('observed_threads') != team)
                    or not 0 <= stage.get('residual_scaled', math.inf) <= RESIDUAL_LIMIT
                    or not 0 <= stage.get('max_error_K', math.inf) <= hw.MAX_ERROR_K):
                return 'Missing stage evidence or invalid solution'
    return None


def measured_choices(table):
    """Compare within a backend only. A small timing lead does not justify extra cores."""
    choices = {}
    for backend, anchor in (('MKL-Pardiso', 1), ('amgcl', 4)):
        rows = [r for r in table if r['backend'] == backend and r['status'] == 'passed'
                and not r.get('fallback') and not r.get('scaling_excluded')
                and (r['threads'] == anchor or r.get('reference_threads') == anchor)]
        if len(rows) < 2 or not any(r['threads'] == anchor for r in rows):
            continue
        fastest = min(r['median_s'] for r in rows)
        # Exclude noisy samples from recommendations, not from the raw measurements.
        if any(r['max_s'] - r['min_s'] > .25*r['median_s'] for r in rows):
            continue
        pick = min((r for r in rows if r['median_s'] <= 1.05*fastest), key=lambda r: r['threads'])
        choices[backend] = dict(threads=pick['threads'], reference_threads=anchor,
                                speedup=pick.get('speedup', 1.0), median_s=pick['median_s'])
    return choices


def readout(report):
    profile = report['profile']
    lines = [f"PCB Thermal  多核自检    {report['runtime_environment']}    {report['status']}",
             f"可用物理核 {profile['available_physical'] or '未知'}    求解上限 {profile['threads']} 线程",
             "求解路径 / 线程上限 / 实际后端 / 耗时中位数 / 平均用核 / 最大温差 / 相对残差"]
    for row in report['summary']:
        label = f"{row['route']}  {row['threads']}T  {row['backend']}"
        if row['status'] != 'passed':
            lines.append(label+'  失败，详见 JSON')
            continue
        lines.append(f"{label}  {row['median_s']:.4f} s  {row['mean_active_cores_median']:.2f} 核  "
                     f"{row['max_error_K']:.3g} K  {row['max_residual_scaled']:.3g}"
                     + (f"  实测最低 {row['min_observed_threads']} 线程" if 'min_observed_threads' in row else '')
                     + ('  有回退' if row['fallback'] else ''))
        if row['route'] == 'pulse':
            threads = row['main_min_observed_threads']
            evidence = (f"主步原生核实测最低 {threads} 线程，{row['main_team_samples']} 次采样"
                        if threads else "缺少完整的主步原生核线程采样")
            lines.append("  网格求解器 " + ", ".join(row['mesh_solvers']) + "，" + evidence)
    if report.get('case') == 'large_pulse':
        lines.append('大板脉冲多核验证通过。每轮核验 1 次短步、5 次 AMGCL 求解和 3 次变步长复用。'
                     if report['large_pulse_verified'] else '未通过 Windows 大板多核验证，请检查线程上限、原生库和内存预算。')
        lines.append('单线程使用 SciPy。不同求解器只列耗时。')
    elif any(r.get('solver_changed') for r in report['summary']):
        lines.append('相对单线程基准，网格求解器发生切换。耗时差包含算法变化，不能当作纯并行加速。')
    elif report['grid_recommendations']:
        lines.append('10 万节点测试建议，仅供同类问题参考，不自动修改工程或系统设置。')
        for name, pick in report['grid_recommendations'].items():
            lines.append(f"{name}  {pick['threads']}T  相对 {pick['reference_threads']}T 为 {pick['speedup']:.2f} 倍")
    else:
        lines.append('暂无可比较的稳定 Windows 多核数据，保留自动线程预算。')
    return '\n'.join(lines)+'\n'


def run(args):
    profile = cpu_profile()
    levels = [n for n in TEAMS if n <= profile['threads']]
    case = 'smoke' if args.smoke else 'request' if args.request else 'bldc' if args.pulse or args.board else 'grid'
    if args.large_pulse:
        case, routes = 'large_pulse', ('large_pulse',)
    else:
        routes = ('direct', 'iterative') if case == 'grid' else ('pulse',)
    report = dict(case=case, utc=datetime.now(timezone.utc).isoformat(), windows_x64=WINDOWS,
                  runtime_environment=ENVIRONMENT,
                  platform=platform.platform(), python=platform.python_version(), libraries=hw.library_inventory(),
                  profile=profile, repeats=args.repeats, teams=levels, skipped=[n for n in TEAMS if n not in levels],
                  reference='first 1-thread run' if routes == ('pulse',) else 'manufactured solution',
                  residual_limit=RESIDUAL_LIMIT, max_error_limit_K=1e-4 if routes == ('pulse',) else hw.MAX_ERROR_K,
                  samples=[])
    teams = sorted(set(levels + [profile['threads']])) if case == 'grid' else levels
    report['teams'] = teams
    print(ENVIRONMENT, case, 'teams', teams, 'repeats', args.repeats, flush=True)
    if ENVIRONMENT != 'windows':
        print('Validation only. Timings are local. Windows scaling disabled.', flush=True)
    with TemporaryDirectory(prefix='pcb-cpu-') as temporary:
        for i in range(args.repeats):
            # Test the actual direct-solver limit on 3/5/6/7-core hosts too.
            # The default grid admits only 4/8T native teams. Large pulses also admit 2T.
            for n in teams if i % 2 == 0 else reversed(teams):
                for route in routes:
                    if route != 'direct' and n not in levels:
                        continue
                    print(f'{i+1}/{args.repeats} {route} {n}T', flush=True)
                    try:
                        row = launch(args, Path(temporary), len(report['samples']), route, n)
                    except OSError as exc:
                        row = dict(status='failed', route=route, threads=n, error=hw.exception_message(exc))
                    row['repeat'] = i+1
                    report['samples'].append(row)
                    if row['status'] != 'passed':
                        print(row['error'], flush=True)
                        if route == 'pulse' and len(report['samples']) == 1:
                            return report
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    case = parser.add_mutually_exclusive_group()
    case.add_argument('--pulse', action='store_true', help='BLDC 8 A pulse using the repository fixture')
    case.add_argument('--board', type=Path, help='BLDC acceptance ZIP in a source kit')
    case.add_argument('--request', type=Path, help='Archived smart CPU pulse input.json')
    case.add_argument('--smoke', action='store_true', help='Small smart CPU pulse')
    case.add_argument('--large-pulse', action='store_true', help='Synthetic 869664-row variable-step CPU check')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--load-focus', action='store_true', help='Require load focus on the reconstructed BLDC pulse')
    parser.add_argument('--amgcl-dir', type=Path, help='Trusted local absolute directory of built DLLs')
    parser.add_argument('--report', type=Path, required=True, help='New JSON output path')
    parser.add_argument('--summary-file', type=Path, help='New, human-readable UTF-8 text file')
    parser.add_argument('--no-pause', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker', choices=['direct', 'iterative', 'pulse', 'large_pulse', 'mixed_pcb2'], help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.load_focus and not (args.pulse or args.board):
        parser.error('--load-focus requires --pulse or --board')
    if getattr(sys, 'frozen', False) and args.amgcl_dir:
        parser.error('Packaged CPU checks use bundled libraries only')
    if args.worker:
        return worker(args)
    if args.repeats < 2 or args.report.exists() or not args.report.parent.is_dir():
        parser.error('Use at least two repeats and a new report path in an existing directory')
    if args.summary_file and (args.summary_file.exists() or not args.summary_file.parent.is_dir()
                              or args.summary_file.resolve() == args.report.resolve()):
        parser.error('Use a separate new summary path in an existing directory')
    report = run(args)
    table = report['summary'] = summarize(report['samples'], args.repeats)
    report['status'] = 'passed' if table and all(r['status'] == 'passed' for r in table) else 'failed'
    if args.large_pulse:
        error = large_pulse_verdict(report)
        report['large_pulse_verified'] = error is None
        if error:
            report['error'] = error
            report['status'] = 'failed'
            print(error, flush=True)
    report['tested_threads'] = {route: sorted(r['threads'] for r in table if r['route']==route)
                                for route in sorted({r['route'] for r in table})}
    report['windows_scaling_measured'] = any('speedup' in row for row in table)
    report['grid_recommendations'] = (measured_choices(table) if report['windows_scaling_measured']
                                      and report['status'] == 'passed' else {})
    with args.report.open('x', encoding='utf8') as output:
        json.dump(report, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write('\n')
    if args.summary_file:
        with args.summary_file.open('x', encoding='utf-8-sig') as summary:
            summary.write(readout(report))
    print('Route       Team Backend              Median(s)      Max dT(K)   Max residual   Scaling')
    names = {'amg': 'PyAMG-CG', 'jacobi': 'Jacobi-CG', 'amgcl': 'AMGCL', 'short_omp': 'Short-PCG'}
    for row in table:
        backend = '+'.join(names.get(k, k) for k in row['backend'].split('+'))
        print(f"{row['route']:<11} {row['threads']:>3}T {backend:<20}", end=' ')
        if row['status'] == 'passed':
            ratio = f"{row['speedup']:.2f}x vs {row['reference_threads']}T" if 'speedup' in row else '-'
            print(f"{row['median_s']:9.4f} {row['max_error_K']:13.3g} {row['max_residual_scaled']:14.3g}   {ratio}",
                  *row['fallback'], row.get('scaling_excluded', ''))
        else:
            print('FAILED')
    print(report['status'], args.report)
    return int(report['status'] != 'passed')


if __name__ == '__main__':
    sys.exit(main())
