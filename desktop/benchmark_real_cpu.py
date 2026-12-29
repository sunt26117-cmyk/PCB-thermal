"""Paired, fresh-process Windows CPU timings for the public 100 mm BLDC board.

    python -B desktop/benchmark_real_cpu.py --self-test
    python -B desktop/benchmark_real_cpu.py --out measurements --repeats 3

Use the desktop Python environment, with PCB_THERMAL_AMGCL_ROOT pointing at
the trusted native build. Only JSON reports are intended for publication.
No project or external board can be selected. The workload timer runs from
engine.run to the returned result and includes the independent residual
observer. Fixture loading, interpreter startup and file I/O are separate.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from runpy import run_path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from . import benchmark_cpu as cpu
else:
    import benchmark_cpu as cpu

require = cpu.hw.require
TEAMS = {'serial': 1, 'multicore': 2, 'fast': 2}
CONTROLS = ('large_board_cpu', 'fast_pulse_cpu', 'fast_auto_step', 'quick_estimate')
LIMITS = ('PCB_THERMAL_CPU_THREADS', 'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT',
          'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS')


def public_input(bench):
    from verify_v24_accuracy import BOARD, BOARD_SHA, MOS, payload

    require(bench.fingerprint(BOARD) == BOARD_SHA, 'Public Gerber digest mismatch')
    smoke = run_path(str(cpu.ROOT/'scripts'/'smoke-exe.py'))
    data = smoke['large_cpu_payload'](bench.intake.archive(BOARD.read_bytes()))
    ref = payload('full', 'fine', None)
    cfg = data['electrical']
    require(data['width'] == data['height'] == 100. and data['cu'] == ref['cu']
            and cfg['ports'] == ref['electrical']['ports'] and data['pth'] and len(data['files']) == 4
            and all(data[k] == ref[k] for k in ('files', 'edge', 'drill'))
            and data['runMode'] == 'pulse' and data['heat'] == 2. and data['cool'] == 0.
            and cfg['current_A'] == 8. and cfg['auto_time_step'] is True
            and cfg['transient_backend'] == 'cpu' and cfg['thermal_mode'] == 'smart'
            and cfg['pixel_mm'] == data['rasterMM'] == .15 and data['copperOnly'] is False,
            'Public VIN fixture or pulse changed')
    data.update(sources=ref['sources'], probes=ref['probes'])
    require(len(data['sources']) == len(data['probes']) == 6, 'Expected six MOS loads')
    for name, source, probe in zip(MOS, data['sources'], data['probes'], strict=True):
        part = data['parts'][name]
        require(source == [name, 1, part['x'], part['y'], 4.5, 4., 1.]
                and probe == ['P_'+name, *source[1:4], 1., 1.], 'Incorrect public MOS load or probe')
    cfg['adaptive_mesh']['solver'] = 'cg'
    return data, BOARD_SHA


def configure_case(data, route, bench):
    """Keep every field other than the four route switches in the physical digest."""
    cfg = data['electrical']
    for name in CONTROLS:
        cfg.pop(name, None)
    common = dict(input_sha256=bench.digest(data), mode=data['runMode'], heat_s=data['heat'],
                  cool_s=data['cool'], steps=data['steps'], ambient_C=data['ambient'],
                  ports=cfg['ports'], sources=data['sources'], probes=data['probes'],
                  current_A=cfg['current_A'], auto_time_step=cfg['auto_time_step'],
                  snapshot_step_s=data['snapshotStep'], mesh_request=cfg['adaptive_mesh'],
                  pixel_mm=cfg['pixel_mm'], electrical_cell_mm=cfg['cell_mm'],
                  cell_mm=data['cell'], cu_um=data['cu'], thickness_mm=data['thick'])
    cfg.update(large_board_cpu=route != 'serial', fast_pulse_cpu=route != 'serial',
               fast_auto_step=route == 'fast', quick_estimate=route == 'fast')
    return common


def observe(stack, bench, row):
    """Measure production solves. Never replace a matrix, acceptance test or backend."""
    import numpy as np
    from verify_v24_accuracy import GATES, fingerprint

    factor = bench.boundaries.FrozenFactor
    original, solve = factor.solve, bench.engine.solve_prepared
    audit = row['audit'] = dict(linear_calls=0, scipy_calls=0, residual_scaled=0.,
                                observer_s=0., methods=Counter(), fallbacks=[],
                                projections=0, max_projection_error_W=0.)
    cg = bench.coupled.JacobiCG.solve
    load = bench.coupling.JouleLoad.__call__

    def joule(*args, **kwargs):
        q, watts = load(*args, **kwargs)
        start = perf_counter()
        error = abs(float(q.sum())-watts)
        require(error <= GATES['projection_W'], 'Joule projection rejected')
        audit['max_projection_error_W'] = max(error, audit['max_projection_error_W'])
        audit['projections'] += 1
        audit['observer_s'] += perf_counter()-start
        return q, watts

    def scipy_cg(*args, **kwargs):
        audit['scipy_calls'] += 1
        return cg(*args, **kwargs)

    def linear(self, matrix, rhs, *args, **kwargs):
        solution = original(self, matrix, rhs, *args, **kwargs)
        start = perf_counter()
        require(self.net.iterative and solution.shape == rhs.shape, 'Expected iterative thermal solve')
        value = float(np.linalg.norm(matrix @ solution-rhs)/(1+np.linalg.norm(rhs)))
        require(math.isfinite(value) and value <= cpu.RESIDUAL_LIMIT, 'Thermal residual rejected')
        audit['residual_scaled'] = max(audit['residual_scaled'], value)
        audit['linear_calls'] += 1
        audit['methods'][self.cg_info.get('method') or 'short_or_jacobi'] += 1
        reason = self.cg_info.get('fallback') or self.budget_fallback
        if reason and reason not in audit['fallbacks']:
            audit['fallbacks'].append(reason)
        audit['observer_s'] += perf_counter()-start
        return solution

    def prepared(data, context, *args, **kwargs):
        start = perf_counter()
        net, circuit = context['net'], context['joule'].circuit
        unit, probes = context['Q_unit_board'], context['W_board']
        require(np.max(abs(unit.sum(axis=0)-1)) <= 1.e-10, 'Unnormalized MOS heat')
        mapping = circuit.mapping
        row['geometry'] = dict(
            dc_sha256=fingerprint(circuit.mask, circuit.pixel_node, circuit.groups, circuit.u,
                                  circuit.v, circuit.r0, circuit.terminals, circuit.injection),
            projection_sha256=fingerprint(mapping.indptr, mapping.indices, mapping.data),
            ports_sha256=fingerprint(unit, probes.indptr, probes.indices, probes.data),
            thermal_sha256=fingerprint(net.K.indptr, net.K.indices, net.K.data, net.C),
            capacity_J_K=float(net.C.sum()), board_rows=int(net.board_size),
            thermal_rows=int(net.K.shape[0]), dc_nodes=int(circuit.dofs))
        audit['observer_s'] += perf_counter()-start
        result = solve(data, context, *args, **kwargs)
        log = result['nonlinear_log']
        cfg = data.get('nonlinear') or {}
        row.update(pulse_hotspot=context['joule'].hotspot, pulse_limit_C=context['joule'].limit)
        # This is the relaxed continuous-load reference. Its nonlinear
        # balance is separate from both the true CG residual and pulse.
        row['steady_reference'] = dict(
            log['steady_reference'], balance_W=result['balance'], residual_W=result['residual_W'],
            tolT_K=cfg.get('tolT', .02), tolP=cfg.get('tolP', .001),
            max_dT_K=log['max_dT_K'], rel_dP_pct=log['rel_dP_pct'],
            v24_balance_limit_W=GATES['balance_W'],
            within_v24_balance=abs(result['balance']) <= GATES['balance_W'],
            within_v24_residual=abs(result['residual_W']) <= GATES['balance_W'], formal_pass=False)
        return result

    stack.enter_context(patch.object(bench.coupling.JouleLoad, '__call__', joule))
    stack.enter_context(patch.object(bench.coupled.JacobiCG, 'solve', scipy_cg))
    stack.enter_context(patch.object(factor, 'solve', linear))
    stack.enter_context(patch.object(bench.engine, 'solve_prepared', prepared))


def native_evidence(route, trial):
    from verify_pcb2_large import check_backend, main_calls

    reason = check_backend(route, 'pulse', [trial])
    require(not reason, reason)
    stats = trial.get('native_amg') or {}
    main = dict(calls=main_calls(stats), team_samples=stats.get('main_team_samples', 0),
                min_observed_threads=stats.get('main_min_observed_threads', 0),
                amg_samples=stats.get('main_amg_samples', 0), short_samples=stats.get('main_short_samples', 0),
                estimate_calls=stats.get('estimate_calls', 0), steady_calls=stats.get('steady_calls', 0))
    if route != 'serial':
        require(stats.get('step_reuse') and stats.get('threads') == stats.get('main_amg_threads')
                == main['min_observed_threads'] == 2 and main['amg_samples'] > 0
                and main['amg_samples']+main['short_samples'] == main['team_samples'] <= main['calls']
                and not any(stats.get(k) for k in ('diagonal_calls', 'short_unavailable', 'chebyshev_fallback')),
                'Expected sampled two-thread AMGCL main steps without CPU fallback')
        require((stats.get('estimate_transient') is True) == (route == 'fast'),
                'Wrong CPU timestep policy')
    return main


def audit_run(row, path, bench, *, tiny=False):
    import numpy as np

    m, audit = row['metrics'], row['audit']
    run, = row['runs']
    trial, = run['trials']
    mesh, = row['meshes']
    policy = row['solver_selection']
    require(policy['requested'] == policy['selected'] == mesh['solver'] == 'cg'
            and not policy.get('budget_fallback') and not audit['fallbacks'], 'Wrong solver or fallback')
    require(row['status'] == ('outside_scope' if tiny else 'measured') and m['resolved']
            and row['large'] is not tiny and m['thermal_mesh'] == 'quadtree',
            row.get('reason') or 'Unresolved or outside benchmark scope')
    require(trial['acceleration']['actual'] == trial['acceleration']['requested'] == 'cpu'
            and audit['projections'] > 0 and audit['linear_calls'] > 0
            and audit['residual_scaled'] <= cpu.RESIDUAL_LIMIT,
            'Missing thermal residual evidence')
    require(all(abs(m[k]) <= bench.METRIC_LIMITS[k] for k in bench.CONSERVATION_LIMITS)
            and abs(m['projected_W']-m['copper_W']) <= 1.e-12, 'Heat or electrical conservation failed')
    require(isinstance(m['exceeded'], bool) and math.isfinite(m['max_drop_mV'])
            and 0. < trial['pre_transient_s'] < row['wall_s']
            and math.isclose(m['sample_s'], row['conditions']['heat_s'], abs_tol=1.e-9),
            'Incomplete steady or pulse endpoint')
    row['main_step_cpu'] = native_evidence(row['route'], trial)
    if row['route'] == 'serial':
        require(audit['scipy_calls'] > 0, 'No SciPy CG solves')
    row['pre_steady_s'] = trial['pre_transient_s']
    row['main_s'] = sum(v for key, v in row['exclusive_wall_s'].items() if key.startswith('main.'))
    row['probe_s'] = sum(v for key, v in row['exclusive_wall_s'].items() if key.startswith('probe.'))
    with np.load(path.with_suffix('.fields.npz'), allow_pickle=False) as fields:
        state, accepted = fields['powered_0'], fields['accepted_0']
        require(state.dtype == np.float64 and state.size == row['geometry']['thermal_rows']
                and np.isfinite(state).all() and len(accepted) == m['substeps_accepted'] > 1
                and np.isfinite(accepted).all() and np.all(accepted[:, 1] > 0)
                and math.isclose(sum(accepted[-1, :2]), m['sample_s'], abs_tol=1.e-9),
                'Missing FP64 native field or accepted steps')
        row['native_peak_C'] = float(state[:row['geometry']['board_rows']].max()+row['conditions']['ambient_C'])


def save(path, row):
    # Preserve the last complete JSON even if the job is stopped mid-write.
    scratch = path.with_suffix('.tmp')
    scratch.write_text(json.dumps(row, allow_nan=False, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    scratch.replace(path)


def worker(path, route, *, tiny=False):
    if __package__:
        from . import app_desktop as app
    else:
        import app_desktop as app
    row = dict(status='running', route=route, team=TEAMS[route], pid=os.getpid(), runtime=cpu.ENVIRONMENT)
    save(path, row)
    try:
        with ExitStack() as stack:
            profile = app.cpu_profile()
            require(profile['threads'] == app._CPU['threads'] == TEAMS[route]
                    and all(int(os.environ[k]) == TEAMS[route] for k in LIMITS), 'CPU team not admitted')
            require(tiny or cpu.ENVIRONMENT == 'windows', 'Native Windows x64 required')
            runtime, _ = cpu.configure_runtime(stack, SimpleNamespace(amgcl_dir=None))
            import benchmark_bldc_pulse as bench
            from verify_pcb2_large import measure

            stack.enter_context(bench.fvm.mkl_threads(profile['threads']))
            hashes = {runtime.name: bench.fingerprint(runtime)} if runtime else {}
            if not tiny:
                hashes['amg_cpu.dll'] = bench.fingerprint(cpu.native_library_path('amg_cpu.dll'))
                data, board = public_input(bench)
            else:
                data, board = bench.smoke(), None
                data.update(heat=.02, cool=0., packages={}, snapshotStep=.01, snapshotMaxFrames=120)
                data['electrical'].update(auto_time_step=True)
                data['electrical'].pop('rise_limit_K', None)
            common = configure_case(data, route, bench)
            row.update(board_sha256=board, cpu_profile=profile, conditions=common, dll_sha256=hashes,
                       switches={name: data['electrical'][name] for name in CONTROLS},
                       request_sha256=bench.digest(data))
            save(path, row)
            observe(stack, bench, row)
            row.update(measure(data, route, path, case_conditions=common))
            row['pardiso'] = bench.fvm.pardiso_stats()
            audit_run(row, path, bench, tiny=tiny)
            row['verified'] = True
    except Exception as exc:
        row.update(status='failed', verified=False, reason=cpu.hw.exception_message(exc)[:500])
    save(path, row)
    return int(not row['verified'])


def launch(path, route, *, tiny=False):
    team = TEAMS[route]
    env = dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_DISABLE_GPU='1', PYTHONHASHSEED='0',
               MKL_DYNAMIC='FALSE', OMP_DYNAMIC='FALSE', **{k: str(team) for k in LIMITS})
    cmd = [sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()),
           '--worker', route, '--out', str(path)]
    if tiny:
        cmd.append('--self-test')
    print(f'{path.name} starting at {team}T', flush=True)
    save(path, dict(status='starting', route=route, team=team))
    start = perf_counter()
    completed = subprocess.run(cmd, env=env)
    row = json.loads(path.read_bytes())
    row['process_wall_s'] = perf_counter()-start
    if completed.returncode or not row.get('verified'):
        row.update(status='failed', verified=False)
        row.setdefault('reason', f'Worker exited with code {completed.returncode}')
    save(path, row)
    print(path.name, row['status'], row.get('wall_s'), row.get('main_step_cpu'), row.get('reason', ''), flush=True)
    return row


def pair(left, right):
    """Pair two admitted worker outputs. The quick estimate changes the time grid."""
    import benchmark_bldc_pulse as bench
    from verify_pcb2_large import compare

    base, test = (json.loads(p.read_bytes()) for p in (left, right))
    require(base['route'] == 'serial' and test['route'] in ('multicore', 'fast'), 'Unexpected pair')
    for key in ('geometry', 'conditions', 'cpu', 'dll_sha256', 'board_sha256'):
        require(base[key] == test[key], f'Changed {key}')
    for r in (base, test):
        require(r['verified'] and r['team'] == TEAMS[r['route']] == r['cpu_profile']['threads']
                and r['runtime'] == 'windows', 'Worker prerequisites not met')
    result = compare(left, right)
    result['files'] = [left.name, right.name]
    result['mode'] = 'quick_estimate' if test['route'] == 'fast' else 'standard'
    result['native_endpoint'] = dict(result['fields'][0]['powered'], rows=base['geometry']['thermal_rows'])
    issues = []
    if result['exceeded'][0] != result['exceeded'][1]:
        issues.append('Changed pulse verdict')
    a, b = (r or {} for r in result['first_exceeded'])
    if bool(a) != bool(b) or any(a.get(k) != b.get(k) for k in ('constraint', 'kind', 'name')):
        issues.append('Changed first crossing')
    if test['route'] == 'multicore':
        if not result['same_accepted_steps']:
            issues.append('Different standard accepted steps')
        for key, value in result['absolute_delta'].items():
            if value > bench.METRIC_LIMITS[key]:
                issues.append(f'Changed {key}')
        if a.get('time_s') is not None and b.get('time_s') is not None:
            if abs(a['time_s']-b['time_s']) > max(a.get('time_tol_s', 1.e-4), b.get('time_tol_s', 1.e-4)):
                issues.append('Crossing outside tolerance')
        elif a.get('time_s') != b.get('time_s'):
            issues.append('Missing first crossing time')
        for key, value in result['fields'][0].items():
            if key != 'steps' and value['max_K'] > bench.FIELD_LIMIT_K:
                issues.append(f'Changed {key} beyond {bench.FIELD_LIMIT_K} K')
    else:
        # A workload ratio with a different time indicator cannot establish
        # an equivalent-step acceleration, even when step counts coincide.
        result['same_step_speedup'] = None
    result['issues'] = issues
    if issues:
        result.update(status='rejected', workload_speedup=None, same_step_speedup=None)
    return result


def order(index):
    routes = list(TEAMS)
    return routes[index:]+routes[:index]


def medians(samples, repeats):
    result = {}
    for route, team in TEAMS.items():
        runs = [s for s in samples if s['route'] == route and s['status'] == 'measured' and s['verified']]
        require(len(runs) == repeats, 'Incomplete measurements')
        result[route] = dict(team=team, repeats=repeats, **{
            k: median(r[k] for r in runs) for k in (
                'wall_s', 'process_wall_s', 'pre_steady_s', 'main_s', 'probe_s', 'peak_rss_bytes')})
    for route in ('multicore', 'fast'):
        result[route]['workload_speedup'] = result['serial']['wall_s']/result[route]['wall_s']
    return result


def benchmark(folder, repeats):
    folder.mkdir(parents=True, exist_ok=False)
    path = folder/'summary.json'
    summary = dict(status='running', fixture='BLDC 100 mm VIN 8 A, six 1 W MOS loads, 2 s',
                   formal_pass=False, repeats=repeats, cpu_profile=cpu.cpu_profile(), samples=[], pairs=[],
                   timing='engine.run including instrumentation. process_wall_s includes startup and archive I/O.',
                   comparison='FP64 endpoint covers every thermal row. Fast mode uses a different time indicator.')
    save(path, summary)
    try:
        require(cpu.ENVIRONMENT == 'windows', 'Native Windows x64 required')
        require(summary['cpu_profile']['threads'] >= 2, 'Two CPU threads not admitted by the desktop policy')
        for i in range(repeats):
            files = {}
            for route in order(i):
                dest = files[route] = folder/f'{i+1}-{route}.json'
                r = launch(dest, route)
                sample = {k: r.get(k) for k in (
                    'route', 'team', 'status', 'verified', 'reason', 'wall_s', 'process_wall_s',
                    'pre_steady_s', 'main_s', 'probe_s', 'peak_rss_bytes', 'steady_reference',
                    'main_step_cpu', 'audit', 'metrics', 'native_peak_C', 'pulse_hotspot',
                    'pulse_limit_C', 'auto_time_step')}
                sample.update(file=dest.name, repetition=i+1)
                summary['samples'].append(sample)
                save(path, summary)
                require(r['verified'], f"{dest.name} failed. {r.get('reason', '')}")
                identity = {key: r[key] for key in ('board_sha256', 'conditions', 'meshes', 'geometry',
                                                    'dll_sha256', 'cpu')}
                require(summary.setdefault('identity', identity) == identity, 'Geometry or hardware changed')
            for route in ('multicore', 'fast'):
                result = pair(files['serial'], files[route])
                summary['pairs'].append(result)
                print(result['mode'], result['native_endpoint'], result['issues'], flush=True)
                save(path, summary)
        require(all(not p['issues'] for p in summary['pairs']), 'Pair failed numerical or event checks')
        summary.update(status='measured', medians=medians(summary['samples'], repeats))
        print(json.dumps(summary['medians']), flush=True)
    except Exception as exc:
        summary.update(status='failed', reason=cpu.hw.exception_message(exc)[:500])
        print(summary['reason'], flush=True)
    save(path, summary)
    return int(summary['status'] != 'measured')


def self_test():
    import benchmark_bldc_pulse as bench

    data, _ = public_input(bench)  # Metadata only. Do not assemble this board in a test.
    shapes = [configure_case(data, r, bench) for r in TEAMS]
    require(shapes[0] == shapes[1] == shapes[2] and shapes[0]['mesh_request']['solver'] == 'cg',
            'Inconsistent public requests')
    require(all(set(order(i)[j] for i in range(3)) == set(TEAMS) for j in range(3)), 'Order did not rotate')
    samples = [dict(route=route, status='measured', verified=True, wall_s=t/threads,
                    process_wall_s=t, pre_steady_s=t, main_s=t, probe_s=t, peak_rss_bytes=t)
               for t in (3, 12, 5) for route, threads in TEAMS.items()]
    result = medians(samples, 3)
    require(result['serial']['wall_s'] == 5 and result['multicore']['workload_speedup'] == 2.,
            'Incorrect medians or workload ratio')
    stats = dict(large_board=True, threads=2, team_source='preconditioner', team_samples=8,
                 min_observed_threads=2, steady_team_samples=3, main_team_samples=5, step_reuse=True,
                 main_min_observed_threads=2, main_amg_threads=2, main_amg_samples=4, main_short_samples=1,
                 steady_calls=3, calls=7, short_calls=1)
    require(native_evidence('multicore', dict(native_amg=stats))['calls'] == 5, 'Steady counted as main')
    for update in (dict(main_min_observed_threads=1), dict(fallback='test'), dict(main_team_samples=0)):
        try:
            native_evidence('multicore', dict(native_amg=dict(stats, **update)))
        except RuntimeError:
            continue
        raise AssertionError('Unverified kernel evidence was accepted')
    with TemporaryDirectory(prefix='public-cpu-') as directory:
        row = launch(Path(directory)/'tiny.json', 'serial', tiny=True)
        require(row['verified'] and row['status'] == 'outside_scope' and row['board_sha256'] is None,
                row.get('reason') or 'Unexpected small-board acceptance')
    print('Public request, serial CG smoke, CPU evidence and rotating order passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--repeats', type=int, choices=(1, 3), default=1)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--worker', choices=TEAMS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if not args.out or args.self_test and args.worker != 'serial':
            parser.error('Invalid worker')
        return worker(args.out, args.worker, tiny=args.self_test)
    if args.self_test:
        if args.out:
            parser.error('--self-test takes no output directory')
        self_test()
        return 0
    if not args.out or args.out.exists():
        parser.error('Choose a new --out directory')
    return benchmark(args.out.resolve(), args.repeats)


if __name__ == '__main__':
    sys.exit(main())
