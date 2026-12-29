"""Repeat the cuDSS/AMGX pulse comparison on one Windows x64 CUDA device."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = 'solver/benchmark_pulse_backends.py'
SMOKE = 'solver/verify_amgx_backend.py'
EVENT = 'solver/verify_gpu_extended.py'
HARDWARE_KEYS = ('device_index', 'device_pci_bus_id', 'device_name', 'total_mib')


def fingerprint(stats, ordinal):
    if stats['device_selection'] != 'explicit' or stats['device_index'] != ordinal:
        raise ValueError('The solver did not bind the explicit CUDA ordinal')
    device = {key: stats[key] for key in HARDWARE_KEYS}
    if not device['device_pci_bus_id'] or not device['device_name'] or device['total_mib'] <= 0:
        raise ValueError('Missing physical GPU identity')
    return device


def require_device(stats, ordinal, expected):
    device = fingerprint(stats, ordinal)
    if expected is not None and device != expected:
        raise ValueError(f'GPU identity changed from {expected} to {device}')
    return device


def json_lines(path):
    with path.open(encoding='utf-8', errors='replace') as log:
        return [json.loads(line) for line in log if line.startswith('{')]


def log_tail(path):
    with path.open('rb') as log:
        log.seek(max(0, path.stat().st_size - 4096))
        return log.read().decode('utf-8', errors='replace').strip()


def failure_reason(data):
    stats = data.get('acceleration') or data.get('transient', {}).get('acceleration', {})
    return (stats.get('fallback') or stats.get('cleanup_error') or data.get('reason')
            or ' | '.join(data.get('issues') or []))


def run_child(folder, name, argv, env, timeout, *, json_report=False):
    row = dict(status='failed', stdout=name + '.log', stderr=name + '.err', command=list(argv))
    if json_report:
        row['report'] = name + '.json'
        argv = [*argv, '--report', folder / row['report']]
    stdout, stderr = (folder / row[key] for key in ('stdout', 'stderr'))
    print('Running', name, flush=True)
    data = {}
    started = perf_counter()
    try:
        with stdout.open('xb') as out, stderr.open('xb') as err:
            completed = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-u', *argv],
                                       cwd=ROOT, env=env, stdout=out, stderr=err, timeout=timeout)
        row.update(exit_code=completed.returncode, process_wall_s=perf_counter() - started)
        if json_report:
            path = folder / row['report']
            if path.is_file():
                parsed = json.loads(path.read_bytes())
                if not isinstance(parsed, dict):
                    raise ValueError('Child report must be a JSON object')
                data = parsed
        elif completed.returncode:
            # The small native verifier writes structured fallback diagnostics.
            data = next((item for item in reversed(json_lines(stdout))
                         if item.get('status') in ('fallback', 'failed')), {})
        if completed.returncode == 0 and (not json_report or data):
            row['status'] = 'completed'
        else:
            row.update(status='fallback' if data.get('status') == 'fallback' else 'failed',
                       reason=(failure_reason(data) or log_tail(stderr) or log_tail(stdout)
                               or f'Child exited with code {completed.returncode} without its report'))
    except subprocess.TimeoutExpired:
        row['reason'] = f'Child exceeded the {timeout:g} s timeout'
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        row['reason'] = f'{type(exc).__name__}: {exc}'
    row.setdefault('process_wall_s', perf_counter() - started)
    if data.get('stopped_before_cpu_retry'):
        row['stopped_before_cpu_retry'] = True
    if stats := data.get('acceleration'):
        row['acceleration'] = stats
    return row, data


def smoke_evidence(folder, row, ordinal):
    stdout = folder / row['stdout']
    sessions = json_lines(stdout)
    if len(sessions) != 2 or 'PASS native AMGX FP64, two sessions, 1024 rows' not in log_tail(stdout):
        raise ValueError('Missing native AMGX FP64 self-check evidence')
    identity = None
    for stats, mode in zip(sessions, ('resetup', 'rebuild')):
        if (stats['amgx_version'] != '2.5.0' or stats['amgx_mode'] != 'dDDI'
                or stats['amgx_reuse'] != mode or 'cleanup_error' in stats):
            raise ValueError(f'AMGX native self-check did not certify {mode}')
        identity = require_device(stats, ordinal, identity)
    row['sessions'] = sessions
    return identity


def event_evidence(folder, row, ordinal, identity, route):
    result, = json_lines(folder / row['stdout'])
    stats = result['acceleration']
    if (result['status'] != 'passed' or result['path'] != 'native' or result['nodes'] != 109662
            or result['candidate']['exceeded'] is not True or not result['candidate']['first_exceeded']
            or stats['actual'] != 'mixed' or not stats['gpu_calls'] or not stats['cpu_calls']
            or 'fallback' in stats or 'cleanup_error' in stats
            or stats.get('gpu_solver', 'cudss') != route):
        raise ValueError(f'Missing native {route} limit-crossing and CPU probe evidence')
    require_device(stats, ordinal, identity)
    row['evidence'] = result


def measurement_evidence(report, row, route, ordinal, identity):
    if (report['status'] != 'measured' or report['native_windows_x64'] is not True
            or report['route'] != route or report['requested_device'] != ordinal):
        raise ValueError(f'Missing native {route} measurement')
    stats = report['transient']['acceleration']
    require_device(stats, ordinal, identity)
    row.update({key: report[key] for key in ('wall_s', 'cpu_s', 'peak_rss_bytes', 'peak_commit_bytes',
                                             'case_sha', 'physical_case_sha256', 'source_sha256',
                                             'meshes', 'metrics', 'host_budgets', 'field_data')})
    row['acceleration'] = stats


def summarize(rounds, routes):
    def statistics(values):
        return dict(median=median(values), min=min(values), max=max(values))

    result = {}
    for route in routes:
        rows = [round_['measurements'][route] for round_ in rounds]
        result[route] = {'runs': len(rows)}
        for key in ('wall_s', 'process_wall_s', 'peak_rss_bytes', 'peak_commit_bytes'):
            result[route][key] = statistics([r[key] for r in rows])
        result[route]['observed_vram_delta_mib'] = statistics([
            r['acceleration']['observed_delta_mib'] for r in rows])
    return result


def write_summary(folder, report):
    pending = folder / 'summary.json.tmp'
    with pending.open('w', encoding='utf-8') as out:
        json.dump(report, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write('\n')
    pending.replace(folder / 'summary.json')


def verify(args, folder, env, result):
    def record(row, evidence, *params):
        if row['status'] == 'completed':
            try:
                output = evidence(*params)
                row['status'] = 'passed'
                return output
            except (KeyError, ValueError, OSError, TypeError, IndexError) as exc:
                row.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
        return None

    def stop(name, row):
        result.update(status='failed', failure=dict(stage=name, reason=row['reason']))
        return 1

    def run(name, argv, json_report=False):
        return run_child(folder, name, argv, env, args.timeout_s, json_report=json_report)

    for name, argv, evidence, route in (
        ('amgx-native', [SMOKE, '--native'], smoke_evidence, None),
        ('cudss-event', [EVENT, '--native', '--stop-on-gpu-fallback'], event_evidence, 'cudss'),
        ('amgx-event', [EVENT, '--native', '--stop-on-gpu-fallback', '--amgx', 'resetup'], event_evidence, 'amgx'),
    ):
        row, _ = run(name, argv)
        result['preflight'][name] = row
        if route is None:
            identity = record(row, evidence, folder, row, args.device)
        else:
            record(row, evidence, folder, row, args.device, identity, route)
        if row['status'] != 'passed':
            return stop(name, row)
        result['device'] = identity
        write_summary(folder, result)

    routes = result['routes']
    baseline = None
    for index in range(args.repeats):
        offset = index % len(routes)
        order = routes[offset:] + routes[:offset]
        round_ = dict(number=index + 1, order=order, measurements={}, comparisons={})
        result['rounds'].append(round_)
        for route in order:
            name = f'round-{index + 1:02d}-{route}'
            argv = [BENCHMARK, '--windows-native', '--route', route, '--pattern', '--mirror']
            if route == 'gpu':
                argv.append('--refine')
            row, capture = run(name, argv, json_report=True)
            round_['measurements'][route] = row
            record(row, measurement_evidence, capture, row, route, args.device, identity)
            if row['status'] != 'passed':
                return stop(name, row)
            write_summary(folder, result)

        files = {route: round_['measurements'][route]['report'] for route in routes}
        cudss = files['gpu']
        if baseline is None:
            baseline = cudss
        pairs = {(baseline, name) for name in files.values() if name != baseline}
        pairs.update((cudss, files[route]) for route in routes if route != 'gpu')
        for number, (left, right) in enumerate(sorted(pairs), 1):
            name = f'round-{index + 1:02d}-pair-{number}'
            row, comparison = run(name, [BENCHMARK, '--windows-native', '--compare',
                                         str(folder / left), str(folder / right)], json_report=True)
            round_['comparisons'][name] = row
            row['pair'] = [left, right]
            if row['status'] != 'completed' or comparison.get('passed') is not True:
                row.update(status='failed', reason=row.get('reason') or failure_reason(comparison)
                           or 'Missing numerical parity result')
                return stop(name, row)
            row['status'] = 'passed'
            write_summary(folder, result)

    result.update(status='passed', medians=summarize(result['rounds'], routes))
    return 0


def native_windows():
    return (sys.platform == 'win32' and ctypes.sizeof(ctypes.c_void_p) == 8
            and platform.machine().lower() in ('amd64', 'x86_64'))


def local_root(value):
    root = Path(value)
    if not root.is_absolute() or root.as_posix().startswith('//'):
        raise argparse.ArgumentTypeError('Specify an absolute local runtime directory')
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='New directory for reports and field archives')
    parser.add_argument('--device', required=True, type=int, help='CUDA ordinal after any CUDA_VISIBLE_DEVICES mask')
    parser.add_argument('--cuda-root', required=True, type=local_root, help='Trusted cuDSS/CUDA runtime root')
    parser.add_argument('--amgx-root', required=True, type=local_root, help='Trusted AMGX runtime directory')
    parser.add_argument('--repeats', type=int, default=3, help='At least three measurements per backend')
    parser.add_argument('--with-rebuild', action='store_true', help='Also measure AMGX rebuild on the full board')
    parser.add_argument('--timeout-s', type=float, default=1200, help='Timeout for each child process')
    args = parser.parse_args(argv)
    if not native_windows():
        parser.error('This acceptance run requires a native Windows x64 interpreter')
    if args.device < 0 or args.repeats < 3:
        parser.error('Provide a nonnegative CUDA ordinal and at least three repeats')
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error('Provide a positive finite timeout')
    if os.getenv('PCB_THERMAL_DISABLE_GPU') == '1':
        parser.error('GPU is disabled by PCB_THERMAL_DISABLE_GPU')
    folder = args.out.resolve()
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        parser.error(f'Cannot create a new output directory: {exc}')

    env = dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_GPU_DEVICE=str(args.device),
               PCB_THERMAL_CUDA_ROOT=str(args.cuda_root), PCB_THERMAL_AMGX_ROOT=str(args.amgx_root),
               PYTHONOPTIMIZE='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    routes = ['gpu', 'amgx', 'amgx-rebuild'] if args.with_rebuild else ['gpu', 'amgx']
    result = dict(status='running', execution='native Windows x64', platform=platform.platform(),
                  routes=routes, repeats=args.repeats, timeout_s=args.timeout_s,
                  requested_device=args.device, cuda_visible_devices=env.get('CUDA_VISIBLE_DEVICES'),
                  cuda_root=str(args.cuda_root), amgx_root=str(args.amgx_root), preflight={}, rounds=[])
    try:
        code = verify(args, folder, env, result)
    except KeyboardInterrupt:
        result.update(status='interrupted', failure=dict(reason='Interrupted by the user'))
        code = 130
    write_summary(folder, result)
    print(result['status'], folder / 'summary.json')
    if result.get('failure'):
        print(result['failure']['reason'], file=sys.stderr)
    return code


if __name__ == '__main__':
    sys.exit(main())
