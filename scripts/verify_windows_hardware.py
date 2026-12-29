"""Run Windows CPU and optional cuDSS checks serially in fresh interpreters.

Use the desktop venv. Optional DLLs are resolved by the existing trusted-root
policies. This entry point never installs libraries or changes desktop limits.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def cpu_result(report):
    if report['runtime_environment'] != 'windows':
        raise ValueError('A native Windows x64 run is required')
    profile = report['profile']
    skipped = {str(n): profile['reason'] for n in (4, 8, 16) if n > profile['threads']}
    return dict(status=report['status'], profile=profile, tested_threads=report['tested_threads'],
                skipped_threads=skipped, summary=report['summary'])


def gpu_result(log, nodes):
    # The verifier prints its final record before raising on a fallback.
    row = json.loads(log.strip().splitlines()[-1])
    stats = row['acceleration']
    if 'fallback' in stats:
        return dict(status='fallback', reason=stats['fallback'], acceleration=stats,
                    stopped_before_cpu_retry=row.get('stopped_before_cpu_retry', False))
    if (row.get('path') != 'native' or row.get('status') != 'passed' or row.get('nodes') != nodes
            or stats.get('actual') not in ('gpu', 'mixed') or stats.get('gpu_calls', 0) <= 0
            or 'cleanup_error' in stats):
        raise ValueError('Missing validated native GPU result')
    return row


def run_case(folder, name, command, *, cpu=False, nodes=None):
    env = dict(os.environ, PYTHONOPTIMIZE='0', PCB_THERMAL_NATIVE_64BIT='1')
    if nodes:
        # Control BLAS variation in the CPU reference. CPU scaling runs keep
        # the caller's thread budget and their own isolated worker settings.
        for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
            env[key] = '1'
    report = folder / (name + '.json')
    if cpu:
        command = [*command, '--report', report]
    print('Running', name, flush=True)
    try:
        log = folder / (name + '.log')
        with log.open('xb') as output, (folder / (name + '.err')).open('xb') as errors:
            p = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-u', *command],
                               cwd=ROOT, env=env, stdout=output, stderr=errors)
        if cpu:
            row = cpu_result(json.loads(report.read_bytes()))
        elif nodes:
            row = gpu_result(log.read_bytes(), nodes)
        else:
            row = dict(status='passed')
        row['exit_code'] = p.returncode
        if p.returncode and row['status'] != 'fallback':
            row['status'] = 'failed'
        return row
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return dict(status='failed', error=str(exc), diagnostics=name + '.err')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New directory for this run')
    parser.add_argument('--repeats', type=int, default=3, help='CPU repeats per team')
    parser.add_argument('--gpu', action='store_true', help='Require native 109662-row GPU validation')
    parser.add_argument('--gpu-board', action='store_true', help='Also require the 637882-row GPU pulse')
    parser.add_argument('--stop-on-gpu-fallback', action='store_true',
                        help='Report main GPU fallback before the CPU retry')
    pulse = parser.add_mutually_exclusive_group()
    pulse.add_argument('--smoke', action='store_true', help='Small CPU pulse')
    pulse.add_argument('--pulse', action='store_true', help='CPU BLDC 8 A 5 s with load focus')
    pulse.add_argument('--request', type=Path, help='Archived CPU pulse input.json')
    args = parser.parse_args(argv)
    if args.stop_on_gpu_fallback and not (args.gpu or args.gpu_board):
        parser.error('--stop-on-gpu-fallback requires --gpu or --gpu-board')
    if args.repeats < 2 or args.out.exists() or (args.request and not args.request.is_file()):
        parser.error('Use a new output directory, at least two repeats and an existing request file')
    folder = args.out.resolve()
    folder.mkdir(parents=True)
    cases = {}
    bench = ['desktop/benchmark_cpu.py', '--repeats', str(args.repeats)]
    cases['grid'] = run_case(folder, 'grid', bench, cpu=True)
    for module in ('gpu_devices', 'transient_backend'):
        cases[module] = run_case(folder, module, [f'solver/verify_{module}.py'])
    if args.gpu or args.gpu_board:
        native = ['solver/verify_gpu_extended.py', '--native']
        if args.stop_on_gpu_fallback:
            native.append('--stop-on-gpu-fallback')
        cases['gpu'] = run_case(folder, 'gpu', native, nodes=109662)
        if args.gpu_board:
            cases['gpu_board'] = (run_case(folder, 'gpu_board', [*native, '--board'], nodes=637882)
                                  if cases['gpu']['status'] == 'passed' else
                                  dict(status='skipped', reason='Native GPU check failed'))
    if args.pulse or args.smoke or args.request:
        options = (['--request', args.request.resolve()] if args.request else
                   ['--smoke'] if args.smoke else ['--pulse', '--load-focus'])
        cases['pulse'] = run_case(folder, 'pulse', [*bench, *options], cpu=True)
    ok = all(case['status'] == 'passed' for case in cases.values())
    result = dict(status='passed' if ok else 'failed', cases=cases)
    with (folder / 'summary.json').open('x', encoding='utf8') as output:
        json.dump(result, output, indent=2, allow_nan=False, ensure_ascii=False)
        output.write('\n')
    print(result['status'], folder / 'summary.json')
    return int(not ok)


if __name__ == '__main__':
    sys.exit(main())
