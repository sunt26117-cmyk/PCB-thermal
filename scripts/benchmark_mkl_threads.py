"""Sweep one Windows EXE in fresh serial workers with the existing CPU policy.

Grid sample:
    py scripts/benchmark_mkl_threads.py --exe PCB.exe --out grid-results
Full PCB2 case, optionally restricted to the best sampled team:
    py scripts/benchmark_mkl_threads.py --exe PCB.exe --board PCB2.zip --teams 4 --out board-results

The supplied EXE must be built with the matching benchmark worker. The first
round is recorded separately. OS and filesystem caches are not flushed.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'solver'))
from pcbthermal.cpu_policy import cpu_profile

TEAMS = (1, 2, 4, 6)


def environment(team):
    env = dict(os.environ, MKL_DYNAMIC='FALSE', OMP_DYNAMIC='FALSE', OMP_NESTED='FALSE')
    # Preserve an explicit ban on active parallel levels.
    env['OMP_MAX_ACTIVE_LEVELS'] = '0' if env.get('OMP_MAX_ACTIVE_LEVELS') == '0' else '1'
    for key in ('PCB_THERMAL_CPU_THREADS', 'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'MKL_NUM_THREADS',
                'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'):
        env[key] = str(team)
    return env


def ranges(values):
    return dict(median=median(values), min=min(values), max=max(values))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def board_evidence(row, expected_sha):
    sample = row['pcb2']
    if row['board_sha256'] != expected_sha:
        raise ValueError('PCB2 file checksum changed')
    for kind in ('thermal', 'electric'):
        domain = sample['backend'][kind]
        if (domain['calls'] <= 0 or domain['calls_by_backend'] != {'pardiso': domain['calls']}
                or domain['fallbacks']):
            raise ValueError(f'{kind} used a different backend')
    schedule = sample['step_sha256']
    steps = sample['transient']['steps']
    if (len(schedule) != 64 or any(c not in '0123456789abcdef' for c in schedule)
            or schedule == hashlib.sha256(b'').hexdigest() or not isinstance(steps, int) or steps < 1):
        raise ValueError('Missing accepted integration steps')
    return dict(step_sha256=schedule, steps=steps, iterations=sample['transient']['iterations'],
                steady_rise_K=sample['steady_reference']['peak_C'] - 25.,
                pulse_rise_K=sample['pulse_peak_C'] - 25.)


def check_physics(reference, current):
    for key in ('step_sha256', 'steps', 'iterations'):
        if current[key] != reference[key]:
            raise ValueError(f'PCB2 {key} changed between workers')
    for key in ('steady_rise_K', 'pulse_rise_K'):
        baseline, value = reference[key], current[key]
        if not (math.isfinite(baseline) and baseline > 0 and math.isfinite(value)
                and abs(value - baseline) <= .01 * baseline):
            raise ValueError(f'PCB2 {key} changed by more than 1 percent of reference rise')


def summarize(rows, teams, board):
    summary = {}
    for team in teams:
        runs = [s['costs'] for s in rows if s['threads'] == team]
        metrics = set.intersection(*(set(run) for run in runs))
        summary[str(team)] = {k: ranges([r[k] for r in runs]) for k in sorted(metrics)}
    metric = 'transient_s' if board else 'workload_s'
    medians = {team: summary[str(team)][metric]['median'] for team in teams}
    best = min(medians.values())
    chosen = min(t for t in teams if medians[t] <= 1.03 * best)
    return summary, dict(scope='PCB2' if board else 'grid screening', metric=metric,
                         threads=chosen, median_s=medians[chosen], fastest_median_s=best,
                         tie_fraction=.03)


def measure(args, team, index, board_sha):
    row_path = args.out / f'round{index}-{team}T.json'
    cmd = [str(args.exe), '--cpu-check', '--worker', 'mixed_pcb2' if args.board else 'direct',
           '--report', str(args.out / 'summary.json'), '--output', str(row_path)]
    if args.board:
        cmd.extend(['--board', str(args.board)])
    env = environment(team)
    start = perf_counter()
    env['PCB_THERMAL_BENCH_START_S'] = str(start)
    completed = subprocess.run(cmd, env=env)
    elapsed = perf_counter() - start
    if not row_path.is_file():
        raise RuntimeError(f'MKL worker produced no report (exit {completed.returncode}). '
                           'Use an EXE built with the matching benchmark worker.')
    row = json.loads(row_path.read_bytes())
    if completed.returncode or row.get('status') != 'passed':
        raise RuntimeError(f'{row_path}: {row.get("error", completed.returncode)}')
    if not (row.get('runtime_environment') == 'windows' and row.get('backend') == 'MKL-Pardiso'
            and row['cpu_profile']['threads'] == team and row['thread_configuration']['affinity']
            and row.get('mkl_pool_limit') == row.get('pardiso_thread_limit') == team
            and row.get('intel_omp_max_active_levels') == [1]
            and row.get('pardiso_phases', {}).get('phase22', {}).get('calls')
            and not row['pardiso']['fallbacks']):
        raise ValueError(f'Unverified Windows MKL configuration: {row_path}')
    costs = dict(process_wall_s=elapsed, startup_to_workload_s=row['startup_to_workload_s'],
                 workload_s=row['wall_s'], peak_rss_bytes=row['peak_rss_bytes'])
    for name, phase in row['pardiso_phases'].items():
        costs[name + '_s'] = phase['seconds']
    evidence = board_evidence(row, board_sha) if args.board else None
    if args.board:
        costs.update({k: row['pcb2'][k] for k in ('build_s', 'steady_s', 'transient_s')})
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in costs.values()):
        raise ValueError(f'Invalid elapsed time or memory measurement: {row_path}')
    if costs['workload_s'] <= 0 or costs['peak_rss_bytes'] <= 0 or (args.board and costs['transient_s'] <= 0):
        raise ValueError(f'Empty workload or memory measurement: {row_path}')
    return dict(threads=team, round=index, worker_report=row_path.name, costs=costs, board_physics=evidence)


def run(args):
    profile = cpu_profile()
    teams = sorted(t for t in args.teams if t <= profile['threads'])
    if not teams:
        raise ValueError(f"No requested team fits {profile['threads']} available threads")
    if os.environ.get('OMP_MAX_ACTIVE_LEVELS') == '0':
        raise ValueError('OMP_MAX_ACTIVE_LEVELS=0 disables the requested parallel sweep')
    args.out.mkdir(parents=True, exist_ok=False)
    executable_sha256 = sha256_file(args.exe)
    board_sha = sha256_file(args.board) if args.board else None
    report = dict(exe=args.exe.name, exe_sha256=executable_sha256, board_sha256=board_sha, cpu_profile=profile,
                  case='PCB2' if args.board else '100000-node grid', teams=teams,
                  skipped=[t for t in args.teams if t not in teams], first_round=[], samples=[])
    for index in range(args.repeats + 1):
        order = teams[index % len(teams):] + teams[:index % len(teams)]
        for team in order:
            print(f'Round {index}, {team} MKL thread(s)', flush=True)
            row = measure(args, team, index, board_sha)
            if args.board:
                if 'physics_reference' not in report:
                    report['physics_reference'] = row['board_physics']
                    report['reference_worker'] = row['worker_report']
                check_physics(report['physics_reference'], row['board_physics'])
            report['first_round' if index == 0 else 'samples'].append(row)
    if sha256_file(args.exe) != executable_sha256:
        raise ValueError('Benchmark executable changed during sweep')
    summary, recommendation = summarize(report['samples'], teams, bool(args.board))
    report['summary'] = summary
    report['recommendation' if args.board else 'grid_candidate'] = recommendation
    (args.out / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--board', type=Path)
    parser.add_argument('--teams', nargs='+', type=int, choices=TEAMS, default=TEAMS)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--out', type=Path, required=True, help='New report directory')
    args = parser.parse_args()
    if sys.platform != 'win32' or args.repeats < 3 or len(set(args.teams)) != len(args.teams):
        parser.error('Use native Windows, distinct teams and at least 3 measured repeats')
    args.exe = args.exe.resolve(strict=True)
    args.board = args.board.resolve(strict=True) if args.board else None
    args.out = args.out.resolve()
    run(args)


if __name__ == '__main__':
    main()
