"""One fresh Windows process per route. Synthetic bare board, no user Gerber."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'solver'))


def main():
    import engine
    from adaptive import native_amg
    from electrical import transient_backend
    from verify_adaptive_memory import payload

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', choices=('cpu', 'gpu', 'auto', 'reject-native', 'reject-gpu', 'reject-both'), required=True)
    parser.add_argument('--heat', type=float, choices=(.008, 2.), default=.008)
    parser.add_argument('--cell', type=float, choices=(.8, 1.6), default=1.6)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = payload(SimpleNamespace(board=False, cg=False, cell=args.cell))
    data.update(heat=args.heat, steps=4 if args.heat == .008 else 12)
    data['nonlinear']['tLimitC'] = 25.02
    cfg = data['electrical']
    cfg.update(solver_policy='auto_fast', thermal_mode='smart', transient_backend='cpu',
               fast_pulse_cpu=args.route != 'gpu', cpu_chebyshev=True, large_board_cpu=args.route != 'gpu',
               auto_cudss=args.route != 'cpu', event_locator='high')
    with ExitStack() as stack:
        if args.route in ('reject-native', 'reject-both'):
            stack.enter_context(patch.object(native_amg, 'FixedAMG',
                                side_effect=RuntimeError('injected native rejection')))
        if args.route in ('reject-gpu', 'reject-both'):
            stack.enter_context(patch.object(transient_backend, '_session',
                                side_effect=RuntimeError('injected GPU rejection')))
        start = perf_counter()
        result = engine.run(data)
        elapsed = perf_counter() - start
    el = result['electrical']
    trial = el['performance']['trials'][0]
    gpu = trial.get('acceleration') or {}
    cpu = trial.get('native_amg') or {}
    log = result['nonlinear_log']['transient']
    record = dict(route=args.route, fixture='verify_adaptive_memory.synthetic', cell_mm=args.cell,
                  pulse_s=args.heat, steps=data['steps'], current_A=cfg['current_A'], elapsed_s=elapsed,
                  auto_plan=el['adaptive_mesh'].get('auto_plan'), resolved=el['resolved'],
                  accepted_steps=trial['accepted_steps'], first_exceeded=el.get('first_exceeded'),
                  peak_C=el['peak_C'], drop_mV=el['max_drop_mV'], copper_W=el['copper_W'],
                  max_balance_W=log['max_balance_W'], cpu_calls=cpu.get('calls', 0),
                  cpu_threads=cpu.get('main_min_observed_threads'), gpu_calls=gpu.get('gpu_calls', 0),
                  native_rejected=gpu.get('native_rejected'), gpu_rejected=gpu.get('fallback'))
    text = json.dumps(record, indent=2, allow_nan=False, default=lambda x: x.item())
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n', encoding='utf-8')
    if not (record['auto_plan'] and el['resolved'] and record['first_exceeded']
            and record['max_balance_W'] < 1e-6):
        raise SystemExit('Missing route, convergence, event or heat balance')
    if args.route in ('gpu','reject-native') and not record['gpu_calls']:
        raise SystemExit('No accepted CUDA calls')
    if args.route == 'cpu' and not record['cpu_calls']:
        raise SystemExit('No accepted native CPU calls')
    if args.route in ('reject-native', 'reject-both') and not record['native_rejected']:
        raise SystemExit('Native rejection not exercised')
    if args.route == 'reject-gpu' and not (record['gpu_rejected'] and record['cpu_calls']):
        raise SystemExit('Expected GPU rejection followed by native CPU')
    if args.route == 'reject-both' and (record['gpu_calls'] or not record['gpu_rejected']):
        raise SystemExit('Dual rejection not exercised')


if __name__ == '__main__':
    main()
