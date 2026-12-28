"""Windows-only, one fresh process per measurement. No budget overrides.

Run with desktop's Python: -B solver/verify_adaptive_memory.py --cell 1.6
Use --board for the real BLDC fixture (more memory and time); --cg for control.
"""
import argparse
from collections import Counter
import json
import os
import threading
import time
from unittest.mock import patch
import weakref


def payload(args):
    if args.board:
        import verify_gerber
        import verify_stage4_v24 as v
        d = verify_gerber.fixture(v.BOARD.read_bytes(), .15)[0]
        d.update(width=100., height=100., layers=4, cell=2., mode='load')
        e = dict(current_A=10., pixel_mm=.15, cell_mm=2., ports=v.ports('VIN'), alpha_per_K=.00393)
        adaptive = dict(max_level=1, max_extra_level=2)
    else:
        from verify_adaptive import _base_payload
        d = _base_payload(width=160, height=120, cell=args.cell, run_mode='pulse', cu=[35]*4)
        d.update(sources=[['Q', 1, 80, 60, 4, 4, .025]], probes=[['P', 1, 80, 60, 1, 1]])
        e = dict(current_A=2., pixel_mm=.2, cell_mm=1.6, rise_limit_K=15.,
                 rects=[dict(layer=1, x_mm=x, y_mm=60, w_mm=w, h_mm=h)
                        for x, w, h in ((50, 60, 8), (80, 20, 3), (110, 60, 8))],
                 ports=[dict(layer=1, x_mm=x, y_mm=60, w_mm=1.6, h_mm=7.2) for x in (21, 139)])
        adaptive = {}
    adaptive.update(enabled=True, solver='cg' if args.cg else 'auto')
    d.update(runMode='pulse', heat=.008, cool=0., steps=4, fields=False,
             electrical=dict(e, enabled=True, action='coupled', maps=False, adaptive_mesh=adaptive))
    return d


def measure(args):
    import psutil
    import engine
    import progress
    from adaptive.boundaries import FrozenFactor
    from pcbthermal import fvm, memory
    if not fvm.USE_PARDISO or os.name != 'nt':
        raise RuntimeError('requires native Windows MKL Pardiso')
    proc = psutil.Process()
    phases, guards, factors = {}, {}, {}
    ids = weakref.WeakKeyDictionary()
    done = threading.Event()
    lock = threading.Lock()
    stage = 'prepare'
    current = None
    thermal = False
    methods = Counter()
    mib = 2**20

    def sample():
        with lock:
            m = proc.memory_info()
            for record in (phases.setdefault(stage, {}), current):
                if record is not None:
                    for k, value in [('rss', m.rss), ('private', m.private)]:
                        value = round(value/mib, 2)
                        record.setdefault(k+'_start', value)
                        record[k+'_max'] = max(record.get(k+'_max', 0), value)

    def monitor():
        while not done.wait(.02):
            sample()

    def emit(event):
        nonlocal stage
        name = event.get('phase_id')
        if name and name != stage:
            sample()
            stage = name
            sample()

    check = memory.check_desktop_budget
    def budget(name, required, **kwargs):
        ok, info = check(name, required, **kwargs)
        record = guards.setdefault(name, dict(calls=0, rejected=0, max_required=0, min_budget=float('inf')))
        record['calls'] += 1
        record['rejected'] += int(not ok)
        record['max_required'] = max(record['max_required'], round(required/mib, 2))
        record['min_budget'] = min(record['min_budget'], round(info['budget_bytes']/mib, 2))
        if name == 'pre_direct_factor':
            print(name, record, flush=True)
        return ok, info

    solve = FrozenFactor.solve
    def heat(factor, *a, **kw):
        nonlocal thermal
        thermal = True
        try:
            value = solve(factor, *a, **kw)
            method = 'short' if factor.short_step else factor.cg_info.get('method', 'direct')
            methods[stage+':'+method] += 1
            return value
        finally:
            thermal = False

    call = fvm._PyPardisoSolver._call_pardiso
    def observe(solver, matrix, rhs):
        nonlocal current
        if solver.phase not in (11, 22, 33):
            return call(solver, matrix, rhs)
        number = ids.setdefault(solver, len(factors)+1)
        rec = factors.setdefault(number, dict(kind='thermal' if thermal else 'other', n=matrix.shape[0]))
        label = str(solver.phase)
        current = rec.setdefault(label, dict(calls=0))
        current['calls'] += 1
        sample()
        try:
            result = call(solver, matrix, rhs)
            if solver.phase == 11:
                rec['iparm_KiB'] = {i: int(solver.get_iparm(i)) for i in (15, 16, 17)}
            return result
        finally:
            sample()
            current = None

    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    start = time.perf_counter()
    try:
        sample()
        with patch.object(memory, 'check_desktop_budget', budget), patch.object(FrozenFactor, 'solve', heat), \
                patch.object(fvm._PyPardisoSolver, '_call_pardiso', observe), \
                progress.progress_scope(emit), fvm.mkl_threads(8):
            result = engine.run(payload(args))
        sample()
    finally:
        done.set()
        worker.join()
    m = proc.memory_info()
    e = result['electrical']
    assert e['resolved'] and e['thermal_mesh'] == 'quadtree'
    assert 'transient' in phases and 'pre_direct_factor' in guards
    assert any(k.startswith('transient:') for k in methods)
    print(json.dumps(dict(seconds=round(time.perf_counter()-start, 2), nodes=e['adaptive_mesh']['candidate_nodes'],
                          peak_C=e['peak_C'], balance_W=result['transient_balance_W'],
                          peak_rss_MiB=round(m.peak_wset/mib, 2), peak_commit_MiB=round(m.peak_pagefile/mib, 2),
                          methods=methods, stages_MiB=phases, guards_MiB=guards, pardiso=fvm.pardiso_stats()), allow_nan=False))
    for number, rec in factors.items():
        if args.verbose or number == 1 or (rec['kind'] == 'thermal' and number <= 3):
            print('factor', number, json.dumps(rec))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--board', action='store_true')
    group.add_argument('--cell', type=float, default=1.6)
    parser.add_argument('--cg', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    os.environ['PCB_THERMAL_NATIVE_64BIT'] = '1'
    measure(parser.parse_args())
