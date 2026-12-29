"""Offline Windows cuDSS replay, never used for production routing.

Default: 109k fixture. --board: experimental BLDC above production's 500k cap.
Set PCB_THERMAL_CUDA_ROOT to the trusted CUDA runtime directory.
--pulse runs two complete 8 ms solves instead of isolated matrix replays.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

CASES = ('pre_steady', 'short', 'long')


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def budget(n, nnz, board):
    from pcbthermal import memory
    require(100000 <= n <= (700000 if board else 500000) and 0 < nnz <= 6000000, 'outside benchmark limits')
    ok, info = memory.check_desktop_budget('adaptive_gpu_replay', 512*2**20 + 160*(nnz+n))
    require(ok, str(info))


def vector(value, n):
    a = np.asarray(value)
    require(a.shape in ((n,), (n, 1)) and a.dtype == np.float64 and np.isfinite(a).all(), 'invalid vector')
    return np.ascontiguousarray(a.reshape(n))


def errors(matrix, x, rhs):
    require(x.shape == rhs.shape == (matrix.shape[0],), 'invalid residual shapes')
    r = matrix @ x - rhs
    scaled = np.linalg.norm(r)/(1+np.linalg.norm(rhs))
    require(scaled <= 1e-10, 'scaled residual rejected')
    return dict(l1_W=float(np.linalg.norm(r, 1)), l2_W=float(np.linalg.norm(r)), scaled=float(scaled))


def capture(folder, board):
    import engine
    import progress
    from adaptive.boundaries import FrozenFactor
    from nonlinear_step import PicardStepper
    from pcbthermal import fvm
    from verify_adaptive_memory import payload
    from types import SimpleNamespace
    stage = None
    step = None
    seen = set()
    cpu, solve = PicardStepper._cpu_solve, FrozenFactor.solve

    def emit(event):
        nonlocal stage
        stage = event.get('phase_id')

    def main_step(self, matrix, rhs, border, factor_scale, signature, initial):
        nonlocal step
        step = None if self._probing or border else factor_scale
        try:
            return cpu(self, matrix, rhs, border, factor_scale, signature, initial)
        finally:
            step = None

    def record(self, matrix, rhs, signature, initial=None):
        case = None
        if stage == 'pre_steady' and step is None:
            case = stage
        elif stage == 'transient' and step is not None:
            case = 'short' if step[0]*step[1] <= 5e-4 else 'long'
        if not case or case in seen:
            return solve(self, matrix, rhs, signature, initial)
        require(self.net.iterative and not self.border, 'expected unbordered CG')
        n = matrix.shape[0]
        budget(n, matrix.nnz, board)
        x0 = np.zeros(n) if initial is None else vector(initial, n).copy()
        b = vector(rhs, n).copy()
        count = self.cg_iterations
        t = perf_counter()
        result = solve(self, matrix, rhs, signature, initial)
        elapsed = perf_counter()-t
        x = vector(result, n)
        meta = dict(case=case, n=n, nnz=matrix.nnz, step=step, cpu_s=elapsed,
                    method='short_jacobi' if self.short_step else self.cg_info.get('method'),
                    fallback=self.cg_info.get('fallback'), iterations=self.cg_iterations-count,
                    cpu_error=errors(matrix, x, b), outside_production_size=n > 500000)
        print(json.dumps(meta, allow_nan=False), flush=True)
        sp.save_npz(folder/(case+'.npz'), matrix, compressed=False)
        np.savez(folder/(case+'-vectors.npz'), rhs=b, initial=x0, cpu=x)
        (folder/(case+'.json')).write_text(json.dumps(meta), encoding='utf8')
        seen.add(case)
        return result

    data = payload(SimpleNamespace(board=board, cg=True, cell=1.6))
    with patch.object(PicardStepper, '_cpu_solve', main_step), patch.object(FrozenFactor, 'solve', record), \
            progress.progress_scope(emit), fvm.mkl_threads(8):
        result = engine.run(data)
    require(result['electrical']['resolved'] and seen == set(CASES), f'incomplete capture: {seen}')


def replay(folder, case, board):
    from electrical.cudss_backend import Session
    from verify_gpu_devices import verify_vram_stats
    meta = json.loads((folder/(case+'.json')).read_text(encoding='utf8'))
    n, nnz = meta['n'], meta['nnz']
    budget(n, nnz, board)
    matrix = sp.load_npz(folder/(case+'.npz'))
    require(matrix.shape == (n, n) and matrix.nnz == nnz and matrix.dtype == np.float64
            and np.isfinite(matrix.data).all(), 'invalid matrix')
    matrix.check_format(full_check=True)
    with np.load(folder/(case+'-vectors.npz'), allow_pickle=False) as z:
        b, cpu, initial = [vector(z[k], n) for k in ('rhs', 'cpu', 'initial')]
    errors(matrix, cpu, b)
    stats = {key: dict(factors=0, reuse=0, max_l1_W=0.) for key in ('main', 'probe')}
    budget(n, nnz, board)
    t = perf_counter()
    session = Session(stats)
    times = dict(init_s=perf_counter()-t)
    try:
        for key in ('first_s', 'same_rhs_s'):
            t = perf_counter()
            y = session.solve(matrix, b, False)
            times[key] = perf_counter()-t
            y = vector(y, n)
            residual = errors(matrix, y, b)
            delta = float(np.max(np.abs(y-cpu)))
            require(delta < 1e-6, f'CPU/GPU delta {delta} K')
            require(stats['main']['factors'] == 1 and stats['main']['reuse'] == int(key == 'same_rhs_s'), 'bad reuse')
            print(json.dumps(dict(case=case, timing=key, gpu_error=residual, max_delta_K=delta)), flush=True)
    finally:
        session.close()
        print(json.dumps(dict(case=case, stats=stats, **times)), flush=True)
    require('cleanup_error' not in stats, 'GPU cleanup failed')
    verify_vram_stats(stats)


def pulse(folder, mode, board):
    from collections import Counter
    from types import SimpleNamespace
    import engine
    import progress
    from adaptive.boundaries import FrozenFactor
    from electrical.coupling import JouleLoad
    from electrical.cudss_backend import Session
    from nonlinear_step import PicardStepper
    from pcbthermal import fvm
    from verify_adaptive_memory import payload

    session = None
    stage = None
    main_step = False
    stats = {key: dict(factors=0, reuse=0, max_l1_W=0.) for key in ('main', 'probe')}
    counts, seconds = Counter(), Counter()
    frames = []
    cpu, solve, save = PicardStepper._cpu_solve, FrozenFactor.solve, JouleLoad.capture

    def emit(event):
        nonlocal stage
        stage = event.get('phase_id')

    def step(self, *a, **kw):
        nonlocal main_step
        main_step = self._cache_adaptive_matrix and not self._probing
        try:
            return cpu(self, *a, **kw)
        finally:
            main_step = False

    def route(self, matrix, rhs, signature, initial=None):
        nonlocal session
        if stage == 'transient' and not main_step:
            counts['cpu_probe_or_ineligible'] += 1
            return solve(self, matrix, rhs, signature, initial)
        require(stage in ('transient', 'pre_steady') and self.net.iterative and not self.border
                and not self.net.boundary.variable and self.net.boundary.law is None, 'ineligible operator')
        n = matrix.shape[0]
        budget(n, matrix.nnz, board)
        b = vector(rhs, n)
        start = perf_counter()
        if mode == 'gpu':
            if session is None:
                session = Session(stats)
            x = vector(session.solve(matrix, b, False), n)
        else:
            x = vector(solve(self, matrix, rhs, signature, initial), n)
        seconds[stage] += perf_counter()-start
        counts[stage] += 1
        errors(matrix, x, b)
        return x.reshape(rhs.shape)

    def snapshot(self, state, time, aux, powered):
        if not frames:
            mesh = self.net.mesh
            np.savez(folder/(mode+'-mesh.npz'), origin=mesh.origin, size=mesh.size, pitch=mesh.pitch)
        np.save(folder/f'{mode}-{len(frames)}.npy', state)
        frames.append(float(time))
        return save(self, state, time, aux, powered)

    data = payload(SimpleNamespace(board=board, cg=True, cell=1.6))
    start = perf_counter()
    try:
        with patch.object(PicardStepper, '_cpu_solve', step), patch.object(FrozenFactor, 'solve', route), \
                patch.object(JouleLoad, 'capture', snapshot), progress.progress_scope(emit), fvm.mkl_threads(8):
            r = engine.run(data)
    finally:
        if session is not None:
            session.close()
    elapsed = perf_counter()-start
    e = r['electrical']
    require(e['resolved'] and e['thermal_mesh'] == 'quadtree' and frames and counts['pre_steady']
            and counts['transient'] and 'cleanup_error' not in stats, 'incomplete pulse or cleanup failed')
    if mode == 'gpu':
        from verify_gpu_devices import verify_vram_stats
        require(stats['main']['factors'] + stats['main']['reuse'] == counts['pre_steady'] + counts['transient'],
                'GPU calls missing')
        verify_vram_stats(stats)
    summary = dict(mode=mode, elapsed_s=elapsed, calls=counts, solve_s=seconds, stats=stats,
                   nodes=e['adaptive_mesh']['candidate_nodes'], frames=frames, peak=e['peak_C'],
                   peak_s=r['transient_board_peak_s'], balance=r['transient_balance_W'],
                   steps=e['substeps_accepted'], event=e['first_exceeded'], probes=r['z'])
    text = json.dumps(summary, allow_nan=False)
    print(text, flush=True)
    (folder/(mode+'.json')).write_text(text, encoding='utf8')


def compare(folder):
    a, b = [json.loads((folder/(mode+'.json')).read_text(encoding='utf8')) for mode in ('cpu', 'gpu')]
    with np.load(folder/'cpu-mesh.npz') as x, np.load(folder/'gpu-mesh.npz') as y:
        for name in ('origin', 'size', 'pitch'):
            np.testing.assert_array_equal(x[name], y[name])
    for key in ('frames', 'steps', 'nodes', 'event', 'peak_s'):
        require(a[key] == b[key], 'mismatch: '+key)
    for key in ('peak', 'probes'):
        np.testing.assert_allclose(a[key], b[key], atol=1e-6, rtol=0)
    require(max(abs(a['balance']), abs(b['balance'])) < 1e-8, 'energy error')
    delta = 0.
    for i in range(len(a['frames'])):
        x, y = [np.load(folder/f'{mode}-{i}.npy') for mode in ('cpu', 'gpu')]
        require(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), 'invalid field')
        delta = max(delta, float(np.max(np.abs(x-y))))
    require(delta < 1e-6, 'field mismatch')
    print('max accepted state delta K', delta, 'instrumented speedup', a['elapsed_s']/b['elapsed_s'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', action='store_true')
    parser.add_argument('--pulse', action='store_true')
    parser.add_argument('--worker', choices=('cpu', 'gpu', 'capture', *CASES), help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(sys.platform == 'win32' and np.dtype(np.intp).itemsize == 8 and
            os.getenv('PCB_THERMAL_DISABLE_GPU') != '1', 'requires Windows x64 and enabled GPU')
    if args.worker:
        root = Path.cwd()
        require(root.name.startswith('tree-gpu-') and os.getenv('PCB_THERMAL_NATIVE_64BIT') == '1', 'worker environment')
        if args.worker in ('cpu', 'gpu'):
            pulse(root, args.worker, args.board)
        elif args.worker == 'capture':
            require(not any(root.iterdir()), 'expected empty capture directory')
            capture(root, args.board)
        else:
            replay(root, args.worker, args.board)
        return
    from electrical.cudss_backend import libraries
    libraries()
    require(shutil.disk_usage('.').free > 2**31, 'insufficient scratch space')
    with tempfile.TemporaryDirectory(prefix='tree-gpu-', dir=Path.cwd()) as tmp:
        for case in (('cpu', 'gpu') if args.pulse else ('capture', *CASES)):
            cmd = [sys.executable, '-B', '-u', '-X', 'utf8', str(Path(__file__).resolve()), '--worker', case]
            if args.board:
                cmd.append('--board')
            subprocess.run(cmd, cwd=tmp, env=dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1'), timeout=360, check=True)
        if args.pulse:
            compare(Path(tmp))


if __name__ == '__main__':
    main()
