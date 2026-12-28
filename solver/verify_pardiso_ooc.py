"""Opt-in Windows bench, not a production backend. Run from the repo root.

Default: isolated OOC smoke test. --board adds one BLDC linear system.
"""
import argparse
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch


def capture(path, halo):
    import engine
    import verify_gerber
    import verify_stage4_v24 as v
    from adaptive.boundaries import FrozenFactor
    from pcbthermal import memory
    import scipy.sparse as sp
    import numpy as np

    checks = []
    original = memory.check_desktop_budget

    def check(stage, required, **kw):
        ok, info = original(stage, required, **kw)
        if stage == 'pre_direct_factor':
            checks.append(info)
            print('direct guard', info, flush=True)
            if not ok:
                raise RuntimeError('direct budget rejected; free RAM or reduce --halo')
        return ok, info

    class Captured(Exception):
        pass

    def intercept(self, matrix, rhs, signature, initial=None):
        assert checks and not self.border and self.net.iterative
        n = matrix.shape[0]
        if n < 100000:
            raise RuntimeError('too small for AMG')
        sp.save_npz(path/'matrix.npz', matrix.tocsr(), compressed=False)
        np.savez(path/'inputs.npz', rhs=rhs.ravel(), initial=np.zeros(n) if initial is None else initial.ravel(),
                 nl=self.net.nl, required=checks[-1]['required_bytes'])
        print('captured', n, matrix.nnz, flush=True)
        raise Captured

    d = verify_gerber.fixture(v.BOARD.read_bytes(), .15)[0]
    d.update(width=100., height=100., layers=4, cell=2., runMode='steady', heat=1., cool=0.,
             steps=2, mode='load', fields=False)
    d['electrical'] = dict(enabled=True, action='coupled', current_A=10., pixel_mm=.15,
                           cell_mm=2., ports=v.ports('VIN'), maps=False, alpha_per_K=.00393,
                           adaptive_mesh=dict(enabled=True, max_level=1, max_extra_level=2, halo=halo, solver='cg'))
    with patch.object(memory, 'check_desktop_budget', check), patch.object(FrozenFactor, 'solve', intercept):
        try:
            engine.run(d)
        except Captured:
            return
    raise RuntimeError('no quadtree solve')


def run(path, mode):
    import numpy as np
    import scipy.sparse as sp
    import psutil
    from pcbthermal import fvm, memory
    from adaptive.boundaries import FrozenFactor
    from types import SimpleNamespace
    if mode == 'smoke':
        line = sp.diags([-1., 2.1, -1.], [-1, 0, 1], shape=(160, 160))
        matrix = sp.kronsum(line, line, format='csr')
        rhs = np.ones(matrix.shape[0])
        nl, required = 1, 0
    else:
        matrix = sp.load_npz(path/'matrix.npz')
        with np.load(path/'inputs.npz') as data:
            rhs, initial = data['rhs'], data['initial']
            nl, required = int(data['nl']), int(data['required'])
    n = len(rhs)
    proc = psutil.Process()
    if mode != 'cg':
        est = memory.estimate_bytes('fvm', n, max(1, n//nl))
        for stage, size in [('pre_direct_factor', required), ('factor_cache', est)]:
            ok, info = memory.check_desktop_budget(stage, size)
            if not ok:
                raise RuntimeError(info)
        if shutil.disk_usage('.').free < max(8*2**30, 3*est):
            raise RuntimeError('low disk space')
    start_rss = proc.memory_info().rss
    writes = proc.io_counters().write_bytes
    with fvm.mkl_threads(8):
        t = time.perf_counter()
        if mode == 'cg':
            factor = FrozenFactor(SimpleNamespace(iterative=True), None)
            try:
                x = factor.solve(matrix, rhs, None, initial)
                elapsed = time.perf_counter()-t
                print('CG', factor.cg_iterations, factor.cg_info, flush=True)
                assert factor.cg_info['method'] == 'amg'
            finally:
                factor.close()
        else:
            upper, _ = fvm._upper_canonical(matrix, 2)
            solver = fvm._PyPardisoSolver(mtype=2)
            init = solver.libmkl.pardisoinit
            kind = ctypes.c_int32(2)
            init(ctypes.c_void_p(solver.pt.ctypes.data), ctypes.byref(kind), ctypes.c_void_p(solver.iparm.ctypes.data))
            solver.set_iparm(1, 1)
            ooc = mode != 'ram'
            solver.set_iparm(60, 2 if ooc else 0)
            try:
                files = 0
                for step, phase in enumerate((11, 22, 33, 33)):
                    solver.set_phase(phase)
                    t0 = time.perf_counter()
                    result = solver._call_pardiso(upper, rhs)
                    end = time.perf_counter()
                    if step == 2:
                        x = result.copy()
                        elapsed = end-t
                    if phase == 11:
                        print('analysis iparm KiB', {i: int(solver.get_iparm(i)) for i in (15, 16, 17, 63)})
                    files = max(files, sum(p.stat().st_size for p in Path.cwd().iterdir() if p.is_file()))
                    print(mode, phase, round(end-t0, 4), 'iparm60', solver.get_iparm(60),
                          'max observed files MiB', round(files/2**20, 2), flush=True)
                if ooc and (not files or solver.get_iparm(60) != 2):
                    raise RuntimeError('OOC not confirmed')
            finally:
                solver.free_memory(everything=True)
            if any(Path.cwd().iterdir()):
                raise RuntimeError('scratch files left after phase -1')
    residual = np.linalg.norm(matrix @ x-rhs)
    assert np.isfinite(residual) and residual <= 1e-10*(1+np.linalg.norm(rhs))
    print(mode, 'cold_s', round(elapsed, 3), 'residual', residual, 'initial/peak MiB',
          round(start_rss/2**20), round(proc.memory_info().peak_wset/2**20),
          'process writes MiB', round((proc.io_counters().write_bytes-writes)/2**20, 2), flush=True)
    if mode == 'cg':
        np.save(path/'cg.npy', x)
    elif mode != 'smoke':
        delta = np.max(np.abs(x-np.load(path/'cg.npy')))
        print('max delta K', delta)
        assert delta < 1e-6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board', action='store_true')
    parser.add_argument('--halo', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='ooc-', dir=Path.cwd()) as tmp:
        root = Path(tmp)
        for mode in (['smoke', 'capture', 'cg', 'ram', 'ooc'] if args.board else ['smoke']):
            folder = root/mode
            folder.mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith('MKL_PARDISO_OOC')}
            env.update(PCB_THERMAL_NATIVE_64BIT='1', MKL_NUM_THREADS='8', OMP_NUM_THREADS='8',
                       MKL_PARDISO_OOC_MAX_CORE_SIZE='512', MKL_PARDISO_OOC_PATH=str(folder))
            cmd = [sys.executable, '-B', '-u', '-X', 'utf8', str(Path(__file__).resolve()), '--worker', mode, str(args.halo)]
            subprocess.run(cmd, cwd=folder, env=env, timeout=180, check=True)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--worker':
        root = Path.cwd().parent
        mode = sys.argv[2]
        if not root.name.startswith('ooc-') or Path.cwd().name != mode or any(Path.cwd().iterdir()):
            raise RuntimeError('worker requires isolated empty scratch directory')
        if mode == 'capture':
            capture(root, int(sys.argv[3]))
        else:
            run(root, mode)
    else:
        main()
