"""Exercise adaptive CPU memory recovery without exhausting workstation RAM."""
import argparse
from contextlib import closing
import ctypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse
from adaptive import native_amg
from adaptive.boundaries import FrozenFactor
from pcbthermal import memory
from pcbthermal.native_raster import thread_budget


def run(lib, border):
    n = 100000
    a = sparse.diags([-1., 4., -1.], [-1, 0, 1], shape=(n, n), format='csr')
    if border:
        b = sparse.coo_matrix(([-.125]*border, (np.arange(border), np.arange(border))),
                              shape=(n, border)).tocsr()
        a = sparse.bmat([[a, b], [b.T, 2.*sparse.eye(border)]], format='csr')
    exact = np.cos(np.arange(n+border) * .01) + 1.
    rhs = a @ exact
    stats = dict(threads=8, calls=0, setups=0, chebyshev=True)
    if border:
        stats['schur_border'] = border
    phases = []
    real = memory.check_desktop_budget
    def check(stage, required):
        ok, details = real(stage, required)
        if low and stage in ('amg_reuse', 'amg_recovery'):
            return False, dict(details, budget_bytes=0)
        return ok, details
    with patch.object(native_amg, '_load_library', return_value=lib), \
            patch.object(memory, 'check_desktop_budget', side_effect=check), \
            closing(FrozenFactor(SimpleNamespace(iterative=True), border)) as f:
        f.native_stats = stats
        err = 0.
        for low in (False, True, False, True, False, False, False):
            x = f.solve(a, rhs, None)
            phases.append(f.native is not None)
            err = max(err, float(np.max(abs(x-exact))))
            assert np.linalg.norm(rhs - a@x) < 1.e-10 * (1 + np.linalg.norm(rhs))
            if f.native is not None:
                assert f.preconditioner is None
        assert phases == [True, False, False, False, False, True, True], (phases, stats)
        assert err < 1e-8 and stats['memory_pauses'] == stats['memory_resumes'] == 1
        assert 'fallback' not in stats and stats['setups'] == 2
        print('PASS border', border, 'native', phases, 'max K error', err, 'setups', stats['setups'])


def transient_recovery(lib):
    # Exercise the actual adaptive dispatch. Force only budget denials, never
    # grant allocations when the workstation's real budget check says no.
    n = 100000
    a = sparse.diags([-1., 3., -1.], [-1, 0, 1], shape=(n, n), format='csr')
    exact = 1. + np.sin(np.arange(n)*.017)
    stats = dict(threads=8, calls=0, setups=0, variable_copper=True)
    methods = []
    budget = memory.check_desktop_budget
    def check(stage, required):
        ok, info = budget(stage, required)
        if stage in deny:
            return False, dict(info, budget_bytes=0)
        return ok, info
    with patch.object(native_amg, '_load_library', return_value=lib), \
            patch.object(memory, 'check_desktop_budget', side_effect=check), \
            closing(FrozenFactor(SimpleNamespace(iterative=True), 0)) as f, \
            patch.object(f, '_cg_once', side_effect=AssertionError('unexpected serial fallback')):
        f.native_stats = stats
        f.transient_copper = True
        for step, deny in enumerate(((), ('amg_reuse',), ('amg_recovery',), (), ())):
            # Each call sees a distinct current matrix and nonzero seed.
            matrix = a + sparse.eye(n, format='csr') * (.01*step)
            rhs = matrix @ exact
            x = f.solve(matrix, rhs[:, None], None, exact[:, None]*.1)
            methods.append(f.cg_info['method'])
            assert np.max(abs(x.ravel()-exact)) < 1.e-8
            assert np.linalg.norm(rhs-matrix @ x.ravel()) < 1.e-10*(1+np.linalg.norm(rhs))
        assert methods == ['amgcl', 'diagonal_omp', 'diagonal_omp', 'diagonal_omp', 'amgcl']
        assert stats['diagonal_calls'] == 3 and stats['memory_resumes'] == 1
        assert not stats.get('diagonal_active') and not stats.get('fallback')
        deny = ('diagonal_cg',)
        try:
            native_amg.solve_diagonal(a, rhs, None, 8)
        except MemoryError:
            pass
        else:
            raise AssertionError('diagonal workspace must respect the guard')
        print('PASS changing copper', methods, 'budget denial and recovery')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dll', type=Path, required=True)
    args = parser.parse_args()
    lib = native_amg._bind(ctypes.CDLL(str(args.dll.resolve(strict=True)), winmode=0x1100))
    assert [thread_budget(8, 100, 100 + (m << 20)) for m in (16, 7, 2, 0)] == [8, 4, 2, 1]
    try:
        thread_budget(8, 101, 100)
    except MemoryError:
        pass
    else:
        raise AssertionError('must not waive the shared memory limit')
    for border in (0, 1, 3):
        run(lib, border)
    if hasattr(lib, 'solve_diagonal'):
        transient_recovery(lib)
