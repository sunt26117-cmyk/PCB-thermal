"""Verify Pardiso symbolic analysis reuse on a dynamically changing thermal matrix.

Runs the same nonlinear pulse twice in one process: first with `reuse` removed,
then with the production path.  Requires the native 64-bit MKL Pardiso build;
other environments skip because SuperLU has no symbolic phase to reuse.
"""
import os
import time

import numpy as np

import engine
from pcbthermal import fvm
from verify_adaptive import coupled_payload


def run(no_reuse):
    original = fvm.lu_factor

    def wrapped(matrix, **kwargs):
        reuse = kwargs.pop('reuse', None)
        if no_reuse:
            if reuse is not None:
                fvm._close_factor(reuse)
            return original(matrix, **kwargs)
        return original(matrix, reuse=reuse, **kwargs)

    fvm.lu_factor = wrapped
    try:
        data, _ = coupled_payload(False, 'pulse', cell=.2, layers=2)
        data.update(nonlinear=dict(enabled=True, autoNaturalConv=True), fields=False)
        before = fvm.pardiso_stats()
        start = time.perf_counter()
        result = engine.run(data)
        after = fvm.pardiso_stats()
        stats = {key: after[key] - before[key] for key in before}
        return result, stats, time.perf_counter() - start
    finally:
        fvm.lu_factor = original


def main():
    if os.environ.get('PCB_THERMAL_NATIVE_64BIT') != '1' or not fvm.USE_PARDISO:
        print('CPU symbolic-reuse verification skipped: native 64-bit Pardiso unavailable')
        return
    without, no_reuse_stats, no_reuse_s = run(True)
    with_reuse, reuse_stats, reuse_s = run(False)
    assert no_reuse_stats['symbolic_reuses'] == 0
    assert reuse_stats['symbolic_reuses'] > 0
    assert reuse_stats['symbolic_runs'] < no_reuse_stats['symbolic_runs']
    assert reuse_stats['numerical_runs'] == no_reuse_stats['numerical_runs']
    assert with_reuse['electrical']['resolved'] and without['electrical']['resolved']
    assert abs(with_reuse['electrical']['peak_C'] - without['electrical']['peak_C']) < 1e-9
    np.testing.assert_allclose(with_reuse['z'], without['z'], atol=1e-9, rtol=0)
    np.testing.assert_allclose(with_reuse['t'], without['t'], atol=1e-12, rtol=0)
    print('CPU symbolic reuse OK', dict(no_reuse_s=round(no_reuse_s, 2), reuse_s=round(reuse_s, 2),
                                        no_reuse=no_reuse_stats, reuse=reuse_stats))


if __name__ == '__main__':
    main()
