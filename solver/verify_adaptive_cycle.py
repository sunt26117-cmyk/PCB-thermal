"""Verify PyAMG fixed-cycle equivalence. Optionally replay a BLDC K/C/b snapshot."""
import argparse
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from adaptive.boundaries import FrozenFactor, _fixed_v_cycle
from adaptive.coupled import JacobiCG


def hierarchy_for(matrix, steady):
    """Use the production setup for both paths and build each hierarchy only once."""
    factor = FrozenFactor(SimpleNamespace(iterative=True), 0)
    factor.steady_sweeps = steady
    built = []

    def capture(hierarchy):
        built.append(hierarchy)
        return _fixed_v_cycle(hierarchy)

    with patch('adaptive.boundaries._fixed_v_cycle', capture):
        factor._setup_amg(matrix)
    assert factor.cg_info.get('method') == 'amg', factor.cg_info
    hierarchy, = built
    return hierarchy.aspreconditioner(cycle='V'), factor.preconditioner, hierarchy.levels[0].A


def solve(matrix, b, prec, initial=None):
    solver = JacobiCG(matrix, prec)
    start = process_time()
    x = solver.solve(b, initial)
    seconds = process_time()-start
    assert solver.residual <= 1.e-10 * (1+np.linalg.norm(b))
    return x, solver.iterations, solver.residual, seconds


def verify():
    from pyamg.gallery import poisson

    a = poisson((9, 9), format='csr')
    b = np.linspace(-.2, 1., a.shape[0])
    initial = np.linspace(0., .1, a.shape[0])
    for steady in (False, True):
        ref, cycle, finest = hierarchy_for(a, steady)
        # Only one finest-level matrix product inside the V cycle, to
        # compute the residual used for restriction to the next level.
        products = []
        matmul = type(finest).__matmul__

        def count(matrix, vector):
            if matrix is finest:
                products.append(vector.shape)
            return matmul(matrix, vector)

        with patch.object(type(finest), '__matmul__', count):
            cycle @ b
        assert products == [b.shape]
        # Exercise vector and column shapes, a zero load, and repeated calls.
        for rhs in (b, b[:, None], np.zeros_like(b), b[::-1], b):
            original = rhs.copy()
            np.testing.assert_array_equal(cycle @ rhs, ref @ rhs)
            np.testing.assert_array_equal(rhs, original)
        dense = cycle @ np.eye(len(b))
        np.testing.assert_allclose(dense, dense.T, atol=1.e-14, rtol=0.)
        np.linalg.cholesky(dense)

        # Picard may update numerical values while the preconditioner stays fixed.
        for operator in (a, a + sp.diags(np.linspace(.1, .3, len(b)))):
            x, n, r, _ = solve(operator, b, ref, initial)
            y, m, s, _ = solve(operator, b, cycle, initial)
            np.testing.assert_array_equal(y, x)
            assert n == m and s == r

    # An unsupported hierarchy still delegates to its own implementation.
    fallback = object()
    single = SimpleNamespace(levels=[SimpleNamespace(A=a)],
                             aspreconditioner=lambda cycle: fallback if cycle == 'V' else None)
    assert _fixed_v_cycle(single) is fallback
    print('PASS PyAMG V-cycle, both smoothers, symmetry, SPD, operator updates and fallback')


def bldc_snapshot():
    """Build the probe's cold operator and VIN load from the repository fixture."""
    import thermal_ports
    from benchmark_bldc_pulse import reconstructed
    from electrical.coupling import probe_solver
    from electrical.dc import Circuit

    project = reconstructed()
    project['electrical']['adaptive_mesh']['load_focus'] = True
    extend, load = thermal_ports.extend, Circuit.load
    captured = {}

    def matrix(*args, **kwargs):
        result = extend(*args, **kwargs)
        captured.update(k=result[0], c=result[1])
        return result

    def source(*args, **kwargs):
        result = load(*args, **kwargs)
        captured['b'] = result[0]
        return result

    with patch.object(thermal_ports, 'extend', matrix), patch.object(Circuit, 'load', source):
        info = probe_solver(project)
    assert info['mesh'] == 'quadtree' and info['load_focus']['active']
    np.testing.assert_allclose(captured['b'].sum(), info['cold_loss_W'], rtol=0., atol=1.e-12)
    return captured['k'].tocsr(), captured['c'].ravel(), captured['b'].ravel()


def replay(k, c, b):
    from nonlinear_step import _copper_stage

    assert k.shape == (637882, 637882) and k.nnz == 4451486 and len(c) == len(b) == k.shape[0]
    # Three accepted step sizes in the 8 A / 5 s input. Keep the cold
    # projected power fixed; this measures linear solves, not a pulse run.
    for dt in [5*2**i/(511*12) for i in (0, 4, 8)] + [None]:
        a = k if dt is None else _copper_stage(k, c, dt, .5)
        ref, cycle, finest = hierarchy_for(a, steady=dt is None)
        np.testing.assert_array_equal(ref @ b, cycle @ b)
        times = np.empty((3, 2))
        for i in range(3):
            for j in (i % 2, 1-i % 2):
                x, n, r, times[i, j] = solve(a, b, (ref, cycle)[j])
                if not i and not j:
                    expected = x, n, r
                np.testing.assert_array_equal(x, expected[0])
                assert (n, r) == expected[1:]
        t0, t1 = np.median(times, axis=0)
        print(f'dt={dt}, iterations={n}, residual={r:.4g} W, max_delta=0 K, '
              f'CPU={t0:.4f} -> {t1:.4f} s ({t0/t1:.3f}x)', flush=True)
        del ref, cycle, finest, a


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--snapshot', type=Path, help='BLDC folder with K.npz and arrays.npz')
    source.add_argument('--board', action='store_true', help='Rebuild the cold BLDC operator from Gerbers')
    args = parser.parse_args()
    try:
        import pyamg
    except ModuleNotFoundError as exc:
        if exc.name != 'pyamg' or args.snapshot or args.board:
            raise
        print('SKIP optional PyAMG unavailable')
    else:
        verify()
        if args.board:
            replay(*bldc_snapshot())
        elif args.snapshot:
            k = sp.load_npz(args.snapshot/'K.npz').tocsr()
            with np.load(args.snapshot/'arrays.npz', allow_pickle=False) as z:
                replay(k, z['C'].ravel(), z['b'].ravel())
