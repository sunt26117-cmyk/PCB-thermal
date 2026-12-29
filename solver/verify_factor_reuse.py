"""Exercise FP64 iterative corrections and recovery with a host factor.

No CUDA installation required. For real GPU and CPU event parity also run
verify_accel_parity.py --native --refine on the Windows desktop.
"""
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from electrical import cudss_backend as gpu, transient_backend as policy
from verify_gpu_extended import HostSlot, emulate, request


class CorrectableSlot(HostSlot):
    inject = None

    def solve(self, matrix, rhs, probe, *, stage=None):
        assert not probe and not self.closed
        return gpu.Slot.solve(self, matrix, rhs, self.stats['main'], stage=stage)

    def _factored_solve(self, b):
        if self.inject is not None:
            bad, self.inject = self.inject, None
            if isinstance(bad, Exception):
                raise bad
            return np.full_like(b, bad)
        return super()._factored_solve(b)


def check_route():
    with emulate(CorrectableSlot) as create:
        for extra in (dict(transient_backend='auto'), dict(quadtree_gpu_extended=False),
                      dict(quadtree_amgx=True), dict(transient_backend='cpu')):
            backend = policy.TransientBackend(request(cudss_refine_reuse=True, **extra), True, quadtree=True)
            assert not backend.enabled and not backend.stats.get('cudss_refine_reuse')
        bad = policy.TransientBackend(request(quadtree_amgx=True, amgx_reuse='bad'), True, quadtree=True)
        assert not bad.enabled and bad.stats['fallback'] == 'invalid_amgx_reuse'
        for flag in (False, 'true', 1, None):
            d = request(cudss_refine_reuse=flag, quadtree_amgx=flag)
            backend = policy.TransientBackend(d, True, quadtree=True)
            assert backend.enabled and not backend.stats.get('cudss_refine_reuse')
            assert 'gpu_solver' not in backend.stats
        create.assert_not_called()


def check_symmetry():
    m = sp.diags([[-1.]*5, [3.]*6, [-1.]*5], [-1, 0, 1], format='csr')
    flags = dict(cache_gpu_symmetry=True)
    cache = gpu.SymmetryIndex(flags)
    stats = {}
    cache.check(m, stats)
    assert stats['symmetry_hits'] == 1 and stats['symmetry_index_bytes'] == 5 * 8
    # Both directions are checked, and a non-identical pair goes through
    # precisely the original tolerance, including tiny rounding differences.
    for i, j in ((1, 2), (4, 3)):
        for offset in (5e-14, 2e-13):
            m[i, j] = -1. + offset
            if offset < 1e-13:
                cache.check(m, stats)
            else:
                with np.testing.assert_raises_regex(RuntimeError, 'non-SPD'):
                    cache.check(m, stats)
            m[i, j] = -1.
    assert stats['symmetry_hits'] == 1
    m[0, 0] = -1.
    with np.testing.assert_raises_regex(RuntimeError, 'non-SPD'):
        cache.check(m, stats)
    m[0, 0] = 3.
    # A one-way explicit zero is numerically symmetric but has no bijection.
    z = sp.csr_matrix(([2., 0., 2.], [0, 1, 1], [0, 2, 3]), shape=(2, 2))
    invalid = gpu.SymmetryIndex(flags)
    invalid.check(z, {})
    assert invalid.pairs is None and not invalid.enabled
    for failure in (dict(return_value=(False, {})), dict(side_effect=MemoryError)):
        fallback = gpu.SymmetryIndex(flags)
        with patch('pcbthermal.memory.check_desktop_budget', **failure):
            fallback.check(m, {})
        assert fallback.pairs is None and not fallback.enabled


def check_refinement():
    stage = (.01, .5, 1., 1.)
    a = sp.eye(100000, format='csr') * 2.
    b = np.linspace(-.02, .01, a.shape[0])
    with emulate(CorrectableSlot) as create:
        backend = policy.TransientBackend(request(cudss_refine_reuse=True), True, quadtree=True)
        s = backend.stats['main']

        def solve(value, key=stage):
            a.data[:] = value
            x = backend.try_gpu(a, b, 0, False, stage=key)
            assert x is not None, backend.stats
            np.testing.assert_allclose(x, b/value, rtol=0., atol=1e-14)

        solve(2.)
        slot = backend.session
        assert backend.try_gpu(a, b, 0, True) is None and backend.session is slot
        for v in (2.000001, 2.000002):
            solve(v)
            assert np.all(slot.prev.data == 2.) and np.all(slot.operator.data == 2.)
        solve(2.)
        assert s['factors'] == s['reuse'] == 1 and s['refinement_accepted'] == 2
        assert 2 <= s['refinement_corrections'] <= 4
        solve(2.9)  # two corrections cannot suffice
        assert s['refactors'] == s['refinement_rejected'] == 1
        for key in ((.02, .5, 1., 1.), (.02, 1., 1., 1.), (.02, 1., 0., 1.), None, stage):
            solve(float(a.data[0]) + 1.e-7, key)
        assert s['refactors'] == 6 and s['refinement_attempts'] == 3
        slot.inject = np.nan
        solve(2.900001)
        assert s['refactors'] == 7 and s['refinement_rejected'] == 2
        assert s['factors'] + s['reuse'] + s['refinement_accepted'] == backend.stats['gpu_calls']
        assert s['max_l1_W'] < 1e-10 and s['max_refinement_K'] < 1e-9
        slot.inject = RuntimeError('injected CUDA failure')
        a.data[:] += 1.e-7
        assert backend.try_gpu(a, b, 0, False, stage=stage) is None
        assert not backend.enabled and slot.closed and 'injected CUDA failure' in backend.stats['fallback']
        assert backend.try_gpu(a, b, 0, False, stage=stage) is None
        create.assert_called_once()


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    # Symmetric positive diagonal alone does not imply a valid error bound.
    assert gpu.Slot._dominance_floor(sp.csr_matrix([[1., -1.2], [-1.2, 2.]]), 1.) < 0
    assert 0.499999999 < gpu.Slot._dominance_floor(sp.csr_matrix([[1., -.5], [-.5, 2.]]), 1.) < .5
    check_route()
    check_symmetry()
    check_refinement()
    print('PASS refinement, factor identity, mutable CSR, probe, stage changes, rejection and CPU fallback')
