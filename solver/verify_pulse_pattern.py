"""Small thermal graph checks, including error recovery. No GPU is required."""
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from adaptive.boundaries import Boundary
from adaptive.coupled import CoupledNetwork
from adaptive.materials import CopperLaw
from adaptive.pulse_pattern import PatternUnavailable, PulsePattern, _positions
from electrical import transient_backend
from nonlinear_step import PicardStepper
from pcbthermal import memory
from verify_accel_parity import audit, compare
from verify_copper_update import pulse_case
from verify_raster_contact import analytic, check_matrix, fixture


def pair(kind='parallel', axis=0, reverse=False, level=1):
    """One XY face on two copper layers plus the interior dielectric nodes."""
    problem, mesh = fixture(4, axis, kind, reverse)
    net = CoupledNetwork(problem, mesh, True, mesh.shape)
    data = pulse_case()
    data['electrical']['reuse_thermal_pattern'] = True
    data['nonlinear']['copperK'].update(level=level, kRef=386., aK=-.25, tRef=net.ambient)
    net.boundary = Boundary(net, data, [])
    return net, data


def rejects(reason, fn, *args):
    try:
        fn(*args)
    except PatternUnavailable as exc:
        assert str(exc) == reason, exc
    else:
        raise AssertionError(f'Expected rejection: {reason}')


def contacts():
    for kind in ('contact', 'mixed', 'parallel', 'blocked', 'one_cut', 'aperture'):
        for axis in (0, 1):
            net, data = pair(kind, axis, reverse=bool(axis))
            if kind in ('mixed', 'parallel'):
                assert len(net.links.raster_contacts) == 4
            if kind != 'parallel':
                assert not net.links.foil_copper.any()
            base = net.K.tocsc() if axis else net.K
            nominal = base.copy()
            stats = dict(updates=0)
            pat = PulsePattern(net, base, data, stats)
            law = CopperLaw(net, data['nonlinear']['copperK'])
            assert law.raster_k0 is None and pat.law.raster_k0 == 385.
            snapshots = []
            for sign, dt, weight in ((1, .001, 1.), (-1, .002, .5), (1, .001, 1.)):
                rise = np.full(net.C.size, 150.)
                rise[:4] = sign*np.array([-40., 20., 60., -10.])
                k, h = pat.assemble(base, rise)
                delta, expected_h = law.update(rise)
                assert abs(k - (nominal + delta)).max() < 1e-16
                np.testing.assert_array_equal(h, expected_h)
                # Independent resistance sum for Cu/resin stripes in both directions.
                means = rise[:4].reshape(2, 2).mean(axis=1)
                metal = np.repeat((386.-.25*means)[:, None], 2, axis=1)
                check_matrix(net, k, analytic(net, 4, kind, metal))
                assert (k - nominal)[net.board_size:].nnz == 0
                a = pat.stage(k, net.C.ravel(), dt, weight)
                assert abs(a - (sp.diags(net.C.ravel()/dt) + weight*k)).max() == 0.
                for operator in (k, a):
                    assert operator.has_canonical_format and operator.dtype == np.float64
                    assert not operator.indices.flags.writeable and not operator.indptr.flags.writeable
                    assert not np.shares_memory(operator.data, base.data)
                    snapshots.append((operator, operator.data.copy()))
            assert stats['builds'] == 1 and stats['updates'] == 3
            assert (base != nominal).nnz == 0
            assert (snapshots[0][0] != snapshots[2][0]).nnz or kind in ('blocked', 'aperture')
            for op, saved in snapshots:
                np.testing.assert_array_equal(op.data, saved)
            for i in (0, 1):
                np.testing.assert_array_equal(snapshots[i][1], snapshots[i+4][1])
    print('PASS analytic series/parallel contacts, insulation, symmetry, SPD, balance and snapshots')


def guards():
    net, data = pair()
    base = net.K
    pat = PulsePattern(net, base, data, dict(updates=0))
    state = np.zeros(net.C.size)
    k, _ = pat.assemble(base, state)
    rejects('changed_base', pat.assemble, base.copy(), state)
    rejects('changed_stage_graph', pat.stage, k.copy(), net.C.ravel(), .001, .5)
    asymmetric = base.copy()
    asymmetric[0, 1] *= .5
    for a in (asymmetric, asymmetric.tocsc()):
        rejects('asymmetric_base', PulsePattern, net, a, data, {})
    for row, col in ((0, 1), (0, 0)):
        missing = base.copy()
        missing[row, col] = missing[col, row] = 0.
        missing.eliminate_zeros()
        rejects('missing_conductance', PulsePattern, net, missing, data, {})
    rejects('multiple_faces_per_entry', _positions, base, np.array([0, 1]), np.array([1, 0]), 1, 2, 2)
    rejects('nonplanar_links', _positions, base, np.array([0]), np.array([2]), 1, 1, 2)
    bad = base.copy()
    bad.data[0] = np.nan
    rejects('noncanonical_matrix', PulsePattern, net, bad, data, {})
    with patch.object(net.boundary.law, 'raster_k0', None), patch.object(net.links, 'foil_copper', None):
        rejects('non_raster_copper', PulsePattern, net, base, data, {})
    for attr in ('variable', 'enclosed'):
        with patch.object(net.boundary, attr, True):
            rejects('unsupported_pulse', PulsePattern, net, base, data, {})
    for change in (dict(fast_pulse_cpu=False), dict(variable_copper_amg=False), dict(auto_time_step=True),
                   dict(additional_networks=[{}]), dict(transient_backend='auto')):
        with patch.dict(data['electrical'], change):
            rejects('unsupported_pulse', PulsePattern, net, base, data, {})
    with patch.dict(data, sources=[['Q', 1, 1, 1, 1, 1, 1]]):
        rejects('unsupported_pulse', PulsePattern, net, base, data, {})
    print('PASS operator, registration, topology and mode exclusions')


def stepper(level=1, enabled=True):
    net, data = pair(level=level)
    data['electrical']['reuse_thermal_pattern'] = enabled
    q = np.zeros(net.C.size)
    q[0] = 1.e-3

    def load(state, scale):
        return q*scale, q.sum()*scale

    return PicardStepper(net, None, data, np.zeros((net.C.size, 0)), {}, joule=load)


def fallback():
    with stepper(enabled=False) as ref:
        x = np.zeros(ref.net.C.size)
        args = (x, 0., .001, 1.)
        expected = ref.advance(*args)[0]
        assert 'pattern_reuse' not in ref.log and ref._pattern is None
    for operation in ('assemble', 'stage'):
        with stepper() as s, patch.object(PulsePattern, operation, side_effect=MemoryError) as failed:
            np.testing.assert_allclose(s.advance(*args)[0], expected, rtol=0., atol=1e-15)
            failed.assert_called_once()
            assert s._pattern is None and s.log['pattern_reuse']['fallback'] == 'memory'
    with stepper() as s:
        check = memory.check_desktop_budget

        def budget(name, *args, **kwargs):
            return (False, {}) if name == 'pulse_pattern' else check(name, *args, **kwargs)

        with patch.object(memory, 'check_desktop_budget', budget):
            np.testing.assert_array_equal(s.advance(*args)[0], expected)
        assert s.log['pattern_reuse']['fallback'] == 'budget' and not s._try_pattern
    with stepper(level=2) as s:
        assert np.isfinite(s.advance(*args)[0]).all()
        assert s.log['pattern_reuse']['fallback'] == 'unsupported_pulse'
    with stepper() as s:
        np.testing.assert_array_equal(s.probe_step(*args), expected)
        assert s._pattern is None and not s.log['pattern_reuse']['builds']
        s.advance(*args)
        pattern, stats, factor = s._pattern, s.log['pattern_reuse'], s.factor
        assert pattern is not None and stats['updates'] == s.log['iterations'] > 1
        saved = dict(stats)
        with patch.object(PulsePattern, 'assemble', side_effect=AssertionError('probe entered main cache')):
            np.testing.assert_array_equal(s.probe_step(*args), expected)
        assert s._pattern is pattern and stats == saved and s.factor is factor
        # A new base, even with equal values, must invalidate any existing map.
        s.system = (s.system[0].copy(), *s.system[1:])
        np.testing.assert_allclose(s.advance(*args)[0], expected, rtol=0., atol=1e-15)
        assert s._pattern is None and not stats['active'] and stats['fallback'] == 'changed_base'
    print('PASS disabled, level 2, budget, allocation failure, read-only probe and changed-base recovery')


def disabled_gpu():
    # The production backend must stay on CPU while the host assembly remains active.
    ref = audit(pulse_case(), active=False, nodes=7720)
    data = pulse_case()
    data['electrical'].update(transient_backend='gpu', quadtree_gpu=True, quadtree_gpu_extended=True,
                              fast_pulse_cpu=False, variable_copper_amg=False, reuse_thermal_pattern=True)
    with patch.dict(os.environ, PCB_THERMAL_NATIVE_64BIT='1', PCB_THERMAL_DISABLE_GPU='1'), \
            patch.object(transient_backend, 'sys', SimpleNamespace(platform='win32')), \
            patch.object(transient_backend, '_session', side_effect=AssertionError('GPU disabled')) as create:
        actual = audit(data, active=True, nodes=7720)
        create.assert_not_called()
    stats = actual[0]['nonlinear_log']['transient']['acceleration']
    assert stats['fallback'] == 'disabled_by_environment' and stats['actual'] == 'cpu'
    assert not stats['gpu_calls'] and stats['cpu_calls'] > 0
    result = compare(ref, actual)
    print('PASS disabled GPU, CPU solve and first exceedance', result['crossing_delta_s'], 's')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Verification requires Python assertions')
    contacts()
    guards()
    fallback()
    disabled_gpu()
