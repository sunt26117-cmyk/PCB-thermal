"""Check linear thermal window accuracy and PARDISO symbolic reuse across stages."""
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import submodel
from pcbthermal import copper, fvm, memory
from verify_submodel import _base_payload


def _counts(before):
    return {key: value - before[key] for key, value in fvm.pardiso_stats().items()}


def _run(allow_reuse):
    data = _base_payload(cell=2.5, heat=2., cool=0., steps=4)
    data['sources'] = [['A', 1, 46, 40, 5, 4, 1.], ['B', 1, 54, 40, 5, 4, 1.]]
    data['probes'] = [['top', 1, 46, 40, 3, 2], ['bottom', 4, 54, 40, 3, 2]]
    original = fvm.lu_factor
    sizes = []
    handles = []

    def factor(matrix, *, reuse=None):
        if not allow_reuse:
            fvm._close_factor(reuse)
            reuse = None
        lu = original(matrix, reuse=reuse)
        if matrix.shape[0] >= fvm.PARDISO_MIN_DOF:
            sizes.append(matrix.shape[0])
        if isinstance(lu, fvm._PardisoFactor):
            # Retain references so __del__ cannot mask a missing explicit close.
            handles.append(lu)
        return lu

    before = fvm.pardiso_stats()
    with patch.object(fvm, 'lu_factor', factor):
        result = submodel.run_submodel(data, margin_mm=15., fine_cell_mm=.5,
                                        bidirectional_power=False)
    assert all(lu._closed for lu in handles)
    # The coarse solve is below the threshold. Only the local interior qualifies.
    stages = submodel._stage_dts_for_segment(data['heat'], data['steps'], True, 'pulse')
    assert len(set(sizes)) == 1 and len(sizes) == 1 + len(stages), sizes
    perf = result['perf']
    coarse, fine = (perf['phases'][key] for key in ('coarse', 'local'))
    assert coarse['superlu'] == len(sizes) and coarse['max_rows'] < fvm.PARDISO_MIN_DOF
    assert fine['max_rows'] == sizes[0]
    assert fine['pardiso' if fvm.USE_PARDISO else 'superlu'] == len(sizes)
    assert fine.get('symbolic_reuses', 0) == (len(sizes) - 1 if allow_reuse and fvm.USE_PARDISO else 0)
    assert 0 < coarse['seconds'] + fine['seconds'] <= perf['elapsed_ms'] / 1000 + 1e-5
    assert result['window']['cut_edges_count'] == 4
    local = result['_local_res']
    assert len(local['t']) == 1 + sum(n for _, _, n in stages)
    assert np.shape(local['probes_t']) == (len(local['t']), 2)
    np.testing.assert_allclose(local['t'][-1], 2., atol=1e-12, rtol=0)
    np.testing.assert_allclose(local['energy']['steady']['input_W'], 2., atol=1e-12, rtol=0)
    assert local['q_cut_steady']['total_W'] > 0
    for key in ('steady_energy_balance_W', 'max_transient_balance_W',
                'steady_residual_W', 'max_linear_residual_W'):
        assert 0 <= local[key] < 1e-8, (key, local[key])
    return local, _counts(before), len(sizes)


def _check_pattern_change():
    # Move one symmetric link while preserving shape and entry count.
    original = sp.diags([-1., 4., -1.], [-1, 0, 1], shape=(8, 8), format='csc')
    changed = original.tolil()
    changed[0, 1] = changed[1, 0] = 0.
    changed[0, 2] = changed[2, 0] = -1.
    changed = changed.tocsc()
    assert original.nnz == changed.nnz
    before = fvm.pardiso_stats()
    with patch.object(fvm, 'PARDISO_MIN_DOF', 1):
        first = fvm.lu_factor(original)
        second = fvm.lu_factor(changed, reuse=first)
        try:
            assert first._closed and first is not second
            rhs = np.arange(8, dtype=float)
            np.testing.assert_allclose(changed @ second.solve(rhs), rhs, atol=1e-12, rtol=0)
        finally:
            fvm._close_factor(second)
    counts = _counts(before)
    assert counts['symbolic_runs'] == counts['releases'] == 2, counts
    assert counts['symbolic_reuses'] == counts['fallbacks'] == 0, counts


def _check_face_workers():
    rng = np.random.default_rng(233)
    sheet = rng.choice([0., 0.0003, 0.032, 0.1], size=(96, 120))
    sheet[:16] = 0.0003
    with patch.object(copper, 'WINDOW_BATCH_PIXELS', 1500):
        reference = copper.face_conductances(sheet, 4)
        masks = [rng.random(face.shape) > .3 for face in reference]
        masks[0][:5] = False
        with copper.face_workers(2):
            actual = copper.face_conductances(sheet, 4)
            partial = copper.face_conductances(sheet, 4, required=masks)
        for want, got, selected, mask in zip(reference, actual, partial, masks):
            np.testing.assert_allclose(want, got, atol=1e-12, rtol=0)
            np.testing.assert_allclose(want[mask], selected[mask], atol=1e-12, rtol=0)
        assert copper._FACE_POOL.get() is None
    with patch.object(submodel, '_NATIVE_64', True), \
            patch('pcbthermal.cpu_policy.cpu_profile', return_value={'threads': 8}), \
            patch.object(memory, 'check_desktop_budget', return_value=(False, {})) as budget:
        assert submodel._face_workers((800, 900), 50000) == 1
        budget.return_value = (True, {})
        assert submodel._face_workers((800, 900), 50000) == 4
        assert submodel._face_workers((4, 8), 50000) == 1
    print('PASS parallel copper faces, outline selection and memory guard')


def main():
    _check_face_workers()
    reference, fresh, n = _run(False)
    actual, reused, m = _run(True)
    assert n == m
    np.testing.assert_array_equal(actual['t'], reference['t'])
    for key in ('steady_full', 'end_full', 'steady_probes', 'probes_t'):
        np.testing.assert_allclose(actual[key], reference[key], rtol=0, atol=1e-9, equal_nan=False)
    for case in (reference, actual):
        np.testing.assert_allclose([r['t_s'] for r in case['cut_history']], case['t'][1:], atol=1e-12, rtol=0)
    for key in ('local_W', 'global_W', 'delta_W'):
        np.testing.assert_allclose([r[key] for r in actual['cut_history']],
                                   [r[key] for r in reference['cut_history']], atol=1e-9, rtol=0)
    for key in ('q_cut_steady', 'q_cut_end'):
        for side, value in reference[key]['sides'].items():
            np.testing.assert_allclose(actual[key]['sides'][side], value, atol=1e-9, rtol=0)
    for key, value in reference['energy']['steady'].items():
        np.testing.assert_allclose(actual['energy']['steady'][key], value, atol=1e-9, rtol=0)
    print('PASS submodel linear pulse', dict(steps=len(actual['t']) - 1, factors=n))
    if not fvm.USE_PARDISO:
        print('SKIP PARDISO phase counts (SuperLU active)')
        return
    assert fresh['numerical_runs'] == reused['numerical_runs'] == n, (fresh, reused)
    assert fresh['fallbacks'] == reused['fallbacks'] == 0, (fresh, reused)
    assert fresh['symbolic_runs'] == fresh['releases'] == n and fresh['symbolic_reuses'] == 0, fresh
    assert reused['symbolic_runs'] == reused['releases'] == 1 and reused['symbolic_reuses'] == n - 1, reused
    _check_pattern_change()
    print('PASS submodel PARDISO reuse and cleanup', dict(fresh=fresh, reused=reused))


if __name__ == '__main__':
    main()
