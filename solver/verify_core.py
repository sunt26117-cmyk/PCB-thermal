"""Native numerical regression and reproducible backend benchmark. Run with python -B."""
import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import engine
import submodel
import verify_submodel as v
from pcbthermal import fvm, memory


def payload(layers=2, fill=0., cell=2.):
    d = v._base_payload(width=36, height=24, steps=4, heat=.4, cell=cell,
                        cu=[70] + [35] * (layers - 2) + [70])
    d.update(sources=[['Q', 1, 12, 12, 4, 4, 2]], probes=[['P', 1, 12, 12, 2, 2]],
             vias=[dict(x_mm=x, y_mm=y, diameter_mm=.4, fill_k=fill, filled=fill == 398.)
                   for x in (10, 12, 14) for y in (10, 12, 14)])
    return d


def benchmark():
    rows = []
    original = fvm.USE_PARDISO
    original_min = fvm.PARDISO_MIN_DOF
    fvm.PARDISO_MIN_DOF = 0
    try:
        for layers in (2, 4, 6, 8):
            for fill in (0., .3, 398.):
                d = payload(layers, fill, 1.)
                ctx = engine.prepare(d)
                A = ctx['net'].K
                rhs = np.column_stack((ctx['Q_unit_board'][:, 0], np.linspace(0., .01, A.shape[0])))
                row = dict(layers=layers, fill=fill, nodes=A.shape[0], nnz=A.nnz,
                           estimate=ctx['estimate'])
                pre = fvm.factorisation_count()
                with fvm.factor_reuse():
                    first = fvm.direct_solve(A, rhs[:, 0])
                    second = fvm.direct_solve(A.copy(), 2 * rhs[:, 0])
                    np.testing.assert_allclose(second, 2 * first, atol=1e-9)
                assert fvm.factorisation_count() == pre + 1
                for enabled in ([False, True] if original else [False]):
                    fvm.USE_PARDISO = enabled
                    start = time.perf_counter()
                    lu = fvm.lu_factor(A)
                    assert isinstance(lu, fvm._PardisoFactor) == enabled
                    x = lu.solve(rhs)
                    elapsed = (time.perf_counter() - start) * 1000
                    rel = np.linalg.norm(A @ x - rhs) / np.linalg.norm(rhs)
                    assert rel < 1e-8
                    row['pardiso' if enabled else 'superlu'] = dict(ms=elapsed, relative_residual=rel)
                    if enabled:
                        row['max_delta_K'] = float(abs(x - reference).max())
                        np.testing.assert_allclose(x, reference, rtol=1e-8, atol=1e-8)
                    else:
                        reference = x
                    del lu
                rows.append(row)
    finally:
        fvm.USE_PARDISO = original
        fvm.PARDISO_MIN_DOF = original_min
    return rows


def convergence():
    def sample(cell, steps):
        d = dict(payload(cell=cell), steps=steps, fields=False)
        r = engine.run(d, False)
        assert engine.LAST_FIELD_BYTES is None
        return r['z'][-1][0][0]

    mesh = [sample(cell, 12) for cell in (2., 1., .5, .25)]
    time_grid = [sample(1., steps) for steps in (4, 8, 16)]
    local = [submodel.run_submodel(payload(), margin, 1.) for margin in (2, 6, 12)]
    windows = [x['probe_end_rise_K']['P'] for x in local]
    np.testing.assert_allclose(windows[-1], sample(1., 4), atol=1e-7)
    assert abs(time_grid[-1] - time_grid[1]) < abs(time_grid[-1] - time_grid[0])
    assert np.isfinite(mesh).all() and abs(mesh[-1] - mesh[2]) < abs(mesh[-1] - mesh[1])
    return dict(mesh_mm=[2, 1, .5, .25], mesh_K=mesh, steps=[4, 8, 16], steps_K=time_grid,
                margin_mm=[2, 6, 12], margin_K=windows, quality=[x['quality'] for x in local])


def windows():
    d = v._base_payload(width=90, height=30, steps=4, cu=[35, 35])
    d.update(sources=[['A', 1, 12, 15, 4, 4, 2], ['B', 1, 77, 15, 4, 4, 1]],
             probes=[['P', 1, 77, 15, 1, 1]],
             submodel=dict(multi_window=True, margin_mm=5, fine_cell_mm=1, adaptive=True))
    r = submodel.run_submodel_ui(d)
    trials = r['submodel']['margin_trials']
    assert len(trials) > 1 and all(q['rating'] == 'pass' for q in trials[-1]['quality'])
    assert len(r['submodel_windows']) == 2
    offset = 0
    for meta in [r['fields_meta'], *r['window_fields_meta']]:
        assert meta['offset_floats'] == offset
        offset += meta['moments'] * meta['layers'] * meta['ny'] * meta['nx']
    assert 4 * offset == len(engine.LAST_FIELD_BYTES)
    np.testing.assert_allclose(r['steady'][0][0], r['submodel_windows'][1]['probe_steady_rise_K']['P'])
    d['submodel']['adaptive'] = False
    d['nonlinear'] = dict(enabled=True, powerModels={
        n: dict(enabled=True, kind='alpha', alpha=.001, tRef=25) for n in ('A', 'B')})
    r = submodel.run_submodel_ui(dict(d, fields=False))
    assert engine.LAST_FIELD_BYTES is None and 'fields_meta' not in r
    assert r['nonlinear_log']['converged'] and np.all(np.array(r['power_W']) > [2, 1])
    d['submodel']['margin_mm'] = 35
    assert len(submodel._plans(d, engine.prepare(d), 35, 1., None)) == 1
    return dict(trials=trials, joint_feedback_W=r['power_W'])


def geometry():
    d = payload(fill=.3)
    r = submodel.run_submodel(d, 4, 1.)
    vias = r['_sub_ctx']['net'].problem.vias
    assert len(vias) == 9 and all(x.fill_k == .3 for x in vias)
    ctx = r['_global_ctx']
    net = ctx['net']
    T = np.arange(net.K.shape[0], dtype=float)
    window = dict(c_left=6, c_right=net.nx, r_bot=0, r_top=net.ny,
                  cut_edges=dict(left=True, right=False, top=False, bottom=False))
    q = submodel.compute_q_cut_global(net, T, window)
    inside = np.zeros((net.nl, net.ny, net.nx), dtype=bool)
    inside[:, :, 6:] = True
    inside = inside.ravel()
    cross = net.K.tocsr()[inside][:, ~inside].tocoo()
    expected = cross.data @ (T[~inside][cross.col] - T[inside][cross.row])
    assert q['via_abs_terms_W'] > 0
    np.testing.assert_allclose(q['total_W'], expected, atol=1e-9)
    slot = SimpleNamespace(is_slot=True, x=20, y=14, x_end=30, y_end=14, diameter=4)
    b = ctx['prob'].board
    b.mesh_rings = engine._mesh_rings(None, [SimpleNamespace(holes=[slot])], (0, 0, 36, 24))
    b.outline = b.mesh_rings[0]
    cut = fvm.Network(ctx['prob'], 36, 24)
    removed = 36 * 24 - cut.cover.sum()
    assert not cut.active[14, 25] and abs(removed - (40 + np.pi * 4)) < .03
    return dict(slot_mm2=removed, via_gross_terms_W=q['via_abs_terms_W'], cut_error_W=q['total_W'] - expected)


def imported_slot():
    d = v._base_payload(width=36, height=24, cell=2, cu=[35, 35], run_mode='steady')
    foil = v._wrap_gerber([v._gerber_rect(0, 0, 36, 24)])
    slot = v._make_excellon([]).replace('0.400', '4.000').replace(
        'M30', 'X20.000Y14.000G85X30.000Y14.000\nM30')
    d.update(files=[dict(name=n, text=foil) for n in ('top.gtl', 'bottom.gbl')],
             edge=dict(name='edge.gko', text=v._make_outline_gerber([(0, 0), (36, 0), (36, 24), (0, 24)])),
             drill=dict(name='board.drl', text=slot),
             sources=[['Q', 1, 12, 12, 4, 4, 2]], probes=[['P', 1, 12, 12, 2, 2]])
    ctx = engine.prepare(d)
    np.testing.assert_allclose(ctx['net']._edge_lengths().sum(), .14 + .004 * np.pi, atol=1e-5)
    hits = engine._import_artwork.cache_info().hits
    r = submodel.run_submodel(d, 10, 1.)
    assert engine._import_artwork.cache_info().hits == hits + 1
    try:
        engine.prepare(dict(d, probes=[['slot', 1, 25, 14, 1, 1]]))
        raise AssertionError('probe inside a slot accepted')
    except ValueError:
        pass
    return r['quality']


def radiation_preserves_copper_faces():
    d = v._base_payload(width=16, height=12, cell=2, cu=[35, 35], run_mode='steady')
    d.update(
        files=[
            dict(name='top.gtl', text=v._wrap_gerber([
                v._gerber_rect(0, 0, 16, 12), '%LPC*%', v._gerber_rect(7, 2, 9, 10)
            ])),
            dict(name='bottom.gbl', text=v._wrap_gerber([v._gerber_rect(0, 0, 16, 12)])),
        ],
        sources=[['Q', 1, 4, 6, 2, 2, 1]],
        nonlinear=dict(enabled=True, convectionInputMode='conv_only', radiation=dict(enabled=True)),
    )
    ctx = engine.prepare(d)
    net = ctx['net']
    cold = np.full((net.problem.board.layers, net.ny, net.nx), 25.)
    hot = cold + 100.
    fixed_faces = net._lateral
    cold_matrix = net.K.copy()
    assert fixed_faces
    engine.apply_nonlinear_state(net, ctx['base_state'], hot, d)
    assert net._lateral is fixed_faces
    hot_matrix = net.K.copy()
    boundary_change = hot_matrix - cold_matrix
    assert boundary_change.nnz and sp.triu(boundary_change, k=1).nnz == 0

    # Force full face recomputation and compare against the cached assembly.
    net._lateral = None
    engine.apply_nonlinear_state(net, ctx['base_state'], hot, d)
    assert (hot_matrix - net.K).nnz == 0

    fixed_faces = net._lateral
    variable_copper = dict(d, nonlinear=dict(d['nonlinear'], copperK=dict(enabled=True)))
    engine.apply_nonlinear_state(net, ctx['base_state'], hot, variable_copper)
    assert net._lateral is not fixed_faces
    assert sp.triu(net.K - hot_matrix, k=1).nnz > 0
    engine.apply_nonlinear_state(net, ctx['base_state'], hot, d)
    assert (hot_matrix - net.K).nnz == 0
    return True


def guards():
    for matrix in (sp.csc_matrix([[1., -1.], [-1., 1.]]), sp.diags([np.nan, 1.])):
        try:
            fvm.lu_factor(matrix)
            raise AssertionError('invalid matrix accepted')
        except ValueError:
            pass
    with patch.object(memory, 'available_bytes', return_value=1000):
        try:
            engine.prepare(payload())
            raise AssertionError('over budget accepted')
        except ValueError:
            pass
    return True


if __name__ == '__main__':
    report = dict(guards=guards(), geometry=geometry(), slot=imported_slot(), windows=windows(),
                  radiation_faces=radiation_preserves_copper_faces(),
                  convergence=convergence(), benchmark=benchmark())
    print(json.dumps(report, indent=2, allow_nan=False))
