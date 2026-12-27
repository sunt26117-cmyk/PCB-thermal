"""Adaptive enclosure and copper k(T) checks. Run with python -B solver/verify_enclosure.py."""

import numpy as np

import engine
from adaptive.coupled import CoupledNetwork
from adaptive.materials import CopperLaw
from adaptive.quadtree import build
from pcbthermal.model import Problem
from physics_nonlinear import film_coefficients
from thermal_ports import extend
from verify_adaptive import report, solve
from verify_boundaries import DISPLAY, NONLINEAR, SINK, boundary_payload, compare


COPPER = dict(enabled=True, kRef=398., aK=-.13, tRef=25.)
METAL = dict(mode='metal', length=26., width=16., height=8., wall=1.,
             density=2700., specific=900., conductivity=200., inside=8., outside=15.)
PLASTIC = dict(METAL, mode='plastic', density=1200., specific=1300., conductivity=.25)


def payload(adaptive, mode='steady', solver='direct', level=None, enclosure=None, combined=False):
    data = boundary_payload(adaptive, mode, thick=.4,
                            sources=[['Q', 1, 10., 5., 2., 2., .025]])
    data['nonlinear'] = dict(NONLINEAR if enclosure else data['nonlinear'])
    if level is not None:
        data['nonlinear']['copperK'] = dict(COPPER, level=level)
    if enclosure is not None:
        data['environment'] = enclosure
    if combined:
        data.update(packages={'Q': [[.8, .01], [1.2, .03]]}, heatsinkBlocks=[SINK])
    if adaptive:
        data['electrical']['adaptive_mesh']['solver'] = solver
    return data


def checked(data):
    result, fields, net, _ = solve(data, DISPLAY)
    electrical = result['electrical']
    assert electrical['resolved'] and result['nonlinear_log']['converged']
    cfg = data['electrical']['adaptive_mesh']
    if cfg['enabled']:
        assert electrical['thermal_mesh'] == 'quadtree'
        assert electrical['adaptive_mesh']['solver'] == cfg['solver']
    assert result['balance'] <= max(1e-8, .001 * result['power_W'][0])
    if data['runMode'] == 'pulse':
        assert result['transient_balance_W'] <= 1e-9
        assert result['nonlinear_log']['transient']['steps'] >= data['steps']
    return result, fields, net


def copper_gap():
    # A 0.1 mm resin gap straddles a face between two 0.5 mm cells.
    problem = Problem.new(32, 16, 4)
    problem.add_zone(1, rect=(3.1, 2, 12.95, 11.05))
    problem.add_zone(1, rect=(13.05, 2, 22, 11.05))
    mesh = build(problem, 2, 2, max_extra_level=0)
    net = CoupledNetwork(problem, mesh, False, mesh.shape)
    i, j, axis = mesh.faces.T
    x, y = mesh.centers.T * 1000
    edges = np.flatnonzero((axis == 0) & np.isclose((x[i]+x[j])/2, 13)
                           & (y[i] > 4) & (y[i] < 8))
    assert edges.size and net.hanging.size
    law = CopperLaw(net, dict(level=2, kRef=390., aK=-.5, tRef=net.ambient))
    rise = np.linspace(10., 100., net.C.size).reshape(net.C.shape)
    rise[0, i[edges]] = 20.
    rise[0, j[edges]] = 60.
    delta, hanging = law.update(rise)
    assert (delta-delta.T).nnz == 0 and abs(delta.sum(axis=1)).max() < 1e-15
    ids = net.hanging + np.arange(net.nl)[:, None]*net.links.foil.shape[1]
    matrix = net.K + delta
    np.testing.assert_allclose(np.asarray(matrix[net.start[ids].ravel(), net.end[ids].ravel()]).ravel(),
                               -hanging.ravel(), rtol=1e-12, atol=1e-16)
    board = problem.board
    resin = board.layer_laminate()[0][0]
    expected = board.copper_thickness[0]*.5/(.20/380 + .20/360 + .10/resin)
    actual = net.links.foil[0, edges] - np.asarray(delta[i[edges], j[edges]]).ravel()
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=0.)
    report('V19-gap', faces=len(edges), relative_error=float(abs(actual/expected-1).max()))


def copper_gap_default():
    # Same 0.1 mm resin gap with default auto local refinement (max_extra_level=2).
    problem = Problem.new(32, 16, 4)
    problem.add_zone(1, rect=(3.1, 2, 12.95, 11.05))
    problem.add_zone(1, rect=(13.05, 2, 22, 11.05))
    mesh = build(problem, 2, 2)
    assert mesh.extra_level == 2, f'Expected extra_level=2, got {mesh.extra_level}'
    net = CoupledNetwork(problem, mesh, False, mesh.shape)
    i, j, axis = mesh.faces.T
    x, y = mesh.centers.T * 1000
    edges = np.flatnonzero((axis == 0) & (np.minimum(x[i], x[j]) < 13.0)
                           & (np.maximum(x[i], x[j]) > 13.0)
                           & (y[i] > 4) & (y[i] < 8))
    assert edges.size > 0 and net.hanging.size >= 0
    assert np.all(net.links.foil_copper[0, edges] == 0.0), 'Non-zero direct copper across resin gap'
    law = CopperLaw(net, dict(level=2, kRef=390., aK=-.5, tRef=net.ambient))
    rise = np.linspace(10., 100., net.C.size).reshape(net.C.shape)
    rise[0, i[edges]] = 20.
    rise[0, j[edges]] = 60.
    delta, hanging = law.update(rise)
    assert (delta-delta.T).nnz == 0 and abs(delta.sum(axis=1)).max() < 1e-15
    if net.hanging.size:
        ids = net.hanging + np.arange(net.nl)[:, None]*net.links.foil.shape[1]
        matrix = net.K + delta
        np.testing.assert_allclose(np.asarray(matrix[net.start[ids].ravel(), net.end[ids].ravel()]).ravel(),
                                   -hanging.ravel(), rtol=1e-12, atol=1e-16)
    board = problem.board
    resin = board.layer_laminate()[0][0]
    t_cu = board.copper_thickness[0]
    di_mm = 0.5 * mesh.size[i[edges]] * mesh.pitch[0] * 1000.0
    dj_mm = 0.5 * mesh.size[j[edges]] * mesh.pitch[0] * 1000.0
    w_mm = mesh.size[j[edges]] * mesh.pitch[1] * 1000.0
    cu_i = np.maximum(0.0, np.abs(13.0 - x[i[edges]]) - 0.05)
    cu_j = np.maximum(0.0, np.abs(x[j[edges]] - 13.0) - 0.05)
    res_mm = (di_mm + dj_mm) - cu_i - cu_j
    expected = t_cu * w_mm / (cu_i / 380.0 + cu_j / 360.0 + res_mm / resin)
    actual = net.links.foil[0, edges] - np.asarray(delta[i[edges], j[edges]]).ravel()
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=0.)
    report('V19-gap-default', extra_level=int(mesh.extra_level), faces=len(edges),
           relative_error=float(abs(actual/expected-1).max()))


def v19():
    copper_gap()
    copper_gap_default()
    control = checked(payload(True))
    fields = []
    for level in (1, 2):
        reference, adaptive = [checked(payload(on, level=level)) for on in (False, True)]
        metrics = compare(reference, adaptive, 'steady')
        effect = float(np.max(abs(adaptive[1] - control[1])))
        assert effect > 1e-4
        fields.append(adaptive[1])
        report('V19', level=level, copper_k_effect_K=effect, **metrics)
    assert np.max(abs(fields[0] - fields[1])) > 1e-4


def v20():
    for enclosure in (METAL, PLASTIC):
        reference, adaptive = [checked(payload(on, enclosure=enclosure))
                               for on in (False, True)]
        metrics = compare(reference, adaptive, 'steady')
        for result, _, _ in (reference, adaptive):
            assert result['shell']['mode'] == enclosure['mode']
            assert result['aux_names'] == ['Air', 'Shell_in', 'Shell_out']
            air, inner, outer = result['aux_steady'][0]
            assert air > inner > outer > 0.
            coefficients = result['nonlinear_log']['eff_h']
            assert coefficients['h_top_eff'] > coefficients['h_rad_top'] > 0.
        air_g, rad_g = enclosure_links(adaptive[2], payload(True, enclosure=enclosure))
        report('V20', enclosure=enclosure['mode'], air_W_K=air_g,
               radiation_W_K=rad_g, **metrics)


def enclosure_links(net, data):
    info = dict(notes=[], w=net.problem.board.width*1000, h=net.problem.board.height*1000)
    n = net.C.size
    base, _, _, ground, aux, _ = extend(net, data, np.zeros((n, 1)), info)
    air, inside, outside = aux
    boundary = net.boundary
    np.testing.assert_allclose(-base[:n, air].toarray().ravel(), boundary.air.ravel(),
                               rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(-base[:n, inside].toarray().ravel(), boundary.radiation.ravel(),
                               rtol=1e-12, atol=1e-15)

    # Evaluate a warmed board with different air and wall reference temperatures.
    rise = np.full(n + len(aux), 10.)
    rise[aux] = [2., 1., .5]
    matrix, ambient_g, _, _, _ = boundary.system(base, ground, rise)
    ambient = data['ambient']
    ht, hb, hs, rt, rb, rs = film_coefficients(
        net.problem.board, data['nonlinear'], ambient+10., ambient+10.,
        ambient+2., ambient+1.)
    for target, (top, bottom, side) in [(air, (ht, hb, hs)), (inside, (rt, rb, rs))]:
        expected = boundary.side * side
        expected[0] += boundary.open[0] * top
        expected[boundary.bottom] += boundary.open[1] * bottom
        assert expected.sum() > 0.
        np.testing.assert_allclose(-matrix[:n, target].toarray().ravel(), expected.ravel(),
                                   rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(-matrix[target, :n].toarray().ravel(), expected.ravel(),
                                   rtol=1e-12, atol=1e-15)
    flux = boundary.flux(rise)
    np.testing.assert_allclose([flux['convection_W'], flux['radiation_W']],
                               [-8*matrix[:n, air].sum(), -9*matrix[:n, inside].sum()])
    assert matrix[:n, outside].nnz == 0
    assert np.flatnonzero(ambient_g).tolist() == [outside]
    np.testing.assert_allclose(matrix @ np.ones(len(rise)), ambient_g, rtol=1e-12, atol=1e-12)
    return float(-matrix[:n, air].sum()), float(-matrix[:n, inside].sum())


def v21():
    options = dict(level=2, enclosure=METAL, combined=True)
    for mode in ('steady', 'pulse'):
        reference = checked(payload(False, mode, **options))
        for solver in ('direct', 'cg'):
            adaptive = checked(payload(True, mode, solver=solver, **options))
            metrics = compare(reference, adaptive, mode)
            ref, test = reference[0], adaptive[0]
            assert ref['aux_names'] == test['aux_names'] == [
                'Tj_Q', 'HS_Shared', 'Air', 'Shell_in', 'Shell_out']
            np.testing.assert_allclose(test['aux_steady'], ref['aux_steady'], atol=1., rtol=0.)
            if mode == 'pulse':
                ref_aux = np.asarray(ref['aux'])[:, 0]
                aligned = np.column_stack([np.interp(test['t'], ref['t'], series)
                                           for series in ref_aux.T])
                np.testing.assert_allclose(np.asarray(test['aux'])[:, 0], aligned, atol=1., rtol=0.)
            if solver == 'cg':
                assert test['boundary_factorizations'] == 0
                log = test if mode == 'steady' else test['nonlinear_log']['transient']
                assert log['cg_iterations'] > 0 and log['cg_max_residual_W'] < 1e-9
                metrics.update(cg_iterations=log['cg_iterations'], residual_W=log['cg_max_residual_W'])
            report('V21', mode=mode, solver=solver, **metrics)

    reference, adaptive = [ampacity(on, **options) for on in (False, True)]
    relative_error = abs(adaptive / reference - 1.)
    assert relative_error <= .02
    report('V21', reference_A=reference, adaptive_A=adaptive, relative_error=relative_error)


def ampacity(adaptive, **options):
    data = payload(adaptive, **options)
    data['electrical'].update(action='ampacity', rise_limit_K=15.,
                              search=dict(max_A=6., tolerance_A=.01))
    result = engine.run(dict(data, fields=False))['electrical']
    if adaptive:
        assert result['thermal_mesh'] == 'quadtree'
        assert result['adaptive_mesh']['solver'] == 'direct'
    bounds = result['ampacity']
    assert bounds['status'] == 'bracketed', bounds
    return bounds['allowable_A']


if __name__ == '__main__':
    v19()
    v20()
    v21()
