"""Adaptive boundary acceptance checks. Run with python -B solver/verify_boundaries.py."""

import numpy as np

from physics_nonlinear import h_radiation
from thermal_ports import extend
from verify_adaptive import coupled_payload, report, solve


DISPLAY = (40, 80)
STATIC_PAD = [1, 9.25, 5., 3., 3., 300.]
OFF_GRID_PAD = [2, 14.37, 7.19, 2.17, 1.41, 450.]
SINK = dict(name='Shared', dynamic=True, mass_g=2., cp=900., r_sink_K_W=8.,
            pads=[[1, 8.5, 5., 3., 3., 1400.], [2, 11.5, 5., 3., 3., 1100.]])
NONLINEAR = dict(enabled=True, tolT=.002, tolP=.0001, maxIter=40,
                 convectionInputMode='conv_only', autoNaturalConv=True,
                 orientation='horizontal', radiation=dict(enabled=True, emissivity=.88))


def boundary_payload(adaptive, mode, **boundaries):
    data, electrical = coupled_payload(adaptive, mode)
    data.update(sources=[['Q', 1, 10., 5., 2., 2., .05]], packages={},
                nonlinear=dict(enabled=True, tolT=.002, tolP=.0001))
    electrical.update(current_A=.75)
    data.update(boundaries)
    return data


def solve_boundary(adaptive, mode, **boundaries):
    data = boundary_payload(adaptive, mode, **boundaries)
    result, fields, net, _ = solve(data, DISPLAY)
    assert result['electrical']['resolved']
    if adaptive:
        assert result['electrical']['thermal_mesh'] == 'quadtree'
        assert hasattr(net, 'mesh')
    assert result['balance'] <= max(1e-8, .001 * result['power_W'][0])
    if mode == 'pulse':
        assert result['transient_balance_W'] <= 1e-9
        assert result['nonlinear_log']['transient']['steps'] >= data['steps']
    return result, fields, net


def compare(reference, adaptive, mode):
    ref, ref_fields, _ = reference
    test, test_fields, _ = adaptive
    assert ref['moment_times_s'] == test['moment_times_s']
    assert ref_fields.shape == test_fields.shape
    maximum = float(np.max(abs(ref_fields - test_fields)))
    peak = abs(ref['electrical']['peak_C'] - test['electrical']['peak_C'])
    assert maximum <= 1. and peak <= 1.
    if mode == 'pulse':
        transient_peak = abs(ref['transient_board_peak_C'] - test['transient_board_peak_C'])
        assert transient_peak <= 1.
    return dict(maximum_K=maximum, peak_error_K=peak, balance_W=test['balance'],
                transient_balance_W=test['transient_balance_W'])


def pad_conductance(pad):
    _, _, _, width, height, h = pad
    return h * width * height * 1e-6


def v16():
    reference, adaptive = [solve_boundary(on, 'steady', pads=[STATIC_PAD])
                           for on in (False, True)]
    metrics = compare(reference, adaptive, 'steady')
    expected = pad_conductance(STATIC_PAD)
    for result, _, net in (reference, adaptive):
        np.testing.assert_allclose(net.g_heatsink.sum(), expected, rtol=1e-12)
        flux = result['boundary_flux'][0][0]
        assert flux['heatsink_W'] > 0.
        flow = sum(flux[key] for key in ('top_W', 'bottom_W', 'side_W', 'heatsink_W'))
        np.testing.assert_allclose(flow, result['power_W'][0], atol=3e-4, rtol=0.)

    _, _, net = solve_boundary(True, 'steady', pads=[STATIC_PAD, OFF_GRID_PAD])
    off_grid = pad_conductance(OFF_GRID_PAD)
    np.testing.assert_allclose(net.g_heatsink[OFF_GRID_PAD[0]-1].sum(), off_grid, rtol=1e-12)
    np.testing.assert_allclose(net.boundary.open.sum(axis=1),
                               2e-4-np.array([9., 2.17*1.41])*1e-6, rtol=1e-13)
    report('V16', pad_W_K=expected, off_grid_pad_W_K=off_grid, **metrics)


def v17():
    boundaries = dict(heatsinkBlocks=[SINK])
    reference, adaptive = [solve_boundary(on, 'pulse', **boundaries)
                           for on in (False, True)]
    metrics = compare(reference, adaptive, 'pulse')
    expected = SINK['mass_g'] * 1e-3 * SINK['cp']
    for on, (result, _, net) in zip((False, True), (reference, adaptive)):
        data = boundary_payload(on, 'pulse', **boundaries)
        info = dict(notes=[])
        matrix, capacity, _, ground, aux, _ = extend(net, data, np.zeros((net.C.size, 1)), info)
        assert info['aux_names'] == result['aux_names'] == ['HS_Shared']
        assert aux == [net.C.size] and len(capacity) == net.C.size + 1
        sink = aux[0]
        np.testing.assert_allclose(capacity[sink], expected, rtol=1e-13)
        np.testing.assert_allclose(ground[sink], 1 / SINK['r_sink_K_W'], rtol=1e-13)
        cells_per_layer = net.C[0].size
        for pad in SINK['pads']:
            layer = pad[0]
            cells = slice((layer-1)*cells_per_layer, layer*cells_per_layer)
            np.testing.assert_allclose(-matrix[sink, cells].sum(), pad_conductance(pad), rtol=1e-12)
        assert np.max(result['aux']) > 0.
    ref, test = reference[0], adaptive[0]
    ref_sink = np.interp(test['t'], ref['t'], np.asarray(ref['aux'])[:, 0, 0])
    sink_error = float(np.max(abs(ref_sink - np.asarray(test['aux'])[:, 0, 0])))
    assert sink_error <= 1.
    report('V17', sink_capacity_J_K=expected, sink_error_K=sink_error, **metrics)


def v18():
    for mode in ('steady', 'pulse'):
        reference, adaptive = [solve_boundary(on, mode, nonlinear=NONLINEAR)
                               for on in (False, True)]
        metrics = compare(reference, adaptive, mode)
        result = adaptive[0]
        log = result['nonlinear_log']
        assert log['converged']
        coeff = log['eff_h']
        ambient = boundary_payload(True, mode)['ambient']
        assert coeff['h_rad_top'] > h_radiation(ambient, ambient, .88)
        assert coeff['h_top_eff'] > coeff['h_rad_top']
        ref_coeff = reference[0]['nonlinear_log']['eff_h']
        np.testing.assert_allclose(list(coeff.values()), [ref_coeff[key] for key in coeff],
                                   atol=.5, rtol=0.)
        assert 0 < result['boundary_factorizations'] < log['iterations']
        report('V18', mode=mode, factorizations=result['boundary_factorizations'],
               iterations=log['iterations'], h_top_eff_W_m2K=coeff['h_top_eff'],
               h_rad_top_W_m2K=coeff['h_rad_top'], **metrics)


def combined():
    peaks = []
    for solver in ('direct', 'cg'):
        d = boundary_payload(True, 'steady', heatsinkBlocks=[SINK], nonlinear=NONLINEAR,
                             pads=[OFF_GRID_PAD])
        d['electrical']['adaptive_mesh']['solver'] = solver
        result, _, _, _ = solve(d)
        assert result['electrical']['thermal_mesh'] == 'quadtree'
        assert result['electrical']['resolved']
        peaks.append(result['electrical']['peak_C'])
    np.testing.assert_allclose(*peaks, rtol=0, atol=1e-6)
    report('Combined', direct_C=peaks[0], cg_C=peaks[1])


if __name__ == '__main__':
    v16()
    v17()
    v18()
    combined()
