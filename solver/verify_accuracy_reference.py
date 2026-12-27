"""Steady coupled regression against a fine uniform board, not an exact solution."""
import json

import numpy as np

from verify_adaptive import coupled_payload, solve


def run():
    pitch = .125
    reference, ref_config = coupled_payload(False, cell=pitch)
    adaptive, test_config = coupled_payload(True, cell=pitch)
    # Hold geometry, ports, excitation and DC discretization fixed.
    assert dict(ref_config, adaptive_mesh=test_config['adaptive_mesh']) == test_config
    ref_result, ref_field, ref_net, _ = solve(reference)
    display = ref_field.shape[-2:]
    test_result, test_field, test_net, _ = solve(adaptive, display)
    ref, test = ref_result['electrical'], test_result['electrical']
    assert ref['resolved'] and test['resolved']
    assert ref['thermal_mesh'] == 'board' and ref['thermal_cell_mm'] == pitch
    assert test['thermal_mesh'] == 'quadtree' and np.ptp(test_net.mesh.size) > 0
    assert ref['nodes'] == test['nodes'] > 0 and ref['branches'] == test['branches'] > 0
    assert ref_field.shape == test_field.shape and display == (80, 160)

    # Matrix rows count thermal unknowns; field pixels sample only the displayed layers.
    ref_dof, test_dof = ref_net.K.shape[0], test_net.K.shape[0]
    assert 0 < test_dof < ref_dof
    error = np.abs(test_field - ref_field)
    maximum = float(error.max())
    p95 = float(np.percentile(error, 95))
    hotspot = abs(test['peak_C'] - ref['peak_C'])  # Includes package junctions.
    drop = abs(test['drop_mV'] - ref['drop_mV'])
    resistance = abs(test['effective_mOhm'] - ref['effective_mOhm'])
    assert ref['drop_mV'] > 0 and ref['effective_mOhm'] > 0
    drop_rel = drop / ref['drop_mV']
    resistance_rel = resistance / ref['effective_mOhm']
    metrics = dict(reference_cell_mm=pitch, display_ny=display[0], display_nx=display[1],
                   reference_dof=ref_dof, adaptive_dof=test_dof, thermal_mesh=test['thermal_mesh'],
                   electrical_nodes=ref['nodes'], electrical_branches=ref['branches'],
                   maximum_K=maximum, p95_K=p95, hotspot_K=float(hotspot),
                   drop_error_mV=float(drop), resistance_error_mOhm=float(resistance),
                   drop_relative_error=float(drop_rel), resistance_relative_error=float(resistance_rel))
    # Fixture-specific limits: half a kelvin locally and 0.2% electrically.
    assert maximum <= .5 and p95 <= .25 and hotspot <= .5, metrics
    assert drop_rel <= .002 and resistance_rel <= .002, metrics
    return metrics


if __name__ == '__main__':
    print(json.dumps(run(), allow_nan=False))
