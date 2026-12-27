"""Fixed small-window local grid sensitivity on the real BLDC board.

Q3 only, global 1 mm, 3 mm margin, one-way.  The 0.5 -> 0.25 mm step also
lets the local resampler use 0.05 -> 0.025 mm copper pixels, so this is a
joint local grid/raster sensitivity, not a pure thermal-grid convergence test.
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import engine
import submodel
from verify_board_seams import BOARD, payload


def run(margin=3.):
    if not submodel._NATIVE_64 or np.dtype(np.intp).itemsize != 8:
        raise RuntimeError('Use PCB_THERMAL_NATIVE_64BIT=1 on native x64')
    base, _ = payload(1.)
    p = base['parts']['Q3']
    base['sources'] = [['Q3', 1, p['x'], p['y'], 4.5, 4., 1.]]
    base['probes'] = [['P_Q3', 1, p['x'], p['y'], 1., 1.]]
    base['fields'] = True
    ref_data = dict(base, cell=.5, rasterMM=.05)
    t = time.monotonic()
    ref_run = engine.run(ref_data)
    ref_meta = ref_run['fields_meta']
    ref_field = np.frombuffer(engine.LAST_FIELD_BYTES, dtype='<f4').reshape(
        ref_meta['moments'], ref_meta['cases'], ref_meta['layers'], ref_meta['ny'], ref_meta['nx'])
    ref_probe = float(ref_run['steady'][0][0])
    ref_peak = float(ref_field.max())
    assert math.isclose(ref_run['pixel_um'], 50.) and abs(ref_run['balance']) < 1e-6
    result = dict(
        board='Gerber_无刷驱动_2026-12-25.zip', source='Q3', power_W=1.,
        global_mm=1., margin_mm=margin, one_way=True,
        reference=dict(cell_mm=.5, pixel_um=50., nodes=ref_run['nodes'], probe_rise_K=ref_probe,
                       peak_board_rise_K=ref_peak, balance_W=ref_run['balance']),
        windows=[], seconds={"reference": time.monotonic()-t},
    )
    engine.LAST_FIELD_BYTES = None
    for fine in (.5, .25):
        d = dict(base, cell=1., fields=False,
                 submodel=dict(window_strategy='fixed', multi_window=False, margin_mm=margin,
                               fine_cell_mm=fine, bidirectional_power=False, max_margin_trials=1))
        t = time.monotonic()
        raw = submodel.run_submodel(d, margin_mm=margin, fine_cell_mm=fine,
                                    target_names=['Q3'], bidirectional_power=False)
        q = raw['quality']
        e = raw['energy']['steady']
        probe = float(raw['probe_steady_rise_K']['P_Q3'])
        peak = float(raw['max_steady_board_rise_K'])
        w = raw['window']
        assert math.isfinite(q['seam_max_K']) and q['seam_samples'] > 0 and q['seam_location']
        assert math.isclose(e['input_W'], 1.) and abs(e['error_W']) < 1e-6
        assert 0 <= q['cut_pct_of_steady_power'] < 5 and math.isclose(raw['mesh']['raster_pixel_mm'], fine/10., rel_tol=1e-6)
        result['windows'].append(dict(
            fine_mm=fine, raster_mm=raw['mesh']['raster_pixel_mm'],
            local_nodes=raw['mesh']['local_matrix_nodes'], bounds_mm=[
                w['x_I_min'], w['x_I_max'], w['y_I_min'], w['y_I_max']],
            area_fraction=w['window_area_ratio'],
            seam_K=q['seam_max_K'], seam_where=q['seam_location'],
            cut_pct=q['cut_pct_of_steady_power'], rating=q['rating'], reasons=q['reasons'],
            probe_rise_K=probe, peak_board_rise_K=peak,
            probe_delta_vs_reference_K=probe-ref_probe,
            peak_delta_vs_reference_K=peak-ref_peak,
            energy_error_W=e['error_W'],
        ))
        result['windows'][-1]['seconds'] = time.monotonic()-t
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--margin', type=float, default=3.)
    result = run(parser.parse_args().margin)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
