"""Audit a synthetic 4-layer plated-through power feed with Gerber and Excellon imports.

Run python -B scripts/verify_net_board_family.py [--out NEW_DIRECTORY].
The layout and loads are illustrative and have no hardware calibration.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'solver')]

import numpy as np
from mesh_history import compare_traces, trace_solve
from verify_net_coarsen import flash
from verify_submodel import (_base_payload, _gerber_rect, _make_excellon,
                             _make_outline_gerber, _wrap_gerber)


def fixture():
    """Two parallel 0.4 mm plated barrels link perpendicular L1 and L4 rails."""
    w, h = 25.6, 19.2
    data = _base_payload(width=w, height=h, cu=[35, 70, 35, 35], cell=1.6,
                         heat=8., cool=0., steps=12)

    def foil(name, *islands):
        parts = []
        for net, x0, y0, x1, y1 in islands:
            parts += [_gerber_rect(x0, y0, x1, y1), flash(net, x0+.5, y0+.5)]
        return dict(name=name, text=_wrap_gerber(parts))

    data.update(
        rasterMM=.1, layers=4, fields=False, gaps=[.16, 1.105, .16],
        edge=dict(name='edge.gko', text=_make_outline_gerber(
            [(0, 0), (w, 0), (w, h), (0, h)])),
        files=[
            foil('top.gtl', ('BUS', 1., 4., 8., 6.),
                 ('A', 9.55, 1.15, 23.45, 7.15), ('B', 9.55, 8.55, 23.45, 17.85)),
            foil('inner1.g1', ('SPREADER', .65, 6.55, 24.95, 18.55)),
            foil('inner2.g2', ('PLANE', 8.55, .65, 24.95, 18.55)),
            foil('bottom.gbl', ('BUS', 5.5, 4., 8., 12.),
                 ('C', 10.25, 2.25, 15.75, 16.95), ('D', 17.25, 2.25, 23.75, 16.95))],
        drill=dict(name='board-PTH.drl', text=_make_excellon([(6.3, 5.), (7.2, 5.)])),
        pth=True, sources=[['Q', 4, 6.8, 8.5, 1.6, 2., .65]],
        probes=[['Q4', 4, 6.8, 8.5, .4, .4], ['Remote', 2, 15., 10., .4, .4]])
    data['electrical'] = dict(
        enabled=True, action='coupled', thermal_mode='smart', transient_backend='cpu',
        pixel_mm=.1, cell_mm=.2, maps=False, current_A=8., alpha_per_K=.00393,
        ports=[dict(layer=1, x_mm=1.6, y_mm=5., w_mm=.6, h_mm=1.4),
               dict(layer=4, x_mm=6.8, y_mm=11.4, w_mm=1.6, h_mm=.6)],
        adaptive_mesh=dict(enabled=True, solver='cg', max_level=2, max_extra_level=2,
                           halo=2, source_edge_detail=True))
    return data


def verify(directory):
    data = fixture()
    trial = deepcopy(data)
    trial['electrical']['adaptive_mesh']['net_coarsen'] = True
    runs = []
    for label, request in [('original', data), ('merged', trial)]:
        result = trace_solve(request, directory / label)
        e = result['electrical']
        assert e['resolved'] and not e['exceeded'] and e['first_exceeded'] is None
        assert abs(result['transient_balance_W']) < 1e-6
        assert abs(e['projected_W'] - e['copper_W']) < 1e-8
        assert len(e['vias']) == 2
        segments = np.array([v['segments_A'] for v in e['vias']])
        assert segments.shape == (2, 3) and (segments > 0.).all()
        np.testing.assert_allclose(segments.sum(axis=0), data['electrical']['current_A'],
                                   rtol=0., atol=1e-7)
        runs.append(dict(thermal_nodes=e['performance']['thermal_nodes'],
                         electrical_nodes=e['nodes'], via_segments_A=segments.tolist(),
                         transient_board_peak_C=result['transient_board_peak_C'],
                         max_drop_mV=e['max_drop_mV'], copper_W=e['copper_W'],
                         projected_W=e['projected_W'], first_exceeded=e['first_exceeded'],
                         balance_W=result['transient_balance_W']))
    report = compare_traces(directory / 'original', directory / 'merged')
    report.update(original_run=runs[0], merged_run=runs[1], request=data,
                  merge=e['adaptive_mesh']['net_coarsen'])
    if report['hotspot_layer_changes'] or report['max_hotspot_shift_mm'] >= 1e-10:
        report['failures'].append('hotspot moved')
    if min(report['merged_region_rise_K']) <= 1.:
        report['failures'].append('insufficient heating at merged leaves')
    report['passed'] = report['passed'] and not report['failures']
    (directory / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False,
                                                    default=lambda x: x.item()),
                                          encoding='utf-8')
    assert report['passed'], report['failures']
    assert runs[1]['thermal_nodes'] < runs[0]['thermal_nodes']
    assert runs[1]['electrical_nodes'] == runs[0]['electrical_nodes']
    print('PASS 4-layer PTH, 8 A, 8 s', report['accepted_steps'], 'accepted steps,',
          report['max_cell_K'], 'K maximum difference, merged-region rise by layer (K)',
          report['merged_region_rise_K'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Keep raw fields and report.json in a new directory')
    args = parser.parse_args()
    if args.out is None:
        with TemporaryDirectory() as temp:
            verify(Path(temp))
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        verify(args.out)
