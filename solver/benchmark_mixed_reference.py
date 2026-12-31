"""BLDC spatial check with a separate, prescribed all-P1 spacing field.

Keep the same materials, ports and boundary laws as benchmark_mixed_primary.
No residual-arc simplification, remote thermal coarsening or pilot. This is an
h-convergence check, not an independent physical model or a measured truth.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from adaptive import mixed_board as mb, hybrid_mesh
from adaptive.hybrid_grading import grid_shape
from benchmark_mixed_primary import measure


def reference(electric, pitch, path, depth=1):
    # Fix the far pitch at 1 mm and halve the source/terminal pitch between
    # runs. Protect the complete driven region by dilating contact boxes.
    def plan(case, _nominal, _preset, pads, interfaces, *args):
        levels = np.full(grid_shape(case, pitch), round(np.log2(1./pitch)), np.uint8)
        detail = np.zeros_like(levels)
        y, x = np.ogrid[:len(levels), :levels.shape[1]]
        x, y = (x+.5)*pitch, (y+.5)*pitch
        for region in interfaces:
            a, b, c, d = region.bounds
            dx = np.maximum(a-x, x-c)
            dy = np.maximum(b-y, y-d)
            distance = np.maximum(dx, dy)
            for r, grade in [(7., 2), (4., 1), (1.5, 0)]:
                np.minimum(levels, grade, out=levels, where=distance < r)
            if depth == 2:
                np.maximum(detail, 1, out=detail, where=distance < .25+pitch)
            detail[distance < .25] = depth
        return pitch, levels, detail, dict(budget_limited=False, feedback_floor=0, resin_steps=depth)

    heat = mb.build_heat
    def triangles(*args, **kwargs):
        return heat(*args, **kwargs, triangulate=True)

    # The generic length/pitch bound assumes the finest spacing on every
    # remote trace. Raise that count cap only in this isolated experiment.
    # Retain the normal desktop byte checks and never run on UI inputs.
    with patch.object(hybrid_mesh, '_MAX_NODES', 950000), \
            patch.object(mb, '_plan', plan), patch.object(mb, 'build_heat', triangles), \
            patch.object(mb, 'compact_arcs', lambda case,*a,**kw:(case, {})), \
            patch.object(mb, '_smooth_controls', lambda *a:np.empty(0, int)):
        result = measure(electric, 'fast', path.with_suffix('.npz'))
    result.update(method='local_P1_reference', detail_mm=pitch/(1 << depth), background_mm=1.)
    path.write_text(json.dumps([result], ensure_ascii=False, indent=2, allow_nan=False))
    print(path, result['peak_C'], result.get('drop_mV'), result['nodes'], result['elapsed_s'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', choices=['thermal', 'electric'], required=True)
    parser.add_argument('--pitch', type=float, choices=[.125, .0625], required=True)
    parser.add_argument('--depth', type=int, choices=[1, 2], default=1)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    reference(args.analysis == 'electric', args.pitch, args.out, args.depth)
