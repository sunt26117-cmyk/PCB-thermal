"""Offline geometry audit on the reconstructed BLDC case. Does not modify the solve.

Count copper boundaries and distinct verified nets in the same layer, both on
existing thermal leaves and on prospective dyadic parents. These are geometric
screens, not approvals to merge cells. Assumes this complete rectangular board.
"""
import argparse
import base64
import json
import numpy as np
from scipy.ndimage import distance_transform_edt, minimum_filter
import shapely as sh

from compare_bldc_shell_modes import parameters
import engine
import intake
from electrical.coupling import probe_solver
from signal_integrity.geometry import build
from verify_stage4_v24 import BOARD


def classes(board, low, high):
    """One flag per XY box, OR across layers. Exclude pure boundary touches."""
    edge, islands, different = np.zeros((3, len(low)), bool)
    origin = np.asarray(board['origin_mm'])
    for tree, owners in board['_indexes']:
        shapes = tree.geometries
        sh.prepare(shapes)
        ids = {name: i+1 for i, name in enumerate(sorted(set(owners)-{None, ''}))}
        labels = np.asarray([ids.get(name, 0) for name in owners], dtype=int)
        for begin in range(0, len(low), 8192):
            batch = slice(begin, begin+8192)
            boxes = sh.box(*(low[batch]+origin+1e-8).T, *(high[batch]+origin-1e-8).T)
            row, index = tree.query(boxes)
            hit = sh.intersects(shapes[index], boxes[row])
            row, index = row[hit], index[hit]
            if not len(row):
                continue
            # Prepared polygons can have a large bounding box around holes.
            edge[begin+row[~sh.covers(shapes[index], boxes[row])]] = True
            islands[batch] |= np.bincount(row, minlength=len(boxes)) > 1
            least = np.full(len(boxes), len(ids)+1)
            most = np.zeros(len(boxes), int)
            named = labels[index] > 0
            np.minimum.at(least, row[named], labels[index[named]])
            np.maximum.at(most, row[named], labels[index[named]])
            different[batch] |= least < most
    return edge, islands, different


def count(mask, flags):
    edge, islands, names = flags
    return dict(total=int(mask.sum()), mixed=int((mask & edge).sum()),
                multi_island=int((mask & islands).sum()), multi_net=int((mask & names).sum()))


def audit(data, overlay, far_mm):
    board = build(data)
    el = dict(data['electrical'], action='pick', ports=data['electrical']['ports'][:1])
    net = engine.run(dict(data, electrical=el))['electrical']['network']
    bits = np.frombuffer(base64.b64decode(net['mask_bits_le']), 'u1')
    mask = np.unpackbits(bits, bitorder='little', count=int(np.prod(net['shape']))).reshape(net['shape'])
    distance = distance_transform_edt(~mask.any(axis=0)) * net['pitch_mm']
    if overlay['encoding'] != 'u16le_xy_size':
        raise ValueError('Unknown mesh encoding')
    xy = np.frombuffer(base64.b64decode(overlay['data']), '<u2').reshape(-1, 3).astype(int)
    pitch = np.asarray(overlay['pitch_mm'])
    extent = np.array([board['width_mm'], board['height_mm']])
    shape = np.rint(extent/pitch).astype(int)
    if (not np.allclose(shape*pitch, extent) or np.prod(shape) > 4_000_000
            or not np.allclose(pitch[0], pitch[1]) or not mask.any()):
        raise ValueError('Unexpected BLDC geometry')
    lo, side = xy[:, :2], xy[:, 2]
    grid = np.zeros(shape[::-1], dtype=np.int16)
    for size in np.unique(side):
        x, y = lo[side == size].T
        for j in range(size):
            for i in range(size):
                grid[y+j, x+i] = size
    if not grid.all() or np.sum(side**2) != grid.size:
        raise ValueError('Expected complete, non-overlapping coverage')
    levels = np.unique(side)[:2]
    fine = side <= levels[-1]
    flags = classes(board, lo[fine]*pitch, (lo[fine]+side[fine, None])*pitch)
    def far(points):
        col, row = np.floor((points-net['origin_mm'])/net['pitch_mm']).astype(int).T
        return distance[row, col] >= far_mm
    remote = far((lo[fine]+side[fine,None]/2)*pitch)
    out = dict(names=len(board['nets']), leaves=len(side), far_mm=far_mm,
               fine_mm=(pitch[0]*levels).tolist(), fine=count(np.ones_like(remote), flags),
               remote_fine=count(remote, flags), candidate_groups={})
    # A complete 2x2 group can contract without inducing a 2:1 split only
    # if none of its face neighbours are smaller than one child.
    neighbours = minimum_filter(grid, footprint=[[0,1,0],[1,1,1],[0,1,0]], mode='nearest')
    holes = board['_drill_index']
    sh.prepare(holes.geometries)
    for size in levels:
        width = size*2
        parents, counts = np.unique(lo[side == size]//width, axis=0, return_counts=True)
        parents = parents[counts == 4]*width
        x, y = parents.T
        ok = np.ones(len(x), bool)
        for j in range(width):
            for i in range(width):
                ok &= neighbours[y+j,x+i] >= size
        a, b = parents[ok]*pitch, (parents[ok]+width)*pitch
        flags = classes(board, a, b)
        # Exclude the loaded corridor, the perimeter, and drills within one
        # mm. These screening distances are for this study only.
        select = far((a+b)*.5) & (a > 1.).all(1) & (b < extent-1.).all(1)
        shift = board['origin_mm']
        hits, _ = holes.query(sh.box(*(a+shift-1.).T, *(b+shift+1.).T))
        select[hits] = False
        out['candidate_groups'][str(width*pitch[0])] = dict(
            balanced=len(a), screened=count(select, flags),
            mixed_single_island=int((select & flags[0] & ~flags[1]).sum()))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--far-mm', type=float, default=5.)
    args = parser.parse_args()
    if not np.isfinite(args.far_mm) or args.far_mm < 0:
        parser.error('Expected a nonnegative screening distance')
    case = dict(parameters('smart', False), **intake.archive(BOARD.read_bytes()))
    case_mesh = probe_solver(case)
    if case_mesh.get('mesh') != 'quadtree' or not case_mesh.get('overlay'):
        raise SystemExit('No quadtree overlay available within the current budget')
    print(json.dumps(audit(case, case_mesh['overlay'], args.far_mm), indent=2))
