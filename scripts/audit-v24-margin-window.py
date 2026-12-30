"""Replay the 36 A, L1 100 um failure with common cut data, without a global solve.

The only stored loads are projected R9 Joule powers. No copper temperatures
inside the free region are retained. This sensitivity check cannot qualify V24.
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

spec = importlib.util.spec_from_file_location('margin', Path(__file__).with_name('verify-v24-margin.py'))
margin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(margin)
ref, check = margin.ref, margin.check
FIXTURE = margin.TEMPLATE.with_name('v24-margin-window.npz')
# 4 x 4 mm at x = 39..43, y = 20.5..24.5 mm. Positive Y is up.
XY = np.array([78, 41])
KEYS = ('foil', 'rim', 'watts', 'labels', 'split')
SIGNATURE = 'dde7fc3eb1c6914695229b256765afa5f7483ff68188100c334a59b14f6a073f'


def crop(labels, split):
    local = split - (10*XY).astype(np.int32)
    x, y = XY
    return labels[y:y+8, x:x+8], local[((local >= 0) & (local < 80)).all(axis=1)]


def extract(root, holdout, out):
    """Regenerate from authenticated R9 arrays and a fresh public Gerber import."""
    digest = margin.validation.digest
    data = margin.validation.load(margin.PREVIOUS)
    check(digest(root/'comparison.json') == margin.R9, 'Changed R9 replay')
    saved = margin.validation.load(root/'comparison.json')
    geometry = root/'r9/geometry.npz'
    stage = root/'r9/registered-fine/fields.npz'
    check(digest(geometry) == saved['rounds']['9']['geometry.npz']
          and digest(stage) == data['frozen']['prior_digests']['fine']['fields']
          and digest(holdout) == data['digests']['fine']['holdout.npz'], 'Changed R9 field inputs')
    with np.load(geometry, allow_pickle=False) as grid:
        labels, split = crop(grid['labels'], grid['split'])
    with np.load(stage, allow_pickle=False) as prior, np.load(holdout, allow_pickle=False) as fields:
        box = prior['bounds'] - np.tile(40*XY, 2)
        keep = np.flatnonzero(((box[:, :2] >= 0) & (box[:, 2:] <= 320)).all(axis=1))
        check(not prior['mos_W'][:, keep].any(), 'A heater intersects the window')
        temp = fields['rise_K'][1][:, keep]
        power = fields['joule_W'][1][:, keep]
    # Use exact intersection on a 12.5 um lattice. Never spread a watt as a temperature.
    rim = np.full((4, 320, 320), np.nan)
    watts = np.full_like(rim, np.nan)
    for n, (x, y, u, v) in enumerate(box[keep]):
        rim[:, y:v, x:u] = temp[:, n, None, None]
        watts[:, y:v, x:u] = power[:, n, None, None]/((u-x)*(v-y))
    check(np.isfinite(rim).all() and abs(watts.sum()-power.sum()) < 1.e-14, 'Incomplete crop')
    rim[:, 80:-80, 80:-80] = 0.
    d = ref.contact.request('coarse', rated=True)
    board, _ = ref.blocks.engine.board(dict(d, cell=.5), artwork={})
    check(all(max(abs(v.x*1e3-41.), abs(v.y*1e3-22.5)) > 2.+v.diameter*500+.15
              for v in board.vias), 'Via or via rim intersects cut')
    src = ref.blocks.copper.CopperSource.of(board)
    raw = [src.raster(k) for k in range(4)]
    check(ref.v24.fingerprint(*raw) == ref.contact.PHYSICAL['thermal_sha256'], 'Changed Gerber pixels')
    foil = np.stack([a[::-1][820:980, 1560:1720] for a in raw])
    check(ref.v24.fingerprint(foil, rim, watts, labels, split) == SIGNATURE,
          'The local fixture does not match the authenticated reference')
    with out.open('xb') as file:
        np.savez_compressed(file, foil=foil, rim=rim, watts=watts, labels=labels, split=split)
    print(ref.v24.fingerprint(foil, rim, watts, labels, split))


def integrate(image, boxes):
    table = np.pad(image.cumsum(1).cumsum(2), ((0, 0), (1, 0), (1, 0)))
    x, y, u, v = boxes.T
    return table[:, v, u] - table[:, y, u] - table[:, v, x] + table[:, y, x]


def run_grid(problem, src, data, grid, kind, offset):
    blocks = ref.blocks
    mesh = blocks.rectangle_grid(grid[0], kind, grid[1])
    report = {}
    net = blocks.assemble(problem, mesh, src, report)
    check(net.nl == 7 and net.n_board == 4, 'Unexpected stack')
    box = mesh.bounds*(2//mesh.scale) + offset
    edge = mesh.exposed.any(axis=1)
    bc = np.zeros((net.nl, mesh.n))
    fixed = np.zeros_like(bc, dtype=bool)
    fixed[:4, edge] = True
    band = box[edge]
    check(((band[:, 2:] <= 80) | (band[:, :2] >= 240)).any(axis=1).all(), 'Cut hits excluded interior')
    bc[:4, edge] = integrate(data['rim'], band)/(band[:, 2:]-band[:, :2]).prod(axis=1)
    q = np.zeros_like(bc)
    q[:4] = integrate(data['watts'], box)
    total = data['watts'][:, offset:320-offset, offset:320-offset].sum()
    check(abs(q.sum()-total) < 1.e-14, 'Power not conserved')
    free = np.flatnonzero(~fixed.ravel())
    K = net.K[free][:, free].tocsc()
    solve = splu(K, permc_spec='MMD_AT_PLUS_A', options={'SymmetricMode': True}).solve
    state = bc.ravel().copy()
    rhs = (q.ravel() - net.K @ state)[free]
    for iteration in range(1, 81):
        flux = net.correction(state)
        check(abs(flux.sum()) < 1.e-12, 'Unbalanced deferred flux')
        update = solve(rhs + flux[free]) - state[free]
        state[free] += .8*update
        if abs(update).max() < 1.e-10:
            break
    residual = float(abs((net.K @ state - net.correction(state) - q.ravel())[free]).max())
    check(residual < 1.e-10 and abs(update).max() < 1.e-10, 'Unresolved window')
    return dict(bounds=mesh.bounds, rise_K=state.reshape(net.nl, -1)[:4]), dict(
        rows=len(state), iterations=iteration, residual_W=residual, capacity_J_K=report['capacity_J_K'],
        local_input_W=float(total))


def study():
    with np.load(FIXTURE, allow_pickle=False) as record:
        data = {name: record[name] for name in KEYS}
    check(ref.v24.fingerprint(*data.values()) == SIGNATURE, 'Changed local reference data')
    d = ref.contact.request('coarse', rated=True)
    results = []
    for width in (3, 4):
        trim = 4-width
        end = 8-trim
        problem, _ = ref.blocks.engine.board(dict(d, files=[], electrical={}, width=width, height=width, side=0.))
        problem.zones.clear()
        layer = data['foil'][:, 20*trim:20*end, 20*trim:20*end]
        problem.imported = ref.blocks.copper.imported_from_rasters(layer[:, ::-1].copy(), .025)
        src = ref.blocks.copper.CopperSource.of(problem)
        check(not problem.vias and all(np.array_equal(src.raster(k)[::-1], layer[k]) for k in range(4)),
              'Changed copper tile')
        for name, (labels, split) in [('R9', (data['labels'], data['split'])), ('R10', crop(*margin.geometry()))]:
            cells = split-10*trim
            cells = cells[((cells >= 0) & (cells < 20*width)).all(axis=1)]
            grid = labels[trim:end, trim:end], cells
            fields, stats = {}, {}
            for kind in ref.GRIDS:
                fields[kind], stats[kind] = run_grid(problem, src, data, grid, kind, 40*trim)
            check(abs(stats['coarse']['capacity_J_K']/stats['fine']['capacity_J_K']-1) < 1.e-10,
                  'Different heat capacities')
            plane, boxes, old = margin.previous_worst()
            boxes = boxes - np.tile((XY+trim)*20, 2)
            detail = ref.blocks.follow_up((plane, boxes, old), fields, grid[0].shape)
            delta, center, _, step = ref.blocks.nested_delta(fields['coarse'], fields['fine'])
            central = np.max(abs(center*step-width/2), axis=1) < .5
            results.append(dict(grid=name, window_mm=width, lanes=stats,
                                central_1mm_max_K=float(abs(delta[:, central]).max()),
                                target_signed_K=detail['previous_worst']['new_signed_K']))
    limit = ref.v24.GATES['maximum_K']
    check(all(abs(r['target_signed_K']) > limit for r in results if r['grid'] == 'R9'),
          'Unable to reproduce the local R9 failure')
    check(all(max(abs(r['target_signed_K']), r['central_1mm_max_K']) <= limit
              for r in results if r['grid'] == 'R10'), 'R10 local window failed')
    return dict(status='diagnostic_only', formal_pass=False, ampacity_verified=False,
                source_run=52620945876, fixture_sha256=SIGNATURE, current_A=36., results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--extract', nargs=2, type=Path, metavar=('R9_REPLAY', 'FINE_HOLDOUT_NPZ'))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    margin.init(args.source)
    if args.extract:
        extract(*args.extract, args.out)
    else:
        result = study()
        ref.write(args.out, result)
        for row in result['results']:
            print(row['grid'], row['window_mm'], row['target_signed_K'], row['central_1mm_max_K'])
