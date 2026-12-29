"""Count the rectangular V24 smart mesh without constructing the thermal graph.

--self-test compares all 16 choices to actual small Gerber meshes.
--report FILE costs the full BLDC fixture. No thermal solver runs in this study.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import binary_dilation

import engine
from adaptive import coupled, quadtree
from electrical.multinet import build_circuit
from electrical.topology import Topology
from pcbthermal import memory
from pcbthermal.raster_topology import RasterTopology
from verify_v24_accuracy import Audit, check_connectivity, check_room, payload, require


def split_maps(target, seed, halo, levels):
    """Source quadrant merging preserves the original level-one closure."""
    # A cell split once forces every face-neighbour to be at most its size.
    # R1-R4 can require two local levels, so seed this closure at half base.
    split = binary_dilation(target == 2) | (target > 0)
    maps = [split]
    y, x = target.shape
    for level in range(1, levels+1):
        needed = binary_dilation(split)  # four faces, no corner contacts
        if level == 1:
            needed |= binary_dilation(seed, np.ones((3, 3), bool), iterations=halo)
        # A partial dyadic block must split even in unmarked board corners.
        split = np.logical_or.reduceat(needed, np.arange(0, needed.shape[0], 2), axis=0)
        split = np.logical_or.reduceat(split, np.arange(0, needed.shape[1], 2), axis=1)
        split[y >> level:, :] = True
        split[:, x >> level:] = True
        maps.append(split)
    return maps


def counts(target, maps, trimmed=0):
    """Yield counts keyed by the number of native pixels per side."""
    n2 = int(np.count_nonzero(target == 2))
    hist = {1: 16*n2 - 4*trimmed, 2: 4*(int(maps[0].sum()) - n2) + trimmed}
    for level, split in enumerate(maps):
        side = 4 << level
        # Count complete unsplit blocks. Each larger such block replaces
        # exactly four children at the preceding stride, including at edges.
        hist[side] = int(np.count_nonzero(~split))
        if level:
            hist[side//2] -= 4*hist[side]
            yield hist.copy()


def seed_mask(p, rt, hot, base):
    """Same two-sided copper edges and box centre tests as _build_at_level."""
    board = p.board
    seed = rt.topology_seed(base, rt.width, rt.height)
    ny, nx = seed.shape
    require(rt.foil.shape == (board.layers, 4*ny, 4*nx) and
            np.allclose([rt.width, rt.height], [nx*base, ny*base], rtol=0, atol=1e-9)
            and abs(rt.y_origin) < 1e-9 and abs(4*rt.pitch-base) < 1e-10,
            'Expected registered four-pixel V24 cells')
    edge = np.zeros((rt.ny, rt.nx), bool)
    for layer in rt.foil:
        change = layer[1:] != layer[:-1]
        edge[1:] |= change
        edge[:-1] |= change
        change = layer[:, 1:] != layer[:, :-1]
        edge[:, 1:] |= change
        edge[:, :-1] |= change
    seed |= edge.reshape(ny, 4, nx, 4).any((1, 3))
    boxes = [(h.polygon.min(axis=0), h.polygon.max(axis=0)) for h in p.heaters]
    for v in p.vias:
        point = np.array([v.x, v.y])
        boxes.append((point-v.diameter/2, point+v.diameter/2))
    boxes.extend((point-base*1e-3, point+base*1e-3) for point in hot)
    pitch = np.array([board.width/rt.nx, board.height/rt.ny])
    xs = (np.arange(rt.nx)+.5)*pitch[0]
    ys = (np.arange(rt.ny)+.5)*pitch[1]
    for lo, hi in boxes:
        low, high = lo-2*pitch, hi+2*pitch
        x0, x1 = xs.searchsorted(low[0]), xs.searchsorted(high[0], side='right')
        y0, y1 = ys.searchsorted(low[1]), ys.searchsorted(high[1], side='right')
        if x1 > x0 and y1 > y0:
            seed[y0//4:(y1+3)//4, x0//4:(x1+3)//4] = True
    return seed


def compare_small(p, rt, hot, base, halo, level, hist, target, maps, detail=False, quadrants=None):
    mesh = quadtree.build(p, base*(1 << level), level, halo, hot, refine_radius=base*1e-3,
                          max_extra_level=2, raster_topology=rt, allow_coarse_raster=True,
                          source_edge_detail=detail)
    quadtree.validate_mesh_topology(mesh, full_rectangle=True)
    require(mesh.extra_level == 2 and not mesh.residual_multi_island, 'Unresolved fixture')
    require(len(mesh.size) == sum(hist.values()), 'Leaf count mismatch')
    for size, count in hist.items():
        points = mesh.origin[mesh.size == size]
        require(len(points) == count, f'Size {size} count mismatch')
        x, y = (points//max(4, size)).T
        if size < 4:
            if quadrants is not None:
                px, py = (points//2).T
                native = quadrants[py, px] == 2
            else:
                native = target[y, x] == 2
            valid = maps[0][y, x] & (native == (size == 1))
        else:
            index = size.bit_length()-3
            valid = ~maps[index][y, x]
            if index < level:
                valid &= maps[index+1][y//2, x//2]
        require(np.all(valid), f'Size {size} location mismatch')


def setup_board(d):
    """Shared dual-raster V24 preparation, including physical connectivity checks."""
    cfg = d['electrical']
    dc_art, art = {}, {}
    dc, _ = engine.board(Audit(d, {}).dc_input(d), artwork=dc_art)
    circuit = build_circuit(Topology(dc, dc_art, cfg), dict(cfg, _sources=d['sources']))
    require(not circuit.topology_conflicts and circuit.net_tier == 'power', 'Unexpected VIN topology')
    p, _ = engine.board(d, artwork=art)
    require(not p.board.rings() and not p.zones and not d.get('pads') and not d.get('heatsinkBlocks')
            and not p.heaters and d['fields'] is False and d['runMode'] == 'steady',
            'Only the rectangular V24 steady fixture is supported')
    for name, layer, x, y, w, h, _ in d['sources']:
        p.add_heater(layer, 1, rect=(x-w/2, y-h/2, x+w/2, y+h/2), name=name)
    cells = int(round(d['width']/d['rasterMM']))*int(round(d['height']/d['rasterMM']))
    check_room('v24_thermal_topology', (18*p.board.layers+96)*cells)
    rt = RasterTopology(p, art)
    connectivity = check_connectivity(circuit, rt)
    levels = range(1, 9)
    base, = {coupled.raster_fine_cells(p, d['cell'], level, 2)[0] for level in levels}
    hot = coupled._hotspots(circuit, p.board.ambient, base)
    return p, circuit, rt, connectivity, base, hot


def study(tiny, source_edge_detail=False):
    d = payload('full', 'smart', 150., tiny=tiny)
    if tiny:
        if source_edge_detail:
            # Touch the lower edge of the strip in the registered detail test.
            d['sources'][0][3] = 1.1
        # Two off-net islands separated by a 25 um gap within a base cell.
        from verify_submodel import _gerber_rect, _wrap_gerber
        d['files'][0]['text'] = _wrap_gerber([_gerber_rect(.5, 1, 7.5, 3),
                                              _gerber_rect(.4, .25, .625, .5),
                                              _gerber_rect(.65, .25, .95, .5)])
    start = time.perf_counter()
    p, circuit, rt, connectivity, base, hot = setup_board(d)
    cells = rt.nx*rt.ny
    levels = range(1, 9)
    layers, per_node, extra, overhead = coupled.mesh_costs(p, d, circuit, {})
    fixed = int(memory.baseline_bytes() + overhead + per_node*extra)
    per_leaf = per_node*layers + 1024
    budget = int(memory.desktop_budget_bytes())
    t = time.perf_counter()
    check_room('v24_split_maps', 8*cells)
    target = rt.refinement_targets(base, rt.width, rt.height)
    require(target.max() == 2, 'Expected both local refinement levels')
    seed = seed_mask(p, rt, hot, base)
    first, second = int((target == 1).sum()), int((target == 2).sum())
    rows = []
    original = target
    for halo in (1, 2):
        detail = {}
        quadrants = None
        if source_edge_detail:
            mask, detail = quadtree.source_edge_targets(p, rt, base*.001, original.shape, halo,
                                                       hot, base*.001)
            require(mask is not None and detail['active'], 'Inactive source detail')
            quadrants = quadtree.source_quadrants(p, rt, base*.001, original, mask, halo,
                                                   detail, hot, base*.001)
            target = original.copy()
            detail['promoted_cells'] = int(np.count_nonzero(target[mask] < 2))
            target[mask] = 2
        maps = split_maps(target, seed, halo, max(levels))
        for level, hist in enumerate(counts(target, maps, detail.get('uniform_quadrants', 0)), 1):
            if tiny:
                compare_small(p, rt, hot, base, halo, level, hist, target, maps, source_edge_detail,
                              quadrants)
            root = 4 << level
            total = sum(hist.values())
            area = sum(s*s*n for s, n in hist.items())
            require(area == cells and min(hist.values()) >= 0, 'Coverage mismatch')
            base_area = sum(s*s*n for s, n in hist.items() if s <= 4)
            require(base_area == (target.size-4*np.count_nonzero(~maps[1]))*16,
                    'Base area mismatch')
            estimate = fixed + per_leaf*total
            rows.append(dict(source_edge_detail=detail, halo=halo, max_level=level, root_mm=base*(1 << level),
                             leaves=total, thermal_rows=layers*total, count_by_pixel_side=hist,
                             refined_coverage=1-hist[root]*root**2/area, base_or_finer_coverage=base_area/area,
                             estimated_cg_bytes=estimate, exceeds_budget=estimate >= budget))
    return dict(fixture='tiny' if tiny else 'BLDC', formal_pass=False, thermal_topology=rt.signature,
                connectivity=connectivity, base_mm=base, hot_seeds=len(hot), heaters=len(p.heaters),
                vias=len(p.vias), level1=first, level2=second, target_leaves=4*first+16*second,
                max_budget_leaves=max(0, (budget-fixed-1)//per_leaf),
                budget_bytes=budget, fixed_bytes=fixed, bytes_per_leaf=per_leaf, candidates=rows,
                setup_s=t-start, count_and_check_s=time.perf_counter()-t, peak_bytes=memory.peak_rss_bytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--report', type=Path)
    parser.add_argument('--source-edge-detail', action='store_true', help='Promote source and Joule edges')
    args = parser.parse_args()
    if args.report is not None and args.report.exists():
        parser.error('Supply a new report path')
    result = study(args.self_test, args.source_edge_detail)
    if args.report is not None:
        with args.report.open('x', encoding='utf-8') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
    print(json.dumps(result, allow_nan=False))
