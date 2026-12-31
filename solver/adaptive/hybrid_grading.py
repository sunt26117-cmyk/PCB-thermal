"""Load-driven targets for the local electric sheet and layered thermal solve.

Inputs are absolute cold loss (W/mm²) and pilot temperature gradient (K/mm).
The pitches are the finest nominal pitches; level n permits pitch * 2**n.
"""
import math

import numpy as np
from scipy.ndimage import minimum_filter

from pcbthermal import memory


def grid_shape(case, pitch):
    from .hybrid_mesh import _MAX_TARGET_CELLS
    x, y, right, top = case.bounds
    ny, nx = math.ceil((top-y)/pitch), math.ceil((right-x)/pitch)
    if (ny*nx > _MAX_TARGET_CELLS or
            not memory.check_desktop_budget('hybrid_targets', ny*nx*64)[0]):
        raise ValueError('分级目标图超出预算，请增大最小步长或缩小窗口')
    return ny, nx


def _field(mesh, op, values, origin, pitch, shape):
    # A single incident sliver should not dominate the load estimate for an
    # entire pilot square. Use area-weighted values, leaving empty cells cold.
    xy = op.mean @ mesh.xy
    ij = np.floor((xy-origin)/pitch).astype(int)
    ny, nx = shape
    i = np.clip(ij[:, 0], 0, nx-1) + nx*np.clip(ij[:, 1], 0, ny-1)
    a = np.bincount(i, op.areas, minlength=nx*ny)
    v = np.bincount(i, values, minlength=nx*ny)
    return np.divide(v, a, out=np.zeros_like(v), where=a > 0).reshape(shape)


def indicators(case, pilot, pitch, current_A, dt):
    """One cold DC solve and one linear thermal prediction, never a Picard loop."""
    heat, sheet = pilot.heat, pilot.electric
    shape = grid_shape(case, pitch)
    origin = case.bounds[:2]
    q = pilot.base.copy()
    loss = np.zeros(shape)
    copper_W = 0.
    if sheet is not None and current_A:
        dc = sheet.solve(current_A, heat.board.ambient)
        q[case.layer] += pilot.M @ dc.power_W
        copper_W = float(dc.power_W.sum())
        loss = _field(sheet.mesh, sheet.op, dc.power_W, origin, pitch, shape)
    temp = heat.solve(q, dt=dt)
    # op.energy(T,1) integrates |grad T|² dA for both Q1 and P1. Preserve
    # the steepest layer. A transient pilot predicts one BE step to the
    # requested horizon, not a steady state on an insulated component.
    energy = np.zeros_like(heat.op.areas)
    for layer in temp:
        np.maximum(energy, heat.op.energy(layer, 1.), out=energy)
    gradient = np.sqrt(_field(heat.mesh, heat.op, energy, origin, pitch, shape))
    return loss, gradient, dict(cold_joule_W=copper_W, max_loss_W_mm2=float(loss.max()),
                                max_gradient_K_mm=float(gradient.max()), pilot_pitch_mm=pitch)


def _halo(levels, origin, bounds, pitch, radius, core=0):
    # Distance from a *cell*, not a point, to the footprint. Limit the work
    # to a cropped box around the footprint even for dense via arrays.
    outer = radius + 5*pitch
    a, b, c, d = bounds
    x0, y0 = origin
    i0 = max(0, math.floor((a-outer-x0)/pitch))
    j0 = max(0, math.floor((b-outer-y0)/pitch))
    i1 = min(levels.shape[1], math.ceil((c+outer-x0)/pitch))
    j1 = min(levels.shape[0], math.ceil((d+outer-y0)/pitch))
    x = x0 + pitch*np.arange(i0, i1)
    y = y0 + pitch*np.arange(j0, j1)
    dx = np.maximum(0, np.maximum(a-x-pitch, x-c))
    dy = np.maximum(0, np.maximum(b-y-pitch, y-d))
    distance = np.hypot(dx, dy[:, None])
    block = levels[j0:j1, i0:i1]
    for level, margin in enumerate((0, 2*pitch, 5*pitch), start=core):
        if level < 3:
            np.minimum(block, level, out=block, where=distance <= radius+margin)


def targets(case, pitch, coarse, loss, gradient, *, electric, current_A):
    shape = grid_shape(case, pitch)
    # Engineering thresholds in W/mm² and K/mm. Unlike per-net percentiles,
    # increasing the actual drive can move a region across multiple levels.
    q_limits = (.00015, .0012, .004) if electric else (.0005, .003, .012)
    g_limits = (1., 4., 10.) if electric else (.25, 1.25, 4.)
    tier = 3 - np.maximum(np.searchsorted(q_limits, loss, side='right'),
                          np.searchsorted(g_limits, gradient, side='right'))
    indices = [np.minimum(((np.arange(n)+.5)*pitch/coarse).astype(int), limit-1)
               for n, limit in zip(shape, tier.shape)]
    levels = tier[np.ix_(*indices)].astype(np.uint8)
    # Keep one buffer cell around a high-gradient or high-loss pilot square.
    levels = minimum_filter(levels, size=3, mode='nearest')
    origin = case.bounds[:2]
    for _, region, watts in case.sources:
        if watts > 0:
            density = watts/region.area
            # A rectangle is a thermal source. On the electrical sheet
            # temperature gradients matter mainly for the change in rho(T).
            radius = min(1.5, .8*math.sqrt(density)) + .5*pitch
            _halo(levels, origin, region.bounds, pitch, radius, core=int(electric))
    if case.foil is not None:
        for contact in (case.source, case.sink):
            radius = max(.5*pitch, min(.6, .10*math.sqrt(abs(current_A))))
            _halo(levels, origin, contact.bounds, pitch, radius,
                  core=0 if electric or abs(current_A) >= 5 else 1)
    for x, y, diameter in case.vias:
        r = diameter*.5
        _halo(levels, origin, (x-r, y-r, x+r, y+r), pitch, .5*pitch)
    return levels, _stats(case, pitch, levels)


def _stats(case, pitch, levels):
    # Requested area fractions before 2:1 propagation and CAD cuts.
    shape = levels.shape
    ny, nx = shape
    x0, y0, x1, y1 = case.bounds
    weights = np.ones(shape)
    weights[:, -1] *= (x1-x0)/pitch - (nx-1)
    weights[-1] *= (y1-y0)/pitch - (ny-1)
    pct = 100*np.bincount(levels.ravel(), weights.ravel(), minlength=4)/weights.sum()
    stats = dict(min_mm=pitch*(2**int(levels.min())), max_mm=pitch*(2**int(levels.max())),
                 core_pct=float(pct[0]), target_pct=pct.tolist())
    return stats


def loaded_resin(case, pitch, levels, stats):
    """Resolve directly heated resin at the edge of a device's copper land.

    A nominal footprint can straddle very narrow exposed dielectric. When
    power is assigned to that resin too, a hot strip can be missed even by
    the graded pilot. Don't magnify the drill raster or the electrical mesh.
    """
    import shapely as s
    from scipy.ndimage import maximum_filter
    bare = []
    for k, area, power in case.sources[:case.device_count]:
        if power < .05*area.area:
            continue
        contact = area.intersection(case.domain)
        resin = contact.difference(case.copper[k])
        if 1.e-8 < resin.area < contact.area-1.e-8:
            bare.append(resin)
    if not bare:
        return pitch, levels, stats
    # The two extra levels are confined to the mixed source, with at most
    # one nominal pitch of halo. The original maximum target size is bounded
    # by the existing 4-level mesh representation.
    resin = s.union_all(bare)
    s.prepare(resin)
    x0, y0 = case.bounds[:2]
    # Fine presets below .1 mm must not make this protected strip *coarser*
    # than .1 / 4. Keep a .025 mm floor, and map grades by physical position
    # when it is not a dyadic subdivision of the nominal pitch.
    for extra in (2, 1):
        step = max(.025, pitch / (1 << extra))
        ratio = pitch / step
        if ratio < 2 or levels.size*ratio**2 > 1_000_000:
            continue
        ny, nx = grid_shape(case, step)
        y, x = np.ogrid[:ny,:nx]
        hits = s.contains_xy(resin, x0+(x+.5)*step, y0+(y+.5)*step)
        mask = maximum_filter(hits, size=2*math.ceil(ratio)+1)
        count = int(mask.sum())
        if not count or count*len(case.cu) > 24000:
            continue
        j = np.minimum(((np.arange(ny)+.5)/ratio).astype(int), levels.shape[0]-1)
        i = np.minimum(((np.arange(nx)+.5)/ratio).astype(int), levels.shape[1]-1)
        detail = np.minimum(levels[np.ix_(j, i)]+int(math.log2(ratio)), 4)
        detail[mask] = 0
        return step, detail, dict(_stats(case, step, detail), resin_steps=extra, resin_cells=count)
    stats['resin_limited'] = True
    return pitch, levels, stats


def _resin_hits(case, pitch, shape, footprints):
    """Mark nominal cells sharing area with directly heated dielectric."""
    import shapely as s
    from .hybrid_mesh import _GRID
    hits = np.zeros(shape, bool)
    origin = np.asarray(case.bounds[:2])
    for k, area, power in case.sources[:case.device_count]:
        if power <= 0 or power < .05*area.area:
            continue
        contact = area.intersection(case.domain)
        resin = contact.difference(case.copper[k])
        if not 1.e-8 < resin.area < contact.area-1.e-8:
            continue
        # Use the same precision as CAD noding. Sharing only a corner or
        # an edge is insufficient, but even a strip missing every cell
        # centre can have positive overlap. Never enumerate remote cells.
        resin = s.set_precision(resin, _GRID)
        if resin.is_empty:
            continue
        footprints.append(contact.bounds)
        lo, hi = np.reshape(resin.bounds, (2, 2))
        x, y = np.maximum(0, np.floor((lo-origin)/pitch).astype(int))
        right, top = np.minimum(shape[::-1], np.ceil((hi-origin)/pitch).astype(int))
        width = right-x
        count = width*(top-y)
        for start in range(0, count, 4096):
            j, i = np.divmod(np.arange(start, min(start+4096, count)), width)
            a, b = origin[0]+(x+i)*pitch, origin[1]+(y+j)*pitch
            cells = s.set_precision(s.box(a, b, a+pitch, b+pitch), _GRID)
            hits[y+j, x+i] |= s.relate_pattern(resin, cells, '2********')
    return hits


def resin_detail(case, pitch, levels, depth=2):
    """Refine a mixed heater locally, keeping the board-wide dyadic origin."""
    from scipy.ndimage import maximum_filter
    from .hybrid_mesh import _detail_bound
    footprints = []
    hits = _resin_hits(case, pitch, levels.shape, footprints)
    stats = dict(resin_hits=int(hits.sum()), resin_steps=0, resin_cells=0,
                 resin_extra_nodes=0, resin_min_mm=pitch, resin_limited=False)
    if not stats['resin_hits']:
        return levels, None, stats
    # Protect one full nominal cell around all hits, then drop one level
    # per ring. Lock the outermost ring at nominal pitch before balancing.
    core = maximum_filter(hits, size=3)
    for extra in range(depth, 0, -1):
        step = pitch/(1 << extra)
        if step < .025:
            continue
        detail = core.astype(np.uint8)*extra
        if extra == 2:
            np.maximum(detail, maximum_filter(core, size=3), out=detail)
        added = int(_detail_bound(detail))
        if added*len(case.cu) > 24000:
            continue
        protected = levels.copy()
        # Resolve spreading into the surrounding foils as well as the
        # actual dielectric sliver. Cap the two radii at 20 and 40
        # nominal cells so a fine tier cannot inflate the spread unboundedly.
        thickness = min(2., 10*pitch, getattr(case, 'thickness', 0.))
        if thickness > 0:
            for bounds in footprints:
                _halo(protected, case.bounds[:2], bounds, pitch, 2*thickness)
                _halo(protected, case.bounds[:2], bounds, pitch, 4*thickness, core=1)
        protected[maximum_filter(detail, size=3) > 0] = 0
        stats.update(resin_steps=extra, resin_cells=int(np.count_nonzero(detail)),
                     resin_extra_nodes=added, resin_min_mm=step, resin_limited=extra < 2)
        return protected, detail, stats
    stats['resin_limited'] = True
    return levels, None, stats


def current_detail(case, pitch, levels, detail, regions, *, xy_budget):
    """Merge ranked section requests into a fixed, already affordable plan.

    Costs are incremental XY bounds, including the buffer and 2:1 neighbours.
    A large request cannot coarsen an electrode or a mixed heater to make room.
    """
    from scipy.ndimage import maximum_filter
    from .hybrid_mesh import _balanced_steps, _detail_bound, _leaf_bound
    origin = np.asarray(case.bounds[:2])
    stats = dict(requested=len(regions), accepted=0, extra_xy_estimate=0,
                 budget_xy=max(0, xy_budget), min_mm=pitch, limited=False)
    if not regions:
        return levels, detail, stats
    if xy_budget < 1:
        stats['limited'] = True
        return levels, detail, stats
    base = _leaf_bound(case.bounds, origin, pitch, _balanced_steps(levels))
    if detail is not None:
        base += _detail_bound(detail)

    def plan(n, depth):
        grid = levels.copy()
        extra = np.zeros_like(grid)
        for r in regions[:n]:
            x, y = r['x_mm'], r['y_mm']
            radius = r['radius_mm']
            step = max(.025, r['target_mm'])
            # Positive grades are coarser than nominal. Negative grades
            # use the same embedded subdivisions as direct laminate heating.
            grade = max(-depth, int(math.floor(math.log2(step/pitch)+1.e-10)))
            while grade < 0 and pitch*2**grade < .025:
                grade += 1
            # Limit each disk to its local window. The shared XY topology
            # pays for an overlapping multi-layer request only once.
            c = np.array([x, y])-origin
            lo = np.maximum(0, np.floor((c-radius)/pitch).astype(int))
            hi = np.minimum(grid.shape[::-1], np.ceil((c+radius)/pitch).astype(int))
            if np.any(hi <= lo):
                continue
            a,b = lo
            u,v = hi
            dx = np.maximum(0., abs((np.arange(a,u)+.5)*pitch-c[0])-.5*pitch)
            dy = np.maximum(0., abs((np.arange(b,v)+.5)*pitch-c[1])-.5*pitch)
            hit = dx**2+dy[:,None]**2 <= radius**2
            block = grid[b:v,a:u]
            np.minimum(block, max(0,grade), out=block, where=hit)
            if grade < 0:
                patch = extra[b:v,a:u]
                np.maximum(patch, -grade, out=patch, where=hit)

        # One equal-grade ring, then one grade per ring down to the base.
        changed = grid < levels
        if changed.any():
            np.minimum(grid, minimum_filter(np.where(changed,grid,4).astype(np.uint8), size=3),
                       out=grid)
        if extra.any():
            extra = maximum_filter(extra, size=3)
            np.maximum(extra, maximum_filter(extra == 2, size=3), out=extra)
            grid[maximum_filter(extra, size=3)>0] = 0
            if detail is not None:
                np.maximum(extra, detail, out=extra)
        else:
            extra = detail
        cost = _leaf_bound(case.bounds, origin, pitch, _balanced_steps(grid))
        if extra is not None:
            cost += _detail_bound(extra)
        return grid, extra, max(0, int(cost-base))

    # Preserve rank. First trim the tail by bisection. If even the first
    # region fails, try a shallower local subdivision instead of losing all.
    for depth in (2, 1, 0):
        lo, hi = 0, len(regions)
        best = None
        while lo < hi:
            n = hi if hi == len(regions) else (lo+hi+1)//2
            grid, extra, cost = plan(n, depth)
            if cost <= xy_budget:
                lo, best = n, (grid,extra,cost)
            else:
                hi = n-1
        if best is not None:
            grid, extra, cost = best
            stats.update(accepted=lo if cost else 0, extra_xy_estimate=cost,
                         limited=depth < 2 or lo < len(regions),
                         min_mm=pitch/(1 << int(extra.max())) if extra is not None else pitch)
            return grid, extra, stats
    stats['limited'] = True
    return levels, detail, stats
