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
    # Report the requested area fractions before 2:1 propagation and CAD cuts.
    # These are window targets, not fractions of elements in the final mesh.
    ny, nx = shape
    x0, y0, x1, y1 = case.bounds
    weights = np.ones(shape)
    weights[:, -1] *= (x1-x0)/pitch - (nx-1)
    weights[-1] *= (y1-y0)/pitch - (ny-1)
    pct = 100*np.bincount(levels.ravel(), weights.ravel(), minlength=4)/weights.sum()
    stats = dict(min_mm=pitch*(2**int(levels.min())), max_mm=pitch*(2**int(levels.max())),
                 core_pct=float(pct[0]), target_pct=pct.tolist())
    return levels, stats
