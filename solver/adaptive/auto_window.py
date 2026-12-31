"""Choose bounded, independent P1/Q1 reviews from the current board loads.

Dimensions and bounds are board-local mm. Only the original SI spatial
indexes need the Gerber datum added back. No cached geometry is changed.
"""
from dataclasses import dataclass
import math

import numpy as np
import shapely as s
from shapely.affinity import translate

from pcbthermal import memory
from .hybrid_patch import _box


_MAX_WINDOWS = 3
_MAX_SIDE = 24.
_MAX_AREA = 320.
# Finest uniform XY targets, counted once per thermal plane. CAD intersections
# add nodes, so the actual assembly retains its independent hard memory guard.
_MAX_TARGETS = 48_000
_PITCHES = (.0625, .08, .1, .125, .16, .2, .25, .32, .4, .5, .64, .8)
_PRESETS = {'fast': 2, 'balanced': 0, 'fine': -2}


def _nominal(drills, density, current, *, diagonal=0., count=0, cell=1.5):
    if drills >= 20 or density >= .25 or current >= 15. or cell <= .25:
        return .1
    if drills or diagonal >= 1. or density >= .05 or current >= 2. or count >= 3 or cell <= .5:
        return .125
    return .2


def _adjust(pitch, preset):
    return _PITCHES[_PITCHES.index(pitch)+_PRESETS[preset]]


def _sizes(pitch):
    # The short-edge target is advisory. Never discard a copper feature or
    # force a hard minimum in the mesher to achieve this value.
    return dict(pitch_mm=pitch, triangle_mm=.16*pitch)


def recommended_sizes(d):
    """Cheap board-wide preview. The solve measures each actual window instead."""
    def number(value):
        if isinstance(value, (int, float)) and math.isfinite(value):
            return value
        return 0.

    density, count = 0., 0
    for row in d.get('sources') or ():
        if len(row) != 7:
            continue
        w, h, watts = map(number, row[4:])
        if min(w, h, watts) > 0:
            density = max(density, watts/(w*h))
            count += 1
    current = number(d.get('hybrid_peak_A'))
    el = d.get('electrical') or {}
    if d.get('hybrid_peak_A') is None and el.get('enabled') and el.get('action', 'coupled') == 'coupled':
        for net in [el, *(el.get('additional_networks') or ())]:
            profile = net.get('current_profile') or ()
            peak = max((abs(number(p.get('scale'))) for p in profile), default=1.)
            amps = abs(number(net.get('current_A')))
            if net.get('return_mode') == 'amps':
                outlets = [number(p.get('outlet_A')) for p in net.get('ports') or () if p.get('role') == 'out']
                amps = sum(outlets) if all(a > 0 for a in outlets) else 0.
            current = max(current, amps*peak)
    drills = max(len(d.get('vias') or ())+len(d.get('non_plated') or ()), int(bool(d.get('drill'))))
    cell = number(d.get('cell'))
    base = _nominal(drills, density, current, count=count, cell=cell if cell > 0 else 1.5)
    return dict(recommended='balanced',
                profiles={name: _sizes(_adjust(base, name)) for name in _PRESETS})


@dataclass(frozen=True)
class _Load:
    index: int
    name: str
    layer: int
    box: object
    watts: float

    @property
    def priority(self):
        # First-order spreading resistance scales inversely with linear size.
        return self.watts / math.sqrt(self.box.area)


def _loads(d, board):
    result = []
    for i, (name, layer, x, y, w, h, watts) in enumerate(d.get('sources') or []):
        if (not 1 <= layer <= len(board['layers']) or layer != int(layer)
                or not math.isfinite(watts) or watts < 0):
            raise ValueError('热源层号或功率无效')
        region = _box([x-w/2, y-h/2, x+w/2, y+h/2])
        if watts > 0:
            result.append(_Load(i, name, int(layer)-1, region, float(watts)))
    return result


def _local_size(box):
    x, y, right, top = box.bounds
    return max(right-x, top-y) <= _MAX_SIDE and box.area <= _MAX_AREA


def _avoid_drills(board, bounds, core):
    """Move individual cuts to a nearby free interval between drill rims."""
    tree = board['_drill_index']
    origin = np.tile(board['origin_mm'], 2)
    edges = bounds.copy()
    absolute = s.box(*(edges+origin))
    if not len(tree.query(absolute.boundary, predicate='intersects')):
        return s.box(*edges)
    # Resolve a whole row of holes at once. Include the maximum allowed
    # outward displacement (1 mm) when projecting holes onto either axis.
    hits = tree.query(s.box(*(edges+origin+[-1, -1, 1, 1])))
    holes = s.bounds(tree.geometries[hits])-origin
    for i in range(4):
        axis = i % 2
        lo, hi = holes[:, axis]-.02, holes[:, axis+2]+.02
        if not ((lo < edges[i]) & (edges[i] < hi)).any():
            continue
        # Endpoints outside the union of open intervals have as many
        # completed intervals as started ones, including in dense arrays.
        possible = np.r_[lo, hi]
        free = (np.searchsorted(np.sort(lo), possible) ==
                np.searchsorted(np.sort(hi), possible, side='right'))
        margin = (core.bounds[i]-possible)*(1 if i < 2 else -1)
        distance = abs(possible-edges[i])
        valid = np.flatnonzero(free & (margin >= 0) & (distance <= 1.))
        if len(valid):
            edges[i] = possible[valid[distance[valid].argmin()]]
    return s.box(*edges)


def _protected(domain, core, clearance):
    """Keep artificial cuts off the load. True board edges can meet it."""
    limits = np.reshape(domain.bounds, (2, 2))
    bounds = np.reshape(core.bounds, (2, 2)) + np.array([[-clearance], [clearance]])
    return s.box(*np.clip(bounds, *limits).ravel())


def _fit(board, core, halo, clearance):
    domain = board['_domain']
    if not _local_size(core) or not domain.covers(core):
        return None
    lo, hi = np.reshape(core.bounds, (2, 2))
    limits = np.reshape(domain.bounds, (2, 2))
    protected = _protected(domain, core, clearance)
    if not _local_size(protected) or not domain.covers(protected):
        return None
    # Prefer a few substrate thicknesses on each side, with a 10 mm minimum
    # field of view for small devices. Retreat at notches and plated slots.
    pad = np.maximum(halo, (10.-(hi-lo))/2)
    for scale in (1., .75, .5, .25, .1, 0.):
        margin = np.maximum(pad*scale, clearance)
        edges = np.array([lo-margin, hi+margin])
        if scale == 1.:
            edges = np.floor(edges+.5)
        edges = np.clip(edges, *limits).ravel()
        window = _avoid_drills(board, edges, protected)
        if not (_local_size(window) and window.covers(protected) and domain.covers(window)):
            continue
        # Only sides on the board bounding rectangle are recognised
        # as physical edges by the local thermal boundary assembly.
        touch = window.intersection(domain.boundary)
        if not touch.is_empty and not domain.envelope.boundary.covers(touch):
            continue
        if (not window.boundary.intersects(board['_drill_cut'])
                and not any(window.intersects(rim) for _, rim, _ in board['_slot_rims'])):
            return window
    return None


def _cluster(board, seed, pending, halo, clearance):
    """Grow a compact group, keeping a feasible fallback after each merge."""
    window = _fit(board, seed, halo, clearance)
    if window is None:
        raise ValueError('无法在板内避开切孔和异形边，同时为负载保留两个细网格的切边间距')
    nearby = sorted(pending, key=lambda row: row.priority/(1.+seed.distance(row.box)), reverse=True)
    core = seed
    for row in nearby:
        if core.covers(row.box) or (core.distance(row.box) > halo and not window.intersects(row.box)):
            continue
        larger = core.union(row.box).envelope
        candidate = _fit(board, larger, halo, clearance)
        if candidate is not None:
            core, window = larger, candidate
    return window, core


def _detail(board, window):
    """Measure oblique straight edges on the actual clipped artwork.

    Ignore arc tessellation and avoid counting jumps between unrelated rings.
    """
    absolute = translate(window, *board['origin_mm'])
    drills = len(board['_drill_index'].query(absolute, predicate='intersects'))
    diagonal = 0.
    vertices = []
    for tree, _ in board['_indexes']:
        pieces = s.clip_by_rect(tree.geometries[tree.query(absolute)], *absolute.bounds)
        rings = s.get_rings(s.get_parts(pieces))
        xy, ring = s.get_coordinates(rings, return_index=True)
        vertices.append(xy)
        delta = np.abs(np.diff(xy, axis=0))
        take = (np.diff(ring) == 0) & (delta.min(axis=1) > .08)
        diagonal += float(np.linalg.norm(delta[take], axis=1).sum())
    # The thermal planes share one XY mesh. A through-hole contour repeated
    # on four foils contributes its vertices only once to that mesh.
    return drills, diagonal, len(np.unique(np.vstack(vertices), axis=0))


def _pitch(window, layers, drills, diagonal, vertices, density, current, preset):
    x, y, right, top = window.bounds
    # Start with a load- and geometry-sensitive pitch. Coarsen in bounded
    # steps before allocating even the pilot, accounting for layer count,
    # memory and CAD vertices that remain at any pitch.
    base = _nominal(drills, density, current, diagonal=diagonal)
    target = _adjust(base, 'fine') if preset == 'fine' else base
    limit = 2*_MAX_TARGETS if preset == 'fine' else _MAX_TARGETS
    unit = layers * memory.FEM_DIRECT_BYTES * memory.FEM_TRANSIENT_FACTOR_DIRECT
    budget = memory.desktop_budget_bytes()

    def cells(pitch):
        return math.ceil((right-x)/pitch)*math.ceil((top-y)/pitch)

    for pitch in _PITCHES:
        if pitch < target or pitch > .5:
            continue
        n = cells(pitch)
        if n*layers <= limit and (n+vertices)*unit <= budget:
            # Start fast mode two increments above the budget-adjusted
            # balanced pitch so a large window also benefits from it.
            actual = _adjust(pitch, 'fast') if preset == 'fast' else pitch
            return actual, cells(actual), pitch > target
    raise ValueError('局部窗口的铜边、钻孔或网格规模超出自动加密预算')


def _config(board, window, loads, electrical, preset):
    sources, heaters, partial = [], [], []
    density = 0.
    for row in loads:
        region = row.box.intersection(window)
        if not region.area:
            continue
        # Each window is a separate submodel. Do not renormalize a clipped
        # device to full power or drop other overlapping devices.
        fraction = 1.
        if not window.covers(row.box):
            fraction = region.area/row.box.area
            partial.append(row.index)
        sources.append(row)
        density = max(density, row.watts/row.box.area)
        heaters.append(dict(layer=row.layer, bounds_mm=list(region.bounds), power_W=row.watts*fraction))
    drills, diagonal, vertices = _detail(board, window)
    current = abs((electrical or {}).get('current_A', 0.))
    pitch, cells, limited = _pitch(window, len(board['layers']), drills, diagonal, vertices, density, current, preset)
    cfg = dict(bounds_mm=list(window.bounds), heaters=heaters, pitch_mm=pitch,
               electric_pitch_mm=pitch, load_adaptive=True,
               quality=dict(preset=preset, electric_pitch_mm=pitch, **_sizes(pitch)))
    if electrical and 'net' in electrical:
        cfg.update({k: electrical[k] for k in ('net', 'source', 'sink', 'contact_mm', 'current_A')
                    if k in electrical})
    info = dict(reason='电流路径' if electrical else '器件发热',
                source_indices=[r.index for r in sources], source_names=[r.name for r in sources],
                partial_sources=partial, drills=drills, diagonal_mm=diagonal,
                target_cells=cells, budget_limited=limited, warnings=[])
    if limited:
        info['warnings'].append(f'受网格预算限制，最小步长调为 {pitch:g} mm')
    if partial:
        info['warnings'].append('窗口边缘的热源按相交面积折算功率')
    return cfg, info


def _select(d, board, electrical, limit):
    preset = d.get('hybrid_quality', 'balanced')
    if not isinstance(preset, str) or preset not in _PRESETS:
        raise ValueError('混合网格档位应为快速、均衡或精细')
    active = _loads(d, board)
    # A small source wholly inside a hole has no integration area. It must
    # not invalidate a neighbouring device's otherwise usable patch.
    loads = [r for r in active if not board['_drill_cut'].covers(r.box)]
    halo = min(4., max(2., 2.*d['thick']))

    def priority(row):
        # Include the neighbourhood in the ranking: two nearby devices
        # can produce a larger hotspot than a single isolated load.
        nearby = sum(other.priority*max(0., 1.-row.box.distance(other.box)/halo)
                     for other in loads if other is not row)
        return row.priority + .5*nearby

    pending = sorted(loads, key=priority, reverse=True)
    result, covered = [], set()
    error = '热源完全落在钻孔中，未覆盖板材' if active else '没有可用于局部加密的有功热源或电流路径'
    while (electrical or pending) and len(result) < limit:
        seed = _box(electrical['bounds_mm']) if electrical else pending.pop(0).box
        try:
            # The pitch depends on the selected geometry. Retry a tight
            # group with more clearance if the memory guard coarsens it.
            clearance = 2*_adjust(.1, preset)
            while True:
                window, core = _cluster(board, seed, pending, halo, clearance)
                pair = _config(board, window, loads, electrical, preset)
                needed = 2*pair[0]['pitch_mm']
                if window.covers(_protected(board['_domain'], core, needed)):
                    break
                clearance = needed
        except ValueError as exc:
            if electrical:
                raise
            error = str(exc)
            continue
        result.append(pair)
        covered.update(r.index for r in loads if window.covers(r.box)
                       and window.covers(_protected(board['_domain'], r.box, needed)))
        pending = [r for r in pending if r.index not in covered]
        electrical = None
    if not result:
        raise ValueError(error)
    missing = [r for r in active if r.index not in covered]
    for _, info in result:
        info['uncovered_indices'] = [r.index for r in missing]
        if missing:
            info['warnings'].append(f'受板框、切孔或 {limit} 个局部窗口预算限制，未完整覆盖热源 '
                                    + '、'.join(r.name for r in missing))
    return result


def select_windows(d, board, electrical=None):
    """Return up to three independent (cfg, info) pairs, electric first."""
    return _select(d, board, electrical, _MAX_WINDOWS)


def select_window(d, board, electrical=None):
    """Plan just the highest-priority window and report the rest as uncovered."""
    return _select(d, board, electrical, 1)[0]
