"""Board-wide P1/Q1 geometry, load grading and conservative source/probe maps.

All geometry is in board-local mm. The board operator and each source column
are layer-major. Only the display grid samples pixel centres. Neither thermal
feedback nor a device temperature depends on the display resolution.
"""
from copy import copy
from dataclasses import dataclass
import math
import re
from time import perf_counter

import numpy as np
from scipy.ndimage import minimum_filter
import scipy.sparse as sp
import shapely as s
from shapely.affinity import translate

from pcbthermal import memory
from source_pads import _rectangles
from .auto_hybrid import _geometry
from .auto_window import _PITCHES, recommended_sizes
from .boundaries import contacts
from .hybrid_fem import operators, sampling, display_sampling
from .hybrid_grading import _field, _halo, _stats, grid_shape, resin_detail, current_detail
from .hybrid_heat import build_heat, axial_heat
from .hybrid_mesh import (Mesh, PLAN_NODE_BYTES, _GRID, _MAX_NODES, _MAX_TARGET_CELLS, _balanced_steps,
                          _leaf_bound, element_geometry)
from .hybrid_patch import Patch, _box
from .hybrid_quality import compact_arcs, compact_rims, triangle_quality


def _local_metal(metal, x0, y0):
    """Undo zero-area retracing introduced by the artwork-origin subtraction."""
    local = translate(metal, -x0, -y0)
    if local.is_empty:
        return local
    # A dark/clear boundary at x and x+one ULP can leave a spurious
    # enclosed zero-width rectangle. Never fill a through slit, snap two
    # islands together or discard an opening just because it is sub-grid.
    ulp = 8*np.spacing(max(1., *map(abs, metal.bounds)))
    parts = s.get_parts(local)
    rings, parent = s.get_rings(parts, return_index=True)
    xy = s.bounds(rings)
    narrow = np.min(xy[:, 2:]-xy[:, :2], axis=1) <= ulp
    narrow[np.unique(parent, return_index=True)[1]] = False  # exteriors
    if narrow.any():
        for i in np.unique(parent[narrow]):
            keep = rings[(parent == i) & ~narrow]
            parts[i] = s.Polygon(keep[0], keep[1:])
        local = s.MultiPolygon(parts)
    if local.is_valid:
        return local
    # A translated ring can double back on itself at float precision. Only
    # accept a repair that preserves each separate island and its cutouts.
    parts = s.get_parts(local)
    mask = ~s.is_valid(parts)
    old = parts[mask]
    fixed = s.buffer(old, 0.)
    if (np.any(s.is_empty(fixed)) or np.any(s.get_type_id(fixed) != s.GeometryType.POLYGON)
            or np.any(s.get_num_interior_rings(old) != s.get_num_interior_rings(fixed))
            or not np.allclose(s.area(old), s.area(fixed), rtol=1.e-12, atol=1.e-14)):
        raise ValueError('铜岛自交影响截面，无法安全消除重合边')
    parts[mask] = fixed
    result = s.MultiPolygon(parts)
    if not result.is_valid:
        raise ValueError('铜岛之间存在未解析的重叠')
    return result


def _outline(d, problem):
    """All SI islands, including unnamed ones. Retain problem.vias numbering."""
    art, reused = _geometry(d, problem)
    from .mixed_slots import match_slots
    b = problem.board
    slot_rims = match_slots(b.plated_slots, art['_slot_rims'])
    x0, y0 = art['origin_mm']
    domain = art['_domain'].difference(art['_drill_cut'])
    frame = (0., 0., b.width*1000, b.height*1000)
    if domain.is_empty or not np.allclose(art['_domain'].bounds, frame, rtol=0., atol=1.e-7):
        raise ValueError('板图与热叠层的尺寸不一致，请检查板框和钻孔')
    outline = art['_domain']
    drills = art['_drill_index']
    npth = [i for i, owner in enumerate(art['_drill_owners']) if owner == '']
    if npth:
        cut = translate(s.union_all(drills.geometries[npth]), -x0, -y0)
        outline = outline.difference(cut)
    copper, indexed = [], []
    for tree, _ in art['_indexes']:
        islands = tree.geometries
        metal = s.MultiPolygon(islands) if len(islands) else s.Polygon()
        ordered = metal.is_valid
        if not ordered:
            metal = s.union_all(islands)
        copper.append(_local_metal(metal, x0, y0))
        # Coordinate cleanup is island-wise and preserves index order.
        # A union, however, can reorder or merge the indexed polygons.
        parts = s.get_parts(copper[-1])
        parts = parts[~s.is_empty(parts)]
        indexed.append(parts if ordered and len(parts) == len(islands) else None)

    # The SI index includes NPTHs. A plated hole touching fewer than two
    # foils still removes board material but provides no inter-plane link.
    vias, passive, indices, drill_ids = [], [], [], []
    for i, v in enumerate(problem.vias):
        x, y, dia = v.x*1000, v.y*1000, v.diameter*1000
        ids = drills.query(s.Point(x+x0, y+y0), predicate='within')
        if len(ids) != 1 or art['_drill_owners'][ids[0]] == '':
            raise ValueError(f'过孔 {i} 与镀孔轮廓无法一一匹配')
        if len(art['_drill_layers'].get(ids[0], ())) >= 2:
            vias.append((x, y, dia))
            indices.append(i)
            drill_ids.append(int(ids[0]))
        else:
            passive.append((x, y, dia))
    case = Patch(frame, domain, copper, list(d['cu']), list(b.gap_thicknesses()*1000),
                 d['plate'], d['thick'], vias, [], 0, None, None, None, board_template=b,
                 slot_rims=slot_rims, passive_vias=tuple(passive))
    case.driven, case.driven_vias = _driven_regions(d, art, case, indices, drill_ids, indexed)
    return case, outline, indices, reused


def _driven_regions(d, art, case, indices, drill_ids, indexed):
    """Protect complete physical components, including unnamed return paths."""
    cfg = d.get('electrical') or {}
    if not cfg.get('enabled'):
        return [], set()
    from electrical.mixed_dc import contact_regions
    # Manual holes can join islands after SI indexing. Their connectivity
    # is known only when the exact DC mesh has been built.
    if not art.get('_island_groups') or d.get('vias'):
        return [case.domain], set(indices)
    labels = art['_island_groups']
    if len(labels) != len(indexed) or any(len(ids) != len(tree.geometries)
                                         for (tree, _), ids in zip(art['_indexes'], labels)):
        return [case.domain], set(indices)
    x0, y0 = art['origin_mm']
    groups = set()
    for k, pad in contact_regions(cfg, len(case.cu), *case.bounds[2:]):
        tree, _ = art['_indexes'][k]
        hit = tree.query(translate(pad, x0, y0), predicate='intersects')
        groups.update(art['_island_groups'][k][i] for i in hit)
    holes = {idx:art['_drill_groups'].get(j) for idx, j in zip(indices, drill_ids)}
    for net in [cfg, *(cfg.get('additional_networks') or ())]:
        for port in net['ports']:
            if port.get('via_index') is not None:
                groups.add(holes.get(port['via_index']))
    if not groups or None in groups:
        return [case.domain], set(indices)
    # Use the identical normalized parts as the board. Translating raw SI
    # polygons separately leaves roundoff-only holes in the selection.
    regions = []
    for parts, ids in zip(indexed, labels):
        for i, label in enumerate(ids):
            if label in groups:
                if parts is None:
                    return [case.domain], set(indices)
                regions.append(parts[i])
    if not regions:
        return [case.domain], set(indices)
    return regions, {i for i, group in holes.items() if group in groups}


def _rect(x, y, w, h):
    return _box([x-w/2, y-h/2, x+w/2, y+h/2])


def _validate(d, case, outline):
    """The primary driver enters before engine.prepare validates its ports."""
    right, top = case.bounds[2:]
    for key, size in [('sources', 7), ('probes', 6)]:
        rows = d.get(key) or []
        if len(rows) > 24:
            raise ValueError('热源和测点各支持最多 24 个')
        names = set()
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) != size:
                raise ValueError('热源或测点格式无效')
            name, layer, x, y, w, h, *power = row
            if (not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_\u4e00-\u9fff-]+', name)
                    or name.startswith('-') or name in names):
                raise ValueError('热源或测点名称无效或重复')
            names.add(name)
            if (not all(isinstance(v, (float, int)) and math.isfinite(v) for v in row[1:])
                    or not 1 <= layer <= len(case.cu) or layer != int(layer)
                    or min(w, h) < .001 or max(w, h) > 500 or power and not 0 <= power[0] <= 1000):
                raise ValueError(f'{name} 层号、坐标、尺寸或功率无效')
            rect = _rect(x, y, w, h)
            if (min(x-w/2, y-h/2, right-x-w/2, top-y-h/2) < -1.e-8
                    or rect.intersection(outline).area <= .99*rect.area):
                raise ValueError(f'{name} 区域超出有效板框')


def _footprints(d, case):
    """Keep all contact contours fixed during equal-area hole compaction."""
    cfg = d.get('electrical') or {}
    electric = []
    if cfg.get('enabled'):
        from electrical.mixed_dc import contact_regions
        electric = [area for _, area in contact_regions(cfg, len(case.cu), *case.bounds[2:])]
    nl = d.get('nonlinear') or {}
    deduct = bool(d.get('ecu') or nl.get('deductTimOcclusion', bool(cfg.get('enabled') or nl.get('enabled'))))
    sinks = []
    for owner, k, x, y, w, h, coefficient in contacts(d, case.board_template):
        if owner is not None:
            raise ValueError('整板混合网格暂不支持动态散热块')
        region = _rect(x, y, w, h)
        if not region.intersection(case.domain).area:
            raise ValueError('导热垫未接触板材')
        sinks.append((k, region, coefficient, deduct))
    case.contacts = tuple(sinks)
    if d.get('packagePaths'):
        raise ValueError('整板混合网格暂不支持多热路封装')
    pads = d.get('sourcePads') or {}
    if not isinstance(pads, dict) or pads.keys() - {r[0] for r in d['sources']}:
        raise ValueError('焊盘组缺少对应的器件热源')
    devices = []
    for name, _, x, y, w, h, _ in d['sources']:
        if name in pads:
            devices.extend(_rect(x+dx, y+dy, a, b) for _, dx, dy, a, b, _ in
                           _rectangles(name, pads[name], w, h))
        else:
            devices.append(_rect(x, y, w, h))
    return electric, [*electric, *devices, *(area for _, area, _, _ in sinks)]


def _loads(d, case):
    """Per-device normalized pad fractions and the associated element regions."""
    groups = d.get('sourcePads') or {}
    ports, sources = [], []
    for role, rows in [('source', d['sources']), ('probe', d.get('probes') or [])]:
        for name, layer, x, y, w, h, *power in rows:
            k = int(layer)-1
            box = _rect(x, y, w, h)
            if not box.intersection(case.domain).area:
                raise ValueError(f'{name} 区域未覆盖板材')
            region = box.intersection(case.copper[k])
            fill = region.area/box.area
            count = sum(box.covers(s.Point(u, v)) for u, v, _ in case.vias)
            warnings = []
            port = dict(name=name, role=role, layer=k+1, area_mm2=box.area,
                        raw=fill, fill=fill, power_W=None, copperOnly=False,
                        via_count=count, warnings=warnings)
            ports.append(port)
            if role == 'probe':
                continue
            watts, = power
            port['power_W'] = watts
            pieces = []
            if name in groups:
                entries = []
                for i, dx, dy, a, b, weight in _rectangles(name, groups[name], w, h):
                    if 'path' in groups[name][i-1]:
                        raise ValueError(f'{name} 焊盘含热路标识但未定义多热路封装')
                    piece = _rect(x+dx, y+dy, a, b).intersection(case.copper[k])
                    if piece.area <= 1.e-12:
                        raise ValueError(f'{name} 焊盘 {i} 未命中有效铜面')
                    entries.append(dict(index=i, x_mm=x+dx, y_mm=y+dy, area_mm2=piece.area,
                                        share=piece.area if weight is None else weight))
                    pieces.append(piece)
                total = sum(entry['share'] for entry in entries)
                if not math.isfinite(total) or total <= 0:
                    raise ValueError(f'{name} 参与注热的焊盘权重之和须大于零')
                for entry in entries:
                    entry['share'] /= total
                parts = [(piece, e['share']) for piece, e in zip(pieces, entries)]
                port.update(copperOnly=True, pad_shares=entries,
                            pad_mode='conductance' if name in (d.get('packages') or {}) else 'power')
            elif d.get('copperOnly') and fill > .01:
                parts = [(region, 1.)]
                port['copperOnly'] = True
            else:
                if d.get('copperOnly'):
                    warnings.append('有效铜覆盖不超过 1%，已按热源矩形面积分配功率')
                parts = [(box, 1.)]
            sources.append(parts)
            case.sources.extend((k, piece, watts*share) for piece, share in parts)
    case.device_count = len(case.sources)
    return ports, sources


def _targets(case, pitch, preset, electric, cfg):
    """Protect loaded areas and contacts. The exact CAD still cuts remote cells."""
    far = 3 if preset == 'fine' else 4
    levels = np.full(grid_shape(case, pitch), far, np.uint8)
    origin = case.bounds[:2]
    for _, area, watts in case.sources:
        if watts > 0:
            density = watts/area.area
            radius = min(1.5, .8*math.sqrt(density)) + .5*pitch
            # Do not turn a broad, weak background heater into a fine mesh
            # covering the full board. Preserve resolution on narrow pads.
            a, b, c, e = area.bounds
            span = min(c-a, e-b)/pitch
            core = int(density < .05 and span > 12) + int(density < .003 and span > 24)
            _halo(levels, origin, area.bounds, pitch, radius, core=core)
    for _, area, _, _ in case.contacts:
        _halo(levels, origin, area.bounds, pitch, pitch, core=1)
    for area in electric:
        _halo(levels, origin, area.bounds, pitch, max(.4, 2*pitch))
    connected = {p.get('via_index') for net in [cfg, *(cfg.get('additional_networks') or ())]
                 for p in net.get('ports') or ()} if cfg.get('enabled') else set()
    # Respect the two long parallel sides, including an antipad on just
    # one layer. Do not densify the entire bounding box of a curved tool path.
    for _, rim in case.slot_rims:
        # Sample along arclength instead of allocating one halo per CAD vertex.
        count = max(4, math.ceil(rim.length/pitch))
        points = s.get_coordinates(s.line_interpolate_point(rim, np.arange(count)/count, normalized=True))
        ij = np.floor((points-origin)/pitch).astype(int)
        ix, iy = np.clip(ij, 0, np.array(levels.shape[::-1])-1).T
        levels[iy, ix] = np.minimum(levels[iy, ix], 1 if preset != 'fine' else 0)
    optional = getattr(case, 'relaxed_vias', ())
    for i, (x, y, dia) in zip(case.via_indices, case.vias):
        # The perimeter itself is always resolved. Reserve the finest halo
        # for driven holes and those in an already loaded neighbourhood.
        r = .5*dia
        core = 0 if i in connected else (1 if i in case.driven_vias or preset == 'fine' else 2)
        if core == 2 and i in optional:
            continue  # Only the extra background halo. Geometry and load feedback stay.
        _halo(levels, origin, (x-r, y-r, x+r, y+r), pitch, .5*pitch, core=core)
    return levels


def _plan(case, nominal, preset, electric, interfaces, cfg, backend, feedback):
    """Budget the balanced leaves and CAD before allocating a planar graph."""
    shapes = [case.domain, *case.copper, *interfaces]
    vertices = int(s.get_num_coordinates(shapes).sum())
    length = float(s.length(shapes).sum())
    # One transition point per arc in addition to the chord endpoints.
    vertices += sum(n for _, n in getattr(case, 'curved_rims', {}).values())
    budget = memory.desktop_budget_bytes()
    capacity = min(_MAX_NODES, budget//PLAN_NODE_BYTES)
    byte_cost = (memory.FEM_DIRECT_BYTES*memory.FEM_TRANSIENT_FACTOR_DIRECT
                 if backend is None else PLAN_NODE_BYTES)
    limit = min(capacity, int(budget / (len(case.cu)*byte_cost)))
    _, _, w, h = case.bounds
    for pitch in (*_PITCHES, 1., 1.25, 1.6, 2., 2.5, 3.2):
        if pitch < nominal or math.ceil(w/pitch)*math.ceil(h/pitch) > _MAX_TARGET_CELLS:
            continue
        if vertices+2*length/pitch > capacity:
            continue
        if feedback is not None and feedback['pitch'] != pitch:
            continue
        initial = _targets(case, pitch, preset, electric, cfg)
        # A broad high-current pilot can request far more leaves than fit.
        # Relax only its extra refinement. Never lose a protected footprint.
        for floor in range(1 if feedback is None else 5):
            levels = (initial if feedback is None else
                      np.minimum(initial, np.maximum(feedback['levels'], floor)))
            # A source can directly heat a narrow strip of laminate. Subdivide
            # just those leaves, without changing the rest of the board pitch.
            for depth in (2, 1, 0):
                protected, detail, info = resin_detail(case, pitch, levels, depth)
                leaves = _leaf_bound(case.bounds, np.zeros(2), pitch, _balanced_steps(protected))
                # Raw CAD rings (including coincident interfaces) belong to
                # one planar graph. Check the stacked leaves independently.
                # check_assembly rechecks the actual, fully noded layer count.
                room = (limit - vertices if backend is None else min(capacity - vertices, limit))
                spare = room - leaves - info['resin_extra_nodes']
                if spare >= 0:
                    # The old plan has first claim on the entire budget, including
                    # all source protection and any accepted gradient feedback.
                    if feedback and feedback.get('regions'):
                        protected, detail, extra = current_detail(
                            case, pitch, protected, detail, feedback['regions'],
                            xy_budget=min(spare, feedback['section_budget_xy']))
                        info['sections'] = extra
                        leaves = _leaf_bound(case.bounds, np.zeros(2), pitch, _balanced_steps(protected))
                    return pitch, protected, detail, dict(
                        target_leaves=int(leaves), cad_vertices=vertices, feedback_floor=floor,
                        budget_limited=pitch > nominal, **info, **_stats(case, pitch, protected))
                if detail is None:
                    break
    raise ValueError(f'整板混合网格轮廓或分级规模超出限制（轮廓坐标 {vertices}，'
                     f'平面容量 {int(capacity)}，叠层每层容量 {limit}，内存预算 {budget/1e9:.3f} GB）')


def _injections(heat, rows, parts, ports):
    """One independent unit column per device, including zero-watt devices."""
    base = np.zeros(heat.fill.shape)
    unit = np.zeros((heat.C.size, len(rows)))
    if not rows:
        return base, unit
    tree = s.STRtree(element_geometry(heat.integration_mesh))
    for j, (row, pieces, port) in enumerate(zip(rows, parts, ports)):
        k = int(row[1])-1
        q = np.zeros(len(heat.op.areas))
        copper_mm2 = resin_mm2 = 0.
        for region, share in pieces:
            ii = tree.query(region)
            if port['copperOnly']:
                ii = ii[heat.fill[k, ii]]
            area = s.area(s.intersection(tree.geometries[ii], region))
            if not area.sum() > 0:
                raise ValueError(f'{row[0]} 热源未覆盖有效板材')
            metal = heat.fill[k, ii]
            copper_mm2 += area[metal].sum()
            resin_mm2 += area[~metal].sum()
            q[ii] += share*area/area.sum()
        # Report nominal device power using the actual injection weights.
        # Pad weights can differ from area fractions. Drills have no cells.
        port.update(heated_copper_mm2=float(copper_mm2), heated_resin_mm2=float(resin_mm2),
                    source_copper_W=float(row[6]*q[heat.fill[k]].sum()),
                    source_resin_W=float(row[6]*q[~heat.fill[k]].sum()))
        port['cells'] = int(np.count_nonzero(q))
        base[k] += row[6]*q
        unit[:, j].reshape(heat.C.shape)[k] = heat.mean.T @ q
    if np.max(abs(unit.sum(axis=0)-1)) > 1.e-11:
        raise ValueError('整板热源投影不守恒')
    return base, unit


def _trace_edges(mesh, fill, locked, guard_gaps):
    """Find material traces and lock the perimeter of each triangle fan."""
    xy, tri = mesh.xy, mesh.tri
    n = len(xy)
    a, b = tri.ravel(), np.roll(tri, 1, axis=1).ravel()
    key = np.minimum(a, b).astype(np.int64)*n + np.maximum(a, b)
    order = key.argsort()
    start = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0])
    shared = np.diff(np.r_[start, len(key)]) == 2
    boundary = order[start[~shared]]
    locked[a[boundary]] = locked[b[boundary]] = True
    pair = start[shared]
    left, right = order[pair], order[pair+1]
    a, b = a[left], b[left]
    traces = fill[:, left//3] != fill[:, right//3]
    borders = None
    if guard_gaps:
        # A chord skipping one or more samples on the *same* arc can be
        # orders of magnitude shorter than a real clearance. Lock opposite
        # outlines, not every chord with two endpoints on the copper rim.
        close = np.square(xy[a]-xy[b]).sum(axis=1) < .05**2
        borders = np.zeros((len(fill), n), bool)
        for on, trace in zip(borders, traces):
            on[a[trace]] = on[b[trace]] = True
            links = sp.csr_matrix((np.ones(trace.sum(), bool), (a[trace], b[trace])), shape=(n, n))
            _, component = sp.csgraph.connected_components(links, directed=False)
            across = close & on[a] & on[b] & (component[a] != component[b])
            locked[a[across]] = locked[b[across]] = True
    interface = np.any(traces, axis=0)
    return (a[interface], b[interface]), borders


def _smooth_controls(mesh, a, b, pitch, levels, excluded, fast=False, *, protect_arcs=False):
    """Interior samples of a single smooth material trace, outside loaded regions.

    All other vertices (including junctions, neck corners and near but
    independent traces on the same foil) keep their temperature unknowns.
    This changes no material area, DC edge or barrel conductance.
    """
    xy = mesh.xy
    n = len(xy)
    u = np.r_[a, b]
    v = np.r_[b, a]
    degree = np.bincount(u, minlength=n)
    mid = np.flatnonzero(degree == 2)
    links = v[u.argsort(kind='stable')]
    pos = degree.cumsum()[mid]-2
    e = xy[links[pos]]-xy[mid]
    f = xy[links[pos+1]]-xy[mid]
    l1, l2 = np.hypot(*e.T), np.hypot(*f.T)
    # Guard turns, and limit the interpolation span along a smooth chain.
    smooth = (e*f).sum(axis=1) < -.95*l1*l2
    near = (l1+l2 < min(.095, .6*pitch)) & (np.minimum(l1,l2) < min(.045,.3*pitch))
    if fast:
        # In the fast preset a near-straight, remote trace may span one
        # nominal step. Collapse temperature DOFs only; both sides of a gap
        # still integrate with their own material and electrical connectivity.
        straight = (e*f).sum(axis=1) < -.99*l1*l2
        near |= (straight & (l1+l2 < min(.2, pitch))
                 & (np.minimum(l1, l2) < min(.075, .45*pitch)))
    if protect_arcs:
        # A chord across a curved copper rim can give a pure-resin vertex a
        # nonzero weight in the stiff copper sheet. Allow only near-straight
        # chains (turn below 2.57 degrees), even on the fast preset.
        smooth = (e*f).sum(axis=1) < -.999*l1*l2
    mid = mid[smooth & near]
    ix, iy = np.clip(np.floor(xy[mid]/pitch).astype(int), 0, np.array(levels.shape[::-1])-1).T
    mid = mid[minimum_filter(levels, size=3)[iy, ix] >= 2]
    if len(mid) and excluded:
        guard = s.STRtree(excluded)
        blocked = guard.query(s.points(xy[mid]), predicate='dwithin', distance=.05)[0]
        mid = np.delete(mid, np.unique(blocked))
    return mid


def _sliver_edges(tri, ids, square, threshold):
    """Return each apex with its nearer corner, and flag actual short edges."""
    size = square[ids]
    # Each squared edge length is indexed by the opposite vertex. The
    # remaining index (0 + 1 + 2 - apex - opposite) closes the short edge.
    apex = size.argmax(axis=1)
    opposite = size.argmin(axis=1)
    u = tri[ids, apex]
    v = tri[ids, 3-apex-opposite]
    # A low altitude alone need not imply a close pair (flat obtuse fan).
    close = size.min(axis=1) <= np.minimum(threshold**2, 1.e-4*size.max(axis=1))
    return u, v, close


def _heated_trace_pairs(mesh, fill, ids, square, priority, threshold, sources,
                        *, borders=None, diagnostics=None):
    """Preserve one trace when both ends of a sliver would be eliminated.

    Overlaying nearly coincident foils can nominate *both* vertices of a
    very short edge, one from each adjacent triangle. Dropping both erases
    the copper boundary in the control mesh. Require reciprocal, unambiguous
    partners, even if a vertex was nominated by several slivers. Neither
    locked vertices nor lone small-altitude candidates can qualify.
    """
    active = {}
    for k, region, watts in sources:
        if watts > 0:
            active.setdefault(k, []).append(region)
    if (not active and borders is None) or not len(ids):
        return np.empty((0, 2), int)
    xy, tri = mesh.xy, mesh.tri
    n = len(xy)
    u, v, close = _sliver_edges(tri, ids, square, threshold)
    partner = np.full(n, -1, int)
    partner[u] = v
    partner[u[~close | (partner[u] != v)]] = -1
    u = np.flatnonzero((partner >= 0) & (priority < 1.))
    v = partner[u]
    pairs = np.column_stack((u, v))[(u < v) & (partner[v] == u) & (priority[v] < 1.)]
    if not len(pairs):
        return pairs

    # Keep the source-layer interface, interpolating only its neighbour
    # on one side. A point on the perimeter of a copper-only pad is not
    # evidence of a directly heated dielectric.
    mask = np.zeros(n, bool)
    mask[pairs] = True
    faces = np.flatnonzero(mask[tri].any(axis=1))
    retain = np.zeros_like(pairs, bool)
    for k, regions in active.items():
        copper = fill[k, faces]
        metal, resin = np.zeros((2, n), bool)
        metal[tri[faces[copper]]] = True
        resin[tri[faces[~copper]]] = True
        at_edge = (metal & resin)[pairs]
        side = at_edge & ~at_edge[:, ::-1]
        if side.any():
            idx = np.flatnonzero(side)
            inside = s.STRtree(regions).query(s.points(xy[pairs.ravel()[idx]]), predicate='within')[0]
            retain.ravel()[idx[inside]] = True
    if diagnostics is not None:
        diagnostics['heated_trace_pairs'] = int(retain.any(axis=1).sum())
    if borders is not None:
        # On a k(T) board keep one trace even away from a heater, but only
        # for reciprocal pairs on distinct foils. In a cluster of round-off
        # vertices, locking one end of *every* edge leaves very stiff fans.
        a, b = pairs.T
        overlay = (borders[:, a].any(axis=0) & borders[:, b].any(axis=0)
                   & ~(borders[:, a] & borders[:, b]).any(axis=0) & ~retain.any(axis=1))
        if diagnostics is not None:
            diagnostics['overlay_trace_pairs'] = int(overlay.sum())
        # Constrain the apex with the smaller height / length ratio.
        retain[overlay, (priority[a[overlay]] < priority[b[overlay]]).astype(int)] = True
    # In case of overlapping heaters on both foils, keep a single trace.
    return np.vstack((pairs[retain[:, 0]], pairs[~retain[:, 0] & retain[:, 1], ::-1]))


def _control_mesh(mesh, fill, threshold, gradient=None, *, remote=None,
                  sources=(), diagnostics=None, guard_gaps=False):
    """Constrain very low triangle altitudes without moving any CAD vertex.

    Almost coincident foils produce thin triangles even with long sides.
    Remove only interior temperature degrees of freedom and retriangulate
    their incident fans. Materials, energy, DC, power and barrel geometry
    all continue to use the original conforming integration elements.
    """
    from scipy.spatial import cKDTree
    xy, tri = mesh.xy, mesh.tri
    n = len(xy)
    if diagnostics is not None:
        diagnostics['heated_trace_pairs'] = 0
        if guard_gaps:
            diagnostics['overlay_trace_pairs'] = 0
    if not len(tri):
        return mesh, None
    locked = np.zeros(n, bool)
    locked[mesh.quad] = True
    if mesh.curves is not None:
        locked[tri[mesh.curves.cell]] = True
    if mesh.fan_nodes:
        locked[-mesh.fan_nodes:] = True
    traces, borders = _trace_edges(mesh, fill, locked, guard_gaps)
    # Priority is smallest height relative to the longest side. Only target
    # sub-micron features and leave well-shaped elements intact.
    a, b, c = xy[tri].transpose(1, 0, 2)
    p, q = b-a, c-a
    cross = p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]
    square = np.square(xy[np.roll(tri, 1, axis=1)]-xy[np.roll(tri, -1, axis=1)]).sum(axis=2)
    side = square.max(axis=1)
    # On high-contrast foils retain ordinary shallow turns. Collapse only
    # near-degenerate triangles whose linear gradient is poorly conditioned.
    sliver = (cross < 1.e-3*side) & (cross < threshold*np.sqrt(side))
    if guard_gaps:
        # A true short pair has a nearby interpolation support. A flat
        # obtuse triangle with long edges can span two different materials.
        sliver &= (cross < 1.e-5*side) | (square.min(axis=1) < 1.e-6*side)
    ids = np.flatnonzero(sliver)
    if not len(ids) and remote is None:
        return mesh, None
    priority = np.full(n, np.inf)
    np.minimum.at(priority, tri[ids, square[ids].argmax(axis=1)], cross[ids]/side[ids])
    if remote is not None:
        # Keep slivers first. Restrict extra removals to short, low-turn
        # chains, and cap the number of successive independent passes.
        extra = _smooth_controls(mesh, *traces, *remote, protect_arcs=guard_gaps)
        priority[extra] = np.minimum(priority[extra], 1.)
    priority[locked] = np.inf
    pairs = _heated_trace_pairs(mesh, fill, ids, square, priority, threshold, sources,
                                borders=borders, diagnostics=diagnostics)
    priority[pairs[:, 0]] = np.inf
    if guard_gaps and len(ids):
        # A chain may contain more than a reciprocal pair. Never interpolate
        # every member onto a distant fan. Existing locks take precedence,
        # otherwise retain the point with the least severe aspect ratio.
        u, v, close = _sliver_edges(tri, ids, square, threshold)
        if close.any():
            links = sp.csr_matrix((np.ones(close.sum(), bool), (u[close], v[close])),
                                  shape=(n, n))
            _, labels = sp.csgraph.connected_components(links, directed=False)
            nodes = np.flatnonzero(np.bincount(labels)[labels] > 1)
            order = np.lexsort((-priority[nodes], labels[nodes]))
            ordered = nodes[order]
            first = np.r_[True, np.diff(labels[ordered]) != 0]
            priority[ordered[first]] = np.inf
    rank = np.full(n, n)
    candidates = np.flatnonzero(priority < np.inf)
    if remote is not None:
        # Inserting an unrelated arc renumbers every subsequent vertex.
        # Disperse equal-priority removals by physical location instead.
        ix,iy = np.rint(xy[candidates]/_GRID).astype(np.int64).astype(np.uint64).T
        order = (ix*2654435761 ^ iy*2246822519) & 0xffffffff
        candidates = candidates[np.lexsort((ix,iy,order))]
    rank[candidates[priority[candidates].argsort(kind='stable')]] = np.arange(len(candidates))
    tree = cKDTree(xy)
    keep = np.ones(n, bool)
    for iteration in range(10):
        # One independent batch of nonoverlapping fans. Do not change
        # neighbouring face boundaries, including collinear vertices.
        faces = np.flatnonzero(np.any(rank[tri] < n, axis=1))
        if not len(faces):
            break
        around = tri[faces]
        best = rank.copy()
        np.minimum.at(best, around, rank[around].min(axis=1)[:, None])
        drop = (best == rank) & (rank < n)
        row, col = np.nonzero(drop[around])
        v = around[row, col]
        u = around[row, (col+1) % 3]
        w = around[row, (col+2) % 3]
        dx, dy = (xy[u]-xy[v]).T
        order = np.lexsort((np.arctan2(dy, dx), v))
        u, v, w = u[order], v[order], w[order]
        start = np.flatnonzero(np.r_[True, np.diff(v) != 0])
        end = np.r_[start[1:], len(v)]-1
        next_u = np.roll(u, -1)
        next_u[end] = u[start]
        if not np.array_equal(next_u, w):
            break
        group = np.cumsum(np.r_[True, np.diff(v) != 0])-1
        rings = s.linearrings(xy[u], indices=group)
        shapes = s.constrained_delaunay_triangles(s.polygons(rings))
        pts = s.get_coordinates(s.get_parts(shapes)).reshape(-1, 4, 2)[:, :3]
        distance, vertices = tree.query(pts, k=2)
        if (len(vertices) != len(u)-2*len(start) or np.any(distance[:, :, 0])
                or np.any(distance[:, :, 1] == 0.)):
            break
        replacement = vertices[:, :, 0].copy()
        a, b, c = pts.transpose(1, 0, 2)
        p, q = b-a, c-a
        det = p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]
        if np.any(abs(det) <= 1.e-12*(p*p+q*q).sum(axis=1)):
            break
        replacement[det < 0] = replacement[det < 0, ::-1]
        remove = faces[row[order]]
        if remote is not None and np.any(priority[v[start]] == 1.):
            from .hybrid_fans import acceptable_stars
            # A simple n-sided interior link yields exactly n-2 triangles.
            # Veto optional smooth-edge contractions independently. Keep
            # the existing conditioning fixes for near-degenerate cells.
            lengths = end-start-1
            if np.any(lengths < 1) or not np.array_equal(s.get_num_geometries(shapes), lengths):
                break
            approved = acceptable_stars(xy[tri[remove]], xy[replacement], start,
                                        start-2*np.arange(len(start)))
            approved |= priority[v[start]] < 1.
            rank[drop] = n
            drop[v[start[~approved]]] = False
            remove = remove[approved[group]]
            replacement = replacement[np.repeat(approved, lengths)]
        tri = np.vstack([np.delete(tri, remove, axis=0), replacement])
        keep[drop] = False
        rank[drop] = n
        if remote is not None and iteration == 2:
            rank[priority == 1.] = n
    if not guard_gaps and len(pairs) and keep[pairs[:, 1]].any():
        # If the independent passes stalled, keep the original sliver
        # treatment instead of leaving both ends of a stiff edge free.
        return _control_mesh(mesh, fill, threshold, gradient, remote=remote, diagnostics=diagnostics)
    if keep.all():
        return mesh, None
    index = np.cumsum(keep)-1
    macro = Mesh(xy[keep], index[tri], index[mesh.quad], mesh.fan_nodes)
    if mesh.curves is not None:
        from .hybrid_bores import remap_controls
        macro = remap_controls(mesh, macro, index)
    removed = np.flatnonzero(~keep)
    weights = sampling(macro, xy[removed]).tocoo()
    prolong = sp.csr_matrix((np.r_[np.ones(keep.sum()), weights.data],
                             (np.r_[np.flatnonzero(keep), removed[weights.row]],
                              np.r_[index[keep], weights.col])), shape=(n, len(macro.xy)))
    if (np.max(abs(prolong.sum(axis=1).A1-1)) > 1.e-12 or
            np.max(abs(prolong @ macro.xy-xy)) > 1.e-8):
        raise ValueError('整板混合网格约束未保持线性场')
    return macro, prolong


def _probe_matrix(heat, rows, ports=None, *, integration=False):
    """Exact area average for each rectangular probe, excluding drilled holes.

    The intersection centroid integrates linear triangles exactly. A clipped
    axis-aligned Q1 cell is itself a rectangle, so this holds there too.
    """
    if not rows:
        return sp.csr_matrix((0, heat.C.size))
    # On a constrained k(T) board, integrate on the same physical cells as
    # the source and material laws. Retriangulating a fan can change its
    # interpolation inside a probe even though all CAD points are fixed.
    mesh = heat.integration_mesh if integration else heat.mesh
    tree = s.STRtree(element_geometry(mesh))
    xy, weights, layers = [], [], []
    arc_rows, arc_nodes, arc_weights = [], [], []
    for i, (name, layer, x, y, w, h, *_) in enumerate(rows):
        region = _rect(x, y, w, h)
        ids = tree.query(region)
        parts = s.intersection(tree.geometries[ids], region)
        area = s.area(parts)
        # Post-solve probes can cross a physical arc or be entirely inside
        # the circular segment excluded from the chord triangulation.
        curved = {}
        if mesh.curves is not None:
            from .hybrid_bores import clipped_integral
            bounds = np.array(region.bounds).reshape(2, 2)
            # A narrow sensor may lie wholly between the chord and its
            # arc. Include both cells even if only one CAD triangle hits.
            c = mesh.curves
            if c.foil is not None:
                pair = np.intersect1d(ids, c.cell[c.foil])
                if len(pair):
                    from .foil_arcs import partners
                    other = np.setdiff1d(partners(mesh, pair), ids)
                    if len(other):
                        ids = np.r_[ids, other]
                        parts = np.r_[parts, s.intersection(tree.geometries[other], region)]
                        area = s.area(parts)
                    # Replaced below by the true clipped area on both sides.
                    area[np.isin(ids, c.cell[c.foil])] = 1.
            for j in np.flatnonzero((area > 0.) & np.isin(ids, mesh.curves.cell)):
                curved[j] = clipped_integral(mesh, ids[j], *bounds)
                area[j] = curved[j].sum()
        total = area.sum()
        if not 1 <= layer <= heat.board.layers or int(layer) != layer or not total > 0.:
            raise ValueError(f'{name} 测温区未覆盖有效板材或层号无效')
        keep = area > 0
        if ports is not None:
            ports[i]['cells'] = int(keep.sum())
        for j, moments in curved.items():
            if keep[j]:
                arc_rows.extend((i,)*3)
                arc_nodes.extend(mesh.tri[ids[j]])
                arc_weights.extend(moments/total)
                keep[j] = False
        xy.append(s.get_coordinates(s.centroid(parts[keep])))
        weights.append(area[keep]/total)
        layers.append(int(layer)-1)
    index = np.repeat(np.arange(len(rows)), list(map(len, weights)))
    reduce = sp.csr_matrix((np.concatenate(weights), (index, np.arange(len(index)))),
                           shape=(len(rows), len(index)))
    out = reduce @ sampling(mesh, np.vstack(xy))
    if arc_rows:
        out += sp.csr_matrix((arc_weights, (arc_rows, arc_nodes)), shape=out.shape)
    if integration and heat.prolong_xy is not None:
        out = out @ heat.prolong_xy
    out = out.tocoo()
    col = out.col + np.asarray(layers)[out.row]*len(heat.mesh.xy)
    return sp.csr_matrix((out.data, (out.row, col)), shape=(len(rows), heat.C.size))


@dataclass
class MixedBoard:
    case: Patch
    heat: object
    base: np.ndarray
    unit: np.ndarray
    probes: sp.csr_matrix
    ports: list
    pitch: float
    levels: np.ndarray
    stats: dict
    outline: object
    _display: object = None
    detail: object = None
    integration_probes: bool = False

    def sample(self, T, rows):
        """Probe averages from (..., layers, xy) nodal fields."""
        T = np.asarray(T)
        matrix = _probe_matrix(self.heat, rows, integration=self.integration_probes)
        result = matrix @ T.reshape(-1, self.heat.C.size).T
        return result.T.reshape((*T.shape[:-2], len(rows)))

    def project(self, T, nx, ny):
        """Cache only the interpolation operator, never an old temperature."""
        T = np.asarray(T)
        if self._display is None or self._display[:2] != (nx, ny):
            _, _, w, h = self.case.bounds
            x, y = np.meshgrid((np.arange(nx)+.5)*w/nx, (np.arange(ny)+.5)*h/ny)
            xy = np.c_[x.ravel(), y.ravel()]
            # A display pixel inside a bore follows the closest wall. Never
            # interpolate a probe, loss or feedback value through a hole.
            active = s.intersects_xy(self.outline, *xy.T)
            if self.case.curved_rims:
                from .hybrid_bores import project_pixels
                project_pixels(self.case.curved_rims, xy, nx, ny, w/nx, h/ny)
            holes = active & ~s.intersects_xy(self.case.domain, *xy.T)
            if holes.any():
                lines = s.shortest_line(s.points(xy[holes]), self.case.domain)
                xy[holes] = s.get_coordinates(s.get_point(lines, -1))
            # Sample on the same physical triangles as the probes and
            # then compose with P once. Interpolating the re-triangulated
            # control fan can move a sharp gradient across a copper rim.
            p = self.heat.prolong_xy if self.integration_probes else None
            mesh = self.heat.integration_mesh if p is not None else self.heat.mesh
            matrix = display_sampling(mesh, xy, active, nx, ny, w, h)
            if p is not None:
                matrix = matrix @ p
            self._display = nx, ny, active, matrix
        _, _, active, matrix = self._display
        fields = T.reshape(-1, self.heat.C.shape[1])
        result = np.full((nx*ny, len(fields)), np.nan)
        result[active] = matrix @ fields.T
        return result.T.reshape((*T.shape[:-1], ny, nx))

    def feedback(self, T=None, element_W=None, *, vias=()):
        """Optional one-pass refinement from a cold DC and/or thermal predictor.

        Bin the integrated losses and gradient energy, so a single sliver
        cannot determine the grade of a large neighbourhood. No solve here.
        """
        heat = self.heat
        coarse = 4*self.pitch
        shape = grid_shape(self.case, coarse)
        origin = self.case.bounds[:2]
        loss, gradient = np.zeros(shape), np.zeros(shape)
        if element_W is not None:
            q = np.asarray(element_W)
            if q.shape != heat.fill.shape or not np.isfinite(q).all():
                raise ValueError('焦耳热反馈须为逐层积分单元功率')
            loss = _field(heat.integration_mesh, heat.op, np.abs(q).sum(axis=0), origin, coarse, shape)
        if T is not None:
            T = np.asarray(T)
            if T.shape != heat.C.shape or not np.isfinite(T).all():
                raise ValueError('温度反馈须为逐层混合网格节点场')
            op = heat.op if heat.mesh is heat.integration_mesh else operators(heat.mesh)
            energy = np.zeros(len(op.areas))
            for plane in T:
                np.maximum(energy, op.energy(plane, 1.), out=energy)
            gradient = np.sqrt(_field(heat.mesh, op, energy, origin, coarse, shape))
        tier = 3-np.maximum(np.searchsorted([.00015, .0012, .004], loss),
                            np.searchsorted([.25, 1.25, 4.], gradient))
        tier[tier == 3] = 4
        ny, nx = self.levels.shape
        target = tier.astype(np.uint8).repeat(4, axis=0).repeat(4, axis=1)[:ny, :nx]
        levels = np.minimum(self.levels, minimum_filter(target, size=3))
        # A thermal via need never carry electrical current. Protect it using
        # the very same strip conductances as the original K, once per depth.
        count = len(self.case.vias)
        through = axial_heat(heat, T, count) if T is not None else np.zeros(count)
        by_id = {row['via_index']:row for row in vias}
        marked = 0
        bore_targets = {}
        for i, (idx, (x, y, dia)) in enumerate(zip(self.case.via_indices, self.case.vias)):
            v = by_id.get(idx, {})
            # Physical units, not percentiles. One or two extra levels at
            # 1 / 10 mW axial transfer, 0.15 / 1.2 mW Joule heat or 0.5 / 2 A.
            grade = max(np.searchsorted([.001, .01], through[i], side='right'),
                        np.searchsorted([.00015, .0012], v.get('copper_W', 0.), side='right'),
                        np.searchsorted([.5, 2.], v.get('peak_A', 0.), side='right'))
            if grade:
                marked += 1
                if (x, y) in self.case.curved_rims:
                    target_n = 16 if grade >= 2 else 12
                    if self.case.curved_rims[(x, y)][1] < target_n:
                        bore_targets[(x, y)] = target_n
                r = dia*.5
                _halo(levels, origin, (x-r, y-r, x+r, y+r), self.pitch, self.pitch, core=2-int(grade))
        self.stats['thermal'].update(loaded_vias=marked, max_axial_W=float(through.max(initial=0.)))
        changed = int(np.count_nonzero(levels != self.levels))
        if not bore_targets and (not changed or not ((1 << levels) < _balanced_steps(self.levels)).any()):
            return None
        return dict(pitch=self.pitch, levels=levels, refined_cells=changed,
                    bore_targets=bore_targets,
                    loaded_vias=marked, max_axial_W=float(through.max(initial=0.)),
                    max_gradient_K_mm=float(gradient.max()), max_loss_W_mm2=float(loss.max()))


def _same_plan(previous, preset, pitch, levels, detail):
    # build_mesh consumes the balanced steps and the local detail. Outside
    # the fine preset _smooth_controls also reads this remote-region mask.
    return (pitch == previous.pitch and np.array_equal(previous.detail, detail)
            and np.array_equal(_balanced_steps(previous.levels), _balanced_steps(levels))
            and (preset == 'fine' or np.array_equal(minimum_filter(previous.levels, size=3) >= 2,
                                                     minimum_filter(levels, size=3) >= 2)))


def refresh_fast_load(d, problem, system, backend):
    """Recheck a linear fast mesh whose cache key omitted only device watts.

    The fast preset skips the thermal predictor. Powers can still change
    CAD compaction pitch, grading, resin detail and heated trace selection.
    Reject the candidate before updating the cached copy if any can differ.
    """
    _validate(d, system.case, system.outline)
    rows = d['sources']
    if all(row[6] == port['power_W'] for row, port in zip(rows, system.ports)):
        return True
    nominal = recommended_sizes(dict(d, vias=problem.vias))['profiles']['fast']['pitch_mm']
    if nominal != system.stats['nominal_pitch_mm']:
        return False
    case = copy(system.case)
    electric, interfaces, parts, _ = case.mesh_inputs
    case.sources = [(int(row[1])-1, piece, row[6]*share)
                    for row, pieces in zip(rows, parts) for piece, share in pieces]
    # _heated_trace_pairs uses precisely the positively powered pieces.
    if any((new[2] > 0) != (old[2] > 0) for new, old in zip(case.sources, system.case.sources)):
        return False
    pitch, levels, detail, thermal = _plan(case, nominal, 'fast', electric, interfaces,
                                          d.get('electrical') or {}, backend, None)
    if (not _same_plan(system, 'fast', pitch, levels, detail)
            or thermal['resin_limited'] != system.stats['thermal']['resin_limited']):
        return False
    # Reuse the same injection code for overlapping sources and weighted pads.
    # Earlier results own separate ports and stats, copied in _retain_mesh.
    for row, port in zip(rows, system.ports):
        port['power_W'] = row[6]
    system.base, system.unit = _injections(system.heat, rows, parts, system.ports)
    system.case, system.levels = case, levels
    system.stats['thermal'] = thermal
    return True


def compact_foil(case, nominal, d, driven, original_copper, known, probes, adaptive):
    """Use the same live-network guards for steady, pulse and cold DC."""
    qualify = adaptive and known and d.get('mixed_loaded_contours', True)
    shared = {}
    fixed = list(probes) if qualify else [*driven, *probes]
    if adaptive and known and d.get('mixed_shared_contours', True):
        from .shared_contours import align
        case, shared = align(case, nominal, protected=[*probes,*driven], original=original_copper)
        fixed.extend(getattr(case,'shared_locks',()))
    mesh_case, info = compact_arcs(case, nominal,
                                   protected=fixed,
                                   adaptive=adaptive, original=original_copper,
                                   driven=driven if qualify else ())
    info.update(shared)
    if shared.get('shared_fits'):
        info['copper_vertices_before'] += shared['shared_removed_vertices']
        info['max_arc_shift_mm'] = max(info['max_arc_shift_mm'],shared['shared_max_mm'])
        mesh_case.material_patch = case.material_patch
        loaded = getattr(mesh_case,'foil_arcs',None)
        if case.foil_arcs is not None and loaded is not case.foil_arcs:
            from .foil_arcs import FoilArcs
            p = case.foil_arcs
            if loaded is not None:
                reserve = p.reserve.copy()
                reserve[:len(loaded.reserve)] += loaded.reserve
                p = FoilArcs(np.vstack([p.edges,loaded.edges]),np.vstack([p.centers,loaded.centers]),
                             max(p.bound,loaded.bound),reserve)
            mesh_case.foil_arcs = p
    return mesh_case, info


def build(d, problem, *, backend=None, feedback=None, previous=None):
    """Reuse immutable artwork for a single grading pass in the same solve."""
    start = perf_counter()
    preset = d.get('hybrid_quality', 'balanced')
    if previous is None:
        case, outline, indices, reused = _outline(d, problem)
        _validate(d, case, outline)
        sizes = recommended_sizes(dict(d, vias=problem.vias))['profiles']
        if not isinstance(preset, str) or preset not in sizes:
            raise ValueError('混合网格档位应为快速、均衡或精细')
        nominal = sizes[preset]['pitch_mm']
        electric, interfaces = _footprints(d, case)
        case.sources = [(0, area, 0.) for area in interfaces]
        driven, driven_vias, original_copper = case.driven, case.driven_vias, case.copper
        known = not (len(driven) == 1 and driven[0] is case.domain)
        probes = [_rect(*p[2:6]) for p in d.get('probes') or ()]
        adaptive = preset != 'fine'
        preprocess = perf_counter()
        # Unknown connectivity keeps the complete domain lock. With exact
        # SI islands only locally certified portions of a live trace can move.
        case.via_indices = indices
        reservations = {} if adaptive and d.get('mixed_curved_vias', True) else None
        case, walls, geometry = compact_rims(case, nominal, adaptive=adaptive, protected=probes,
                                            reservations=reservations)
        case, arcs = compact_foil(case, nominal, d, driven, original_copper, known, probes, adaptive)
        geometry.update(arcs)
        case.via_indices = indices
        case.driven, case.driven_vias = driven, driven_vias
        curved = {}
        if reservations:
            from .bore_plan import plan_bores
            case, walls, curved = plan_bores(case, walls, [*interfaces, *probes], preset,
                                              d.get('electrical') or {}, nominal, geometry, reservations)
        case.walls, case.curved_rims = walls, curved
        geometry['preprocess_s'] = perf_counter()-preprocess
        if driven:
            case.original_copper = original_copper
        case.relaxed_vias = set()
        if d.get('mixed_relax_vias') is True:
            from .flow_audit import relaxed_vias
            case.relaxed_vias = relaxed_vias(case, nominal, preset, d.get('electrical') or {},
                                             [*interfaces, *probes])
        case.sources = []
        ports, parts = _loads(d, case)
        case.mesh_inputs = (electric, interfaces, parts, geometry.copy())
    else:
        case, outline, ports = previous.case, previous.outline, previous.ports
        indices, walls, reused = case.via_indices, case.walls, True
        nominal = previous.stats['nominal_pitch_mm']
        electric, interfaces, parts, original = case.mesh_inputs
        geometry = original.copy()
        if feedback and feedback.get('bore_targets'):
            from .bore_plan import refine_bores
            case = refine_bores(case, feedback['bore_targets'], geometry)
            case.mesh_inputs = (electric, interfaces, parts, geometry.copy())
    pitch, levels, detail, thermal = _plan(case, nominal, preset, electric, interfaces,
                                          d.get('electrical') or {}, backend, feedback)
    if feedback:
        thermal.update({k:feedback[k] for k in ('loaded_vias', 'max_axial_W') if k in feedback})
    imported = perf_counter()
    public_feedback = {k:v for k,v in (feedback or {}).items() if k not in ('levels','regions','bore_targets')}
    if previous is not None:
        if case is previous.case and _same_plan(previous, preset, pitch, levels, detail):
            previous.stats['feedback'] = public_feedback
            previous.stats['thermal']['feedback_floor'] = thermal['feedback_floor']
            if 'sections' in thermal:
                previous.stats['thermal']['sections'] = thermal['sections']
            return previous
        # The pilot is owned by _build and cannot be used after a regrid.
        previous.heat = previous.unit = previous.probes = previous.base = previous._display = None
    nl = d.get('nonlinear') or {}
    variable_k = bool(nl.get('enabled') and (nl.get('copperK') or {}).get('enabled'))

    def plan_controls(mesh, fill):
        from .hybrid_quality import macro_mesh
        controls = len(mesh.xy) > 40000 or variable_k
        threshold = min(.16*pitch, .001 if controls else .04)
        if variable_k and not d.get('mixed_copper_reduction', True):
            threshold = 0.
        geometry['thermal_edge_target_mm'] = threshold
        if not threshold:
            return mesh, None
        if not controls:
            return macro_mesh(mesh, fill, threshold)
        excluded = [*case.driven, *interfaces, *(_rect(*p[2:6]) for p in d.get('probes') or ())]
        remote = None if preset == 'fine' else (pitch, levels, excluded, preset == 'fast')
        return _control_mesh(mesh, fill, threshold, remote=remote, sources=case.sources,
                             diagnostics=geometry, guard_gaps=variable_k)

    monitor = bool(case.vias)
    heat_start = perf_counter()
    heat = build_heat(case.domain, pitch, case.copper, thickness_um=case.cu,
                      dielectric_mm=case.gaps, thickness_mm=case.thickness, h=0.,
                      ambient_C=problem.board.ambient, origin=case.bounds[:2],
                      cut_C=None, full_board=True, board_template=problem.board,
                      levels=levels, detail=detail, vias=case.vias, plating_um=case.plating, walls=walls,
                      passive_vias=case.passive_vias, curved_rims=case.curved_rims,
                      foil_arcs=getattr(case, 'foil_arcs', None),
                      material_patch=getattr(case, 'material_patch', None),
                      grade_junctions=bool(geometry.get('loaded_fits')),
                      monitor_vias=monitor, slot_rims=case.slot_rims,
                      contacts=case.contacts, interfaces=interfaces, backend=backend,
                      plan_controls=plan_controls)
    timing = getattr(backend, 'job_timings', None)
    if timing is not None:
        timing['heat_s'] += perf_counter()-heat_start
    removed = len(heat.integration_mesh.xy) - len(heat.mesh.xy)
    c = heat.integration_mesh.curves
    geometry.update(getattr(heat,'material_audit',{}))
    geometry['foil_arc_edges'] = int(c.foil.sum()//2) if c and c.foil is not None else 0
    if removed:
        # A sliver can have a conductance above 1e6 W/K. Congruence can
        # lose several digits of the much smaller film term. Reconstruct
        # the diagonal by the partition of unity (K * 1 = g). There are
        # no prescribed temperatures or hidden reservoirs on this board.
        heat.K.setdiag(0.)
        heat.K.setdiag(heat.g.ravel()-heat.K @ np.ones(heat.C.size))
    steps = _balanced_steps(levels)
    if detail is not None and detail.any():
        steps = steps.astype(np.float32)
        steps[detail == 1] = .5
        steps[detail == 2] = .25
    quality = triangle_quality(heat.mesh, pitch, origin=case.bounds[:2], steps=steps)
    if removed:
        geometry['integration_quality'] = triangle_quality(heat.integration_mesh, pitch,
                                                            origin=case.bounds[:2], steps=steps)
    del steps
    geometry.update(quality, constrained_xy=removed,
                    via_capacity_J_K=heat.via_capacity_J_K, storage_only_vias=len(case.passive_vias),
                    fan_nodes=heat.mesh.fan_nodes,
                    integration_xy=len(heat.integration_mesh.xy))
    base, unit = _injections(heat, d['sources'], parts, ports)
    probes = _probe_matrix(heat, d.get('probes') or [], ports[len(parts):], integration=variable_k)
    warnings = [p['name']+' '+msg for p in ports for msg in p['warnings']]
    if thermal['budget_limited']:
        warnings.append(f'受整板网格预算限制，目标步长从 {nominal:g} 调整为 {pitch:g} mm')
    if thermal.get('resin_limited'):
        warnings.append('直接注热基材的局部细化受限，请核查热源位置和网格收敛性')
    if thermal['feedback_floor']:
        warnings.append('温度梯度与铜耗反馈的额外加密受整板预算限制，已保留热源与端口分级')
    if case.slot_rims:
        geometry.update(plated_slots=len(heat.slot_edges),
                        slot_segments=sum(len(r.cell) for r in heat.slot_edges),
                        slot_copper_mm2=sum(float(r.area_m2.sum()) for r in heat.slot_edges)*1.e6)
        if heat.board.layers == 1:
            warnings.append('单层混合网格按厚度等温处理槽壁，计入周向导热、热容及侧壁散热')
    if len(indices) < len(problem.vias):
        warnings.append(f'{len(problem.vias)-len(indices)} 个镀孔接触不足两层铜，已扣孔并计孔壁热容，无层间导热')
    stats = dict(preset=preset, pitch_mm=pitch, nominal_pitch_mm=nominal,
                 thermal=thermal, geometry=geometry, geometry_reused=reused, vias=len(indices),
                 thermal_nodes=heat.C.size, thermal_xy_tri=len(heat.mesh.tri),
                 thermal_xy_quad=len(heat.mesh.quad), warnings=warnings,
                 feedback=public_feedback, via_relax=dict(enabled=d.get('mixed_relax_vias') is True,
                     omitted_halos=len(case.relaxed_vias), via_indices=sorted(case.relaxed_vias)),
                 import_s=imported-start, build_s=perf_counter()-start)
    return MixedBoard(case, heat, base, unit, probes, ports, pitch, levels, stats, outline,
                      detail=detail, integration_probes=variable_k)
