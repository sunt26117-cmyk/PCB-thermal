"""Board-wide P1/Q1 geometry, load grading and conservative source/probe maps.

All geometry is in board-local mm. The board operator and each source column
are layer-major. Only the display grid samples pixel centres. Neither thermal
feedback nor a device temperature depends on the display resolution.
"""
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
from .hybrid_fem import operators, sampling
from .hybrid_grading import _field, _halo, _stats, grid_shape
from .hybrid_heat import build_heat
from .hybrid_mesh import (Mesh, _MAX_NODES, _MAX_TARGET_CELLS, _balanced_steps,
                          _leaf_bound, element_geometry)
from .hybrid_patch import Patch, _box
from .hybrid_quality import compact_rims, triangle_quality


def _outline(d, problem):
    """All SI islands, including unnamed ones. Retain problem.vias numbering."""
    art, reused = _geometry(d, problem)
    if art['_slot_rims']:
        raise ValueError('整板混合网格暂不支持金属化槽壁')
    b = problem.board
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
    copper = []
    for tree, _ in art['_indexes']:
        islands = tree.geometries
        metal = s.MultiPolygon(islands) if len(islands) else s.Polygon()
        if not metal.is_valid:
            metal = s.union_all(islands)
        copper.append(translate(metal, -x0, -y0))

    # The SI index includes NPTHs. A plated hole touching fewer than two
    # foils still removes board material but provides no inter-plane link.
    vias, indices = [], []
    for i, v in enumerate(problem.vias):
        x, y, dia = v.x*1000, v.y*1000, v.diameter*1000
        ids = drills.query(s.Point(x+x0, y+y0), predicate='within')
        if len(ids) != 1 or art['_drill_owners'][ids[0]] == '':
            raise ValueError(f'过孔 {i} 与镀孔轮廓无法一一匹配')
        if len(art['_drill_layers'].get(ids[0], ())) >= 2:
            vias.append((x, y, dia))
            indices.append(i)
    case = Patch(frame, domain, copper, list(d['cu']), list(b.gap_thicknesses()*1000),
                 d['plate'], d['thick'], vias, [], 0, None, None, None, board_template=b)
    return case, outline, indices, reused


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
    deduct = nl.get('deductTimOcclusion', bool(cfg.get('enabled') or nl.get('enabled')))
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
    for i, (x, y, dia) in zip(case.via_indices, case.vias):
        # The perimeter itself is always resolved. Reserve the finest halo
        # for driven holes and those in an already loaded neighbourhood.
        r = .5*dia
        core = 0 if i in connected else (1 if preset == 'fine' else 2)
        _halo(levels, origin, (x-r, y-r, x+r, y+r), pitch, .5*pitch, core=core)
    return levels


def _plan(case, nominal, preset, electric, interfaces, cfg, backend, feedback):
    """Budget the balanced leaves and CAD before allocating a planar graph."""
    shapes = [case.domain, *case.copper, *interfaces]
    vertices = int(s.get_num_coordinates(shapes).sum())
    length = float(s.length(shapes).sum())
    budget = memory.desktop_budget_bytes()
    capacity = min(_MAX_NODES, budget//4800)
    byte_cost = (memory.FEM_DIRECT_BYTES*memory.FEM_TRANSIENT_FACTOR_DIRECT
                 if backend is None else 4800)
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
            leaves = _leaf_bound(case.bounds, np.zeros(2), pitch, _balanced_steps(levels))
            if vertices + leaves <= limit:
                return pitch, levels, dict(target_leaves=int(leaves), cad_vertices=vertices,
                                           feedback_floor=floor, budget_limited=pitch > nominal,
                                           **_stats(case, pitch, levels))
    raise ValueError('整板混合网格轮廓或分级规模超过可用内存，请检查板图复杂度与求解后端')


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
        for region, share in pieces:
            ii = tree.query(region)
            if port['copperOnly']:
                ii = ii[heat.fill[k, ii]]
            area = s.area(s.intersection(tree.geometries[ii], region))
            if not area.sum() > 0:
                raise ValueError(f'{row[0]} 热源未覆盖有效板材')
            q[ii] += share*area/area.sum()
        port['cells'] = int(np.count_nonzero(q))
        base[k] += row[6]*q
        unit[:, j].reshape(heat.C.shape)[k] = heat.mean.T @ q
    if np.max(abs(unit.sum(axis=0)-1)) > 1.e-11:
        raise ValueError('整板热源投影不守恒')
    return base, unit


def _control_mesh(mesh, fill, threshold, gradient=None):
    """Constrain very low triangle altitudes without moving any CAD vertex.

    Almost coincident foils produce thin triangles even with long sides.
    Remove only interior temperature degrees of freedom and retriangulate
    their incident fans. Materials, energy, DC, power and barrel geometry
    all continue to use the original conforming integration elements.
    """
    from scipy.spatial import cKDTree
    xy, tri = mesh.xy, mesh.tri
    n = len(xy)
    if not len(tri):
        return mesh, None
    edges = np.roll(tri, 1, axis=1)
    lo = np.minimum(tri, edges).astype(np.int64)
    code, count = np.unique(lo*n+np.maximum(tri, edges), return_counts=True)
    boundary = code[count != 2]
    locked = np.zeros(n, bool)
    locked[boundary//n] = locked[boundary % n] = True
    locked[mesh.quad] = True
    # Priority is smallest height relative to the longest side. Only target
    # sub-micron features and leave well-shaped elements intact.
    a, b, c = xy[tri].transpose(1, 0, 2)
    p, q = b-a, c-a
    cross = p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]
    square = np.square(xy[np.roll(tri, 1, axis=1)]-xy[np.roll(tri, -1, axis=1)]).sum(axis=2)
    side = square.max(axis=1)
    ids = np.flatnonzero((cross < 1.e-3*side) & (cross < threshold*np.sqrt(side)))
    if not len(ids):
        return mesh, None
    priority = np.full(n, np.inf)
    np.minimum.at(priority, tri[ids, square[ids].argmax(axis=1)], cross[ids]/side[ids])
    priority[locked] = np.inf
    rank = np.full(n, n)
    candidates = np.flatnonzero(priority < np.inf)
    rank[candidates[priority[candidates].argsort(kind='stable')]] = np.arange(len(candidates))
    tree = cKDTree(xy)
    keep = np.ones(n, bool)
    for _ in range(10):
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
        tri = np.vstack([np.delete(tri, faces[row], axis=0), replacement])
        keep[drop] = False
        rank[drop] = n
    if keep.all():
        return mesh, None
    index = np.cumsum(keep)-1
    macro = Mesh(xy[keep], index[tri], index[mesh.quad])
    removed = np.flatnonzero(~keep)
    weights = sampling(macro, xy[removed]).tocoo()
    prolong = sp.csr_matrix((np.r_[np.ones(keep.sum()), weights.data],
                             (np.r_[np.flatnonzero(keep), removed[weights.row]],
                              np.r_[index[keep], weights.col])), shape=(n, len(macro.xy)))
    if (np.max(abs(prolong.sum(axis=1).A1-1)) > 1.e-12 or
            np.max(abs(prolong @ macro.xy-xy)) > 1.e-8):
        raise ValueError('整板混合网格约束未保持线性场')
    return macro, prolong


def _probe_matrix(heat, rows, ports=None):
    """Exact area average for each rectangular probe, excluding drilled holes.

    The intersection centroid integrates linear triangles exactly. A clipped
    axis-aligned Q1 cell is itself a rectangle, so this holds there too.
    """
    if not rows:
        return sp.csr_matrix((0, heat.C.size))
    tree = s.STRtree(element_geometry(heat.mesh))
    xy, weights, layers = [], [], []
    for i, (name, layer, x, y, w, h, *_) in enumerate(rows):
        region = _rect(x, y, w, h)
        parts = s.intersection(tree.geometries[tree.query(region)], region)
        area = s.area(parts)
        if not 1 <= layer <= heat.board.layers or int(layer) != layer or not area.sum() > 0.:
            raise ValueError(f'{name} 测温区未覆盖有效板材或层号无效')
        keep = area > 0
        if ports is not None:
            ports[i]['cells'] = int(keep.sum())
        xy.append(s.get_coordinates(s.centroid(parts[keep])))
        weights.append(area[keep]/area.sum())
        layers.append(int(layer)-1)
    index = np.repeat(np.arange(len(rows)), list(map(len, weights)))
    reduce = sp.csr_matrix((np.concatenate(weights), (index, np.arange(len(index)))))
    out = (reduce @ sampling(heat.mesh, np.vstack(xy))).tocoo()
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

    def sample(self, T, rows):
        """Probe averages from (..., layers, xy) nodal fields."""
        T = np.asarray(T)
        matrix = _probe_matrix(self.heat, rows)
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
            holes = active & ~s.intersects_xy(self.case.domain, *xy.T)
            if holes.any():
                lines = s.shortest_line(s.points(xy[holes]), self.case.domain)
                xy[holes] = s.get_coordinates(s.get_point(lines, -1))
            self._display = nx, ny, active, sampling(self.heat.mesh, xy[active])
        _, _, active, matrix = self._display
        fields = T.reshape(-1, self.heat.C.shape[1])
        result = np.full((nx*ny, len(fields)), np.nan)
        result[active] = matrix @ fields.T
        return result.T.reshape((*T.shape[:-1], ny, nx))

    def feedback(self, T=None, element_W=None):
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
        changed = int(np.count_nonzero(levels != self.levels))
        if not changed or not ((1 << levels) < _balanced_steps(self.levels)).any():
            return None
        return dict(pitch=self.pitch, levels=levels, refined_cells=changed,
                    max_gradient_K_mm=float(gradient.max()), max_loss_W_mm2=float(loss.max()))


def build(d, problem, *, backend=None, feedback=None):
    """Construct the full physical laminate. No artificial cut or pilot solve."""
    start = perf_counter()
    preset = d.get('hybrid_quality', 'balanced')
    case, outline, indices, reused = _outline(d, problem)
    _validate(d, case, outline)
    sizes = recommended_sizes(dict(d, vias=problem.vias))['profiles']
    if not isinstance(preset, str) or preset not in sizes:
        raise ValueError('混合网格档位应为快速、均衡或精细')
    nominal = sizes[preset]['pitch_mm']
    electric, interfaces = _footprints(d, case)
    case.sources = [(0, area, 0.) for area in interfaces]
    case, walls, geometry = compact_rims(case, nominal)
    case.via_indices, case.walls = indices, walls
    case.sources = []
    ports, parts = _loads(d, case)
    pitch, levels, thermal = _plan(case, nominal, preset, electric, interfaces,
                                   d.get('electrical') or {}, backend, feedback)
    imported = perf_counter()
    heat = build_heat(case.domain, pitch, case.copper, thickness_um=case.cu,
                      dielectric_mm=case.gaps, thickness_mm=case.thickness, h=0.,
                      ambient_C=problem.board.ambient, origin=case.bounds[:2],
                      cut_C=None, full_board=True, board_template=problem.board,
                      levels=levels, vias=case.vias, plating_um=case.plating, walls=walls,
                      contacts=case.contacts, interfaces=interfaces, backend=backend)
    nl = d.get('nonlinear') or {}
    threshold = min(.16*pitch, .04)
    if len(heat.mesh.xy) > 40000:
        threshold = min(threshold, .001)
    if nl.get('enabled') and (nl.get('copperK') or {}).get('enabled'):
        threshold = 0.
    # On large overlays it is the aspect ratio, not edge length alone,
    # that controls stiffness. Keep the ordinary reducer for small boards.
    reducer = _control_mesh if len(heat.mesh.xy) > 40000 else None
    removed = heat.reduce_slivers(threshold, reducer=reducer) if threshold else 0
    if removed:
        # A sliver can have a conductance above 1e6 W/K. Congruence can
        # lose several digits of the much smaller film term. Reconstruct
        # the diagonal by the partition of unity (K * 1 = g). There are
        # no prescribed temperatures or hidden reservoirs on this board.
        heat.K.setdiag(0.)
        heat.K.setdiag(heat.g.ravel()-heat.K @ np.ones(heat.C.size))
    geometry.update(triangle_quality(heat.mesh, pitch), constrained_xy=removed,
                    thermal_edge_target_mm=threshold)
    base, unit = _injections(heat, d['sources'], parts, ports)
    probes = _probe_matrix(heat, d.get('probes') or [], ports[len(parts):])
    warnings = [p['name']+' '+msg for p in ports for msg in p['warnings']]
    if thermal['budget_limited']:
        warnings.append(f'受整板网格预算限制，目标步长从 {nominal:g} 调整为 {pitch:g} mm')
    if thermal['feedback_floor']:
        warnings.append('温度梯度与铜耗反馈的额外加密受整板预算限制，已保留热源与端口分级')
    if len(indices) < len(problem.vias):
        warnings.append(f'{len(problem.vias)-len(indices)} 个镀孔接触不足两层铜，已扣孔但无层间导热')
    stats = dict(preset=preset, pitch_mm=pitch, nominal_pitch_mm=nominal,
                 thermal=thermal, geometry=geometry, geometry_reused=reused, vias=len(indices),
                 thermal_nodes=heat.C.size, thermal_xy_tri=len(heat.mesh.tri),
                 thermal_xy_quad=len(heat.mesh.quad), warnings=warnings,
                 feedback={k: v for k, v in (feedback or {}).items() if k != 'levels'},
                 import_s=imported-start, build_s=perf_counter()-start)
    return MixedBoard(case, heat, base, unit, probes, ports, pitch, levels, stats, outline)
