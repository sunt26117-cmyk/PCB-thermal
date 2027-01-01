"""Board DC on the copper subset of a contact-conforming P1/Q1 heat mesh.

Only the physical integration cells are shared. A conductor has its own
unknowns even when it lies on top of a different layer or touches another
foil at a vertex. Round vias have one equipotential rim per layer. Plated
slots retain finite tangential and axial resistances. Lengths are mm outside
the material and wall calculations, which use SI.
"""
from bisect import bisect_right
import math
import os
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import shapely as s

from adaptive.hybrid_fem import operators
from adaptive.hybrid_mesh import Mesh
from pcbthermal import fvm, memory, viawell
from pcbthermal.model import Via
from .barrel import axial_profile
from .dc import terminal_groups
from .mixed_slot_dc import SlotWall
from .multinet import _schedule
from .topology import encoded, integer, number, rectangle, require


class ConnectivityError(ValueError):
    """Physical open, short or ambiguous terminal. A raster retry is unsafe."""


def _connected(ok, message):
    if not ok:
        raise ConnectivityError(message)


def _pad(port, layers, width, height):
    k, x, y, w, h = rectangle(port, layers, width, height)
    require(w > 0, '求解需要有面积的接触区，或指定 via_index 和层号')
    return k, s.box(x-w/2, y-h/2, x+w/2, y+h/2)


def _configs(cfg):
    extra = cfg.get('additional_networks', [])
    require(isinstance(extra, list) and len(extra) <= 7, '最多支持 8 路独立网络')
    names = set()
    for i, row in enumerate([cfg, *extra]):
        require(isinstance(row, dict), '附加网络格式无效')
        name = str(row.get('name') or '').strip() or (f'网络 {i+1}' if i else '主网络')
        require(name not in names and len(name) <= 64, '网络名请勿重复或超过 64 字符')
        names.add(name)
        ports = row.get('ports')
        require(isinstance(ports, list) and 2 <= len(ports) <= 64
                and all(isinstance(p, dict) for p in ports), name+' 需要一个入口和至少一个出口')
        mode = row.get('return_mode', 'shared')
        if mode == 'amps':
            require(not row.get('current_profile'), '指定出口安培数时不能同时使用电流曲线')
            values = [number(p.get('outlet_A', 0.), 1.e-9, 1.e6, '出口电流') for p in ports[1:]]
            amps = sum(values)
            ports = [ports[0], *(dict(p, share=a/amps) for p, a in zip(ports[1:], values))]
            mode = 'split'
        else:
            amps = row.get('current_A', 0.)
        if mode == 'split':
            require(all(p.get('share') is not None for p in ports[1:]), '指定分流需填写出口份额')
        yield dict(row, name=name, ports=ports, return_mode=mode,
                   current_A=number(amps, 1.e-9, 1.e6, name+' 入口电流'))


def contact_regions(cfg, layers, width, height):
    """Yield (zero-based layer, contact polygon) to constrain the shared mesh."""
    for network in _configs(cfg):
        for port in network['ports']:
            if port.get('via_index') is None:
                yield _pad(port, layers, width, height)


def _sides(mesh):
    """Pair opposite half-edges. Retain local side numbers for nodal traces."""
    n = len(mesh.xy)
    a, b, cell, side = [], [], [], []
    for offset, nodes in ((0, mesh.tri), (len(mesh.tri), mesh.quad)):
        m = nodes.shape[1]
        a.append(nodes.ravel())
        b.append(np.roll(nodes, -1, axis=1).ravel())
        cell.append(np.arange(offset, offset+len(nodes), dtype=np.int32).repeat(m))
        side.append(np.tile(np.arange(m, dtype=np.int8), len(nodes)))
    a, b, cell, side = map(np.concatenate, (a, b, cell, side))
    keys = np.minimum(a, b).astype(np.int64)*n + np.maximum(a, b)
    order = keys.argsort()
    paired = np.diff(keys[order]) == 0
    left, right = order[:-1][paired], order[1:][paired]
    require(not np.any(paired[1:] & paired[:-1])
            and np.array_equal(a[left], b[right]) and np.array_equal(b[left], a[right]),
            '电网格共边连接无效')
    outer = order[~(np.r_[paired, False] | np.r_[False, paired])]
    return ((cell[left], side[left], cell[right], side[right]),
            (cell[outer], side[outer], mesh.xy[a[outer]], mesh.xy[b[outer]]))


def _rims(case, outer, mesh=None):
    """Match boundary ownership on the CAD chords before measuring physical arcs."""
    cell, side, a, b = outer
    curves = getattr(mesh, 'curves', None)
    specs = getattr(case, 'curved_rims', None) or {}
    foil = getattr(curves, 'foil', None)
    bore_count = 0 if curves is None else (len(curves.cell) if foil is None
                                           else np.count_nonzero(~foil))
    if not len(case.vias):
        require(not specs and not bore_count, '曲面边界缺少对应的镀孔')
        return (np.empty(0, int), cell[:0], side[:0], np.empty(0), np.empty(0))
    holes = [ring for p in s.get_parts(case.domain) for ring in p.interiors]
    centers = np.asarray(case.vias)[:, :2]
    i, j = s.STRtree(s.polygons(holes)).query(s.points(centers), predicate='within')
    require(np.array_equal(np.sort(i), np.arange(len(centers))) and len(set(j)) == len(j),
            '镀孔与混合网格内孔未能一一匹配')
    rims = np.asarray(holes)[j[np.argsort(i)]]
    bounds = s.bounds(rims)
    curved = np.array([tuple(c) in specs for c in centers], bool)
    diameter = np.asarray(case.vias)[:, 2]
    require(curved.sum() == len(specs), '曲面边界缺少对应的镀孔')
    require(np.all(abs(((bounds[:, :2]+bounds[:, 2:])*.5-centers)[~curved]) <= 1.e-7)
            and np.allclose((bounds[:, 2:]-bounds[:, :2])[~curved], diameter[~curved, None], rtol=.05),
            '孔壁轮廓与钻孔位置或直径不符')
    # GEOS may have rounded an endpoint by half the mesh precision grid.
    edge, via = s.STRtree(rims).query(s.points((a+b)*.5), predicate='dwithin', distance=2.e-8)
    length = np.linalg.norm(a[edge]-b[edge], axis=1)
    perimeter = s.length(rims)
    require(len(np.unique(edge)) == len(edge)
            and np.all(s.dwithin(rims[via], s.points(a[edge]), 2.e-8))
            and np.all(s.dwithin(rims[via], s.points(b[edge]), 2.e-8))
            and np.allclose(np.bincount(via, length, minlength=len(rims)), perimeter,
                            rtol=1.e-6, atol=2.e-8), '混合电网未完整解析镀孔边界')
    rim, local = cell[edge], side[edge]
    if curved.any() or bore_count:
        # Match each tagged *side*, not just its triangle. A triangle at a
        # cut can also touch another boundary. Preserve the CAD ownership.
        selected = curved[via]
        arcs = np.flatnonzero(selected)
        require(curves is not None and len(arcs) == bore_count and len(arcs) > 0,
                '曲面镀孔缺少完整的单元边界')
        radii, counts = np.asarray([specs[tuple(c)] for c in centers[curved]]).T
        require(np.allclose(2*radii, diameter[curved], rtol=0, atol=2.e-8) and
                np.array_equal(np.bincount(via[arcs], minlength=len(rims))[curved], counts),
                '曲面镀孔直径或单元边数不符')
        tag = 4*curves.cell + curves.side
        order = np.argsort(tag)
        keys = 4*rim[arcs]+local[arcs]
        index = np.searchsorted(tag[order], keys)
        require(np.all(index < len(tag)) and np.array_equal(tag[order[index]], keys),
                '曲面镀孔与电网格边归属不一致')
        ii, vv = edge[arcs], via[arcs]
        u, w = a[ii]-centers[vv], b[ii]-centers[vv]
        radius = diameter[vv]/2.
        # Exterior sides of a CCW conductor element traverse an inner rim
        # clockwise. Independent angle checks catch swapped arc metadata.
        theta = np.arctan2(u[:, 1]*w[:, 0]-u[:, 0]*w[:, 1], np.sum(u*w, axis=1))
        tags = order[index]
        require(foil is None or not foil[tags].any(), '铜边不可替代孔壁')
        arc_length = curves.length[tags]
        require(np.allclose(curves.center[tags], centers[vv], atol=2.e-8, rtol=0)
                and np.allclose(np.linalg.norm(u, axis=1), radius, atol=2.e-8, rtol=0)
                and np.allclose(np.linalg.norm(w, axis=1), radius, atol=2.e-8, rtol=0)
                and np.all(theta > 0) and np.allclose(arc_length, theta*radius, rtol=1.e-7, atol=2.e-8),
                '曲面镀孔半径或接触弧长不符')
        length[arcs] = arc_length
        perimeter[curved] = np.pi*diameter[curved]
        require(np.allclose(np.bincount(via, length, minlength=len(rims))[curved],
                            perimeter[curved], rtol=1.e-7, atol=2.e-8), '曲面镀孔周长未闭合')
    return via, rim, local, length, perimeter


class _Layout:
    """Resolve complete physical components before any terminal can tie nodes."""

    def __init__(self, case, heat):
        self.case, self.heat = case, heat
        mesh = heat.integration_mesh
        self.xy = heat.op.mean @ mesh.xy
        self.cad_areas = heat.op.areas
        if getattr(mesh, 'curves', None) is not None:
            from adaptive.hybrid_bores import chord_areas
            self.cad_areas = chord_areas(mesh, heat.op.areas)
        self.edges, outer = _sides(mesh)
        self.rims = _rims(case, outer, mesh)
        self.indices = list(getattr(case, 'via_indices', range(len(case.vias))))
        require(len(self.indices) == len(case.vias) == len(set(self.indices)), '过孔序号不唯一')
        via, rim, _, _, _ = self.rims
        a, _, b, _ = self.edges
        count = heat.fill.size
        self.slots = getattr(heat, 'slot_edges', ())
        slot_start = count + len(case.vias)
        size = slot_start + len(self.slots)
        rows, cols = [], []
        for k, fill in enumerate(heat.fill):
            shared = fill[a] & fill[b]
            contact = fill[rim]
            base = k*len(fill)
            rows.extend((base+a[shared], base+rim[contact]))
            cols.extend((base+b[shared], count+via[contact]))
        # One component per continuous slot for connectivity only. The DC
        # system below resolves all individual edges and layers separately.
        for i, edge in enumerate(self.slots):
            k, j = np.nonzero(heat.fill[:, edge.cell])
            rows.append(k*heat.fill.shape[1]+edge.cell[j])
            cols.append(np.full(len(j), slot_start+i))
        rows, cols = map(np.concatenate, (rows, cols))
        graph = sp.csr_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(size, size))
        _, labels = sp.csgraph.connected_components(graph, directed=False)
        self.labels = labels[:count].reshape(heat.fill.shape)
        self.labels[~heat.fill] = -1
        self.wall = labels[count:slot_start]
        self.slot_labels = labels[slot_start:]

    def contact(self, port):
        L, n = self.labels.shape
        if port.get('via_index') is not None:
            idx = integer(port['via_index'], 0, 2**31-1, '过孔序号')
            _connected(idx in self.indices, '过孔端口未命中导通的镀孔')
            v = self.indices.index(idx)
            k = integer(port['layer'], 1, L, '过孔接触层') - 1
            via, rim, *_ = self.rims
            _connected(self.heat.fill[k, rim[via == v]].any(), '过孔端口所在层没有孔壁铜接触')
            return self.wall[v], (v, k)
        k, pad = _pad(port, L, *self.case.bounds[2:])
        cells = np.flatnonzero(self.heat.fill[k] & s.contains_xy(pad, *self.xy.T))
        region = pad.intersection(self.case.copper[k]).intersection(self.case.domain)
        _connected(region.area > 0., '选区未命中有效铜面，请检查层号及坐标')
        require(len(cells) and abs(self.cad_areas[cells].sum()-region.area) < 2.e-8*region.length + 1.e-14,
                '混合网格未沿电极轮廓剖分')
        ids = np.unique(self.labels[k, cells])
        _connected(len(ids) == 1, '选区跨越多个电气网络，请缩小区域')
        return ids[0], k*n + cells

    def select(self, cfg):
        contacts = [self.contact(p) for p in cfg['ports']]
        key = contacts[0][0]
        _connected(all(k == key for k, _ in contacts), '入口与出口未导通，请检查断线、反焊盘或缺少过孔')
        return key, [c for _, c in contacts]

    def mesh(self, key):
        """Number one unknown per edge-connected fan of incident corners.

        Even within the same net a slit can end at a single coincident vertex.
        Connecting all equal XYs there would create an artificial shortcut.
        """
        source = self.heat.integration_mesh
        active = self.labels == key
        layer, cell = np.nonzero(active)
        tri = cell < len(source.tri)
        order = np.r_[np.flatnonzero(tri), np.flatnonzero(~tri)]
        layer, cell = layer[order], cell[order]
        nt = int(tri.sum())
        vertices = np.r_[source.tri[cell[:nt]].ravel(), source.quad[cell[nt:]-len(source.tri)].ravel()]
        size = np.where(cell < len(source.tri), 3, 4)
        start = np.cumsum(size) - size
        local = np.full(self.labels.shape, -1, np.int32)
        local[layer, cell] = np.arange(len(cell))
        a, i, b, j = self.edges
        rows, cols = [], []
        for plane in local:
            keep = (plane[a] >= 0) & (plane[b] >= 0)
            u, v = plane[a[keep]], plane[b[keep]]
            rows.extend((start[u]+i[keep], start[v]+j[keep]))
            cols.extend((start[v]+(j[keep]+1)%size[v], start[u]+(i[keep]+1)%size[u]))
        rows, cols = map(np.concatenate, (rows, cols))
        graph = sp.csr_matrix((np.ones(len(rows), bool), (rows, cols)),
                              shape=(len(vertices), len(vertices)))
        n, nodes = sp.csgraph.connected_components(graph, directed=False)
        rep = np.empty(n, int)
        rep[nodes] = np.arange(len(nodes))
        options = {}
        if getattr(source, 'curves', None) is not None:
            from adaptive.hybrid_bores import subset_curves
            options['curves'] = subset_curves(source, cell[:nt])
        mesh = Mesh(source.xy[vertices[rep]], nodes[:3*nt].reshape(-1, 3), nodes[3*nt:].reshape(-1, 4),
                    **options)
        return mesh, np.repeat(layer, size)[rep], local, layer, cell


class _Barrels:
    """Condense uncontacted thermal layers without adding passive paths.

    W samples contacted cells by actual rim length. P interpolates the
    unloaded axial profile across antipads. Its transpose routes Joule watts
    only to contacting foils. H restores the loaded wall temperature at the
    eliminated layers for the next resistance evaluation.
    """

    def __init__(self, layout, key, local, op, ties, rho):
        board = layout.heat.board
        layers = board.layers
        self.which = np.flatnonzero(layout.wall == key)
        self.ids = [int(layout.indices[i]) for i in self.which]
        self.geometry = [layout.case.vias[i] for i in self.which]
        self.nodes = len(ties) - len(self.ids)*layers + np.arange(len(self.ids)*layers).reshape(-1, layers)
        via, rim, side, length, perimeter = layout.rims
        # Keep the actual laminate temperature next to the hole in the
        # report even at an antipad. Such a layer must not drive barrel rho.
        selected = layout.wall[via] == key
        wall = np.searchsorted(self.which, via[selected])
        measure = np.bincount(wall, length[selected], minlength=len(self.ids))
        self.ring = sp.csr_matrix((length[selected]/measure[wall], (wall, rim[selected])),
                                  shape=(len(self.ids), local.shape[1]))
        k, r = np.nonzero(local[:, rim] >= 0)
        v = np.searchsorted(self.which, via[r])
        rows = v*layers + k
        cells = local[k, rim[r]]
        total = np.bincount(rows, length[r], minlength=self.nodes.size)
        self.contact = np.minimum(1., total.reshape(self.nodes.shape)/perimeter[self.which, None])
        require(np.all((self.contact > 0).sum(axis=1) >= 2), '载流过孔需有两个以上实际铜层接触')
        self.W = sp.csr_matrix((length[r]/total[rows], (rows, cells)),
                               shape=(self.nodes.size, len(op.areas)))
        start = op.mean.indptr[cells]
        count = op.mean.indptr[cells+1]-start
        ends = op.mean.indices[np.r_[start+side[r], start+(side[r]+1)%count]]
        owners = self.nodes.ravel()[np.tile(rows, 2)]
        ties[ends] = owners
        _connected(np.array_equal(ties[ends], owners), '不同镀孔的导电孔壁相交')

        area = [Via(x*1.e-3, y*1.e-3, d*1.e-3).copper_area(board.via_plating)
                for x, y, d in self.geometry]
        self.area = np.asarray(area)[:, None]
        gap = np.asarray(board.gap_thicknesses())
        foil = np.asarray(board.copper_thickness)
        height = gap + .5*(foil[:-1]+foil[1:])
        self.r0 = rho*height / self.area
        self.isothermal = getattr(layout.heat, 'isothermal', False)
        if self.isothermal:
            # A prescribed DC temperature has no thermal wall model. Split
            # each gap's display watts between the adjacent contacted levels
            # by axial distance, including across skipped antipads.
            z = np.r_[0., np.cumsum(height)]
            self.P = np.zeros((len(self.ids), layers, layers))
            contact = self.contact > 0
            for mask in np.unique(contact, axis=0):
                interp = np.stack([np.interp(z, z[mask], col[mask]) for col in np.eye(layers)], axis=1)
                self.P[np.all(contact == mask, axis=1)] = interp
            return
        thermal_length = viawell.barrel_length(board, gap)
        kA = board.materials.k_copper*self.area
        self.g = kA / thermal_length
        d = np.diff(np.eye(layers), axis=0)
        conductance = d.T @ (d/thermal_length[:, None])
        H = np.zeros((len(self.ids), layers, layers))
        contact = self.contact > 0
        for mask in np.unique(contact, axis=0):
            if mask.all():
                continue
            h = np.zeros_like(conductance)
            select = np.ix_(~mask, ~mask)
            h[select] = np.linalg.inv(conductance[select])
            H[np.all(contact == mask, axis=1)] = h
        self.H = H/kA[:, :, None]
        P = np.eye(layers) - H @ conductance
        P *= contact[:, None, :]
        require(np.all(P >= -1.e-12) and np.allclose(P.sum(axis=2), 1., rtol=0, atol=1.e-12),
                '孔壁温度插值未守恒')
        self.P = np.maximum(P, 0.)
        self.P /= self.P.sum(axis=2, keepdims=True)

    def sample(self, temperature):
        contact = (self.W @ temperature).reshape(self.nodes.shape)
        return (self.P @ contact[:, :, None])[:, :, 0]

    def state(self, base, loss):
        load = np.zeros_like(base)
        load[:, :-1] += .5*loss
        load[:, 1:] += .5*loss
        if self.isothermal:
            return load, base, None
        wall = base + (self.H @ load[:, :, None])[:, :, 0]
        return load, wall, axial_profile(wall, loss, self.g)

    def deposit(self, load):
        watts = (self.P.transpose(0, 2, 1) @ load[:, :, None]).ravel()
        return self.W.T @ watts

    def report(self, temperature, wall, profile, current, loss, name):
        board = self.ring @ temperature.reshape(self.nodes.shape[1], -1).T
        for i, (idx, (x, y, _)) in enumerate(zip(self.ids, self.geometry)):
            amps = float(abs(current[i]).max())
            details = {}
            if profile is not None:
                mid, mean, peak, fraction = profile
                details = dict(board_layer_C=board[i].tolist(), barrel_layer_C=wall[i].tolist(),
                               barrel_mid_C=mid[i].tolist(), barrel_mean_C=mean[i].tolist(),
                               barrel_peak_C=peak[i].tolist(), barrel_peak_fraction=fraction[i].tolist())
            yield dict(via_index=idx, x_mm=float(x), y_mm=float(y), network_name=name,
                       segments_A=current[i].tolist(), peak_A=amps,
                       peak_A_mm2=amps/(float(self.area[i, 0])*1.e6),
                       copper_W=float(loss[i].sum()), segment_W=loss[i].tolist(),
                       layer_C=board[i].tolist(), rim_contact=self.contact[i].tolist(), **details)


class _DifferenceBasis:
    """Keep every voltage DOF on very thin P1/Q1 cells.

    Potentials on the two ends of a stiff edge agree to many digits. Using
    absolute potentials loses their small difference in both assembly and
    KCL. Within each stiff component store one potential and all remaining
    differences from it. This is an invertible change of variables applied
    *after* the physical contact and terminal constraints.
    """

    def __init__(self, op, groups, free, S):
        # A symmetric local sheet stiffness with zero row sums has energy
        # sum_{i<j} -Kij (vi-vj)^2. Retain signed terms on obtuse triangles.
        edges, cells, weights = [], [], []
        offset = 0
        for nodes, local in op.blocks:
            i, j = np.triu_indices(nodes.shape[1], 1)
            edges.append(nodes[:, np.c_[i, j]].reshape(-1, 2))
            cells.append(np.repeat(np.arange(offset, offset+len(nodes), dtype=np.int32), len(i)))
            weights.append(-local[:, i, j].ravel())
            offset += len(nodes)
        ends = np.vstack(edges)
        self.cell = np.concatenate(cells)
        self.weight = np.concatenate(weights)
        # Local coefficients are dimensionless, order one on regular cells.
        # Include adjacent high-aspect cells down to one decade below the
        # trigger. Only edges in this conductor's actual stencil participate.
        u, v = groups[ends[abs(self.weight) > 1.e3]].T
        active = free[u] & free[v]
        size = len(free)
        graph = sp.csr_matrix((np.ones(active.sum(), bool), (u[active], v[active])),
                              shape=(size, size))
        count, label = sp.csgraph.connected_components(graph, directed=False)
        roots = np.full(count, size)
        np.minimum.at(roots, label, np.arange(size))
        ref = roots[label]
        delta = np.flatnonzero(ref != np.arange(size))
        self.count = len(delta)
        extra = sp.csr_matrix((np.ones(len(delta)), (delta, ref[delta])), shape=graph.shape)
        self.P = (sp.eye(size, format='csr')+extra)[free][:, free]
        self.trace = sp.csr_matrix((np.tile([1., -1.], len(ends)), ends.ravel(),
                                    np.arange(0, ends.size+1, 2)), shape=(len(ends), S.shape[0]))
        # Difference first, then multiply by conductance. The shortcut
        # P.T @ A @ P would already contain the cancelled large diagonals.
        self.E = self.trace @ (S @ self.P)
        self.E.eliminate_zeros()
        self.row = np.repeat(np.arange(len(ends), dtype=np.int32), np.diff(self.E.indptr))

    def assemble(self, sheet):
        g = self.weight*sheet[self.cell]
        E = self.E
        weighted = sp.csr_matrix((E.data*g[self.row], E.indices, E.indptr), shape=E.shape)
        return E.T @ weighted, g

    def state(self, coordinates, g):
        drop = self.E @ coordinates
        current = g*drop
        # Evaluate currents back at original foil vertices for the usual
        # independent KCL and IV checks, including the grounded electrode.
        return np.bincount(self.cell, current*drop), self.trace.T @ current


class _ElectricReuse:
    """Cost and last unit-current coordinates for one transient conductor.

    The operator on the live direct factor is the reference conductance
    snapshot, including foil, vias, slots and any difference basis. It stays
    fixed across hits. Never keep a second copy of the factor or its CSR.
    """

    def __init__(self, stats, name):
        self.unit = None
        self.stats = stats.setdefault('network_reuse', {})[name] = dict(
            attempts=0, hits=0, exact_hits=0, attempt_s=0., direct_calls=0, direct_s=0.,
            physical_retries=0, retry_s=0., stopped=False)

    def check_cost(self):
        # Compare total cost C*n with avoided refactorizations p*n*F.
        # Sample a few calls first, including any failed barrel iterations.
        s = self.stats
        # Conservatively credit only hits that avoided a numerical factor.
        if (s['attempts'] >= 8 and s['direct_calls']
                and s['attempt_s']*s['direct_calls'] >= (s['hits']-s['exact_hits'])*s['direct_s']):
            s['stopped'] = True
            self.unit = None


class _Network:
    """One grounded sparse system per independent set of ports."""

    def __init__(self, layout, key, cfg, contacts, materials, backend):
        self.cfg, self.backend = cfg, backend
        self.rho, self.alpha, self.ref = materials
        self.mesh, self.layer, local, layers, cells = layout.mesh(key)
        self.op = op = operators(self.mesh)
        self.rows = layers*local.shape[1]+cells
        self.foil = np.asarray(layout.heat.board.copper_thickness)[layers]
        self.n = len(self.mesh.xy)
        ties = np.arange(self.n + local.shape[0]*int((layout.wall == key).sum()))
        self.vias = wall = _Barrels(layout, key, local, op, ties, self.rho)
        self.slots = []
        first = len(ties)
        for idx in np.flatnonzero(layout.slot_labels == key):
            slot = SlotWall(layout.slots[idx], layout.heat, local, op, first, ties, self.rho)
            self.slots.append(slot)
            first += slot.ids.size
        if self.slots:
            ties = np.r_[ties, np.arange(len(ties), first)]
        self.slot_states = []
        terminals = []
        for contact in contacts:
            if isinstance(contact, tuple):
                v, k = contact
                terminals.append(np.array([wall.nodes[np.searchsorted(wall.which, v), k]]))
            else:
                terminals.append(np.unique(op.mean[local.ravel()[contact]].indices))
        # First collapse physical rim contacts, then area electrodes. Reactions
        # on shared-potential returns are still tracked for each owner separately.
        _, self.physical = np.unique(ties, return_inverse=True)
        owners = [np.unique(self.physical[t]) for t in terminals]
        col = np.concatenate(owners)
        row = np.repeat(np.arange(len(owners)), list(map(len, owners)))
        n = int(self.physical.max())+1
        multiplicity = np.bincount(col, minlength=n)
        # Adjacent shared returns can meet on an edge, with equal reaction
        # shares at coincident nodes. Never allow overlapping copper areas,
        # two owners for the same via, or a tie between prescribed currents.
        if multiplicity.max() > 1:
            _connected(cfg['return_mode'] == 'shared' and np.all(multiplicity[owners[0]] == 1),
                       '端口接触区域重叠或相接，独立电极需要分离')
            faces = []
            for c, ids in zip(contacts, owners):
                if isinstance(c, tuple):
                    _connected(np.all(multiplicity[ids] == 1), '过孔端口接触区域重叠')
                else:
                    faces.append(c)
            cells = np.concatenate(faces)
            _connected(len(np.unique(cells)) == len(cells), '端口接触区域重叠')
            cfg = dict(cfg, ports=cfg['ports'][:2])
            terminals = [terminals[0], np.concatenate(terminals[1:])]
        groups, terms, self.injection, _ = terminal_groups(cfg, self.physical, terminals, n)
        self.terminals = terms if len(terms) == len(owners) else np.r_[terms[0], np.repeat(terms[1], len(owners)-1)]
        self.port_current = sp.csr_matrix((1./multiplicity[col], (row, col)), shape=(len(owners), n))
        self.groups = groups[self.physical]
        self.free = np.arange(len(self.injection)) != self.terminals[1]
        self.S = sp.csr_matrix((np.ones(self.n), (np.arange(self.n), self.groups[:self.n])),
                               shape=(self.n, len(self.free)))[:, self.free]
        a, b = wall.nodes[:, :-1].ravel(), wall.nodes[:, 1:].ravel()
        if self.slots:
            a = np.concatenate([a, *(slot.u for slot in self.slots)])
            b = np.concatenate([b, *(slot.v for slot in self.slots)])
        self.B = sp.csr_matrix((np.repeat([1., -1.], len(a)),
                                (np.tile(np.arange(len(a)), 2), self.groups[np.r_[a, b]])),
                               shape=(len(a), len(self.free)))[:, self.free]
        self.basis = None
        self.rhs = self.injection[self.free]
        if any(np.max(np.diagonal(K, axis1=1, axis2=2)) > 1.e4 for _, K in op.blocks):
            self.basis = _DifferenceBasis(op, self.groups, self.free, self.S)
            self.B = self.B @ self.basis.P
            self.rhs = self.basis.P.T @ self.rhs
        self.factor = None
        self.reuse = None
        self.fixed = None
        self.static_row = None
        self.wall_loss = np.zeros_like(wall.r0)
        self.voltage = self.source_V = self.density = self.power = None
        self.foil_loss = self.foil_rho = self.amps = None
        self.branches = int(sum(len(block)*math.comb(block.shape[1], 2)
                                for block in (self.mesh.tri, self.mesh.quad)) + len(a))

    def _voltage(self, sheet_matrix, resistance, amps, reuse=None):
        if not amps:
            return np.zeros_like(self.rhs)
        if self.fixed is not None:
            return self.fixed*amps
        A = sheet_matrix
        if resistance.size:
            A = A + self.B.T @ self.B.multiply(1./resistance.reshape(-1, 1))
        if self.backend is None:
            self.factor = fvm.lu_factor(A)
        else:
            A = A.tocsr()
            if reuse is not None:
                stats = reuse.stats
                if reuse.unit is not None:
                    start = perf_counter()
                    exact = self.factor.stats.get('exact_unit_hits', 0)
                    unit = self.factor.try_electric(A, self.rhs, reuse.unit)
                    stats['attempts'] += 1
                    reuse.unit = unit
                    stats['attempt_s'] += perf_counter()-start
                    if unit is not None:
                        stats['hits'] += 1
                        stats['exact_hits'] += self.factor.stats.get('exact_unit_hits', 0) - exact
                        return unit*amps
                start = perf_counter()
                factors = self.backend.stats['electric']['factors']
            self.factor = self.backend.factor(A, kind='electric', reuse=self.factor)
        unit = self.factor.solve(self.rhs)
        if reuse is not None and self.factor.route == 'direct':
            reuse.unit = unit
            # Exact matrix hits need only a backsolve. They are not samples
            # of the cost of a new checked numerical factorization.
            if self.factor.stats['factors'] > factors:
                stats['direct_s'] += perf_counter()-start
                stats['direct_calls'] += 1
        if not self.alpha:
            self.fixed = unit
        return unit*amps

    def _state(self):
        # All solution arrays are replaced, never edited in place.
        return {key: getattr(self, key) for key in (
            'wall_loss', 'voltage', 'source_V', 'density', 'power', 'fixed', 'static_row',
            'foil_loss', 'foil_rho', 'amps', 'slot_states')}

    def _discard_factor(self):
        if self.factor is not None:
            self.factor.close()
            self.factor = None
        self.reuse.unit = None

    @property
    def reuse_active(self):
        return self.reuse is not None and not self.reuse.stats['stopped']

    def solve(self, temperature, amps):
        reuse = self.reuse
        if not self.reuse_active or not amps:
            return self._solve(temperature, amps)
        start = perf_counter()
        saved = self._state()
        stats = reuse.stats
        hits, exact, elapsed = stats['hits'], stats['exact_hits'], stats['attempt_s']
        try:
            result = self._solve(temperature, amps, reuse)
        except (ValueError, FloatingPointError):
            # A checked linear solution may still fail wall feedback, KCL,
            # IV or the dual transfer checks. Replay the entire conductor
            # with fresh factors, starting from the original wall loads.
            self.__dict__.update(saved)
            self._discard_factor()
            if stats['hits'] == hits:
                raise
            stats['hits'] = hits
            stats['exact_hits'] = exact
            stats['physical_retries'] += 1
            retry = perf_counter()
            stats['attempt_s'] = elapsed + (retry-start)
        else:
            reuse.check_cost()
            return result
        # Drop the failed solve's traceback and array temporaries before
        # allocating another factor. The direct error, if any, is final.
        try:
            result = self._solve(temperature, amps)
        except (ValueError, FloatingPointError):
            self.__dict__.update(saved)
            self._discard_factor()
            raise
        finally:
            stats['retry_s'] += perf_counter()-retry
        reuse.check_cost()
        return result

    def _solve(self, temperature, amps, reuse=None):
        # During a fixed-resistivity pulse the foil solution within a current
        # segment is identical. Loaded barrels still need fresh temperatures.
        if self.static_row is not None and self.static_row['current_A'] == amps:
            return dict(self.static_row), []
        self.static_row = None
        temp = temperature[self.rows]
        rho = self.rho*(1. + self.alpha*(temp-self.ref))
        require(np.all(np.isfinite(rho) & (rho > 0.)), '温度或铜电阻率无效')
        if self.basis is None:
            foil_matrix = self.op.stiffness(self.foil/rho)
            sheet = self.S.T @ foil_matrix @ self.S
        else:
            sheet, conductance = self.basis.assemble(self.foil/rho)
        via = self.vias
        base = via.sample(temp)
        slot_temperature = [slot.sample @ temperature[slot.rows] for slot in self.slots]
        slot_resistance = [slot.r0*(1. + self.alpha*(t-self.ref))
                           for slot, t in zip(self.slots, slot_temperature)]
        previous = self.wall_loss if amps else np.zeros_like(self.wall_loss)
        _, _, profile = via.state(base, previous)
        solution = np.zeros_like(self.injection)
        for _ in range(20):
            mean = base[:, :-1] if via.isothermal else profile[1]
            resistance = via.r0*(1. + self.alpha*(mean-self.ref))
            branches = np.concatenate([resistance.ravel(), *slot_resistance]) if self.slots else resistance
            require(np.all(np.isfinite(branches) & (branches > 0)), '孔壁温度或电阻率无效')
            coordinates = self._voltage(sheet, branches, amps, reuse)
            solution[self.free] = coordinates if self.basis is None else self.basis.P @ coordinates
            v = solution[self.groups]
            dv = -np.diff(v[via.nodes], axis=1)
            axial = dv/resistance
            wall_loss = dv*axial
            load, wall, profile = via.state(base, wall_loss)
            if via.isothermal or not self.alpha or np.max(abs(profile[1]-mean), initial=0.) <= 1.e-7:
                break
        else:
            raise ValueError('过孔电热反馈未收敛，请检查过孔接触及电流')
        self.wall_loss = wall_loss
        self.voltage = v[:self.n]
        reaction = np.zeros_like(v)
        if self.basis is None:
            foil_loss = self.op.energy(self.voltage, self.foil/rho)
            reaction[:self.n] = foil_matrix @ self.voltage
        else:
            foil_loss, reaction[:self.n] = self.basis.state(coordinates, conductance)
        require(np.all(foil_loss >= -1.e-15), '电网格局部焦耳功率无效')
        foil_loss = np.maximum(foil_loss, 0.)
        # Keep the accepted element law and foil watts separate from the
        # subsequent redistribution of barrel power for section diagnostics.
        self.foil_loss, self.foil_rho, self.amps = foil_loss, rho, amps
        self.density = 1.e-3*np.sqrt(foil_loss/(rho*self.foil*self.op.areas))
        self.power = foil_loss + via.deposit(load)
        reaction[via.nodes[:, :-1]] += axial
        reaction[via.nodes[:, 1:]] -= axial
        projected = float(self.power.sum())
        dual = abs(float(temp @ self.power - (temp @ foil_loss + np.sum(base*load))))
        max_temp = np.max(abs(temp))
        slots, self.slot_states = [], []
        for slot, R, t in zip(self.slots, slot_resistance, slot_temperature):
            state, result, loss = slot.solve(v, R, reaction, self.cfg['name'])
            self.slot_states.append(state)
            slots.append(result)
            projected += float(state.power.sum())
            dual += abs(float(temperature[slot.rows] @ state.power - t @ loss))
            max_temp = max(max_temp, np.max(abs(t)))
        slot_watts = sum((r['copper_W'] for r in slots), 0.)
        watts = float(foil_loss.sum()+wall_loss.sum()+slot_watts)
        require(abs(watts-projected) <= max(1.e-12, watts*1.e-10)
                and dual <= max(1.e-10, watts*max_temp*1.e-10), '电热双向映射未守恒')
        error = float(np.max(abs(np.bincount(self.groups, reaction)-amps*self.injection)))
        require(error <= max(1.e-10, amps*1.e-7), '混合电网节点电流未守恒，请检查电极、铜面与网格')
        port_i = self.port_current @ np.bincount(self.physical, reaction)
        port_v = np.zeros_like(self.injection)
        port_v[self.groups] = v
        port_v = port_v[self.terminals]
        iv_error = abs(float(port_v @ port_i) - watts)
        require(iv_error <= max(1.e-12, watts*1.e-7), '端口功率与混合电网铜损不一致')
        ports = [dict(name=str(p.get('name', i)), current_A=float(a), potential_mV=float(1.e3*u),
                      drop_mV=float(1.e3*(port_v[0]-u)))
                 for i, (p, a, u) in enumerate(zip(self.cfg['ports'], port_i, port_v))]
        drop = max(abs(p['drop_mV']) for p in ports)
        vias = list(via.report(temperature, wall, profile, axial, wall_loss, self.cfg['name']))
        row = dict(name=self.cfg['name'], current_A=amps, rated_A=self.cfg['current_A'],
                   ports=ports, max_drop_mV=drop, drop_V=drop*.001, copper_W=watts,
                   projected_W=projected, kcl_error_A=error, power_error_W=iv_error,
                   projection_error_W=abs(watts-projected), transfer_error_W_C=dual,
                   nodes=len(self.free), electric_nodes=self.n, branches=self.branches,
                   electric_tri=len(self.mesh.tri), electric_quad=len(self.mesh.quad),
                   resistance_ohm=watts/amps**2 if amps else None,
                   via_W=float(wall_loss.sum()), foil_W=float(foil_loss.sum()), slot_W=slot_watts)
        if slots:
            row['plated_slots'] = slots
        if self.basis is not None:
            row['voltage_difference_dofs'] = self.basis.count
        if amps:
            row['effective_mOhm'] = 1.e3*row['resistance_ohm']
        if len(ports) == 2 or self.cfg['return_mode'] == 'shared':
            row['drop_mV'] = ports[1]['drop_mV']
        if self.cfg.get('current_profile'):
            row['current_profile'] = self.cfg['current_profile']
        self.source_V = float(port_v[0])
        if not self.alpha and not vias:
            self.static_row = dict(row)
        return row, vias


class MixedDC:
    """Fixed connectivity for load grading, Picard iterations and pulse steps."""

    def __init__(self, case, heat, cfg, pitch, backend, project):
        self.heat = heat
        self.bounds = case.bounds
        self.pixel = number(cfg.get('pixel_mm', min(.2, pitch)), .005, .2, '铜图像素')
        materials = (number(cfg.get('rho_ohm_m', 1.724e-8), 1.e-10, 1.e-5, '铜电阻率'),
                     number(cfg.get('alpha_per_K', .00393), 0, .02, '电阻温度系数'),
                     number(cfg.get('reference_C', 20), -100, 300, '电阻率参考温度'))
        configs = list(_configs(cfg))
        self.names = [c['name'] for c in configs]
        raw = [c.get('current_profile', []) for c in configs]
        self.duration = (float(project['heat']) if project and project['runMode'] == 'pulse' else None)
        if project is None:
            # Standalone DC probes have no heat duration, only switch instants.
            end = max((p['time_s'] for seq in raw for p in seq), default=0.)
            project = dict(runMode='pulse', heat=end+1.)
        self.switches, profiles = _schedule(project, cfg, self.names, raw)
        self.profiles = profiles or [([0.], [1.])]*len(configs)
        self.members = []
        slot_nodes = sum(len(s.cell) for s in getattr(heat, 'slot_edges', ()))*heat.board.layers
        estimate = 320*heat.fill.shape[1] + 48*(heat.fill.size+slot_nodes)
        require(memory.check_desktop_budget('mixed_dc_graph', estimate)[0],
                '混合电网连通图超出内存预算，请增大网格间距')
        layout = _Layout(case, heat)
        seen = {}
        count = 0
        for c in configs:
            try:
                key, contacts = layout.select(c)
                if key in seen:
                    raise ConnectivityError(f'与{seen[key]}属于同一连通网络，请合并端口以免重复计算')
                seen[key] = c['name']
                count += int((layout.labels == key).sum())
                count += heat.board.layers*sum(len(layout.slots[i].cell)
                                               for i in np.flatnonzero(layout.slot_labels == key))
                require(memory.check_desktop_budget('mixed_dc', 2600*count)[0],
                        '混合电网络超出内存预算，请增大网格间距')
                self.members.append(_Network(layout, key, c, contacts, materials, backend))
            except ConnectivityError as exc:
                raise ConnectivityError(f"{c['name']} · {exc}") from exc
            except ValueError as exc:
                raise ValueError(f"{c['name']} · {exc}") from exc
        self.vias = []

    def begin_transient(self):
        if self.duration is None or os.getenv('PCB_THERMAL_ELECTRIC_REUSE') == '0':
            return
        for net in self.members:
            if not net.alpha or net.vias.isothermal or net.backend is None:
                continue
            direct = (net.factor.route == 'direct' if net.factor is not None else
                      net.backend.requested in ('auto', 'direct', 'mkl'))
            if direct:
                net.reuse = _ElectricReuse(net.backend.stats['electric'], net.cfg['name'])

    def snapshot(self, *, probe=False):
        """Return a rollback hook for transient event and adaptive-time probes.

        Detach main factors before probes. An ordinary rejected step may
        already have refactorized in place, so discard its numerical cache.
        """
        saved = [m._state() for m in self.members]
        vias = self.vias
        detached = []
        if probe:
            for m in self.members:
                if m.reuse_active:
                    detached.append((m, m.reuse, m.factor))
                    m.factor = m.reuse = None

        def restore():
            self.vias = vias
            for m, values in zip(self.members, saved):
                m.__dict__.update(values)
                if m.reuse_active:
                    m._discard_factor()
            for m, reuse, factor in detached:
                if m.factor is not None:
                    m.factor.close()
                m.reuse, m.factor = reuse, factor
        return restore

    def solve(self, temperature_C, time_s=None):
        """Return integrated heat-cell watts and a JSON-ready electrical report.

        time_s=None uses each network's peak drive for grading. A transient
        caller supplies a time within the active, piecewise-constant interval.
        """
        field = np.asarray(temperature_C, dtype=float)
        if getattr(self.heat, 'isothermal', False):
            require(field.ndim == 0 and np.isfinite(field), '冷态直流需要指定统一铜温')
            temperature = np.broadcast_to(field, self.heat.fill.size)
        else:
            if field.ndim == 0:
                field = np.broadcast_to(field, self.heat.C.shape)
            require(field.shape == self.heat.C.shape and np.isfinite(field).all(),
                    '混合电网需要有效的逐层热节点温度')
            temperature = (self.heat.mean @ field.T).T.ravel()
        require(time_s is None or np.isfinite(time_s), '电流采样时间无效')
        power = np.zeros(self.heat.fill.size)
        networks, vias = [], []
        for net, (times, scales) in zip(self.members, self.profiles):
            if time_s is None:
                scale = max(scales)
            elif time_s < 0 or (self.duration is not None and time_s >= self.duration):
                scale = 0.
            else:
                scale = scales[bisect_right(times, time_s)-1]
            row, walls = net.solve(temperature, net.cfg['current_A']*scale)
            power[net.rows] = net.power
            networks.append(row)
            vias.extend(walls)
        for net in self.members:
            for slot, state in zip(net.slots, net.slot_states):
                # The same cell may border several segments. Even a layer
                # without a foil contact receives its share of liner heat.
                np.add.at(power, slot.rows, state.power)
        self.vias = sorted(vias, key=lambda v: -v['peak_A'])
        main = networks[0]
        report = dict(main) if len(networks) == 1 else dict(ports=main['ports'],
                           current_A=main['current_A'], resistance_ohm=None)
        report.update(networks=networks, vias=self.vias, via_top10=self.vias[:10],
                      topology_warnings=[], transfer='shared_integration_cells_and_rim_transpose')
        for key in ('nodes', 'electric_nodes', 'electric_tri', 'electric_quad', 'branches',
                    'foil_W', 'via_W', 'slot_W', 'copper_W', 'power_error_W', 'transfer_error_W_C'):
            report[key] = sum(r[key] for r in networks)
        slots = [s for r in networks for s in r.get('plated_slots', ())]
        if slots:
            report['plated_slots'] = sorted(slots, key=lambda s: s['slot_index'])
        for key in ('kcl_error_A', 'max_drop_mV', 'drop_V'):
            report[key] = max(r[key] for r in networks)
        report['projected_W'] = float(power.sum())
        report['projection_error_W'] = abs(report['projected_W']-report['copper_W'])
        require(report['projection_error_W'] <= max(1.e-12, 1.e-10*report['copper_W']),
                '多网混合电热投影未守恒')
        return power.reshape(self.heat.fill.shape), report

    def mesh_geometry(self):
        """The same zero-based foil numbering before and after the solve."""
        offsets = np.cumsum([0, *(m.n for m in self.members[:-1])])
        curved_edges = {}
        tri_offset = 0
        for member in self.members:
            if getattr(member.mesh, 'curves', None) is not None:
                from adaptive.hybrid_bores import curve_payload
                for name, rows in curve_payload(member.mesh).items():
                    curved_edges.setdefault(name, []).extend(
                        [tri_offset+cell, side, x, y] for cell, side, x, y in rows)
            tri_offset += len(member.mesh.tri)
        def elements(key):
            return np.vstack([getattr(m.mesh, key)+start for m, start in zip(self.members, offsets)]).tolist()
        return dict(xy=np.vstack([m.mesh.xy for m in self.members]).tolist(),
                    tri=elements('tri'), quad=elements('quad'),
                    layer=np.concatenate([m.layer for m in self.members]).tolist(),
                    **curved_edges)

    def view(self):
        """Node layer and network IDs are zero-based. Via currents run top to bottom."""
        require(all(n.voltage is not None for n in self.members), '请先求解混合电网')
        return dict(**self.mesh_geometry(),
                    network=np.repeat(np.arange(len(self.members)), [m.n for m in self.members]).tolist(),
                    voltage_V=np.concatenate([m.voltage for m in self.members]).tolist(),
                    vias=[dict(via_index=v['via_index'], x_mm=v['x_mm'], y_mm=v['y_mm'],
                               network=self.names.index(v['network_name']),
                               layers=np.flatnonzero(v['rim_contact']).tolist(), segments_A=v['segments_A'])
                          for v in self.vias])

    def add_fields(self, report, *, maps=True, diagnose=None):
        """Attach the legacy bottom-to-top sparse display raster, never used by DC."""
        width, height = self.bounds[2:]
        pitch = self.pixel
        nx, ny = [math.ceil(v/pitch-1.e-8) for v in (width, height)]
        shape = (self.heat.board.layers, ny, nx)
        size = math.prod(shape)
        estimate = size*(160 if diagnose else 88)
        require(0 < size <= 50_000_000 and memory.check_desktop_budget('mixed_dc_view', estimate)[0],
                '混合电场显示超出内存预算，请增大铜图像素')
        origin = np.array([0., height-ny*pitch])
        accum = np.zeros((4, size)) if maps else None
        for index, net in enumerate(self.members):
            require(net.voltage is not None, '请先求解混合电网')
            if diagnose:
                # Keep different nets and the through-wall current out of
                # each other's in-plane width and current-crowding checks.
                local = np.zeros((7, size))
                _raster(net, local, origin, pitch, nx, ny)
                diagnose(index, local.reshape(7, *shape), origin)
                if maps:
                    accum += local[:4]
                del local
            else:
                _raster(net, accum, origin, pitch, nx, ny)
            if not maps:
                continue
            for slot, state in zip(net.slots, net.slot_states):
                slot.raster(state, net.source_V, accum, origin, pitch, nx, ny)
        if not maps:
            return report
        mask = accum[0] > 0
        weight, density, drop, watts = accum[:, mask]
        report['network'] = dict(shape=list(shape), pitch_mm=pitch, origin_mm=origin.tolist(),
                                 via_indices=sorted(v['via_index'] for v in self.vias),
                                 pixel_count=int(mask.sum()),
                                 mask_bits_le=encoded(np.packbits(mask, bitorder='little'), 'u1'))
        slots = [int(s.edge.index) for net in self.members for s in net.slots]
        if slots:
            report['network']['slot_indices'] = sorted(slots)
        report['fields'] = dict(J_A_mm2=encoded(density/weight, '<f4'),
                                drop_mV=encoded(drop/weight, '<f4'), copper_W=encoded(watts, '<f4'))
        return report


def _samples(n, triangle):
    """Bound scratch space even if the display pitch is much finer than a leaf."""
    for start in range(0, n*n, 65536):
        i, j = np.divmod(np.arange(start, min(start+65536, n*n)), n)
        if triangle:
            # The two halves of the square give the centroids of the upright
            # and inverted subtriangles after folding along the hypotenuse.
            lower = i+j < n
            u, v = [np.where(lower, a+1/3, n-a-1/3)/n for a in (i, j)]
            yield np.column_stack((1.-u-v, u, v))
        else:
            u, v = (i+.5)/n, (j+.5)/n
            yield np.column_stack(((1-u)*(1-v), u*(1-v), u*v, (1-u)*v))


def _curved_sample(net, ids, basis):
    """Map bounded batches into physical copper and recover its sheet field."""
    from adaptive.hybrid_bores import curved_forward
    nodes = net.mesh.tri[ids]
    point, grad, det = curved_forward(net.mesh, np.repeat(ids, len(basis)),
                                      np.tile(basis, (len(ids), 1)))
    voltage = net.voltage[nodes]
    dv = voltage-voltage[:, :1]
    grad = grad.reshape(len(ids), len(basis), 3, 2)
    current = np.einsum('ev,epvd->epd', dv, grad) * (-.001/net.foil_rho[ids, None, None])
    measure = det.reshape(len(ids), len(basis))
    magnitude2 = np.einsum('epd,epd->ep', current, current)
    return point.reshape(len(ids), len(basis), 2), current, measure, magnitude2


def _raster_curved(net, accum, origin, pitch, nx, ny, ids, n, electrode):
    # Normalize area and |J|² separately to the accepted element area and
    # Joule integral. The barrel load on a contacting cell is area-distributed.
    points = n*n
    batch = max(1, 65536//points)
    for off in range(0, len(ids), batch):
        cells = ids[off:off+batch]
        nodes = net.mesh.tri[cells]
        if points > 65536:
            area_sum = np.zeros((len(cells), 1))
            loss_sum = np.zeros_like(area_sum)
            for basis in _samples(n, True):
                _, _, measure, magnitude2 = _curved_sample(net, cells, basis)
                area_sum += measure.sum(axis=1, keepdims=True)
                loss_sum += (measure*magnitude2).sum(axis=1, keepdims=True)
        for basis in _samples(n, True):
            xy, current, measure, magnitude2 = _curved_sample(net, cells, basis)
            loss = measure*magnitude2
            if points <= 65536:
                area_sum = measure.sum(axis=1, keepdims=True)
                loss_sum = loss.sum(axis=1, keepdims=True)
            fraction = measure/area_sum
            area = net.op.areas[cells, None]*fraction
            loss_fraction = np.divide(loss, loss_sum, out=fraction.copy(), where=loss_sum > 0)
            foil = net.foil_loss[cells, None]
            watts = foil*loss_fraction + (net.power[cells, None]-foil)*fraction
            ix, iy = np.floor((xy-origin)/pitch).astype(int).transpose(2, 0, 1)
            pixels = (net.layer[nodes[:, :1]]*ny + iy.clip(0, ny-1))*nx + ix.clip(0, nx-1)
            drop = (net.source_V-net.voltage[nodes] @ basis.T)*1000
            for channel, values in zip(accum, (area, area*np.sqrt(magnitude2), area*drop, watts)):
                np.add.at(channel, pixels, values)
            if electrode is not None:
                np.add.at(accum[4], pixels, area*current[:, :, 0])
                np.add.at(accum[5], pixels, area*current[:, :, 1])
                np.add.at(accum[6], pixels, electrode[nodes].any(axis=1)[:, None])


def _raster(net, accum, origin, pitch, nx, ny):
    """Deposit physical samples per element. Even subpixel cells retain their watts."""
    start = 0
    electrode = None
    if len(accum) > 4:
        from adaptive.current_sections import _flow
        electrode = np.isin(net.groups[:net.n], net.terminals)
    for part in (net.mesh.tri, net.mesh.quad):
        if not len(part):
            continue
        # Subdivide long cells as well as wide ones. A uniform rule in
        # reference coordinates is area preserving for P1 and rectangular Q1.
        extent = np.ptp(net.mesh.xy[part], axis=1)
        counts = np.maximum(1, np.ceil(extent.max(axis=1)/pitch-1.e-7).astype(int))
        curves = getattr(net.mesh, 'curves', None)
        curved = None
        if part.shape[1] == 3 and curves is not None:
            curved = np.zeros(len(part), bool)
            curved[curves.cell] = True
        for n in np.unique(counts):
            ij = np.flatnonzero(counts == n)
            if curved is not None:
                arcs = curved[ij]
                if arcs.any():
                    _raster_curved(net, accum, origin, pitch, nx, ny, ij[arcs], n, electrode)
                ij = ij[~arcs]
                if not len(ij):
                    continue
            for weights in _samples(n, part.shape[1] == 3):
                batch = 65536//len(weights)
                for off in range(0, len(ij), batch):
                    ids = ij[off:off+batch]
                    nodes = part[ids]
                    xy = weights @ net.mesh.xy[nodes]
                    ix, iy = np.floor((xy-origin)/pitch).astype(int).transpose(2, 0, 1)
                    pixels = (net.layer[nodes[:, :1]]*ny + iy.clip(0, ny-1))*nx + ix.clip(0, nx-1)
                    area = net.op.areas[start+ids, None]/(n*n)
                    drop = (net.source_V-net.voltage[nodes] @ weights.T)*1000
                    for channel, values in zip(accum, (area, area*net.density[start+ids, None],
                                                       area*drop, net.power[start+ids, None]/(n*n))):
                        np.add.at(channel, pixels, values)
                    if len(accum) > 4:
                        # Recover the P1/Q1 voltage gradient at each sample.
                        # Coordinates are mm, resistivity is ohm m, J is A/mm².
                        vertices = net.mesh.xy[nodes]
                        a, b = _flow(vertices, net.voltage[nodes], 1.e-3/net.foil_rho[start+ids])
                        j = a[:, None]+b[:, None, None]*(xy-vertices[:, :1])[:, :, ::-1]
                        np.add.at(accum[4], pixels, area*j[:, :, 0])
                        np.add.at(accum[5], pixels, area*j[:, :, 1])
                        np.add.at(accum[6], pixels, electrode[nodes].any(axis=1)[:, None])
        start += len(part)


def build(case, heat, cfg, pitch, *, backend=None, levels=None, project=None):
    """Extract a separate DC graph on the already graded integration mesh.

    Pass the polygons from contact_regions as build_heat interfaces. The
    accepted heat mesh already includes levels and any geometry protection.
    """
    return MixedDC(case, heat, cfg, pitch, backend, project)
