"""Local layered heat conduction on one conforming P1/Q1 mesh.

Each foil and its two neighbouring half-gaps share a temperature. Capacity,
face films and through-thickness conductances are lumped onto the XY nodes.
Lengths in the public geometry are in mm, the stack model uses SI units.
"""
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import shapely

from pcbthermal import fvm, memory, viawell
from pcbthermal.model import Board, Dielectric, Via
from .hybrid_fem import operators, sampling
from .hybrid_mesh import PLAN_NODE_BYTES, build_mesh, triangulated


def _check_budget(size):
    # The standard fem_time estimate switches to iterative above its direct
    # limit. Keep the direct-solve allowance here, including all planes.
    needed = size * memory.FEM_DIRECT_BYTES * memory.FEM_TRANSIENT_FACTOR_DIRECT
    if not memory.check_desktop_budget('hybrid_heat', needed)[0]:
        raise ValueError('局部混合热求解超出内存预算，请增大网格间距或缩小窗口')


def _shared_edges(mesh):
    """Pairs of integration cells sharing an entire side, never just a corner."""
    keys = []
    for cells in (mesh.tri, mesh.quad):
        other = np.roll(cells, 1, axis=1)
        lo = np.minimum(cells, other).astype(np.int64)
        keys.append((len(mesh.xy)*lo + np.maximum(cells, other)).ravel())
    key = np.concatenate(keys)
    order = key.argsort()
    shared = np.flatnonzero(np.diff(key[order]) == 0)
    owners = np.repeat(np.arange(len(mesh.tri)+len(mesh.quad), dtype=np.int32),
                       np.repeat([3, 4], [len(mesh.tri), len(mesh.quad)]))
    return owners[order[shared]], owners[order[shared+1]]


def _island_fill(parts, areas, centers, edges, layer, *, snapped=False):
    """Require one edge-connected set per physical in-plane copper island.

    Query the same interior points as the ordinary fill test. Identifying
    their CAD owners also catches a short compensated by a split elsewhere.
    This check precedes laminate, barrel and temperature constraint assembly.
    """
    # A sliver centroid may be less than half a CAD rounding unit from
    # the interface. Retry with the actual coordinates of the mesh cuts.
    # _snap rejects collapsed islands / holes; all checks below still use
    # the original island count and areas, including the common-edge test.
    regions = parts
    if snapped:
        from .hybrid_mesh import _snap
        regions = _snap(parts)
    island, cell = centers.query(regions, predicate='contains')
    owner = np.full(len(areas), -1, np.int32)
    owner[cell] = island
    mask = owner >= 0
    totals = np.bincount(island, areas[cell], minlength=len(parts))
    a, b = edges
    shared = mask[a] & mask[b]
    a, b = a[shared], b[shared]
    error = f'第 {layer+1} 层局部网格与原始铜岛连通性不一致'
    if (np.any(totals == 0) or np.any(owner[a] != owner[b]) or
            np.any(abs(totals-shapely.area(parts)) > 2.e-8*shapely.length(parts)+1.e-14)):
        raise ValueError(error)
    ids = np.cumsum(mask, dtype=np.int32)-1
    size = int(mask.sum())
    graph = sp.csr_matrix((np.ones(len(a), bool), (ids[a], ids[b])), shape=(size, size))
    if sp.csgraph.connected_components(graph, directed=False, return_labels=False) != len(parts):
        if not snapped:
            return _island_fill(parts, areas, centers, edges, layer, snapped=True)
        raise ValueError(error)
    return mask


def copper_fill(mesh, op, copper, domain, *, check_islands=True):
    """Classify shared P1/Q1 integration cells before any physical assembly."""
    # Each interface is a mesh constraint, so the interior point classifies
    # the whole element. All planes, including bare resin, share the mesh.
    xy = op.mean @ mesh.xy
    # CAD topology and island checks use the straight scaffolding. Material,
    # films and sources below always integrate the physical element areas.
    areas = op.areas
    if mesh.curves is not None:
        from .hybrid_bores import chord_areas
        areas = chord_areas(mesh, areas)
    fill = np.empty((len(copper), len(xy)), bool)
    centers = edges = None
    for k, shape in enumerate(copper):
        region = shape.intersection(domain)
        parts = ()
        if check_islands and shapely.get_num_geometries(region) > 1:
            parts = shapely.get_parts(region)
            parts = parts[shapely.area(parts) > 0]
        if len(parts) > 1:
            if centers is None:
                centers = shapely.STRtree(shapely.points(xy))
                edges = _shared_edges(mesh)
            fill[k] = _island_fill(parts, areas, centers, edges, k)
        else:
            fill[k] = shapely.contains_xy(shape, *xy.T)
        if abs(areas[fill[k]].sum() - region.area) > 2.e-8*region.length + 1.e-14:
            raise ValueError('Mixed mesh does not resolve copper area')
    return fill


def _full_board_edges(mesh, vias):
    """Lump actual exterior, notch, slot and NPTH edge lengths to their ends.

    The mixed mesh is conforming. Only edges with one incident face see air.
    Exclude plated barrels by their centers and radii, including compacted
    equal-area approximations. Input coordinates are mm, return lengths in m.
    """
    n = len(mesh.xy)
    codes = []
    for cells in (mesh.tri, mesh.quad):
        nxt = np.roll(cells, -1, axis=1)
        codes.append((np.minimum(cells, nxt).astype(np.int64)*n + np.maximum(cells, nxt)).ravel())
    unique, count = np.unique(np.concatenate(codes), return_counts=True)
    if np.any(count > 2):
        raise ValueError('整板网格包含非流形边')
    a, b = np.divmod(unique[count == 1], n)
    if len(vias):
        from scipy.spatial import cKDTree
        data = np.asarray(vias, float)
        centers, radii = data[:, :2], data[:, 2]*.5
        mid = (mesh.xy[a]+mesh.xy[b])*.5
        # Query every candidate rim. The nearest centre need not belong to
        # the nearest barrel when neighbouring drill diameters differ.
        pairs = cKDTree(mid).sparse_distance_matrix(cKDTree(centers), float(radii.max())+.006,
                                                     output_type='ndarray')
        i, j = pairs['i'], pairs['j']
        end = np.stack((mesh.xy[a[i]], mesh.xy[b[i]]))
        delta = np.linalg.norm(end-centers[j], axis=-1)-radii[j]
        plated = np.zeros(len(a), bool)
        plated[i[np.max(np.abs(delta), axis=0) <= .00501]] = True
        a, b = a[~plated], b[~plated]
    half = np.linalg.norm(mesh.xy[a]-mesh.xy[b], axis=1)*.0005
    length = np.bincount(a, half, n)+np.bincount(b, half, n)
    return np.zeros(n, bool), length


def _board_edges(domain, mesh, template):
    """Distinguish physical board edges from artificial cuts of an XY box.

    A corner on a cut retains the prescribed trace. Each physical segment
    contributes half its length to each endpoint, including these corners.
    """
    frame = (0., 0., template.width*1000, template.height*1000)
    if not isinstance(domain, shapely.Polygon) or not shapely.Polygon(domain.exterior).equals(domain.envelope):
        raise ValueError('自动混合网格需要避开不规则板边和切孔')
    cut = np.zeros(len(mesh.xy), bool)
    length = np.zeros(len(mesh.xy))
    for i, edge in enumerate(domain.bounds):
        axis = i % 2
        side = abs(mesh.xy[:, axis]-edge) <= 1.e-8
        if abs(edge-frame[i]) > 1.e-7:
            cut |= side
            continue
        ids = np.flatnonzero(side)
        ids = ids[np.argsort(mesh.xy[ids, 1-axis])]
        half = np.diff(mesh.xy[ids, 1-axis]) * .5e-3
        length[ids[:-1]] += half
        length[ids[1:]] += half
    return cut, length


def _cut_values(domain, mesh, layers, ambient, cut_C, cut=None):
    """NaN denotes a free node. True hole walls are never artificial cuts."""
    values = np.full((layers, len(mesh.xy)), np.nan)
    if cut_C is None:
        return values
    if isinstance(cut_C, str):
        if cut_C != 'ambient':
            raise ValueError('Unknown thermal cut condition')
        cut_C = ambient
    if cut is None:
        perimeter = shapely.multilinestrings([p.exterior for p in shapely.get_parts(domain)])
        shapely.prepare(perimeter)
        cut = shapely.dwithin(perimeter, shapely.points(mesh.xy), 1.e-8)
    if not cut.any():
        return values
    xy = mesh.xy[cut]
    for layer in range(layers):
        values[layer, cut] = cut_C(layer, xy) if callable(cut_C) else cut_C
    if np.isinf(values).any() or (not callable(cut_C) and not np.isfinite(cut_C)):
        raise ValueError('Invalid cut temperature')
    return values


def _via_trace_and_storage(board, mesh, vias, area, radius, circle, capacity):
    """Interpolate the FE rim and lump each complete wall once, including antipads."""
    curves = mesh.curves
    if curves is not None:
        from scipy.spatial import cKDTree
        # A finer rim can have many more edges than the angular contact
        # samples. Integrate the linear boundary basis on every circular arc.
        dist, owner = cKDTree(vias[:, :2]).query(curves.center)
        keep = dist <= 1.e-8
        if curves.foil is not None:
            keep &= ~curves.foil
        owner, length = owner[keep], curves.length[keep]
        if np.any(np.abs(curves.radius[keep]-.5*vias[owner, 2]) > 1.e-8):
            raise ValueError('曲边孔壁与钻孔直径不符')
        perimeter = np.bincount(owner, length, minlength=len(vias))
        half = .5 * area[owner] * length / perimeter[owner]
        cell, side = curves.cell[keep], curves.side[keep]
        a = mesh.tri[cell, side]
        b = mesh.tri[cell, (side+1) % 3]
        curved = perimeter > 0.
        area = np.where(curved, 0., area)
        radius[curved] = .5*vias[curved, 2:]
    rim = vias[:, None, :2] + radius[:, :, None] * circle
    trace = sampling(mesh, rim.reshape(-1, 2))
    # A legacy polygonal rim uses the same trace as its conductance. Each
    # trace row sums to one, irrespective of pitch and of copper coverage.
    n = viawell.RIM_SAMPLES
    section = trace.T @ np.repeat(area/n, n)
    if curves is not None:
        np.add.at(section, a, half)
        np.add.at(section, b, half)
        # Only the CAD contact test needs the outward tolerance. Conductance
        # and capacity stay on the actual circular boundary.
        rim[curved] += 1.e-9*circle
    # The entire drill has already been cut out. Restore just the annulus
    # through the physical stack, not the fitted axial resistance length.
    m = board.materials
    slab = board.slab_thicknesses()
    section *= m.rho_copper*m.cp_copper
    ids = np.flatnonzero(section)
    for row, height in zip(capacity, slab):
        row[ids] += section[ids]*height
    return rim.reshape(-1, 2), trace, float(section.sum()*slab.sum())


def _via_links(board, mesh, domain, copper, vias, capacity, walls=None, monitor=None, passive_vias=()):
    """Parallel angular strips of a plated barrel, through contacting foils.

    Each strip skips antipads and conducts in series across the intervening
    gaps. The two endpoints use the same FE trace, so the heat leaving one
    plane equals the heat entering the other, even on a coarse hole rim.
    """
    active = len(vias)
    vias = np.asarray([*vias, *passive_vias], dtype=float)
    if (vias.ndim != 2 or vias.shape[1] != 3 or not np.isfinite(vias).all()
            or np.any(vias[:, 2]*1.e-3 <= 2*board.via_plating)):
        raise ValueError('Expected via x, y, drill in mm, drill larger than twice the plating')
    if len(np.unique(vias[:, :2], axis=0)) != len(vias):
        raise ValueError('Repeated via centre')
    uncut = np.flatnonzero(shapely.intersects_xy(domain, *vias[:, :2].T))
    if len(uncut):
        raise ValueError(f'Via {uncut[0]} has no drill cut in the thermal domain')
    n = viawell.RIM_SAMPLES
    angle = (np.arange(n) + .5) * (2*np.pi/n)
    # Trace just outside the drill to classify coincident copper boundaries.
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    radius = np.broadcast_to(vias[:, 2:] * .5 + 1.e-9, (len(vias), n)).copy()
    if walls:
        # Sample on the actual chord, just outside the reduced equal-area
        # polygon. Physical diameter and angular conductance stay unchanged.
        from scipy.spatial import cKDTree
        centers = list(walls)
        matches = cKDTree(centers).query_ball_point(vias[:, :2], r=1.e-8)
        for i, indices in enumerate(matches):
            if len(indices) > 1:
                raise ValueError('过孔中心与多个简化孔重叠')
            if indices:
                r, sides = walls[centers[indices[0]]]
                half = np.pi/sides
                radius[i] = r*np.cos(half)/np.cos(angle % (2*half)-half) + 1.e-8
    k = board.materials.k_copper
    area = np.array([Via(*(v*1.e-3)).copper_area(board.via_plating) for v in vias])
    rim, trace, storage = _via_trace_and_storage(board, mesh, vias, area, radius, circle, capacity)
    if not active:
        return None, storage
    # Preserve the active-via order used by the DC model and flow audit.
    if len(passive_vias):
        rim, trace = rim[:active*n], trace[:active*n]
    kA = k * np.repeat(area[:active], n) / n
    depth = np.r_[0., np.cumsum(viawell.barrel_length(board, board.gap_thicknesses()))]
    last = np.full(len(rim), -1)
    connected = np.zeros(len(rim), dtype=bool)
    links = []
    for layer, metal in enumerate(copper):
        hit = shapely.intersects_xy(metal, *rim.T)
        for other in np.unique(last[hit & (last >= 0)]):
            strip = hit & (last == other)
            connected |= strip
            g = kA[strip] / (depth[layer] - depth[other])
            row = np.zeros(board.layers)
            row[other], row[layer] = 1., -1.
            link = sp.kron(row[None, :], sp.diags(np.sqrt(g)) @ trace[strip], format='csr')
            links.append(link)
            if monitor is not None:
                monitor.append((other, layer, np.flatnonzero(strip)//n, np.sqrt(g), link))
        last[hit] = layer
    missing = np.flatnonzero(~connected.reshape(-1, n).any(axis=1))
    if len(missing):
        raise ValueError(f'Via {missing[0]} has no resolved copper-to-copper rim contact')
    B = sp.vstack(links, format='csr')
    return B.T @ B, storage


def _slot_links(board, rims, capacity, vertical):
    """Assemble the liner on the original P1/Q1 traces, before any constraints.

    The opening is already absent from all sheets and face films. Its edge
    film is already in _full_board_edges. As for via barrels, the wall uses
    nominal copper conductivity even if the in-plane foil law varies.
    """
    mat = board.materials
    slab = board.slab_thicknesses()
    a = np.concatenate([rim.a for rim in rims])
    b = np.concatenate([rim.b for rim in rims])
    area = np.concatenate([rim.area_m2 for rim in rims])
    length = np.concatenate([rim.length_m for rim in rims])

    # Lump each strip's axial section equally to its two endpoints. This
    # conserves both storage and through-board conductance on unequal edges.
    ids, inverse = np.unique(np.r_[a, b], return_inverse=True)
    section = np.bincount(inverse, weights=np.tile(.5*area, 2))
    capacity[:, ids] += (mat.rho_copper * mat.cp_copper) * slab[:, None] * section
    # The single-sided mixed stack already lumps the entire thickness into
    # one plane. For multiple planes the liner also crosses bare resin layers.
    if vertical is not None:
        distance = viawell.barrel_length(board, board.gap_thicknesses())
        vertical[:, ids] += mat.k_copper * section / distance[:, None]

    # A segment of length L has effective wall thickness area/L. Its local
    # energy on layer k is (kCu * slab[k] * area/L²) * (Ta - Tb)².
    g = mat.k_copper * area / np.square(length)
    n = capacity.shape[1]
    ring = sp.coo_matrix((np.r_[g, g, -g, -g], (np.r_[a, b, a, b], np.r_[a, b, b, a])),
                         shape=(n, n))
    return sp.kron(sp.diags(slab), ring, format='csr')


def axial_heat(heat, temperature, count):
    """Largest absolute heat transfer across any one depth of each barrel.

    Sum strips at each cut before taking a maximum. A barrel that skips
    antipads must not be counted repeatedly. Used only for mesh selection.
    """
    flow = np.zeros((heat.board.layers-1, count))
    if not heat.barrel_strips:
        return np.zeros(count)
    t = np.asarray(temperature).ravel()
    if heat.prolong is not None:
        t = heat.prolong @ t
    for i, j, ids, root_g, link in heat.barrel_strips:
        watts = root_g * np.abs(link @ t)
        flow[i:j] += np.bincount(ids, weights=watts, minlength=count)
    return flow.max(axis=0, initial=0.)


class _Packages:
    """Append the same Cauer ladder and parallel terminal contacts as the board."""

    def __init__(self, heat, packages):
        from thermal_ports import extend

        n = heat.C.size
        weights = np.empty((n, len(packages)))
        watts = np.empty(len(packages))
        models = {}
        for j, (name, stages, power) in enumerate(packages):
            q = np.asarray(power, dtype=float)
            watts[j] = q.sum()
            if (name in models or q.shape != heat.fill.shape or np.any(q < 0)
                    or not np.isfinite(watts[j]) or watts[j] <= 0):
                raise ValueError('局部封装需要唯一位号和正功率热源')
            models[name] = stages
            # mean includes the prolongation of any constrained slivers.
            weights[:, j] = (heat.mean.T @ q.T).T.ravel()/watts[j]
        self.board_W = weights @ watts
        adapter = SimpleNamespace(K=heat.K, C=heat.C, g_amb=heat.g, mesh=heat.mesh,
                                  problem=SimpleNamespace(board=heat.board))
        data = dict(packages=models, sources=[(name,) for name in models])
        self.K, self.C, injection, _, outputs, _ = extend(adapter, data, weights, dict(notes=[]))
        self.junction_W = injection[n:] @ watts
        self.outputs = {name: i-n for name, i in zip(models, outputs)}
        self.accepted = np.zeros(len(self.C)-n)
        self.trial = None
        self.free = np.r_[heat._free, np.ones(len(self.accepted), bool)]
        self.update_cut(heat._offset)

    def update_cut(self, offset):
        self.trial = None
        self.offset = np.r_[offset, np.zeros_like(self.accepted)]
        self.shift = self.K @ self.offset


class HeatNetwork:
    """A reusable steady or backward Euler solve with prescribed cut temperatures."""

    def __init__(self, board, mesh, op, fill, K, C, g, cut_C):
        self.board, self.mesh, self.op = board, mesh, op
        self.fill, self.K, self.C, self.g = fill, K, C, g
        self.mean, self.integration_mesh = op.mean, mesh
        self.barrel_strips, self.slot_edges, self.prolong = [], (), None
        self.prolong_xy = None
        self.cut_C = cut_C
        self._free = np.isnan(cut_C).ravel()
        self._offset = np.where(self._free, 0., cut_C.ravel()-board.ambient)
        self._shift = K @ self._offset
        self.backend = self._factor_backend = None
        self._lu = None
        self._dt = None
        self._packages = None
        self.package_capacity_J_K = 0.

    def add_packages(self, packages):
        """Route constant heater watts through Cauer junctions on the final mesh.

        Each entry is (name, stages, element watts). The element watts include
        all contacts for that device and remain part of every solve's input.
        """
        if not packages:
            return
        if self._packages is not None:
            raise ValueError('局部封装已装配')
        self._packages = _Packages(self, packages)
        self.package_capacity_J_K = float(self._packages.C[self.C.size:].sum())
        self._lu = None

    def accept_packages(self):
        """Advance package history exactly once after a converged board step."""
        p = self._packages
        if p is None:
            return {}
        if p.trial is None:
            raise ValueError('局部封装尚无待接受的求解结果')
        p.accepted, p.trial = p.trial, None
        return {name: float(self.board.ambient+p.accepted[i]) for name, i in p.outputs.items()}

    def reduce_slivers(self, threshold, gradient=None, *, reducer=None):
        """Constrain tiny interface triangles by linear interpolation.

        Use congruence on the *original* material stiffness, row-sum mass
        lumping, and the same adjoint pair for Joule heat and temperature.
        op.areas and fill still index the physical integration elements.
        """
        from .hybrid_quality import macro_mesh
        if self._packages is not None:
            raise ValueError('请在最终网格上装配局部封装')
        if self.integration_mesh is not self.mesh:
            return 0
        macro, prolong = (reducer or macro_mesh)(self.mesh, self.fill, threshold, gradient)
        return self.apply_controls(macro, prolong)

    def apply_controls(self, macro, prolong):
        """Apply the geometry-only constraint map to the assembled equations."""
        if prolong is None:
            return 0
        original = self.mesh
        self.integration_mesh = original
        self.mesh = macro
        # A foil's k(T) is integrated on the original cells even on boards
        # without barrels. Keep the single-plane map for those updates.
        self.prolong_xy = prolong
        p = sp.kron(sp.eye(self.board.layers), prolong, format='csr')
        if self.barrel_strips or self.slot_edges:
            self.prolong = p
        k = (p.T @ self.K @ p).tocsr()
        self.K = (k+k.T)*.5
        self.C = (prolong.T @ self.C.T).T.copy()
        self.g = (prolong.T @ self.g.T).T.copy()
        self.face_g = (prolong.T @ self.face_g.T).T
        self.side_g = (prolong.T @ self.side_g.T).T
        self.pad_g = (prolong.T @ self.pad_g.T).T
        self.mean = self.op.mean @ prolong
        retained = np.diff(prolong.indptr) == 1
        if not np.all(np.isnan(self.cut_C[:, ~retained])) or retained.sum() != len(macro.xy):
            raise ValueError('分级网格约束改变了切边')
        self.cut_C = self.cut_C[:, retained]
        self._free = np.isnan(self.cut_C).ravel()
        self._offset = np.where(self._free, 0., self.cut_C.ravel()-self.board.ambient)
        self._shift = self.K @ self._offset
        self._lu = None
        return int(len(original.xy)-len(macro.xy))

    def update_cut(self, profile):
        """Move prescribed temperatures without changing the free matrix or LU."""
        for k, row in enumerate(self.cut_C):
            fixed = np.isfinite(row)
            if not fixed.any():
                continue
            row[fixed] = profile(k, self.mesh.xy[fixed])
            if not np.isfinite(row[fixed]).all():
                raise ValueError('切边温度无效')
        self._offset = np.where(self._free, 0., self.cut_C.ravel()-self.board.ambient)
        self._shift = self.K @ self._offset
        if self._packages is not None:
            self._packages.update_cut(self._offset)

    def sample(self, temperature_C, xy_mm):
        """Interpolate nodal temperatures to points, returning (layers, points)."""
        return (sampling(self.mesh, xy_mm) @ np.asarray(temperature_C).T).T

    def solve(self, power_W, previous_C=None, dt=None):
        """Solve for absolute nodal °C from integrated element watts, layers first.

        Supply dt in seconds for one implicit step. Its default initial
        temperature is ambient. The last factorization is reused at fixed dt.
        Thermal balance includes reactions on the cut, positive outwards.
        """
        p = self._packages
        if p is not None:
            p.trial = None
        power = np.asarray(power_W, dtype=float)
        if power.shape != self.fill.shape or not np.isfinite(power).all():
            raise ValueError('Expected finite element watts for each layer')
        if dt is None and previous_C is not None:
            raise ValueError('A previous temperature requires a time step')
        ambient = self.board.ambient
        load = (self.mean.T @ power.T).T.ravel()
        if np.any(power > 0) and not np.any(load[self._free] > 0):
            raise ValueError('发热区仅连接定温切边，请缩小热网格步长或扩大窗口')
        if p is None:
            K, C, free, offset, shift = self.K, self.C.ravel(), self._free, self._offset, self._shift
        else:
            K, C, free, offset, shift = p.K, p.C, p.free, p.offset, p.shift
            # Move the device load exactly once. Joule heat and unpackaged
            # heaters still act on the board in every Picard iteration.
            load = np.r_[load-p.board_W, p.junction_W]
        rhs = load - shift
        if dt is not None:
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError('Time step must be finite and positive')
            old = np.asarray(ambient if previous_C is None else previous_C, dtype=float)
            if old.shape not in ((), self.C.shape) or not np.isfinite(old).all():
                raise ValueError('Expected finite previous nodal temperatures')
            old = old.ravel() - ambient
            if p is not None:
                old = np.r_[np.broadcast_to(old, self.C.size), p.accepted]
            mass = C / dt
            rhs += mass * old

        rise = offset.copy()
        if free.any():
            if self._factor_backend is not self.backend:
                self._lu = None
                self._factor_backend = self.backend
            if self._lu is None or self._dt != dt:
                if dt is None and not self.g.any():
                    count, labels = sp.csgraph.connected_components(K, directed=False)
                    if np.unique(labels[~free]).size != count:
                        raise ValueError('Steady thermal component has no heat sink')
                if self.backend is None:
                    self._lu = None
                    _check_budget(C.size)
                A = K[free][:, free]
                if dt is not None:
                    A = A + sp.diags(mass[free])
                self._lu = (fvm.lu_factor(A) if self.backend is None else
                            self.backend.factor(A, kind='thermal', reuse=self._lu))
                self._dt = dt
            rise[free] = self._lu.solve(rhs[free])

        storage = mass * (rise - old) if dt is not None else 0.
        residual = load - K @ rise - storage
        self.cut_W = float(residual[~free].sum())
        self.convection_W = float(np.sum(self.g.ravel() * rise[:self.C.size]))
        self.storage_W = float(np.sum(storage))
        self.balance_W = abs(float(power.sum()) - self.cut_W - self.convection_W - self.storage_W)
        self.residual_W = float(np.max(np.abs(residual[free]), initial=0.))
        scale = max(1.e-3, np.abs(power).sum(), np.abs(rhs).sum())
        if not (self.residual_W <= 1.e-7*scale and self.balance_W <= 1.e-7*scale):
            raise ValueError('Thermal solve failed its nodal or global energy balance')
        if p is not None:
            p.trial = rise[self.C.size:].copy()
        return ambient + rise[:self.C.size].reshape(self.C.shape)


def build_heat(domain, pitch, copper, *, thickness_um, dielectric_mm, h, ambient_C,
               origin=None, cut_C='ambient', vias=(), plating_um=25., triangulate=False, thickness_mm=None,
               levels=None, walls=None, board_template=None, layer_k=None, contacts=(), interfaces=(), backend=None,
               full_board=False, detail=None, monitor_vias=False, slot_rims=(), h_bottom=None,
               plan_controls=None, passive_vias=(), curved_rims=None, foil_arcs=None,
               grade_junctions=False, material_patch=None):
    """Build a thermal patch from the board region and one copper geometry per layer.

    Supply L foil thicknesses and L-1 dielectric gaps. Use thickness_mm
    to include the laminate backing of a single-sided board. h (W/m²K) acts on each outer face. The exterior is
    fixed to ambient by default. Use cut_C=None for insulated edges, a
    constant Celsius value or cut_C(layer_index, xy_mm) for a mapped cut.
    A callback can leave individual nodes insulated by returning NaN.
    Optional vias are (x_mm, y_mm, drill_mm) rows. Subtract drilled holes
    from domain to exclude their area from the laminate and films. The
    barrel adds copper storage on every slab. passive_vias are complete
    plated holes with fewer than two contacting foils, for storage only.
    slot_rims pairs each PlatedSlot with its matching opening ring in mm.
    Each slot liner adds tangential and axial conduction plus copper storage.
    With board_template, physical board sides inherit the board's edge
    convection. layer_k optionally freezes each foil's in-plane k (W/m K).
    Use triangulate=True to split the rectangles for a P1 comparison.
    """
    layers = len(copper)
    foil = np.asarray(thickness_um, dtype=float)*1.e-6
    gap = np.asarray(dielectric_mm, dtype=float)*1.e-3
    if (not layers or foil.shape != (layers,) or gap.shape != (layers-1,)
            or not np.isfinite(np.r_[foil, gap, h, ambient_C, plating_um]).all()
            or np.any(foil <= 0) or np.any(gap <= 0) or h < 0 or plating_um <= 0):
        raise ValueError('Invalid thermal stack or boundary conditions')
    allowance = (memory.FEM_DIRECT_BYTES*memory.FEM_TRANSIENT_FACTOR_DIRECT
                 if backend is None else PLAN_NODE_BYTES)
    from time import perf_counter
    mesh_start = perf_counter()
    mesh = build_mesh(domain, pitch, interfaces=(*copper, *interfaces), origin=origin,
                      levels=levels, detail=detail, fan_node_bytes=layers*allowance,
                      curved_rims=curved_rims, grade_junctions=grade_junctions,
                      material_patch=material_patch)
    if curved_rims:
        from .hybrid_bores import attach_bores
        mesh = attach_bores(mesh, curved_rims)
    if foil_arcs is not None:
        from .foil_arcs import attach
        mesh = attach(mesh, foil_arcs)
    if backend is None:
        _check_budget(layers * len(mesh.xy))
    else:
        backend.check_assembly(layers * len(mesh.xy), layered=full_board and plan_controls is None)
    if triangulate:
        mesh = triangulated(mesh)
    timing = getattr(backend, 'job_timings', None)
    if timing is not None:
        timing['mesh_s'] += perf_counter()-mesh_start
    op = operators(mesh)
    width, height = np.ptp(mesh.xy, axis=0)*1.e-3
    thickness = foil.sum()+gap.sum()
    if layers == 1 and thickness_mm is not None:
        thickness = float(thickness_mm)*1e-3
        if not np.isfinite(thickness) or thickness < foil[0]:
            raise ValueError('Single-sided board thinner than copper')
    if h_bottom is not None and (not np.isfinite(h_bottom) or h_bottom < 0):
        raise ValueError('Invalid bottom surface coefficient')
    board = Board(width=width, height=height, thickness=thickness,
                  layers=layers, copper_thickness=foil.tolist(),
                  dielectrics=[Dielectric(t) for t in gap] or None, via_plating=plating_um*1.e-6,
                  h_top=h, h_bottom=h if h_bottom is None else h_bottom, h_side=None, ambient=ambient_C)
    if board_template is not None:
        # Inherit the solved stack, material and surface coefficients. Never
        # modify the global board or re-import its outlines for a local slab.
        if board_template.layers != layers:
            raise ValueError('局部叠层与全板层数不一致')
        board.dielectrics = board_template.dielectrics
        board.materials = board_template.materials
        board.h_top, board.h_bottom = board_template.h_top, board_template.h_bottom
        board.h_side = board_template.h_side
    fill = copper_fill(mesh, op, copper, domain, check_islands=board_template is not None)
    # Material integration uses all vertices. The solver allocates vectors on
    # the independent controls only. Count them before building any stiffness.
    if plan_controls is not None:
        controls, prolong = plan_controls(mesh, fill)
        if backend is not None:
            backend.check_layer_nodes(layers * len(controls.xy))
    thermal_fill, joint, audit = fill, None, {}
    if material_patch is not None:
        from .shared_material import integrate, through
        thermal_fill, joint, audit = integrate(mesh, op, fill, material_patch)
    metal = foil[:, None]*thermal_fill
    resin = board.slab_thicknesses()[:, None] - metal
    kxy, rho_cp = board.layer_laminate()
    mat = board.materials
    kcu = mat.k_copper
    if layer_k is not None:
        kcu = np.asarray(layer_k, dtype=float)
        if kcu.shape != (layers,) or not np.isfinite(kcu).all() or np.any(kcu <= 0):
            raise ValueError('逐层铜导热率应为有限正数，且与铜层数一致')
        kcu = kcu[:, None]
    sheet = kcu*metal + kxy[:, None]*resin
    area = op.areas*1.e-6
    capacity = area*(mat.rho_copper*mat.cp_copper*metal + rho_cp[:, None]*resin)
    C = np.ascontiguousarray((op.mean.T @ capacity.T).T)
    g = np.zeros_like(C)
    face_g = np.empty((2, C.shape[1]))
    pad_g = np.zeros_like(face_g)
    side_g = np.broadcast_to(0., C.shape)
    # Retain only numeric areas for variable films. No geometric intersection
    # is needed during the nonlinear iteration, even under a partial TIM.
    open_area = np.tile(area, (2, 1)) if contacts else None
    if contacts:
        from .hybrid_mesh import element_geometry
        elements = element_geometry(mesh)
        tree = shapely.STRtree(elements)
    for face in (0, -1):
        film = board.face_film_h(board.h_top if face == 0 else board.h_bottom, face, thermal_fill[face])
        if layers == 1 and face == -1:
            film = film / (1 + film*(thickness-foil[0])/mat.k_fr4_through)
        pad = np.zeros_like(area) if contacts else None
        for layer, footprint, coefficient, deduct in contacts:
            if (0 if layer == 0 else -1) != face:
                continue
            # Integrate only the portion on the board inside this window,
            # excluding actual holes. The opposite surface stays exposed.
            ids = tree.query(footprint)
            contact = shapely.area(shapely.intersection(elements[ids], footprint))*1.e-6
            pad[ids] += coefficient*contact
            if deduct:
                open_area[face, ids] -= contact
        if contacts:
            np.maximum(open_area[face], 0., out=open_area[face])
        surface = (open_area[face] if contacts else area)*film
        face_g[face] = op.mean.T @ surface
        if pad is not None:
            pad_g[face] = op.mean.T @ pad
        g[face] += face_g[face] + pad_g[face]

    if contacts:
        del tree, elements
    cut = None
    if board_template is not None:
        if full_board:
            cut, length = _full_board_edges(mesh, [*vias, *passive_vias])
        else:
            cut, length = _board_edges(domain, mesh, board_template)
        if board.h_side:
            side_g = board.h_side * board.slab_thicknesses()[:, None] * length
            g += side_g

    K = sp.block_diag([op.stiffness(s) for s in sheet], format='csr')
    diagonal = g.copy()
    vertical = None
    if layers > 1:
        bare = (foil[:, None]-metal)/2
        kz = board.gap_properties()[0]
        conductance = area*kz[:, None]/(gap[:, None] + bare[:-1] + bare[1:])
        if joint is not None:
            through(conductance, area, thermal_fill, joint, kz, gap, foil)
        vertical = (op.mean.T @ conductance.T).T
    rims = ()
    if slot_rims:
        from .mixed_slots import slot_edges
        rims = slot_edges(mesh, slot_rims, board.via_plating)
        board.plated_slots = tuple(rim.slot for rim in rims)
        K += _slot_links(board, rims, C, vertical)
    if vertical is not None:
        diagonal[:-1] += vertical
        diagonal[1:] += vertical
        n = len(mesh.xy)
        K += sp.diags([-vertical.ravel(), -vertical.ravel()], [-n, n])
    K += sp.diags(diagonal.ravel())
    monitor = [] if monitor_vias else None
    via_capacity = 0.
    if len(vias) or len(passive_vias):
        links, via_capacity = _via_links(board, mesh, domain, copper, vias, C, walls, monitor, passive_vias)
        if links is not None:
            K += links
    fixed = _cut_values(domain, mesh, layers, ambient_C, cut_C, cut)
    heat = HeatNetwork(board, mesh, op, fill, K, C, g, fixed)
    heat.thermal_fill, heat.material_audit = thermal_fill, audit
    heat.face_g, heat.pad_g, heat.side_g = face_g, pad_g, side_g
    heat.open_area = open_area
    heat.barrel_strips = monitor or []
    heat.via_capacity_J_K = via_capacity
    heat.slot_edges = rims
    heat.backend = backend
    if plan_controls is not None:
        heat.apply_controls(controls, prolong)
    return heat
