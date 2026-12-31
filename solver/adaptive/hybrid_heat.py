"""Local layered heat conduction on one conforming P1/Q1 mesh.

Each foil and its two neighbouring half-gaps share a temperature. Capacity,
face films and through-thickness conductances are lumped onto the XY nodes.
Lengths in the public geometry are in mm, the stack model uses SI units.
"""
import numpy as np
import scipy.sparse as sp
import shapely

from pcbthermal import fvm, memory, viawell
from pcbthermal.model import Board, Dielectric, Via
from .hybrid_fem import operators, sampling
from .hybrid_mesh import build_mesh, triangulated


def _check_budget(size):
    # The standard fem_time estimate switches to iterative above its direct
    # limit. Keep the direct-solve allowance here, including all planes.
    needed = size * memory.FEM_DIRECT_BYTES * memory.FEM_TRANSIENT_FACTOR_DIRECT
    if not memory.check_desktop_budget('hybrid_heat', needed)[0]:
        raise ValueError('局部混合热求解超出内存预算，请增大网格间距或缩小窗口')


def _cut_values(domain, mesh, layers, ambient, cut_C):
    """NaN denotes a free node. True hole walls are never artificial cuts."""
    values = np.full((layers, len(mesh.xy)), np.nan)
    if cut_C is None:
        return values
    if isinstance(cut_C, str):
        if cut_C != 'ambient':
            raise ValueError('Unknown thermal cut condition')
        cut_C = ambient
    perimeter = shapely.multilinestrings([p.exterior for p in shapely.get_parts(domain)])
    shapely.prepare(perimeter)
    cut = shapely.dwithin(perimeter, shapely.points(mesh.xy), 1.e-8)
    xy = mesh.xy[cut]
    for layer in range(layers):
        values[layer, cut] = cut_C(layer, xy) if callable(cut_C) else cut_C
    if np.isinf(values).any() or (not callable(cut_C) and not np.isfinite(cut_C)):
        raise ValueError('Invalid cut temperature')
    return values


def _via_links(board, mesh, copper, vias, walls=None):
    """Parallel angular strips of a plated barrel, through contacting foils.

    Each strip skips antipads and conducts in series across the intervening
    gaps. The two endpoints use the same FE trace, so the heat leaving one
    plane equals the heat entering the other, even on a coarse hole rim.
    """
    vias = np.asarray(vias, dtype=float)
    if (vias.ndim != 2 or vias.shape[1] != 3 or not np.isfinite(vias).all()
            or np.any(vias[:, 2]*1.e-3 <= 2*board.via_plating)):
        raise ValueError('Expected via x, y, drill in mm, drill larger than twice the plating')
    if len(np.unique(vias[:, :2], axis=0)) != len(vias):
        raise ValueError('Repeated via centre')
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
    rim = (vias[:, None, :2] + radius[:, :, None] * circle).reshape(-1, 2)
    trace = sampling(mesh, rim)
    k = board.materials.k_copper
    area = [Via(*(v*1.e-3)).copper_area(board.via_plating) for v in vias]
    kA = k * np.repeat(area, n) / n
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
            links.append(sp.kron(row[None, :], sp.diags(np.sqrt(g)) @ trace[strip], format='csr'))
        last[hit] = layer
    missing = np.flatnonzero(~connected.reshape(-1, n).any(axis=1))
    if len(missing):
        raise ValueError(f'Via {missing[0]} has no resolved copper-to-copper rim contact')
    B = sp.vstack(links, format='csr')
    return B.T @ B


class HeatNetwork:
    """A reusable steady or backward Euler solve with prescribed cut temperatures."""

    def __init__(self, board, mesh, op, fill, K, C, g, cut_C):
        self.board, self.mesh, self.op = board, mesh, op
        self.fill, self.K, self.C, self.g = fill, K, C, g
        self.mean, self.integration_mesh = op.mean, mesh
        self.cut_C = cut_C
        self._free = np.isnan(cut_C).ravel()
        self._offset = np.where(self._free, 0., cut_C.ravel()-board.ambient)
        self._shift = K @ self._offset
        self._lu = None
        self._dt = None

    def reduce_slivers(self, threshold, gradient=None):
        """Constrain tiny interface triangles by linear interpolation.

        Use congruence on the *original* material stiffness, row-sum mass
        lumping, and the same adjoint pair for Joule heat and temperature.
        op.areas and fill still index the physical integration elements.
        """
        from .hybrid_quality import macro_mesh
        if self.integration_mesh is not self.mesh:
            return 0
        macro, prolong = macro_mesh(self.mesh, self.fill, threshold, gradient)
        if prolong is None:
            return 0
        original = self.mesh
        self.integration_mesh = original
        self.mesh = macro
        p = sp.kron(sp.eye(self.board.layers), prolong, format='csr')
        k = (p.T @ self.K @ p).tocsr()
        self.K = (k+k.T)*.5
        self.C = (prolong.T @ self.C.T).T.copy()
        self.g = (prolong.T @ self.g.T).T.copy()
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

    def sample(self, temperature_C, xy_mm):
        """Interpolate nodal temperatures to points, returning (layers, points)."""
        return (sampling(self.mesh, xy_mm) @ np.asarray(temperature_C).T).T

    def solve(self, power_W, previous_C=None, dt=None):
        """Solve for absolute nodal °C from integrated element watts, layers first.

        Supply dt in seconds for one implicit step. Its default initial
        temperature is ambient. The last factorization is reused at fixed dt.
        Thermal balance includes reactions on the cut, positive outwards.
        """
        power = np.asarray(power_W, dtype=float)
        if power.shape != self.fill.shape or not np.isfinite(power).all():
            raise ValueError('Expected finite element watts for each layer')
        if dt is None and previous_C is not None:
            raise ValueError('A previous temperature requires a time step')
        ambient = self.board.ambient
        load = (self.mean.T @ power.T).T.ravel()
        rhs = load - self._shift
        if dt is not None:
            if not np.isfinite(dt) or dt <= 0:
                raise ValueError('Time step must be finite and positive')
            old = np.asarray(ambient if previous_C is None else previous_C, dtype=float)
            if old.shape not in ((), self.C.shape) or not np.isfinite(old).all():
                raise ValueError('Expected finite previous nodal temperatures')
            old = old.ravel() - ambient
            mass = self.C.ravel() / dt
            rhs += mass * old

        free = self._free
        if np.any(power > 0) and not np.any(load[free] > 0):
            raise ValueError('发热区仅连接定温切边，请缩小热网格步长或扩大窗口')
        rise = self._offset.copy()
        if free.any():
            if self._lu is None or self._dt != dt:
                if dt is None and not self.g.any():
                    count, labels = sp.csgraph.connected_components(self.K, directed=False)
                    if np.unique(labels[~free]).size != count:
                        raise ValueError('Steady thermal component has no heat sink')
                self._lu = None  # Release the previous factor before allocating another.
                _check_budget(self.C.size)
                A = self.K[free][:, free]
                if dt is not None:
                    A = A + sp.diags(mass[free])
                self._lu = fvm.lu_factor(A)
                self._dt = dt
            rise[free] = self._lu.solve(rhs[free])

        storage = mass * (rise - old) if dt is not None else 0.
        residual = load - self.K @ rise - storage
        self.cut_W = float(residual[~free].sum())
        self.convection_W = float(np.sum(self.g.ravel() * rise))
        self.storage_W = float(np.sum(storage))
        self.balance_W = abs(float(power.sum()) - self.cut_W - self.convection_W - self.storage_W)
        self.residual_W = float(np.max(np.abs(residual[free]), initial=0.))
        scale = max(1.e-3, np.abs(power).sum(), np.abs(rhs).sum())
        if not (self.residual_W <= 1.e-7*scale and self.balance_W <= 1.e-7*scale):
            raise ValueError('Thermal solve failed its nodal or global energy balance')
        return ambient + rise.reshape(self.C.shape)


def build_heat(domain, pitch, copper, *, thickness_um, dielectric_mm, h, ambient_C,
               origin=None, cut_C='ambient', vias=(), plating_um=25., triangulate=False, thickness_mm=None,
               levels=None, walls=None):
    """Build a thermal patch from the board region and one copper geometry per layer.

    Supply L foil thicknesses and L-1 dielectric gaps. Use thickness_mm
    to include the laminate backing of a single-sided board. h (W/m²K) acts on each outer face. The exterior is
    fixed to ambient by default. Use cut_C=None for insulated edges, a
    constant Celsius value or cut_C(layer_index, xy_mm) for a mapped cut.
    A callback can leave individual nodes insulated by returning NaN.
    Optional vias are (x_mm, y_mm, drill_mm) rows. Subtract drilled holes
    from domain to exclude their area from the laminate and films. Via
    links conduct through the plating without added barrel heat capacity.
    Use triangulate=True to split the rectangles for a P1 comparison.
    """
    layers = len(copper)
    foil = np.asarray(thickness_um, dtype=float)*1.e-6
    gap = np.asarray(dielectric_mm, dtype=float)*1.e-3
    if (not layers or foil.shape != (layers,) or gap.shape != (layers-1,)
            or not np.isfinite(np.r_[foil, gap, h, ambient_C, plating_um]).all()
            or np.any(foil <= 0) or np.any(gap <= 0) or h < 0 or plating_um <= 0):
        raise ValueError('Invalid thermal stack or boundary conditions')
    mesh = build_mesh(domain, pitch, interfaces=copper, origin=origin, levels=levels)
    _check_budget(layers * len(mesh.xy))
    if triangulate:
        mesh = triangulated(mesh)
    op = operators(mesh)
    width, height = np.ptp(mesh.xy, axis=0)*1.e-3
    thickness = foil.sum()+gap.sum()
    if layers == 1 and thickness_mm is not None:
        thickness = float(thickness_mm)*1e-3
        if not np.isfinite(thickness) or thickness < foil[0]:
            raise ValueError('Single-sided board thinner than copper')
    board = Board(width=width, height=height, thickness=thickness,
                  layers=layers, copper_thickness=foil.tolist(),
                  dielectrics=[Dielectric(t) for t in gap] or None, via_plating=plating_um*1.e-6,
                  h_top=h, h_bottom=h, h_side=None, ambient=ambient_C)
    # Each interface is a mesh constraint, so the interior point classifies
    # the whole element. All planes, including bare resin, share the mesh.
    xy = op.mean @ mesh.xy
    fill = np.stack([shapely.contains_xy(metal, *xy.T) for metal in copper])
    for mask, shape in zip(fill, copper):
        region = shape.intersection(domain)
        if abs(op.areas[mask].sum() - region.area) > 2.e-8*region.length + 1.e-14:
            raise ValueError('Thermal mesh does not resolve copper area')
    metal = foil[:, None]*fill
    resin = board.slab_thicknesses()[:, None] - metal
    kxy, rho_cp = board.layer_laminate()
    mat = board.materials
    sheet = mat.k_copper*metal + kxy[:, None]*resin
    area = op.areas*1.e-6
    capacity = area*(mat.rho_copper*mat.cp_copper*metal + rho_cp[:, None]*resin)
    C = np.ascontiguousarray((op.mean.T @ capacity.T).T)
    g = np.zeros_like(C)
    for face in (0, -1):
        film = board.face_film_h(h, face, fill[face])
        if layers == 1 and face == -1:
            film = film / (1 + film*(thickness-foil[0])/mat.k_fr4_through)
        g[face] += op.mean.T @ (area*film)

    K = sp.block_diag([op.stiffness(s) for s in sheet], format='csr')
    diagonal = g.copy()
    if layers > 1:
        bare = (foil[:, None]-metal)/2
        kz = board.gap_properties()[0]
        conductance = area*kz[:, None]/(gap[:, None] + bare[:-1] + bare[1:])
        vertical = (op.mean.T @ conductance.T).T
        diagonal[:-1] += vertical
        diagonal[1:] += vertical
        n = len(mesh.xy)
        K += sp.diags([-vertical.ravel(), -vertical.ravel()], [-n, n])
    K += sp.diags(diagonal.ravel())
    if len(vias):
        K += _via_links(board, mesh, copper, vias, walls)
    fixed = _cut_values(domain, mesh, layers, ambient_C, cut_C)
    return HeatNetwork(board, mesh, op, fill, K, C, g, fixed)
