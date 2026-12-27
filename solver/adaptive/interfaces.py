"""Shared subfaces, through-plane links and exposed sides, in SI units."""
from dataclasses import dataclass
import numpy as np
from pcbthermal import laminate, viawell


@dataclass
class Interfaces:
    foil: np.ndarray       # (layer, face), includes series Cu-to-resin contacts
    substrate: np.ndarray
    vertical: np.ndarray   # (gap, leaf), dielectric only
    vias: tuple            # start, end, G after eliminating the barrel nodes
    slab: np.ndarray
    sheet: np.ndarray
    capacity: np.ndarray
    layer_pairs: np.ndarray
    sides: np.ndarray      # (leaf, normal axis, sign)
    foil_copper: np.ndarray = None  # direct continuous Cu-Cu conductance; strictly 0.0 across gaps/slots


def _exposed(mesh):
    i, j, axis = mesh.faces.T
    delta = mesh.origin[j, axis] - mesh.origin[i, axis]
    occupied = np.zeros((len(mesh.size), 2, 2), bool)
    occupied[i, axis, (delta > 0).astype(int)] = True
    occupied[j, axis, (delta < 0).astype(int)] = True
    cell, axis, side = np.nonzero(~occupied)
    return np.column_stack((cell, axis, 2*side - 1))


class _FootprintGrid:
    """Read only the lattice pixels requested by the existing via well model."""

    def __init__(self, mesh, sheet):
        self.shape = mesh.shape
        self.sheet = sheet
        self.sizes = np.unique(mesh.size)
        self.lookup = {(y, x, size): i for i, ((x, y), size) in
                       enumerate(zip(mesh.origin, mesh.size))}

    def leaf(self, row, col):
        for size in self.sizes:
            key = (row // size * size, col // size * size, size)
            if key in self.lookup:
                return self.lookup[key]
        return None

    def __getitem__(self, key):
        cell = self.leaf(*key[-2:])
        if len(key) == 2:
            return float(cell is not None)
        return self.sheet[key[0], cell]


def _via_links(problem, mesh, sheet):
    start, end, conductance = [], [], []
    board = problem.board
    if board.layers > 1 and problem.vias:
        grid = _FootprintGrid(mesh, sheet)
        blocks, _ = viawell.build(problem, board.gap_thicknesses(), grid, grid,
                                  *mesh.pitch, *mesh.shape[::-1], 0., point_map=False)
        n = len(mesh.size)
        for rows, cols, weights, matrix in blocks:
            # Distribute each reduced layer pair as parallel positive links.
            # This preserves the well conductance for equal footprint temperatures
            # and avoids dense within-layer terms in the graph Laplacian.
            cells = [grid.leaf(r, c) for r, c in zip(rows, cols)]
            for a, b in zip(*np.nonzero(np.triu(matrix, 1))):
                start.extend(a*n + cell for cell in cells)
                end.extend(b*n + cell for cell in cells)
                conductance.extend(weights * matrix[a, b])
    return (np.asarray(start, dtype=np.intp), np.asarray(end, dtype=np.intp),
            np.asarray(conductance, dtype=float))


def _copper_intervals(polygons, axis, tangent):
    """Union of metal intervals on a normal ray, including overlapping zones."""
    intervals = []
    for polygon in polygons:
        x, y = polygon[:, axis], polygon[:, 1-axis]
        u, v = np.roll(x, 1), np.roll(y, 1)
        hit = (y > tangent) != (v > tangent)
        if hit.any():
            crossing = x[hit] + (tangent-y[hit]) * (u[hit]-x[hit]) / (v[hit]-y[hit])
            intervals.extend(np.sort(crossing).reshape(-1, 2))
    merged = []
    for start, stop in sorted(intervals, key=lambda pair: pair[0]):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(stop, merged[-1][1])
        else:
            merged.append([start, stop])
    return merged


def cut_rays(problem, mesh):
    """Yield copper lengths in each half of four parallel rays across shared and 2:1 hanging faces.

    Includes every resin gap in series, even a gap narrower than a finest lattice cell,
    and reports a boolean continuity flag per ray so direct copper conductance is
    strictly 0.0 whenever any FR-4 gap separates the two leaf centres.
    """
    i, j, normal = mesh.faces.T
    centers = mesh.centers
    for layer, cells in mesh.cut_copper.items():
        polygons = [z.polygon for z in problem.zones if z.layer == layer and z.fill]
        if not polygons:
            continue
        touched = np.zeros(len(mesh.size), bool)
        touched[cells] = True
        for axis in (0, 1):
            faces = np.flatnonzero((normal == axis) & (touched[i] | touched[j]))
            if not faces.size:
                continue
            # j is always the finer (or equal) leaf, so (origin[j, tangent], size[j])
            # uniquely identifies the tangential span of each shared or hanging subface.
            tangent = 1 - axis
            t_origins = mesh.origin[j[faces], tangent].astype(np.int64)
            t_sizes = mesh.size[j[faces]].astype(np.int64)
            keys = (t_origins << 20) | t_sizes
            order = np.argsort(keys, kind='stable')
            sorted_keys = keys[order]
            groups = np.flatnonzero(np.diff(sorted_keys)) + 1
            for group in np.split(order, groups):
                if not group.size:
                    continue
                ids = faces[group]
                si, sj = i[ids], j[ids]
                t_orig = float(t_origins[group[0]])
                t_size = float(t_sizes[group[0]])
                width = t_size * float(mesh.pitch[tangent])
                ci, cj = centers[si, axis], centers[sj, axis]
                di = 0.5 * mesh.size[si] * float(mesh.pitch[axis])
                dj = 0.5 * mesh.size[sj] * float(mesh.pitch[axis])
                length = di + dj
                x_face = np.maximum(mesh.origin[si, axis], mesh.origin[sj, axis]) * float(mesh.pitch[axis])
                i_lo, i_hi = np.minimum(ci, x_face), np.maximum(ci, x_face)
                j_lo, j_hi = np.minimum(cj, x_face), np.maximum(cj, x_face)
                seg_lo, seg_hi = np.minimum(ci, cj), np.maximum(ci, cj)
                first = np.zeros((4, len(ids)), dtype=float)
                second = np.zeros_like(first)
                continuous = np.zeros((4, len(ids)), dtype=bool)
                for ray, offset in enumerate((0.125, 0.375, 0.625, 0.875)):
                    y = (t_orig + offset * t_size) * float(mesh.pitch[tangent])
                    for a, b in _copper_intervals(polygons, axis, y):
                        first[ray] += np.maximum(0.0, np.minimum(i_hi, b) - np.maximum(i_lo, a))
                        second[ray] += np.maximum(0.0, np.minimum(j_hi, b) - np.maximum(j_lo, a))
                        continuous[ray] |= (a <= seg_lo + 1e-15) & (b >= seg_hi - 1e-15)
                yield layer, ids, width, length, first, second, continuous


def apply_cut_rays(mesh, rays, foil, thickness, k, copper_k, foil_copper=None):
    """Put metal and resin in series per ray, then sum in parallel."""
    i, j, _ = mesh.faces.T
    for entry in rays:
        if len(entry) == 7:
            layer, ids, width, length, first, second, continuous = entry
        else:
            layer, ids, width, length, first, second = entry
            continuous = np.maximum(0.0, length - (first + second)) <= 0.0
        resin = np.maximum(0.0, length - (first + second))
        resistance = (first / copper_k[layer, i[ids]] + second / copper_k[layer, j[ids]]
                      + resin / k[layer])
        g_ray = thickness[layer] * width / (4.0 * resistance)
        foil[layer, ids] = g_ray.sum(axis=0)
        if foil_copper is not None:
            foil_copper[layer, ids] = np.where(continuous, g_ray, 0.0).sum(axis=0)


def interfaces(problem, mesh, metal_area=None):
    board = problem.board
    mat = board.materials
    slab = board.slab_thicknesses()
    thickness = np.asarray(board.copper_thickness)
    k, rho_cp = board.layer_laminate()
    gap = board.gap_thicknesses()
    kz = board.gap_properties()[0]
    lam = laminate.nodes(board)
    if lam is not None and metal_area is not None:
        lam = laminate.nodes(board, laminate.n_for_gap(slab[0]-thickness[0], *laminate.parameters()))
    if lam is not None:
        slab = np.r_[lam.copper_slab, lam.slabs]
        thickness = np.pad(thickness, (0, lam.count))
        k = np.r_[k, np.full(lam.count, lam.k_inplane)]
        rho_cp = np.r_[rho_cp, np.full(lam.count, lam.rho_cp)]
        gap = np.full(lam.count, lam.gap)
        kz = np.full(lam.count, lam.k_through)
    if np.any(slab < thickness) or np.any(gap <= 0):
        raise ValueError('Invalid stack-up thickness')
    cu = np.pad(mesh.copper, ((0, len(slab)-board.layers), (0, 0)))
    metal = cu * thickness[:, None]
    dielectric = slab[:, None] - metal
    capacity = mesh.area * (metal * mat.rho_copper * mat.cp_copper + dielectric * rho_cp[:, None])
    sheet = metal * mat.k_copper + dielectric * k[:, None]

    i, j, axis = mesh.faces.T
    half = mesh.pitch[axis] / 2
    di, dj = half * mesh.size[i], half * mesh.size[j]
    width = mesh.pitch[1-axis] * mesh.size[j]
    # Each leaf is uniform at the resolved mask scale. Resistances in each
    # channel add normally, the two channels conduct in parallel.
    foil_k = np.where(cu, mat.k_copper, k[:, None])
    foil = thickness[:, None] * width / (di/foil_k[:, i] + dj/foil_k[:, j])
    foil_copper = np.where(cu[:, i] & cu[:, j], foil, 0.0)
    if mesh.cut_copper:
        apply_cut_rays(mesh, cut_rays(problem, mesh), foil, thickness, k,
                       np.broadcast_to(mat.k_copper, cu.shape), foil_copper=foil_copper)
    substrate = (k * (slab-thickness))[:, None] * width / (di+dj)
    vertical = (kz/gap)[:, None] * mesh.area
    vias = _via_links(problem, mesh, sheet)
    pairs = [(a, a+1) for a in range(len(gap))]
    if metal_area is not None and lam is not None:
        capacity[0] += ((metal_area[0]-cu[0]*mesh.area)*thickness[0]
                        * (mat.rho_copper*mat.cp_copper-rho_cp[0]))
        vertical[0] = kz[0]*mesh.area/(gap[0]+(1-metal_area[0]/mesh.area)*thickness[0]/2)
    elif metal_area is not None:
        # Split each thick gap on the shared XY forest. Keep board layers first
        # so electrical, heater and Cauer indices stay independent of the stack.
        fill = metal_area / mesh.area
        capacity = (slab[:, None]*mesh.area*rho_cp[:, None]
                    + thickness[:, None]*metal_area*(mat.rho_copper*mat.cp_copper-rho_cp[:, None]))
        bare = (1-fill)*thickness[:, None]/2
        pairs, conductances, interiors = [], [], []
        _, kxy, specific = board.gap_properties()
        for a, d in enumerate(gap):
            count = laminate.n_for_gap(d, *laminate.parameters())
            if not board.h_side and np.all(fill[a:a+2] >= laminate.BARE):
                count = 1
            step = d/count
            move = (d-step)/2
            slab[a:a+2] -= move
            capacity[a:a+2] -= specific[a]*move*mesh.area
            substrate[a:a+2] -= kxy[a]*move*width/(di+dj)
            sheet[a:a+2] -= kxy[a]*move
            prev = a
            for sub in range(count):
                last = sub == count-1
                nxt = a+1 if last else board.layers+len(interiors)
                if not last:
                    interiors.append((step, kxy[a], specific[a]))
                distance = step + (bare[a] if sub == 0 else 0.) + (bare[a+1] if last else 0.)
                pairs.append((prev, nxt))
                conductances.append(kz[a]*mesh.area/distance)
                prev = nxt
        vertical = np.stack(conductances)
        if interiors:
            th, conductivity, density = np.asarray(interiors).T
            extra = (th*conductivity)[:, None]
            slab = np.r_[slab, th]
            capacity = np.vstack((capacity, (th*density)[:, None]*mesh.area))
            sheet = np.vstack((sheet, np.broadcast_to(extra, (len(th), len(mesh.size)))))
            substrate = np.vstack((substrate, extra*width/(di+dj)))
            foil = np.pad(foil, ((0, len(th)), (0, 0)))
            foil_copper = np.pad(foil_copper, ((0, len(th)), (0, 0)))
    if mesh.face_aperture is not None:
        foil = foil * mesh.face_aperture[None, :]
        foil_copper = foil_copper * mesh.face_aperture[None, :]
        substrate = substrate * mesh.face_aperture[None, :]
    return Interfaces(foil, substrate, vertical, vias, slab, sheet, capacity,
                      np.asarray(pairs, dtype=np.intp).reshape(-1, 2), _exposed(mesh),
                      foil_copper=foil_copper)
