"""Build the local thermal forest on the already snapped fine-window lattice."""
from itertools import chain

import numpy as np
import shapely
from scipy.ndimage import binary_dilation

from pcbthermal import copper, geometry, memory
from pcbthermal.raster_topology import RasterTopology
from . import quadtree
from .boundaries import contacts
from .projection import layer_islands
from .window_laminate import plan
from .window_islands import patches


def _raster_edges(seed, rt, pitch):
    """Project even sub-cell cuts onto the window, including partial bottom pixels."""
    ny, nx = seed.shape
    # A boolean sparse product is any positive overlap. Both operators use
    # bottom-up rows, with the same top anchoring as the original artwork.
    rx = copper._average_matrix(rt.nx, 0., rt.pitch, nx, pitch[0]).astype(bool)
    ry = copper._average_matrix(rt.ny, rt.y_origin, rt.pitch, ny, pitch[1]).astype(bool)
    for k in rt.source_layers:
        raw, foil = rt.raw[k], rt.foil[k]
        edge = (raw > 0) & (raw < 255)
        edge |= rt.cut_pixels[k] | rt.unresolved_mask[k]
        dx = (foil[:, 1:] != foil[:, :-1]) | rt.blocked_x[k]
        edge[:, 1:] |= dx
        edge[:, :-1] |= dx
        dy = (foil[1:] != foil[:-1]) | rt.blocked_y[k]
        edge[1:] |= dy
        edge[:-1] |= dy
        if ny * rt.nx <= nx * rt.ny:
            seed |= (rx @ (ry @ edge).T).T
        else:
            seed |= ry @ (rx @ edge.T).T


def _boxes(d, board, pitch):
    # Keep the steep spreading gradient just outside the source footprint
    # off the first hanging faces, in addition to the ordinary feature halo.
    for _, _, x, y, w, h, *_ in d.get('sources', ()):
        yield (np.array([x-w/2, y-h/2])*1e-3 - 2*pitch,
               np.array([x+w/2, y+h/2])*1e-3 + 2*pitch)
    for _, _, x, y, w, h, *_ in chain(contacts(d, board), d.get('probes', ())):
        yield (np.array([x-w/2, y-h/2])*1e-3, np.array([x+w/2, y+h/2])*1e-3)


def _drawn_conflict(problem, mesh):
    """A cut cell can hide a gap between two distinct drawn islands."""
    for layer, (islands, tree) in layer_islands(problem, mesh).items():
        if len(islands) < 2:
            continue
        ids = mesh.cut_copper.get(layer, ())
        batch = max(1, min(4096, 65536 // len(islands)))
        for start in range(0, len(ids), batch):
            cells = ids[start:start+batch]
            lo = mesh.origin[cells] * mesh.pitch
            hi = lo + mesh.size[cells, None] * mesh.pitch
            boxes = shapely.box(*lo.T, *hi.T)
            i, j = tree.query(boxes, predicate='intersects')
            # Ignore mere tangencies on an exactly aligned grid line.
            inside = shapely.relate_pattern(boxes[i], islands[j], 'T********')
            if np.any(np.bincount(i[inside]) > 1):
                return True
    return False


def build_window(problem, d, info):
    """Return (mesh or None, XY statistics). No regular thermal network is required."""
    nx, ny = int(info['nx_f']), int(info['ny_f'])
    pixels = nx * ny
    meta = dict(mode='uniform', reference=pixels, leaves=pixels, protected=0, reason='')

    def decline(reason):
        meta['reason'] = reason
        return None, meta

    if (d.get('submodel') or {}).get('smart_mesh') is not True:
        return None, meta
    if min(nx, ny) < 9:
        return decline('细窗过窄，保留全部切面')
    board = problem.board
    pitch = np.array([info['dx_f'], info['dy_f']], dtype=float)
    extent = np.array([board.width, board.height])
    if not np.allclose(pitch * [nx, ny] * 1e-3, extent, rtol=1e-12, atol=1e-15):
        return decline('局部网格与切面坐标不一致')

    # Check packed raster dimensions before unpacking any coverage. Topology
    # stores every board layer, even if the artwork omits an internal layer.
    source = copper.resolve(None, problem)
    raw_pixels = 0
    if source is not None:
        rows, cols = map(int, source.entries[source.layers[0]]['mask']['shape'])
        raw_pixels = rows * cols * board.layers
    # Include temporary labels, cut masks, leaf dictionaries and the
    # independent topology certification. The network has its own budget.
    overhead = memory.process_rss_bytes() + (32 << 20) + 64 * raw_pixels + pixels * (64 + 16 * board.layers)
    per_leaf = 2600 + 2 * board.layers
    ok, budget = memory.check_desktop_budget('window_mesh', overhead + per_leaf)
    if not ok:
        return decline('细窗四叉树临时内存预算不足')
    max_leaves = min(pixels, int((budget['budget_bytes'] - overhead) / per_leaf))
    try:
        seed = np.zeros((ny, nx), dtype=bool)
        # Halo dilation adds two interior rings to the Dirichlet row. Keep
        # the same resolution on physical sides, even on a plain rectangle.
        seed[[0, -1], :] = True
        seed[:, [0, -1]] = True
        rt = RasterTopology(problem) if source is not None else None
        if rt is not None:
            # The high gradient in bare substrate next to a hot trace can
            # extend well beyond the mixed pixels. Add one board thickness
            # (capped at eight cells) around artwork edges only.
            band = np.zeros_like(seed)
            _raster_edges(band, rt, pitch)
            radius = min(8, max(1, int(np.ceil(1000*board.total_thickness()/pitch.min()))))
            seed |= binary_dilation(band, np.ones((3, 3), bool), iterations=radius)
        # Refine both sides of every change of vertical stencil. It has no
        # additional copper/material jump; the ordinary feature halo is separate.
        transition = np.zeros_like(seed)
        plans, cover, edge = plan(problem, transition)
        mesh = quadtree.build(
            problem, float(pitch.max()) * 4, max_level=2, halo=2, max_extra_level=0,
            max_leaves=max_leaves, contact_boxes=tuple(_boxes(d, board, pitch * 1e-3)), fine_seed=seed, fine_required=transition,
            raster_topology=rt, allow_coarse_raster=True)
        if board.rings():
            # Translated outlines extend past the local box. Only the
            # physical perimeter inside the box contributes side film.
            x, y = mesh.origin.T
            if (not np.allclose(cover[y, x], mesh.cover, rtol=1e-9, atol=1e-11)
                    or np.count_nonzero(cover) != (mesh.size**2).sum()
                    or not np.allclose(edge[y, x], mesh.edge_length, rtol=1e-9, atol=1e-12)
                    or not np.isclose(edge.sum(), mesh.edge_length.sum(), rtol=1e-9, atol=1e-12)):
                return decline('细窗轮廓或实际侧壁与规则参考网格不一致')
        # A rectangular full plane has no internal polygon cuts. Its outer
        # perimeter otherwise triggers a ray intersection per boundary pixel.
        if not board.rings() and source is None:
            for z in problem.zones:
                if (z.fill == 1 and geometry.axis_aligned_rectangle(z.polygon)
                        and np.all(z.polygon.min(axis=0) <= 0)
                        and np.all(z.polygon.max(axis=0) >= extent)
                        and mesh.copper[z.layer].all()):
                    mesh.cut_copper.pop(z.layer, None)
        mesh.window_plans = plans
        mesh.island_groups = patches(mesh) if rt is not None else {}
        reference = int(np.sum(mesh.size.astype(np.int64)**2))
        meta.update(reference=reference, leaves=reference,
                    protected=int(np.count_nonzero(mesh.size == 1)))
        if not mesh.island_groups and 100 * len(mesh.size) > 85 * reference:
            return decline('切面、铜边及热源保护后自由度节省不足 15%')
        if mesh.cut_copper and _drawn_conflict(problem, mesh):
            return decline('细窗单元内仍有多个绘制铜岛')
        quadtree.validate_mesh_topology(mesh, full_rectangle=not board.rings())
    except MemoryError:
        return decline('细窗四叉树临时内存不足')
    except (ValueError, shapely.errors.GEOSException) as exc:
        return decline(f'细窗四叉树校验未通过（{exc}）')
    meta.update(mode='native', leaves=len(mesh.size))
    return mesh, meta
