"""Resolve connected copper in physical board coordinates, independently of thermal cells."""
import base64
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import shapely
from shapely import Point, STRtree, box as shapely_box
from shapely.ops import unary_union

from pcbthermal import copper, memory
from pcbthermal.geometry import (
    axis_segments_blocked_by_rings,
    board_region,
    points_in_rings,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, low, high, name):
    val = float(value)
    require(math.isfinite(val) and low <= val <= high, f'{name} 应在 {low} 至 {high} 之间')
    return val


def integer(value, low, high, name):
    val = number(value, low, high, name)
    require(val.is_integer(), name + ' 应为整数')
    return int(val)


def encoded(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode('ascii')


def rectangle(row, layers, width, height):
    k = integer(row['layer'], 1, layers, '铜层') - 1
    x = number(row['x_mm'], 0, width, 'X')
    y = number(row['y_mm'], 0, height, 'Y')
    w = number(row.get('w_mm', 0), 0, width, '宽')
    h = number(row.get('h_mm', 0), 0, height, '高')
    require((w == 0) == (h == 0), '区域宽度与高度需同时指定')
    require(min(x-w/2, y-h/2, width-x-w/2, height-y-h/2) >= -1e-8, '选区超出板框')
    return k, x, y, w, h


def configure_manual(problem, cfg):
    b = problem.board
    width, height = b.width * 1000, b.height * 1000
    for rect in cfg.get('rects', []):
        k, x, y, w, h = rectangle(rect, b.layers, width, height)
        require(w > 0, '手动画铜必须输入宽高')
        problem.add_zone(k+1, rect=(x-w/2, y-h/2, x+w/2, y+h/2))
    for array in cfg.get('via_arrays', []):
        nx = integer(array['nx'], 1, 1000, '过孔列数')
        ny = integer(array['ny'], 1, 1000, '过孔行数')
        require(nx * ny + len(problem.vias) <= 10000, '手动过孔数量过大')
        _, x, y, w, h = rectangle(dict(array, layer=1), b.layers, width, height)
        diameter = number(array['diameter_mm'], .01, 20, '钻孔直径')
        require(min(w/nx, h/ny) > diameter, '孔距应大于孔径')
        problem.add_via_array((x-w/2, y-h/2, x+w/2, y+h/2), nx, ny, diameter)


def _extract_polygons(geom):
    """Return non-empty Polygon parts from a Shapely geometry."""
    out = []
    if geom is None or geom.is_empty:
        return out
    if geom.geom_type == 'Polygon':
        if geom.area > 0.0:
            out.append(geom)
    elif hasattr(geom, 'geoms'):
        for sub in geom.geoms:
            out.extend(_extract_polygons(sub))
    return out


def _circle_crossings(shape, center, radius):
    """Angles where straight copper boundary segments cut the drill circle."""
    rings = shapely.get_rings(shapely.get_parts(shape))
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    same = ring[:-1] == ring[1:]
    a = xy[:-1][same] - center
    d = np.diff(xy, axis=0)[same]
    length = np.hypot(*d.T)
    nz = length > 0
    a, length = a[nz], length[nz]
    unit = d[nz] / length[:, None]
    along = -(a * unit).sum(axis=1)
    foot = a + along[:, None] * unit
    chord2 = radius**2 - (foot * foot).sum(axis=1)
    distance = along[:, None] + np.sqrt(np.maximum(chord2, 0))[:, None] * [-1, 1]
    # Constructing a rectangle from centre and width can move a tangent
    # edge by a few coordinate ulps. Such an edge has no contact arc.
    roundoff = 32 * np.spacing(max(radius, *abs(center))) * radius
    edge, end = np.nonzero((chord2[:, None] > roundoff) & (distance >= 0) & (distance <= length[:, None]))
    x, y = (a[edge] + distance[edge, end, None] * unit[edge]).T
    return np.arctan2(y, x)


def _gerber_wall(layer, points):
    """Check candidate wall points in Gerber coordinates, without faceting apertures."""
    from signal_integrity.geometry_artwork import primitive
    left, bottom, right, top = layer.op_boxes().T
    xmin, ymin = points.min(axis=0)
    xmax, ymax = points.max(axis=0)
    nearby = np.flatnonzero((left <= xmax) & (bottom <= ymax) & (right >= xmin) & (top >= ymin))
    # Last covering operation wins. A dark flash can restore copper erased
    # by an earlier clear flash. Apply image polarity only after compositing.
    pending = np.ones(len(points), dtype=bool)
    dark = np.zeros(len(points), dtype=bool)
    x, y = points.T
    for i in nearby[::-1]:
        kind, polarity, args = layer.ops[i]
        if kind == 'flash':
            ap, cx, cy = args
            hit = ap.inside(x-cx, y-cy)
        elif kind == 'stroke' and args[0].kind == 'C':
            ap, x0, y0, x1, y1 = args
            line = shapely.LineString([(x0, y0), (x1, y1)])
            hit = shapely.dwithin(line, shapely.points(points), ap.radius)
        else:  # Regions and rectangular strokes already have straight edges.
            hit = shapely.intersects_xy(primitive(layer.ops[i]), x, y)
        dark[pending & hit] = polarity
        pending &= ~hit
        if not pending.any():
            break
    return dark ^ layer.negative


def _arc_contacts(shape, center, radius, pixels, layer, origin):
    """Certify a positive wall arc and an uninterrupted copper path to each pixel."""
    delta = pixels - center
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    order = np.argsort(angles)
    bearings = angles[order]
    # Split at pixel-sector boundaries and exact circle/polygon crossings.
    # Include the bearings so a thin contact between two rays is tested too.
    sectors = (bearings + np.r_[bearings[1:], bearings[0] + math.tau]) / 2
    crossings = _circle_crossings(shape, center, radius)
    cuts = np.unique(np.r_[bearings, sectors, crossings] % math.tau)
    span = np.diff(np.r_[cuts, cuts[0] + math.tau])
    mid = (cuts + .5 * span)[span > 1e-12] % math.tau
    mid[mid > sectors[-1]] -= math.tau
    pixel = order[np.searchsorted(sectors, mid)]
    normal = np.column_stack((np.cos(mid), np.sin(mid)))
    wall = center + radius * normal
    rays = shapely.linestrings(np.stack((wall, pixels[pixel]), axis=1))
    # Exclude point tangencies, lines that cut back through the drill, and
    # paths that jump an etched clearance before reaching the pixel centre.
    valid = ((delta[pixel] * normal).sum(axis=1) > radius)
    valid &= shapely.contains_properly(shape, rays)
    if layer is not None and valid.any():
        valid[valid] = _gerber_wall(layer, wall[valid] + origin)
    connected = np.zeros(len(pixels), dtype=bool)
    connected[pixel[valid]] = True
    return connected


class Topology:
    """Four-neighbour foil islands connected only by drilled, plated barrel rims.

    Enforces zero spurious bridging across sub-pixel air slots, concave notches,
    narrow FR-4 copper gaps, diagonal corner contacts, and ambiguous gray raster
    bridges, and tracks unresolved conflicts for tiered interception.
    """

    def __init__(self, problem, artwork, cfg):
        board = problem.board
        self.problem = problem
        self.layers = board.layers
        self.width, self.height = board.width * 1000, board.height * 1000
        source = copper.CopperSource.of(problem)
        self.raster_topology = None
        self._vector_copper = {}
        self._conflict_mask = None
        rings = board.rings()
        rings_mm = tuple(np.asarray(ring, dtype=float) * 1000.0 for ring in rings) if rings else ()
        def guard_mask(ny, nx):
            pixels = int(self.layers)*int(ny)*int(nx)
            require(0 < pixels <= 50000000 and pixels * 18 < memory.limit_bytes(),
                    '电气掩膜超出预算，请增大 pixel_mm 或减小模型')
        if source is not None:
            # One shared truth for the electrical network, the adaptive
            # thermal mesh and the local submodel.
            from pcbthermal.raster_topology import RasterTopology
            guard_mask(*source.raster(source.layers[0]).shape)
            rt = RasterTopology(problem, artwork, vector_copper=self._vector_copper)
            self.raster_topology = rt
            self.pitch = rt.pitch
            self.nx, self.ny = rt.nx, rt.ny
            self.x, self.y = rt.x, rt.y
            foil = rt.foil.copy()
            self.blocked_x = rt.blocked_x.copy()
            self.blocked_y = rt.blocked_y.copy()
            self.conflicts = [dict(c) for c in rt.conflicts]
            self._conflict_mask = rt.unresolved_mask.copy()
            self.spurious_connections_removed = int(rt.spurious_connections_removed)
        else:
            self.pitch = cfg['pixel_mm']
            self.nx = math.ceil(self.width/self.pitch - 1e-8)
            self.ny = math.ceil(self.height/self.pitch - 1e-8)
            guard_mask(self.ny,self.nx)
            self.x = (np.arange(self.nx) + .5) * self.pitch
            self.y = self.height - (self.ny - np.arange(self.ny) - .5) * self.pitch
            foil = np.zeros((self.layers, self.ny, self.nx), bool)
            if cfg.get('rects'):
                for rect in cfg['rects']:
                    k, x, y, w, h = rectangle(rect, self.layers, self.width, self.height)
                    foil[k, self.span(self.y, y, h), self.span(self.x, x, w)] = True
            else:
                foil.fill(True)
            foil[:, self.y < 0] = False
            foil[:, :, self.x > self.width] = False
            if rings_mm:
                for start in range(0, self.ny, 64):
                    ys = self.y[start:start+64]
                    xx, yy = np.meshgrid(self.x, ys)
                    on_board = points_in_rings(xx, yy, rings_mm)
                    foil[:, start:start+len(ys)] &= on_board
            for x, y, diameter in artwork.get('non_plated', ()):
                self.drill(foil, x, y, diameter, require_hit=False)
            self.blocked_x = np.zeros((self.layers, self.ny, max(self.nx - 1, 0)), dtype=bool)
            self.blocked_y = np.zeros((self.layers, max(self.ny - 1, 0), self.nx), dtype=bool)
            self.conflicts = []
            self.spurious_connections_removed = 0
            # A. Sever any 4-neighbor foil edge crossing an air slot, cutout, or concave notch.
            if rings_mm:
                self._sever_ring_edges(foil, rings_mm)
            # B. Vector copper topology enforcement for manual rectangles / zones.
            if cfg.get('rects') or any(z.fill for z in problem.zones):
                self._enforce_vector_copper(foil, cfg, rings_mm, artwork)

        self.warnings = []
        if self._conflict_mask is None:
            self._conflict_mask = np.zeros(foil.shape, dtype=bool)
            for conflict in self.conflicts:
                self._conflict_mask[conflict['pixel']] = True

        self.rims = []
        vias = problem.vias
        if vias:
            coords = np.array([(v.x, v.y) for v in vias])
            for a, b in cKDTree(coords).query_pairs(max(v.diameter for v in vias)):
                require(np.linalg.norm(coords[a]-coords[b]) > (vias[a].diameter+vias[b].diameter)/2,
                        '存在重复或相交的过孔，请检查钻孔和手工孔')
        for v in vias:
            require(v.filled or v.diameter > 2*board.via_plating, '孔壁镀铜厚度超过钻孔半径')
            require(v.diameter * 1000 >= 2*self.pitch-1e-9, '电气像素过粗，钻孔直径至少需要 2 格')
            rim = self.drill(foil, v.x*1000, v.y*1000, v.diameter*1000)
            if rings_mm and rim[0].size:
                rim = self._filter_rim_by_rings(rim, v.x*1000, v.y*1000, rings_mm)
            self.rims.append(rim)

        # D. Edge-aware 4-neighbor connected components.
        from pcbthermal.raster_topology import label_foil
        labels, count = label_foil(foil, self.blocked_x, self.blocked_y)

        self.labels = labels
        # Keep geometric rims for cross-resolution registration. Electrical
        # contacts are layer-specific and use the final foil after all drilling.
        self.via_contacts = [self._via_contacts(v, rim, artwork)
                             for v, rim in zip(vias, self.rims)]
        self._vector_copper.clear()
        self.parent = np.arange(count+1, dtype=np.int32)
        self.slot_contacts = []
        if getattr(board, 'plated_slots', ()):
            from .slots import slot_contacts
            self.slot_contacts = slot_contacts(self, artwork)

        def join_wall(values):
            adjacent = np.unique(values)
            adjacent = adjacent[adjacent > 0]
            if adjacent.size > 1:
                root = self.root(adjacent[0])
                for island in adjacent[1:]:
                    self.parent[self.root(island)] = root
        for pixels in self.via_contacts:
            join_wall(labels[pixels])
        for wall in self.slot_contacts:
            join_wall(labels[wall.pixels])
        for n in range(1, count+1):
            self.parent[n] = self.root(n)

    def _sever_ring_edges(self, foil, rings_mm):
        """Block any 4-neighbor foil edge whose centre-to-centre segment crosses rings_mm."""
        ring_segs = []
        for ring in rings_mm:
            p = np.asarray(ring, dtype=float)
            if len(p) >= 3:
                q = np.roll(p, -1, axis=0)
                for a, b in zip(p, q):
                    if abs(a[0] - b[0]) > 1e-12 or abs(a[1] - b[1]) > 1e-12:
                        ring_segs.append(shapely.LineString([a, b]))
        if not ring_segs:
            return
        rtree = STRtree(ring_segs)
        any_foil = foil.any(axis=0)
        if self.nx > 1:
            rr, cc = np.nonzero(any_foil[:, :-1] & any_foil[:, 1:])
            if rr.size:
                eps = 1e-9 * self.pitch
                boxes = shapely_box(self.x[cc], self.y[rr] - eps, self.x[cc + 1], self.y[rr] + eps)
                hit = np.unique(rtree.query(boxes, predicate='intersects')[0])
                if hit.size:
                    hr, hc = rr[hit], cc[hit]
                    blk = axis_segments_blocked_by_rings(
                        self.y[hr], self.x[hc], self.x[hc + 1], 0, rings_mm
                    )
                    if np.any(blk):
                        br, bc = hr[blk], hc[blk]
                        self.spurious_connections_removed += int(
                            (foil[:, br, bc] & foil[:, br, bc + 1]).sum()
                        )
                        self.blocked_x[:, br, bc] = True
        if self.ny > 1:
            rr, cc = np.nonzero(any_foil[:-1, :] & any_foil[1:, :])
            if rr.size:
                eps = 1e-9 * self.pitch
                boxes = shapely_box(self.x[cc] - eps, self.y[rr], self.x[cc] + eps, self.y[rr + 1])
                hit = np.unique(rtree.query(boxes, predicate='intersects')[0])
                if hit.size:
                    hr, hc = rr[hit], cc[hit]
                    blk = axis_segments_blocked_by_rings(
                        self.x[hc], self.y[hr], self.y[hr + 1], 1, rings_mm
                    )
                    if np.any(blk):
                        br, bc = hr[blk], hc[blk]
                        self.spurious_connections_removed += int(
                            (foil[:, br, bc] & foil[:, br + 1, bc]).sum()
                        )
                        self.blocked_y[:, br, bc] = True

    def _filter_rim_by_rings(self, rim, vx, vy, rings_mm):
        """Drop via rim pixels cut off from the barrel centre by a slot or outline notch."""
        iy, ix = rim
        px, py = self.x[ix], self.y[iy]
        segs = [shapely.LineString([(vx, vy), (float(x), float(y))]) for x, y in zip(px, py)]
        ring_segs = []
        for ring in rings_mm:
            p = np.asarray(ring, dtype=float)
            if len(p) >= 3:
                q = np.roll(p, -1, axis=0)
                for a, b in zip(p, q):
                    if abs(a[0] - b[0]) > 1e-12 or abs(a[1] - b[1]) > 1e-12:
                        ring_segs.append(shapely.LineString([a, b]))
        if not ring_segs:
            return rim
        rtree = STRtree(ring_segs)
        blocked = np.zeros(len(segs), dtype=bool)
        s_idx, _ = rtree.query(segs, predicate='crosses')
        if s_idx.size:
            blocked[np.unique(s_idx)] = True
        keep = ~blocked
        return iy[keep], ix[keep]

    def _enforce_vector_copper(self, foil, cfg, rings_mm, artwork):
        """Use exact Shapely polygon islands to sever sub-pixel gaps and diagonal touches."""
        rects_by_layer = {}
        if cfg.get('rects'):
            for rect in cfg['rects']:
                k, x, y, w, h = rectangle(rect, self.layers, self.width, self.height)
                rects_by_layer.setdefault(k, []).append(
                    shapely_box(x - w / 2, y - h / 2, x + w / 2, y + h / 2)
                )
        else:
            for z in self.problem.zones:
                if z.fill:
                    rects_by_layer.setdefault(z.layer, []).append(
                        shapely.Polygon(np.asarray(z.polygon, dtype=float) * 1000.0)
                    )
        if not rects_by_layer:
            return
        domain = board_region(rings_mm) if rings_mm else None
        npth = artwork.get('non_plated', ())
        npth_union = None
        if npth:
            npth_union = unary_union([Point(x, y).buffer(d * 0.5, quad_segs=32) for x, y, d in npth if d > 0])
        half_p = 0.5 * self.pitch
        area_tol = 1e-12 * self.pitch * self.pitch

        for k, polys in rects_by_layer.items():
            merged = unary_union(polys)
            if domain is not None:
                merged = merged.intersection(domain)
            if npth_union is not None:
                merged = merged.difference(npth_union)
            self._vector_copper[k] = merged
            islands = _extract_polygons(merged)
            if not islands:
                foil[k] = False
                continue
            itree = STRtree(islands)
            rr, cc = np.nonzero(foil[k])
            if not rr.size:
                continue
            pts = shapely.points(self.x[cc], self.y[rr])
            pi, ii = itree.query(pts, predicate='covered_by')
            island_id = np.zeros((self.ny, self.nx), dtype=np.int32)
            # If a pixel centre lands on multiple islands (e.g. exact corner point), keep it isolated (-1).
            counts = np.bincount(pi, minlength=len(rr))
            unique_hit = counts[pi] == 1
            if np.any(unique_hit):
                island_id[rr[pi[unique_hit]], cc[pi[unique_hit]]] = ii[unique_hit] + 1
            ambig = np.flatnonzero(counts > 1)
            if ambig.size:
                island_id[rr[ambig], cc[ambig]] = -1
            # Clear foil pixels whose centre fell outside every vector island.
            outside = island_id[rr, cc] == 0
            if np.any(outside):
                foil[k, rr[outside], cc[outside]] = False

            # Sever any 4-neighbor edge connecting distinct vector islands.
            severed_px = np.zeros((self.ny, self.nx), dtype=bool)
            if self.nx > 1:
                a_id, b_id = island_id[:, :-1], island_id[:, 1:]
                cut = foil[k, :, :-1] & foil[k, :, 1:] & (a_id != b_id)
                if np.any(cut):
                    cy, cx = np.nonzero(cut)
                    new_cut = ~self.blocked_x[k, cy, cx]
                    self.spurious_connections_removed += int(new_cut.sum())
                    self.blocked_x[k, cy, cx] = True
                    severed_px[cy, cx] = True
                    severed_px[cy, cx + 1] = True
            if self.ny > 1:
                a_id, b_id = island_id[:-1, :], island_id[1:, :]
                cut = foil[k, :-1, :] & foil[k, 1:, :] & (a_id != b_id)
                if np.any(cut):
                    cy, cx = np.nonzero(cut)
                    new_cut = ~self.blocked_y[k, cy, cx]
                    self.spurious_connections_removed += int(new_cut.sum())
                    self.blocked_y[k, cy, cx] = True
                    severed_px[cy, cx] = True
                    severed_px[cy + 1, cx] = True

            # Test the full clearance, including off-centre slots. Retain
            # the midpoint test below for tangencies at the contact face.
            from pcbthermal.raster_topology import cut_reentrant_gaps
            self.spurious_connections_removed += cut_reentrant_gaps(
                merged, self.x, self.y, foil[k], self.blocked_x[k], self.blocked_y[k])
            if self.nx > 1:
                both = foil[k, :, :-1] & foil[k, :, 1:]
                rr, cc = np.nonzero(both)
                if rr.size:
                    mx = 0.5 * (self.x[cc] + self.x[cc + 1])
                    my = self.y[rr]
                    cut = ~shapely.contains_xy(merged, mx, my)
                    if np.any(cut):
                        br, bc = rr[cut], cc[cut]
                        new_cut = ~self.blocked_x[k, br, bc]
                        self.spurious_connections_removed += int(new_cut.sum())
                        self.blocked_x[k, br, bc] = True
                        severed_px[br, bc] = True
                        severed_px[br, bc + 1] = True
            if self.ny > 1:
                both = foil[k, :-1, :] & foil[k, 1:, :]
                rr, cc = np.nonzero(both)
                if rr.size:
                    mx = self.x[cc]
                    my = 0.5 * (self.y[rr] + self.y[rr + 1])
                    cut = ~shapely.contains_xy(merged, mx, my)
                    if np.any(cut):
                        br, bc = rr[cut], cc[cut]
                        new_cut = ~self.blocked_y[k, br, bc]
                        self.spurious_connections_removed += int(new_cut.sum())
                        self.blocked_y[k, br, bc] = True
                        severed_px[br, bc] = True
                        severed_px[br + 1, bc] = True

            # Record unresolved conflicts where a single pixel box overlaps >= 2 islands with positive area.
            if len(islands) > 1:
                eroded = ndimage.binary_erosion(foil[k], border_value=0)
                cand_mask = (foil[k] & ~eroded) | severed_px
                cr, cc_c = np.nonzero(cand_mask)
                if cr.size:
                    pboxes = shapely_box(
                        self.x[cc_c] - half_p, self.y[cr] - half_p,
                        self.x[cc_c] + half_p, self.y[cr] + half_p,
                    )
                    qi, qj = itree.query(pboxes, predicate='intersects')
                    if qi.size:
                        # Group hits by pixel index and check positive intersection areas.
                        hit_counts = np.bincount(qi, minlength=len(cr))
                        multi_mask = hit_counts[qi] >= 2
                        if np.any(multi_mask):
                            m_qi, m_qj = qi[multi_mask], qj[multi_mask]
                            inter_areas = shapely.area(shapely.intersection(pboxes[m_qi], np.asarray(islands, dtype=object)[m_qj]))
                            pos_hits = {}
                            for p_idx, isl_idx, a_val in zip(m_qi.tolist(), m_qj.tolist(), inter_areas.tolist()):
                                if a_val > area_tol:
                                    pos_hits.setdefault(p_idx, set()).add(isl_idx)
                            for p_idx, isl_set in sorted(pos_hits.items()):
                                if len(isl_set) >= 2:
                                    r_i, c_i = int(cr[p_idx]), int(cc_c[p_idx])
                                    self.conflicts.append(dict(
                                        layer=k + 1,
                                        x_mm=float(self.x[c_i]),
                                        y_mm=float(self.y[r_i]),
                                        kind='subpixel_gap',
                                        unresolved=True,
                                        pixel=(k, r_i, c_i),
                                        detail='像素跨越多个独立铜岛，存在亚像素间隙或点接触',
                                    ))

    def _enforce_raster_bridges(self, foil, raw_layers, artwork, rings_mm):
        """Detect gray raster pixels bridging distinct solid copper cores and verify locally."""
        gerber_layers = artwork.get('gerber_layers')
        board_box = artwork.get('board_box_mm')
        has_vector = (gerber_layers is not None and board_box is not None and
                      len(gerber_layers) == self.layers)
        struct4 = ndimage.generate_binary_structure(2, 1)
        npth = artwork.get('non_plated', ())
        for k in range(self.layers):
            raw = raw_layers[k]
            core = (raw == 255) & foil[k]
            gray = (raw >= 128) & (raw < 255) & foil[k]
            if not np.any(gray):
                continue
            core_lbl, _ = ndimage.label(core, struct4)
            gray_lbl, n_gray = ndimage.label(gray, struct4)
            if n_gray == 0:
                continue
            suspect_comp = set()
            objs = ndimage.find_objects(gray_lbl)
            for gid, sl in enumerate(objs, 1):
                if sl is None:
                    continue
                r0, r1 = max(0, sl[0].start - 1), min(self.ny, sl[0].stop + 1)
                c0, c1 = max(0, sl[1].start - 1), min(self.nx, sl[1].stop + 1)
                g_sub = gray_lbl[r0:r1, c0:c1] == gid
                touch = ndimage.binary_dilation(g_sub, struct4) & ~g_sub
                adj_cores = np.unique(core_lbl[r0:r1, c0:c1][touch])
                adj_cores = adj_cores[adj_cores > 0]
                if adj_cores.size >= 2:
                    suspect_comp.add(gid)
            if not suspect_comp:
                continue
            if has_vector:
                self._resolve_gerber_gray_bridges(
                    k, foil, gray_lbl, suspect_comp, gerber_layers[k], board_box, rings_mm, npth
                )
            else:
                self._block_raw_gray_bridges(k, foil, gray_lbl, core_lbl, suspect_comp, struct4)

    def _block_raw_gray_bridges(self, k, foil, gray_lbl, core_lbl, suspect_comp, struct4):
        """Without vector artwork, sever ambiguous gray bridges and record conflicts."""
        for gid in sorted(suspect_comp):
            gy, gx = np.nonzero(gray_lbl == gid)
            for r, c in zip(gy.tolist(), gx.tolist()):
                if c > 0 and foil[k, r, c - 1] and not self.blocked_x[k, r, c - 1]:
                    self.blocked_x[k, r, c - 1] = True
                    self.spurious_connections_removed += 1
                if c + 1 < self.nx and foil[k, r, c + 1] and not self.blocked_x[k, r, c]:
                    self.blocked_x[k, r, c] = True
                    self.spurious_connections_removed += 1
                if r > 0 and foil[k, r - 1, c] and not self.blocked_y[k, r - 1, c]:
                    self.blocked_y[k, r - 1, c] = True
                    self.spurious_connections_removed += 1
                if r + 1 < self.ny and foil[k, r + 1, c] and not self.blocked_y[k, r, c]:
                    self.blocked_y[k, r, c] = True
                    self.spurious_connections_removed += 1
                self.conflicts.append(dict(
                    layer=k + 1,
                    x_mm=float(self.x[c]),
                    y_mm=float(self.y[r]),
                    kind='gray_bridge',
                    unresolved=True,
                    pixel=(k, r, c),
                    detail='灰度边界像素疑似桥接多个铜岛且无矢量复核',
                ))

    def _resolve_gerber_gray_bridges(self, k, foil, gray_lbl, suspect_comp, gerber_layer,
                                     board_box, rings_mm, npth):
        """Locally re-rasterize suspect gray clusters at 4x resolution to verify connectivity."""
        from pcbthermal.gerber.raster import Window, rasterize
        struct4 = ndimage.generate_binary_structure(2, 1)
        suspect_mask = np.isin(gray_lbl, list(suspect_comp))
        # Group nearby suspect pixels into local windows padded by 2 coarse pixels.
        cluster_lbl, n_clusters = ndimage.label(
            ndimage.binary_dilation(suspect_mask, np.ones((3, 3), dtype=bool), iterations=2),
            np.ones((3, 3), dtype=bool),
        )
        factor = 4
        sub_pix = self.pitch / factor
        bx0, _, _, by_top = board_box
        for cid, sl in enumerate(ndimage.find_objects(cluster_lbl), 1):
            if sl is None:
                continue
            r0, r1 = sl[0].start, sl[0].stop
            c0, c1 = sl[1].start, sl[1].stop
            sub_mask_c = suspect_mask[r0:r1, c0:c1]
            if not np.any(sub_mask_c):
                continue
            win = Window(
                x_left=bx0 + c0 * self.pitch,
                y_top=by_top - (self.ny - r1) * self.pitch,
                width=(c1 - c0) * self.pitch,
                height=(r1 - r0) * self.pitch,
            )
            fine = rasterize(gerber_layer, win, sub_pix, supersample=1)[::-1] >= 128
            # Clip fine sub-grid by board rings and NPTH holes.
            fy_coords = self.y[r0] - 0.5 * self.pitch + (np.arange(fine.shape[0]) + 0.5) * sub_pix
            fx_coords = self.x[c0] - 0.5 * self.pitch + (np.arange(fine.shape[1]) + 0.5) * sub_pix
            if rings_mm:
                fxx, fyy = np.meshgrid(fx_coords, fy_coords)
                fine &= points_in_rings(fxx, fyy, rings_mm)
            for hx, hy, hd in npth:
                if hd <= 0:
                    continue
                if (hx + hd * 0.5 < fx_coords[0] or hx - hd * 0.5 > fx_coords[-1] or
                        hy + hd * 0.5 < fy_coords[0] or hy - hd * 0.5 > fy_coords[-1]):
                    continue
                fxx, fyy = np.meshgrid(fx_coords, fy_coords)
                fine &= (fxx - hx) ** 2 + (fyy - hy) ** 2 > (hd * 0.5) ** 2
            fine_lbl, _ = ndimage.label(fine, struct4)

            sr, sc = np.nonzero(sub_mask_c)
            for lr, lc in zip(sr.tolist(), sc.tolist()):
                r, c = r0 + lr, c0 + lc
                block_lbl = fine_lbl[lr * factor:(lr + 1) * factor, lc * factor:(lc + 1) * factor]
                own_comps = np.unique(block_lbl[block_lbl > 0])
                if own_comps.size >= 2:
                    # Single coarse pixel contains >= 2 disconnected fine copper components.
                    foil[k, r, c] = False
                    if c > 0 and foil[k, r, c - 1] and not self.blocked_x[k, r, c - 1]:
                        self.blocked_x[k, r, c - 1] = True
                        self.spurious_connections_removed += 1
                    if c + 1 < self.nx and foil[k, r, c + 1] and not self.blocked_x[k, r, c]:
                        self.blocked_x[k, r, c] = True
                        self.spurious_connections_removed += 1
                    if r > 0 and foil[k, r - 1, c] and not self.blocked_y[k, r - 1, c]:
                        self.blocked_y[k, r - 1, c] = True
                        self.spurious_connections_removed += 1
                    if r + 1 < self.ny and foil[k, r + 1, c] and not self.blocked_y[k, r, c]:
                        self.blocked_y[k, r, c] = True
                        self.spurious_connections_removed += 1
                    self.conflicts.append(dict(
                        layer=k + 1,
                        x_mm=float(self.x[c]),
                        y_mm=float(self.y[r]),
                        kind='subpixel_gap',
                        unresolved=True,
                        pixel=(k, r, c),
                        detail='Gerber 4x 局部复核发现单像素内存在多个断开的铜岛',
                    ))
                    continue
                if own_comps.size == 0:
                    foil[k, r, c] = False
                    self.spurious_connections_removed += 1
                    continue
                # Check all 4 coarse neighbor borders on the 4x fine sub-grid.
                for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < self.ny and 0 <= nc < self.nx) or not foil[k, nr, nc]:
                        continue
                    lnr, lnc = nr - r0, nc - c0
                    if not (0 <= lnr < r1 - r0 and 0 <= lnc < c1 - c0):
                        continue
                    n_block = fine_lbl[lnr * factor:(lnr + 1) * factor, lnc * factor:(lnc + 1) * factor]
                    if dc == -1:
                        pair_ok = np.any((block_lbl[:, 0] > 0) & (block_lbl[:, 0] == n_block[:, -1]))
                        if not pair_ok and not self.blocked_x[k, r, nc]:
                            self.blocked_x[k, r, nc] = True
                            self.spurious_connections_removed += 1
                    elif dc == 1:
                        pair_ok = np.any((block_lbl[:, -1] > 0) & (block_lbl[:, -1] == n_block[:, 0]))
                        if not pair_ok and not self.blocked_x[k, r, c]:
                            self.blocked_x[k, r, c] = True
                            self.spurious_connections_removed += 1
                    elif dr == -1:
                        pair_ok = np.any((block_lbl[0, :] > 0) & (block_lbl[0, :] == n_block[-1, :]))
                        if not pair_ok and not self.blocked_y[k, nr, c]:
                            self.blocked_y[k, nr, c] = True
                            self.spurious_connections_removed += 1
                    elif dr == 1:
                        pair_ok = np.any((block_lbl[-1, :] > 0) & (block_lbl[-1, :] == n_block[0, :]))
                        if not pair_ok and not self.blocked_y[k, r, c]:
                            self.blocked_y[k, r, c] = True
                            self.spurious_connections_removed += 1

    def check_net_conflicts(self, mask, contacts, cfg, *, action='dc', current_A=0.0, sources=()):
        """Tiered interception for unresolved sub-pixel or gray-bridge conflicts.

        High-power / live main-circuit tasks raise ValueError on any unresolved
        conflict touching the selected net; passive / weak-signal tasks emit
        structured warnings and proceed.
        """
        explicit = str(cfg.get('net_class', '') or '').strip().lower()
        if explicit in ('power', 'high_power', 'main'):
            tier = 'power'
        elif explicit in ('passive', 'signal', 'weak', 'low_power'):
            tier = 'passive'
        elif action == 'pick':
            tier = 'passive'
        else:
            i_thresh = float(cfg.get('conflict_power_A', 0.5))
            p_thresh = float(cfg.get('conflict_power_W', 0.1))
            # Only heat sources that actually overlap the selected network
            # raise it to a power task.  An unrelated 1 W MOS elsewhere on the
            # board must not turn a weak-signal net into a power circuit.
            src_power = 0.0
            for row in (sources or ()):
                if len(row) < 7:
                    continue
                try:
                    layer = int(row[1]) - 1
                    x, y, w, h = (float(row[2]), float(row[3]), float(row[4]), float(row[5]))
                    power = float(row[6])
                except (TypeError, ValueError):
                    continue
                if not (0 <= layer < self.layers) or power <= 0.0:
                    continue
                sx = self.span(self.x, x, w)
                sy = self.span(self.y, y, h)
                hit = False
                if sx.start < sx.stop and sy.start < sy.stop:
                    hit = bool(mask[layer, sy, sx].any())
                else:
                    ci = int(np.argmin(np.abs(self.x - x)))
                    ri = int(np.argmin(np.abs(self.y - y)))
                    hit = bool(mask[layer, ri, ci])
                if hit:
                    src_power += power
            if action == 'ampacity' or abs(float(current_A)) >= i_thresh or (
                    action == 'coupled' and src_power >= p_thresh):
                tier = 'power'
            else:
                tier = 'passive'

        if not self.conflicts or not np.any(self._conflict_mask):
            return tier, [], []
        touch_mask = mask.copy()
        for k, iy, ix in contacts:
            touch_mask[k, iy, ix] = True
        struct4 = ndimage.generate_binary_structure(2, 1)
        for k in range(self.layers):
            if np.any(touch_mask[k]):
                touch_mask[k] = ndimage.binary_dilation(touch_mask[k], struct4)
        hit_mask = touch_mask & self._conflict_mask
        if not np.any(hit_mask):
            return tier, [], []
        # The conflict list may aggregate a whole all-gray component into one
        # record while the mask holds every pixel; report a representative
        # record on a layer that actually touches the selected net.
        hits = [
            c for c in self.conflicts
            if c.get('unresolved') and touch_mask[c['pixel']]
        ]
        if not hits:
            hits = [
                c for c in self.conflicts
                if c.get('unresolved') and hit_mask[int(c['layer']) - 1].any()
            ]
        if not hits:
            hits = [c for c in self.conflicts if c.get('unresolved')][:1]
        first = hits[0]
        summary = (
            f"检测到 {len(hits)} 处未解析亚像素/灰度桥接冲突"
            f"（首处 L{first['layer']} ({first['x_mm']:.3f}, {first['y_mm']:.3f}) mm, {first['kind']}）"
        )
        if tier == 'power':
            raise ValueError(f'{summary}：高功耗/带电主回路已阻断，请减小 pixel_mm 复核')
        msg = f'{summary}：无源/弱电网络已记录告警放行，请谨慎复核'
        if msg not in self.warnings:
            self.warnings.append(msg)
        return tier, hits, [msg]

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    @staticmethod
    def span(axis, center, width):
        return slice(*np.searchsorted(axis, [center-width/2, center+width/2]))

    def drill(self, foil, x, y, diameter, *, require_hit=True):
        sx = self.span(self.x, x, diameter+4*self.pitch)
        sy = self.span(self.y, y, diameter+4*self.pitch)
        disk = (self.x[sx][None,:]-x)**2 + (self.y[sy][:,None]-y)**2 <= (diameter/2)**2
        if not disk.any():
            if require_hit:
                raise ValueError('钻孔超出板框或分辨率不足')
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
        foil[:, sy, sx] &= ~disk
        iy, ix = np.nonzero(ndimage.binary_dilation(disk) & ~disk)
        return iy+sy.start, ix+sx.start

    def _raw_rim(self, k, rim, center, radius):
        """Certify a vectorless pixel or pair of face neighbours cut by the wall."""
        iy, ix = rim
        raw = self.raster_topology.raw[k]
        dx = np.maximum(abs(self.x[ix]-center[0]) - .5*self.pitch, 0)
        dy = np.maximum(abs(self.y[iy]-center[1]) - .5*self.pitch, 0)
        hit = np.hypot(dx, dy) < radius - 16*np.spacing(max(radius, *abs(center)))
        ambiguous = np.zeros_like(hit)
        for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            row, col = np.clip(iy+dr, 0, self.ny-1), np.clip(ix+dc, 0, self.nx-1)
            inside = np.hypot(self.x[col]-center[0], self.y[row]-center[1]) <= radius
            hit |= inside & (raw[row, col] == 255)
            ambiguous |= inside & (raw[row, col] > 0)
        live = self.labels[k, iy, ix] > 0
        require(not np.any(live & ((raw[iy, ix] != 255) | (~hit & ambiguous))),
                '过孔附近存在灰度铜图，请提供原始 Gerber 核实孔壁接触')
        return hit

    def _via_contacts(self, via, rim, artwork):
        iy, ix = rim
        center = np.array([via.x, via.y]) * 1000
        radius = via.diameter * 500
        reach = radius + 2 * self.pitch
        bounds = np.r_[center-reach, center+reach]
        pixels = np.column_stack((self.x[ix], self.y[iy]))
        live = self.labels[:, iy, ix] > 0
        for k in np.flatnonzero(live.any(axis=1)):
            shape = self._vector_copper.get(k)
            if shape is None:
                if self.raster_topology is not None:
                    require(not self.raster_topology.has_vector, f'无法核实第 {k+1} 层孔壁铜面')
                    live[k] &= self._raw_rim(k, rim, center, radius)
                # Manual boards without zones are solid copper.
                continue
            shapely.prepare(shape)
            if shapely.contains_properly(shape, shapely_box(*bounds)):
                continue
            local = shapely.clip_by_rect(shape, *bounds)
            layer = origin = None
            if self.raster_topology is not None and self.raster_topology.has_vector:
                layer = artwork['gerber_layers'][k]
                origin = artwork['board_box_mm'][:2]
            live[k] &= _arc_contacts(local, center, radius, pixels, layer, origin)
        k, i = np.nonzero(live)
        return k, iy[i], ix[i]

    def _via_layer(self, i, k, *, pick=False):
        layers, iy, ix = self.via_contacts[i]
        if pick and len(layers) and not np.any(layers == k):
            k = layers[0]
        return k, iy[layers == k], ix[layers == k]

    def contact(self, port, point=False):
        if 'via_index' in port:
            i = integer(port['via_index'], 0, len(self.rims)-1, '过孔序号')
            k = integer(port['layer'], 1, self.layers, '过孔接触层') - 1
            k, iy, ix = self._via_layer(i, k)
        else:
            k, x, y, w, h = rectangle(port, self.layers, self.width, self.height)
            if w == 0:
                require(point, '求解需要有面积的接触区，或指定 via_index 和层号')
                ix = np.array([np.abs(self.x-x).argmin()])
                iy = np.array([np.abs(self.y-y).argmin()])
                # A pick can identify a slot's net but never imposes an
                # equipotential on its distributed wall during a solve.
                for wall in self.slot_contacts:
                    if shapely.intersects_xy(shapely.Polygon(wall.slot.ring*1000.), x, y):
                        layers, rows, cols = wall.pixels
                        ix, iy = cols[layers == k], rows[layers == k]
                        break
                for i, v in enumerate(self.problem.vias):
                    if math.hypot(x-v.x*1000, y-v.y*1000) <= v.diameter*500:
                        k, iy, ix = self._via_layer(i, k, pick=True)
                        break
            else:
                sx, sy = self.span(self.x, x, w), self.span(self.y, y, h)
                iy, ix = np.nonzero(self.labels[k, sy, sx])
                iy, ix = iy+sy.start, ix+sx.start
        live = self.labels[k, iy, ix] > 0
        iy, ix = iy[live], ix[live]
        require(ix.size, '选区未命中有效铜面，请检查层号及坐标')
        nets = np.unique(self.parent[self.labels[k, iy, ix]])
        require(nets.size == 1, '选区跨越多个电气网络，请缩小区域')
        return int(nets[0]), (k, iy, ix)

    def select(self, ports, point=False):
        contacts = [self.contact(port, point) for port in ports]
        require(contacts, '至少需要一个选区')
        net = contacts[0][0]
        require(all(n == net for n, _ in contacts), '入口与出口未导通，请检查断线、反焊盘或缺少过孔')
        mask = self.parent[self.labels] == net
        selected = [i for i, pixels in enumerate(self.via_contacts) if mask[pixels].any()]
        return mask, [p for _, p in contacts], selected

    def describe(self, mask, selected):
        result = dict(shape=list(mask.shape), pitch_mm=self.pitch, origin_mm=[0., self.height-self.ny*self.pitch],
                      via_indices=selected, pixel_count=int(mask.sum()),
                      mask_bits_le=encoded(np.packbits(mask.ravel(), bitorder='little'), 'u1'))
        if self.slot_contacts:
            result['slot_indices'] = [c.index for c in self.slot_contacts if c.selected(mask)]
        return result
