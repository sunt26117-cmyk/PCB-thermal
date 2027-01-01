"""Shared topology of imported raster copper.

This module is preprocessing only: it turns one imported coverages raster
(rows from the bottom, matching the electrical topology) into the corrected
binary copper, edge-aware island labels, blocked four-neighbour edges and the
set of unresolved pixels.  The electrical network, the adaptive thermal mesh
and the local submodel all consume the same decisions.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from functools import cache
import hashlib
import math

import numpy as np
from scipy import ndimage
import shapely
from shapely import STRtree, LineString, Polygon, box as shapely_box
from shapely.ops import unary_union

from . import copper, geometry
from .geometry import axis_segments_blocked_by_rings, points_in_rings


def _foil_primitive(op):
    """Reuse the normal artwork operation order, including local macro erasures."""
    from signal_integrity.geometry_artwork import primitive, QUADRANTS
    from shapely.affinity import rotate, translate
    kind, _, args = op
    if kind != 'flash' or args[0].kind != 'M':
        return primitive(op)
    ap, x, y = args
    aperture = Polygon()
    for part in ap.macro:
        shape, *p = part['vector']
        if shape == 'disk':
            cx, cy, r = p
            g = shapely.Point(cx, cy).buffer(r, quad_segs=QUADRANTS)
        elif shape == 'box':
            cx, cy, w, h, angle = p
            g = rotate(shapely_box(cx-w, cy-h, cx+w, cy+h), angle, (cx, cy))
        elif shape == 'outline':
            pts, angle = p
            g = rotate(Polygon(pts), angle, (0., 0.))
        elif shape == 'regular':
            cx, cy, r, n, angle = p
            a = np.arange(n)*(math.tau/n) + math.radians(angle)
            g = Polygon(np.column_stack((cx+r*np.cos(a), cy+r*np.sin(a))))
        else:
            cx, cy, outer, inner, gap, angle = p
            center = shapely.Point(cx, cy)
            g = center.buffer(outer, quad_segs=QUADRANTS) - center.buffer(inner, quad_segs=QUADRANTS)
            if gap > 0:
                cross = (shapely_box(cx-gap, cy-outer, cx+gap, cy+outer) |
                         shapely_box(cx-outer, cy-gap, cx+outer, cy+gap))
                g = g - rotate(cross, angle, (cx, cy))
        aperture = aperture.union(g) if part['exposure'] else aperture.difference(g)
    return translate(aperture, x, y)


def cut_reentrant_gaps(metal, x, y, foil, blocked_x, blocked_y, *, unresolved=None, cuts=None):
    """Cut local clearances of the final copper geometry, in board mm.

    A U-shaped conductor is a single island even when its two legs must not
    share a face. Intersect its rings with the pixel-centre scan lines. Sorted
    crossings alternate entry/exit (including holes); the intervals from an
    exit to the next entry are gaps. Work scales with boundary crossings, not
    the number of pairs of interior pixels. Pair all rings in artwork order
    after dark and clear operations have been combined.
    """
    rings, owner = shapely.get_rings(shapely.get_parts(metal), return_index=True)
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    removed = 0
    for axis, (along, across, mask, blocked) in enumerate((
            (x, y, foil, blocked_x), (y, x, foil.T, blocked_y.T))):
        if len(along) < 2:
            continue
        # Exclude the artificial joins between closed rings. Half-open
        # intervals count a shared vertex exactly once at a crossing.
        a, b = xy[:-1, 1-axis], xy[1:, 1-axis]
        lo = np.searchsorted(across, np.minimum(a, b))
        hi = np.searchsorted(across, np.maximum(a, b))
        edges = np.flatnonzero((ring[1:] == ring[:-1]) & (hi > lo))
        if not edges.size:
            continue
        # Bound temporary arrays by splitting only between complete scanlines.
        spans = np.bincount(lo[edges], minlength=len(across)+1)
        spans -= np.bincount(hi[edges], minlength=len(spans))
        cumulative = np.cumsum(np.cumsum(spans[:-1]))
        start = 0
        pitch = along[1] - along[0]
        while start < len(across):
            target = (cumulative[start-1] if start else 0) + 262144
            stop = int(np.searchsorted(cumulative, target, side='right'))
            if stop == start:
                raise ValueError('单行铜图边界交点过多，请简化铜图后再计算')
            use = edges[(hi[edges] > start) & (lo[edges] < stop)]
            end = np.minimum(hi[use], stop)
            counts = end - np.maximum(lo[use], start)
            start = stop
            idx = np.repeat(use, counts)
            row = np.arange(idx.size) + np.repeat(end - counts.cumsum(), counts)
            fraction = (across[row] - a[idx]) / (b[idx] - a[idx])
            pos = xy[idx, axis] + fraction * (xy[idx+1, axis] - xy[idx, axis])
            order = np.lexsort((pos, row))
            left, right = order[1:-1:2], order[2::2]
            gap = pos[right] - pos[left]
            valid = (row[left] == row[right]) & (gap > pitch*1e-10)
            left, right = left[valid], right[valid]
            mid = (pos[left]+pos[right])*.5
            col = np.searchsorted(along, mid) - 1
            inside = (col >= 0) & (col < len(along)-1)
            left, right, c = left[inside], right[inside], col[inside]
            r = row[left]
            hit = mask[r,c] & mask[r,c+1] & ~blocked[r,c]
            if unresolved is not None:
                # Keep the existing power-block / weak-signal warning contract
                # for distinct islands already flagged as unresolved.
                flags = unresolved.T if axis else unresolved
                different = owner[ring[idx[left]]] != owner[ring[idx[right]]]
                hit &= ~(different & (flags[r,c] | flags[r,c+1]))
            if not hit.any():
                continue
            r, c = r[hit], c[hit]
            flat = np.unique(r * blocked.shape[1] + c)
            blocked[r, c] = True
            removed += flat.size
            if cuts is not None:
                inherited = cuts[axis+1].T if axis else cuts[axis+1]
                inherited[r,c] = True
                # A grey centre inside a slit must not bridge the step where
                # an oblique barrier changes columns. Preserve raw coverage.
                for cell in (c, c+1):
                    outside = ((along[cell] >= pos[left[hit]]) &
                               (along[cell] <= pos[right[hit]]))
                    rr, cc = r[outside], cell[outside]
                    mask[rr,cc] = False
                    (cuts[0].T if axis else cuts[0])[rr,cc] = True
    return removed


def _label_plane(foil, blocked_x, blocked_y, output):
    """Subdivide a blocked-edge plane without materializing a pixel graph.

    Even/even sites are conductor pixels. An intervening site exists iff both
    endpoints conduct and their shared face is open. Odd/odd sites stay empty,
    so no new corner connections are possible. Each inserted site follows
    one of its endpoints in scan order, preserving the original island order.
    """
    structure = ndimage.generate_binary_structure(2, 1)
    if not (blocked_x.any() or blocked_y.any()):
        return ndimage.label(foil, structure, output=output)
    h, w = foil.shape
    grid = np.zeros((2*h-1, 2*w-1), dtype=bool)
    grid[::2, ::2] = foil
    grid[::2, 1::2] = foil[:, :-1] & foil[:, 1:] & ~blocked_x
    grid[1::2, ::2] = foil[:-1] & foil[1:] & ~blocked_y
    components, count = ndimage.label(grid, structure)
    output[:] = components[::2, ::2]
    return count


def label_foil(foil, blocked_x, blocked_y):
    """Four-neighbour, edge-aware labels before or after PTH removal.

    Work on one layer at a time. Only via barrels can join different layers.
    """
    labels = np.empty(foil.shape, np.int32)
    total = 0
    for layer, bx, by, target in zip(foil, blocked_x, blocked_y, labels, strict=True):
        count = _label_plane(layer, bx, by, target)
        if total and count:
            np.add(target, total, out=target, where=target != 0)
        total += count
    return labels, total


@dataclass
class RasterTopology:
    """Topology of the imported copper at its native raster."""

    pitch: float                      # mm, native source pixel
    y_origin: float                   # mm, lower edge of row 0 (can be negative)
    nx: int
    ny: int
    x: np.ndarray                     # mm, bottom-up centres
    y: np.ndarray
    raw: np.ndarray                   # (layers, ny, nx) uint8, bottom-up
    foil: np.ndarray                  # (layers, ny, nx) bool, corrected
    labels: np.ndarray                # (layers, ny, nx) int32, pre-via islands
    blocked_x: np.ndarray             # (layers, ny, nx-1)
    blocked_y: np.ndarray             # (layers, ny-1, nx)
    cut_blocked_x: np.ndarray         # topology cuts inherited by submodels
    cut_blocked_y: np.ndarray
    cut_pixels: np.ndarray            # whole pixels removed by 4x adjudication
    unresolved_mask: np.ndarray       # (layers, ny, nx), unresolved pixels
    conflicts: list = field(default_factory=list)
    spurious_connections_removed: int = 0
    source_layers: tuple = ()
    has_vector: bool = False

    @property
    def layers(self):
        return self.foil.shape[0]

    def pixel_centres(self):
        """Physical centres of the native pixels in mm, bottom-up."""
        return self.x, self.y

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _span(axis, centre, width):
        return slice(*np.searchsorted(axis, [centre - width / 2.0, centre + width / 2.0]))

    def _drill(self, foil, x_mm, y_mm, diameter_mm, *, require_hit=False):
        sx = self._span(self.x, x_mm, diameter_mm + 4.0 * self.pitch)
        sy = self._span(self.y, y_mm, diameter_mm + 4.0 * self.pitch)
        disk = ((self.x[sx][None, :] - x_mm) ** 2 +
                (self.y[sy][:, None] - y_mm) ** 2) <= (diameter_mm / 2.0) ** 2
        if not disk.any():
            if require_hit:
                raise ValueError('钻孔超出板框或分辨率不足')
            return
        foil[:, sy, sx] &= ~disk

    def _sever_ring_edges(self, foil, rings_mm):
        ring_segs = []
        for ring in rings_mm:
            p = np.asarray(ring, dtype=float)
            if len(p) >= 3:
                q = np.roll(p, -1, axis=0)
                for a, b in zip(p, q):
                    if abs(a[0] - b[0]) > 1e-12 or abs(a[1] - b[1]) > 1e-12:
                        ring_segs.append(LineString([a, b]))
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
                    blk = axis_segments_blocked_by_rings(self.y[hr], self.x[hc], self.x[hc + 1], 0, rings_mm)
                    if np.any(blk):
                        br, bc = hr[blk], hc[blk]
                        self.spurious_connections_removed += int((foil[:, br, bc] & foil[:, br, bc + 1]).sum())
                        self.blocked_x[:, br, bc] = True
        if self.ny > 1:
            rr, cc = np.nonzero(any_foil[:-1, :] & any_foil[1:, :])
            if rr.size:
                eps = 1e-9 * self.pitch
                boxes = shapely_box(self.x[cc] - eps, self.y[rr], self.x[cc] + eps, self.y[rr + 1])
                hit = np.unique(rtree.query(boxes, predicate='intersects')[0])
                if hit.size:
                    hr, hc = rr[hit], cc[hit]
                    blk = axis_segments_blocked_by_rings(self.x[hc], self.y[hr], self.y[hr + 1], 1, rings_mm)
                    if np.any(blk):
                        br, bc = hr[blk], hc[blk]
                        self.spurious_connections_removed += int((foil[:, br, bc] & foil[:, br + 1, bc]).sum())
                        self.blocked_y[:, br, bc] = True

    def _block_x(self, k, r, c, *, cut=True):
        if not (0 <= r < self.ny and 0 <= c < self.nx - 1):
            return
        if cut:
            self.cut_blocked_x[k, r, c] = True
        if not self.blocked_x[k, r, c]:
            if self.foil[k, r, c] and self.foil[k, r, c + 1]:
                self.spurious_connections_removed += 1
            self.blocked_x[k, r, c] = True

    def _block_y(self, k, r, c, *, cut=True):
        if not (0 <= r < self.ny - 1 and 0 <= c < self.nx):
            return
        if cut:
            self.cut_blocked_y[k, r, c] = True
        if not self.blocked_y[k, r, c]:
            if self.foil[k, r, c] and self.foil[k, r + 1, c]:
                self.spurious_connections_removed += 1
            self.blocked_y[k, r, c] = True

    def _block_all_neighbours(self, k, r, c):
        self._block_x(k, r, c - 1)
        self._block_x(k, r, c)
        self._block_y(k, r - 1, c)
        self._block_y(k, r, c)

    def _mark_unresolved(self, k, r, c):
        self.unresolved_mask[k, r, c] = True

    def _labels_from_foil(self, foil):
        return label_foil(foil, self.blocked_x, self.blocked_y)[0]

    # ------------------------------------------------------------------
    # Gray / sub-pixel adjudication
    # ------------------------------------------------------------------
    def _apply_bridge_rules(self, artwork, rings_mm, *, sampled=None):
        struct4 = ndimage.generate_binary_structure(2, 1)
        gerber_layers = artwork.get('gerber_layers')
        board_box = artwork.get('board_box_mm')
        self.has_vector = bool(gerber_layers is not None and board_box is not None and
                               len(gerber_layers) == self.layers)
        npth = artwork.get('non_plated', ())
        for k in range(self.layers):
            raw = self.raw[k]
            if sampled is not None:
                # Replicated grey coverage carries capacity but is not new
                # sub-pixel evidence. Use the adjudicated coarse classification.
                raw = np.where(sampled, raw, self.foil[k].astype(np.uint8)*255)
            if self.has_vector:
                self._mark_subresolution_regions(k, gerber_layers[k])
            # Copper-classified gray only: values below 128 do not conduct, but
            # their capacity is still counted by copper_area.
            gray = (raw >= 128) & (raw < 255) & self.foil[k]
            if not np.any(gray):
                continue
            core = (raw == 255) & self.foil[k]
            core_lbl, _ = ndimage.label(core, struct4)
            gray_lbl, n_gray = ndimage.label(gray, struct4)
            if n_gray == 0:
                continue
            objects = ndimage.find_objects(gray_lbl)
            suspect = []
            all_gray = []
            for gid, sl in enumerate(objects, 1):
                if sl is None:
                    continue
                r0, r1 = max(0, sl[0].start - 1), min(self.ny, sl[0].stop + 1)
                c0, c1 = max(0, sl[1].start - 1), min(self.nx, sl[1].stop + 1)
                g_sub = gray_lbl[r0:r1, c0:c1] == gid
                touch = ndimage.binary_dilation(g_sub, struct4) & ~g_sub
                adj_cores = np.unique(core_lbl[r0:r1, c0:c1][touch])
                adj_cores = adj_cores[adj_cores > 0]
                if self.has_vector:
                    # With vectors, adjudicate genuine bridges and isolated
                    # all-gray copper; a one-core anti-alias border is benign.
                    if adj_cores.size != 1:
                        suspect.append(gid)
                else:
                    if adj_cores.size >= 2:
                        suspect.append(gid)
                    elif adj_cores.size == 0:
                        all_gray.append(gid)
            if self.has_vector:
                if suspect:
                    layer = gerber_layers[k]
                    thin = None
                    try:
                        thin = layer.thinnest_feature_mm()
                    except Exception:
                        thin = None
                    self._resolve_gerber_gray_bridges(
                        k, gray_lbl, suspect, layer, board_box, rings_mm, npth, thin
                    )
                # No vector: handled below.
            else:
                for gid in sorted(suspect):
                    self._block_raw_gray_bridge(k, gray_lbl, gid)
                for gid in sorted(all_gray):
                    self._mark_all_gray_unverified(k, gray_lbl, gid)
        # Vectorless all-gray components with a single core are ordinary
        # anti-alias borders and remain connected without a conflict.

    def _mark_subresolution_regions(self, k, layer):
        """Flag region gaps narrower than two 4x sub-pixels.

        ``Layer.thinnest_feature_mm`` counts strokes and flashes only; region
        polygons have no single width.  Their separation is measured here so
        a 0.02 mm region gap at a 0.10 mm raster cannot silently pass as solid
        copper just because the coarse 4x samples missed it.
        """
        if getattr(layer, 'negative', False):
            return
        polys = []
        for kind, dark, args in getattr(layer, 'ops', ()):
            if kind != 'region' or not dark:
                continue
            pts = np.asarray(args, dtype=float)
            if pts.ndim == 2 and len(pts) >= 3:
                p = Polygon(pts)
                if p.is_valid and p.area > 0.0:
                    polys.append(p)
        if len(polys) < 2:
            return
        merged = unary_union(polys)
        comps = [g for g in getattr(merged, 'geoms', [merged]) if g.geom_type == 'Polygon' and g.area > 0.0]
        if len(comps) < 2:
            return
        limit = 0.5 * self.pitch
        tree = STRtree(comps)
        for a in range(len(comps)):
            for b in tree.query(comps[a].buffer(limit), predicate='intersects'):
                b = int(b)
                if b <= a:
                    continue
                d = comps[a].distance(comps[b])
                if not (0.0 < d < limit):
                    continue
                band = comps[a].buffer(limit).intersection(comps[b].buffer(limit))
                if band.is_empty:
                    continue
                # Mark raster pixels around the band conservatively; this is
                # local to the sub-resolution gap, not the whole layer.
                band = band.buffer(0.5 * self.pitch)
                x0, y0, x1, y1 = band.bounds
                c0 = max(0, int(math.floor((x0 - self.pitch) / self.pitch)))
                c1 = min(self.nx, int(math.ceil((x1 + self.pitch) / self.pitch)))
                r0 = max(0, int(math.floor((y0 - self.y_origin - self.pitch) / self.pitch)))
                r1 = min(self.ny, int(math.ceil((y1 - self.y_origin + self.pitch) / self.pitch)))
                if c1 <= c0 or r1 <= r0:
                    continue
                gx, gy = np.meshgrid(self.x[c0:c1], self.y[r0:r1])
                inside = shapely.contains_xy(band, gx, gy)
                if not np.any(inside):
                    # A sub-pixel band can miss all pixel centres; mark the
                    # pixel(s) nearest to its representative point.
                    px, py = band.representative_point().x, band.representative_point().y
                    ci = min(self.nx - 1, max(0, int(px / self.pitch)))
                    ri = min(self.ny - 1, max(0, int((py - self.y_origin) / self.pitch)))
                    self.unresolved_mask[k, ri, ci] = True
                    rep = (ri, ci)
                else:
                    self.unresolved_mask[k, r0:r1, c0:c1] |= inside
                    ir, ic = np.nonzero(inside)
                    rep = (r0 + int(ir[0]), c0 + int(ic[0]))
                self.conflicts.append(dict(
                    layer=k + 1, x_mm=float(self.x[rep[1]]), y_mm=float(self.y[rep[0]]),
                    kind='gerber_subresolution', unresolved=True,
                    pixel=(k, rep[0], rep[1]),
                    detail='Gerber 区域间隙低于 4x 分辨下限 (0.5 pixel)',
                ))

    def _block_raw_gray_bridge(self, k, gray_lbl, gid):
        gy, gx = np.nonzero(gray_lbl == gid)
        for r, c in zip(gy.tolist(), gx.tolist()):
            self._block_all_neighbours(k, r, c)
            self._mark_unresolved(k, r, c)
            self.conflicts.append(dict(
                layer=k + 1,
                x_mm=float(self.x[c]),
                y_mm=float(self.y[r]),
                kind='gray_bridge',
                unresolved=True,
                pixel=(k, r, c),
                detail='灰度边界像素疑似桥接多个铜岛且无矢量复核',
            ))

    def _mark_all_gray_unverified(self, k, gray_lbl, gid):
        gy, gx = np.nonzero(gray_lbl == gid)
        if not gy.size:
            return
        self.unresolved_mask[k][gray_lbl == gid] = True
        r, c = int(gy[0]), int(gx[0])
        self.conflicts.append(dict(
            layer=k + 1,
            x_mm=float(self.x[c]),
            y_mm=float(self.y[r]),
            kind='unverified_all_gray',
            unresolved=True,
            pixel=(k, r, c),
            detail='无255实心核的全灰连通块，无法几何区分细铜与灰桥',
        ))

    def _resolve_gerber_gray_bridges(self, k, gray_lbl, suspect, gerber_layer,
                                     board_box, rings_mm, npth, thin_mm):
        """Locally re-rasterize suspect gray clusters at 4x resolution."""
        from pcbthermal.gerber.raster import Window, rasterize
        struct4 = ndimage.generate_binary_structure(2, 1)
        suspect_mask = np.isin(gray_lbl, list(suspect))
        cluster_lbl, _ = ndimage.label(
            ndimage.binary_dilation(suspect_mask, np.ones((3, 3), dtype=bool), iterations=2),
            np.ones((3, 3), dtype=bool),
        )
        factor = 4
        sub_pix = self.pitch / factor
        bx0, _, _, by_top = board_box
        too_fine = thin_mm is not None and float(thin_mm) < 0.5 * self.pitch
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
                if too_fine:
                    self._mark_unresolved(k, r, c)
                    if not any(rec.get('kind') == 'gerber_subresolution' and
                               rec.get('pixel') == (k, r, c) for rec in self.conflicts):
                        self.conflicts.append(dict(
                            layer=k + 1, x_mm=float(self.x[c]), y_mm=float(self.y[r]),
                            kind='gerber_subresolution', unresolved=True, pixel=(k, r, c),
                            detail='Gerber 最细特征低于 4x 重光栅分辨下限',
                        ))
                block_lbl = fine_lbl[lr * factor:(lr + 1) * factor, lc * factor:(lc + 1) * factor]
                own_comps = np.unique(block_lbl[block_lbl > 0])
                if own_comps.size >= 2:
                    self.foil[k, r, c] = False
                    self.cut_pixels[k, r, c] = True
                    self._block_all_neighbours(k, r, c)
                    self._mark_unresolved(k, r, c)
                    self.conflicts.append(dict(
                        layer=k + 1, x_mm=float(self.x[c]), y_mm=float(self.y[r]),
                        kind='subpixel_gap', unresolved=True, pixel=(k, r, c),
                        detail='Gerber 4x 局部复核发现单像素内存在多个断开的铜岛',
                    ))
                    continue
                if own_comps.size == 0:
                    self.foil[k, r, c] = False
                    continue
                for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < self.ny and 0 <= nc < self.nx) or not self.foil[k, nr, nc]:
                        continue
                    lnr, lnc = nr - r0, nc - c0
                    if not (0 <= lnr < r1 - r0 and 0 <= lnc < c1 - c0):
                        continue
                    n_block = fine_lbl[lnr * factor:(lnr + 1) * factor, lnc * factor:(lnc + 1) * factor]
                    if dc == -1:
                        pair_ok = np.any((block_lbl[:, 0] > 0) & (block_lbl[:, 0] == n_block[:, -1]))
                        if not pair_ok:
                            self._block_x(k, r, nc)
                    elif dc == 1:
                        pair_ok = np.any((block_lbl[:, -1] > 0) & (block_lbl[:, -1] == n_block[:, 0]))
                        if not pair_ok:
                            self._block_x(k, r, c)
                    elif dr == -1:
                        pair_ok = np.any((block_lbl[0, :] > 0) & (block_lbl[0, :] == n_block[-1, :]))
                        if not pair_ok:
                            self._block_y(k, nr, c)
                    else:
                        pair_ok = np.any((block_lbl[-1, :] > 0) & (block_lbl[-1, :] == n_block[0, :]))
                        if not pair_ok:
                            self._block_y(k, r, c)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def of(cls, problem, artwork=None):
        source = copper.CopperSource.of(problem)
        return cls(problem, artwork=artwork) if source is not None else None

    def __init__(self, problem, artwork=None, *, inherited=None, vector_copper=None):
        artwork = artwork or {}
        source = copper.CopperSource.of(problem)
        if source is None:
            raise ValueError('RasterTopology requires imported copper')
        board = problem.board
        self.problem = problem
        self.source = source
        self.layers_count = board.layers
        self.width = board.width * 1000.0
        self.height = board.height * 1000.0
        self.pitch = source.pix * 1000.0
        shape = source.raster(source.layers[0]).shape
        self.ny, self.nx = int(shape[0]), int(shape[1])
        # Source rows are anchored at the board top, including any partial
        # last pixel. Reversing them does not align row 0 with the board base.
        self.y_origin = self.height - self.ny * self.pitch
        self.x = (np.arange(self.nx) + 0.5) * self.pitch
        self.y = self.height - (self.ny - np.arange(self.ny) - 0.5) * self.pitch
        raw = np.zeros((board.layers, self.ny, self.nx), dtype=np.uint8)
        for k in source.layers:
            raw[k] = source.raster(k)[::-1]
        self.raw = raw
        foil = raw >= 128
        rings = board.rings()
        rings_mm = tuple(np.asarray(r, dtype=float) * 1000.0 for r in rings) if rings else ()
        if rings_mm:
            for start in range(0, self.ny, 64):
                ys = self.y[start:start + 64]
                xx, yy = np.meshgrid(self.x, ys)
                on_board = points_in_rings(xx, yy, rings_mm)
                foil[:, start:start + len(ys)] &= on_board
        for x, y, diameter in artwork.get('non_plated', ()):
            self._drill(foil, x, y, diameter, require_hit=False)
        self.foil = foil
        self.blocked_x = np.zeros((board.layers, self.ny, max(self.nx - 1, 0)), dtype=bool)
        self.blocked_y = np.zeros((board.layers, max(self.ny - 1, 0), self.nx), dtype=bool)
        self.cut_blocked_x = np.zeros_like(self.blocked_x)
        self.cut_blocked_y = np.zeros_like(self.blocked_y)
        self.cut_pixels = np.zeros((board.layers, self.ny, self.nx), dtype=bool)
        self.unresolved_mask = np.zeros((board.layers, self.ny, self.nx), dtype=bool)
        self.conflicts = []
        self.spurious_connections_removed = 0
        self.source_layers = tuple(source.layers)
        if rings_mm:
            self._sever_ring_edges(self.foil, rings_mm)
        if inherited is None:
            self._apply_bridge_rules(artwork, rings_mm)
        else:
            # Preserve the original edge cuts even at the fine/coarse seam.
            parent, sampled = inherited
            scale = round(parent.pitch / self.pitch)
            if (scale not in (2, 4) or sampled.shape != (self.ny, self.nx) or
                    (self.ny, self.nx) != (scale*parent.ny, scale*parent.nx)):
                raise ValueError('Incompatible patch registration')
            for k in self.source_layers:
                for dst, src in ((self.blocked_x, parent.blocked_x),
                                 (self.cut_blocked_x, parent.cut_blocked_x)):
                    dst[k, :, scale-1::scale] = src[k].repeat(scale, axis=0)
                for dst, src in ((self.blocked_y, parent.blocked_y),
                                 (self.cut_blocked_y, parent.cut_blocked_y)):
                    dst[k, scale-1::scale] = src[k].repeat(scale, axis=1)
                for dst, src in ((self.cut_pixels, parent.cut_pixels),
                                 (self.unresolved_mask, parent.unresolved_mask)):
                    dst[k] = src[k].repeat(scale, axis=0).repeat(scale, axis=1)
                self.foil[k] &= ~self.cut_pixels[k]
            self._apply_bridge_rules(artwork, rings_mm, sampled=sampled)
        if vector_copper is not None and self.has_vector:
            from shapely.affinity import translate
            from signal_integrity.geometry_artwork import islands
            bounds = artwork['board_box_mm']
            for k, layer in enumerate(artwork['gerber_layers']):
                if not self.foil[k].any():
                    continue
                try:
                    parts = islands(layer, shapely_box(*bounds), Polygon(), draw=_foil_primitive)
                except (ValueError, shapely.errors.GEOSException) as exc:
                    raise ValueError(f'第 {k+1} 层无法核实铜皮间隙，请将特殊光圈转为标准区域轮廓') from exc
                metal = translate(shapely.MultiPolygon(parts), -bounds[0], -bounds[1])
                vector_copper[k] = metal
                self.spurious_connections_removed += cut_reentrant_gaps(
                    metal, self.x, self.y, self.foil[k], self.blocked_x[k], self.blocked_y[k],
                    unresolved=self.unresolved_mask[k],
                    cuts=(self.cut_pixels[k], self.cut_blocked_x[k], self.cut_blocked_y[k]))
        self.labels = self._labels_from_foil(self.foil)
        self.has_vector = bool(artwork.get('gerber_layers') and artwork.get('board_box_mm') is not None and
                               len(artwork.get('gerber_layers')) == board.layers)
        signature = hashlib.blake2b(digest_size=16)
        for arr in (self.raw, self.foil, self.blocked_x, self.blocked_y,
                    self.unresolved_mask, self.cut_pixels):
            signature.update(np.ascontiguousarray(arr).tobytes())
        self.signature = signature.hexdigest()

    # ------------------------------------------------------------------
    # Thermal-face integration
    # ------------------------------------------------------------------
    def face_crossing_widths(self, mesh):
        """Length (m) of allowed same-island copper crossing every mesh face.

        ``mesh.faces`` follows interfaces.py: i is the coarse (or first) leaf,
        j the fine leaf, axis the normal axis.  The shared face spans leaf j.
        Blocked and different-island raster intervals contribute exactly zero;
        the remaining intervals keep their exact overlap length.
        """
        kernels = getattr(mesh, 'raster_kernels', None)
        if kernels is not None:
            try:
                return kernels.widths(self, mesh)
            except MemoryError as exc:
                raise ValueError('共享边铜宽计算超出内存预算') from exc
            except (ValueError, OSError) as exc:
                kernels.log['widths_fallback'] = type(exc).__name__
        fi, fj, faxis = np.asarray(mesh.faces, dtype=np.intp).T
        n = len(fi)
        out = np.zeros((self.layers, n), dtype=float)
        if not n:
            return out
        p = self.pitch * 1e-3
        origin = mesh.origin
        size = mesh.size
        pitch = mesh.pitch
        axis = faxis
        a0 = axis == 0
        a1 = axis == 1
        normal_coord = np.maximum(origin[fi, axis], origin[fj, axis]) * pitch[axis]
        tangential = 1 - axis
        lo_t = origin[fj, tangential] * pitch[tangential]
        width_t = size[fj] * pitch[tangential]
        tol = 1e-7 * p
        # Shift only the Y component before both alignment and integration.
        y_origin_m = self.y_origin * 1e-3
        normal_coord[a1] -= y_origin_m
        lo_t[a0] -= y_origin_m
        units_n = normal_coord / p
        units_lo = lo_t / p
        aligned_n = np.abs(units_n - np.rint(units_n)) * p <= tol
        aligned = aligned_n & (np.abs(units_lo - np.rint(units_lo)) * p <= tol)
        one = aligned & (np.abs(width_t - p) <= tol)

        # A wider grid-aligned face crosses a run of raster edges. Group by
        # the actual clipped span, keeping gathers bounded even for long
        # runs. Transpose Y faces so both orientations use [tangent, normal].
        wide = aligned & (width_t > 1.5*p)
        if wide.any():
            wide &= np.abs(width_t - np.rint(width_t / p)*p) <= tol
            pixel_budget = 1 << 17
            for a, selected, nt, nn in ((0, a0, self.ny, self.nx), (1, a1, self.nx, self.ny)):
                faces = np.flatnonzero(wide & selected)
                for start in range(0, len(faces), 32768):
                    ids = faces[start:start + 32768]
                    normal = np.rint(units_n[ids]).astype(np.intp)
                    t0, t1 = units_lo[ids], (lo_t[ids] + width_t[ids]) / p
                    lo = np.clip(np.floor(t0 + 1e-12), 0, nt).astype(np.intp)
                    hi = np.clip(np.ceil(t1 - 1e-12), 0, nt).astype(np.intp)
                    lengths = np.where((normal > 0) & (normal < nn), hi - lo, 0)
                    # Huge individual runs retain the streaming scalar path.
                    wide[ids[lengths > pixel_budget]] = False
                    for length in np.unique(lengths):
                        if not 0 < length <= pixel_budget:
                            continue
                        group = np.flatnonzero(lengths == length)
                        batch = pixel_budget // length
                        for first in range(0, len(group), batch):
                            g = group[first:first + batch]
                            u = normal[g, None]
                            v = lo[g, None] + np.arange(length)
                            # Keep original endpoint roundoff and add in pixel
                            # order, including any partial edge intervals.
                            span = np.minimum(t1[g, None], v + 1.) - np.maximum(t0[g, None], v)
                            np.maximum(span, 0., out=span)
                            for k in range(self.layers):
                                lab = self.labels[k] if a == 0 else self.labels[k].T
                                blocked = self.blocked_x[k] if a == 0 else self.blocked_y[k].T
                                left = lab[v, u - 1]
                                allow = (left > 0) & (left == lab[v, u]) & ~blocked[v, u - 1]
                                values = np.where(allow, span, 0.)
                                np.add.accumulate(values, axis=1, out=values)
                                out[k, ids[g]] = values[:, -1] * p
        other = np.flatnonzero(~(one | wide))
        for k in range(self.layers):
            lab = self.labels[k]
            bx = self.blocked_x[k]
            by = self.blocked_y[k]
            # Fast path: faces exactly one native pixel wide and grid-aligned.
            sel = one & a0
            if np.any(sel):
                ids = np.flatnonzero(sel)
                row = np.rint(units_lo[ids]).astype(np.intp)
                col = np.rint(units_n[ids]).astype(np.intp)
                valid = (row >= 0) & (row < self.ny) & (col > 0) & (col < self.nx)
                if np.any(valid):
                    v = np.flatnonzero(valid)
                    r, c = row[v], col[v]
                    left = lab[r, c - 1]
                    right = lab[r, c]
                    allow = (left > 0) & (left == right) & ~bx[r, c - 1]
                    out[k, ids[v]] = np.where(allow, width_t[ids[v]], 0.0)
            sel = one & a1
            if np.any(sel):
                ids = np.flatnonzero(sel)
                col = np.rint(units_lo[ids]).astype(np.intp)
                row = np.rint(units_n[ids]).astype(np.intp)
                valid = (row > 0) & (row < self.ny) & (col >= 0) & (col < self.nx)
                if np.any(valid):
                    v = np.flatnonzero(valid)
                    r, c = row[v], col[v]
                    lower = lab[r - 1, c]
                    upper = lab[r, c]
                    allow = (lower > 0) & (lower == upper) & ~by[r - 1, c]
                    out[k, ids[v]] = np.where(allow, width_t[ids[v]], 0.0)
            # General path for unaligned faces and oversized runs.
            for f in other.tolist():
                a = int(axis[f])
                if a == 0:
                    u = units_n[f]
                    ci = int(round(u))
                    on_boundary = abs(u - ci) * p <= tol
                    if on_boundary:
                        c_left, c_right = ci - 1, ci
                        x_block = ci - 1
                    else:
                        c_left = c_right = int(math.floor(u))
                        x_block = None
                    t0, t1 = units_lo[f], (lo_t[f] + width_t[f]) / p
                    r_lo = max(0, int(math.floor(t0 + 1e-12)))
                    r_hi = min(self.ny, int(math.ceil(t1 - 1e-12)))
                    total = 0.0
                    for r in range(r_lo, r_hi):
                        if not (0 <= r < self.ny):
                            continue
                        if c_left < 0 or c_right >= self.nx:
                            continue
                        left, right = lab[r, c_left], lab[r, c_right]
                        if left <= 0 or left != right:
                            continue
                        if x_block is not None and not (0 <= x_block < self.nx - 1 and not bx[r, x_block]):
                            continue
                        overlap = min(t1, r + 1.0) - max(t0, float(r))
                        if overlap > 0.0:
                            total += overlap
                    out[k, f] = total * p
                else:
                    v = units_n[f]
                    ri = int(round(v))
                    on_boundary = abs(v - ri) * p <= tol
                    if on_boundary:
                        r_lower, r_upper = ri - 1, ri
                        y_block = ri - 1
                    else:
                        r_lower = r_upper = int(math.floor(v))
                        y_block = None
                    t0, t1 = units_lo[f], (lo_t[f] + width_t[f]) / p
                    c_lo = max(0, int(math.floor(t0 + 1e-12)))
                    c_hi = min(self.nx, int(math.ceil(t1 - 1e-12)))
                    total = 0.0
                    for c in range(c_lo, c_hi):
                        if r_lower < 0 or r_upper >= self.ny:
                            continue
                        if not (0 <= c < self.nx):
                            continue
                        lower, upper = lab[r_lower, c], lab[r_upper, c]
                        if lower <= 0 or lower != upper:
                            continue
                        if y_block is not None and not (0 <= y_block < self.ny - 1 and not by[y_block, c]):
                            continue
                        overlap = min(t1, c + 1.0) - max(t0, float(c))
                        if overlap > 0.0:
                            total += overlap
                    out[k, f] = total * p
        return out

    def refinement_targets(self, step_base_mm, width_mm, height_mm, max_levels=2):
        """Extra local refinement levels per base cell (raster R1-R4).

        R1: a base cell contains >=2 copper island labels.
        R2: it contains a blocked edge or an unresolved pixel.
        R3/R4: copper and empty pixels share a cell (boundary or narrow slot).
        """
        nx_b = max(1, int(math.ceil(width_mm / step_base_mm - 1e-10)))
        ny_b = max(1, int(math.ceil(height_mm / step_base_mm - 1e-10)))
        target = np.zeros((ny_b, nx_b), dtype=np.uint8)
        if max_levels <= 0:
            return target
        xs, ys = self.pixel_centres()
        bc = np.clip((xs / step_base_mm).astype(np.intp), 0, nx_b - 1)
        br = np.clip((ys / step_base_mm).astype(np.intp), 0, ny_b - 1)
        if not bc.size or not br.size:
            return target

        # Centre bins are monotone but can skip cells. Reduce contiguous runs,
        # not nominal pixel blocks: this also retains clipped/partial end bins.
        cols = np.r_[0, np.flatnonzero(bc[1:] != bc[:-1]) + 1]
        rows = np.r_[0, np.flatnonzero(br[1:] != br[:-1]) + 1, self.ny]
        limits = np.iinfo(self.labels.dtype)
        single = cols.size == self.nx and rows.size == self.ny + 1
        stripe_rows = max(1, (1 << 19) // self.nx)  # 2 MiB per int32 input stripe

        def grouped(op, values, starts):
            if cols.size != self.nx:
                values = op.reduceat(values, cols, axis=1)
            if starts.size != values.shape[0]:
                values = op.reduceat(values, starts, axis=0)
            return values

        for k, foil in enumerate(self.foil):
            if not foil.any():
                continue
            bx, by, unresolved = self.blocked_x[k], self.blocked_y[k], self.unresolved_mask[k]
            has_r2 = bx.any() or by.any() or unresolved.any()
            if single and not has_r2:
                continue
            # Bound scratch space by a stripe of complete cell rows. A stripe
            # may be taller than the budget only for a single very large cell.
            group = 0
            while group < rows.size - 1:
                start = rows[group]
                limit = start + stripe_rows
                end = max(group + 1, rows.searchsorted(limit, side='right') - 1)
                stop = rows[end]
                starts = rows[group:end] - start
                ids = np.ix_(br[rows[group:end]], bc[cols])
                level = target[ids]
                group = end
                if not single:
                    metal = foil[start:stop]
                    labels = self.labels[k, start:stop]
                    # Only pixels selected by the original foil mask count.
                    # Empty groups have lo > hi, one label lo == hi, R1 lo < hi.
                    lo = grouped(np.minimum, np.where(metal, labels, limits.max), starts)
                    hi = grouped(np.maximum, np.where(metal, labels, limits.min), starts)
                    cut = (lo <= hi) & ~grouped(np.logical_and, metal, starts)
                    np.maximum(level, cut, out=level)
                    level[lo < hi] = 2
                if has_r2:
                    # Mark both endpoints, including edges crossing a stripe.
                    marked = unresolved[start:stop].copy()
                    marked[:, :-1] |= bx[start:stop]
                    marked[:, 1:] |= bx[start:stop]
                    lower = by[start:stop]
                    upper = by[max(0, start - 1):stop - 1]
                    marked[:len(lower)] |= lower
                    marked[len(marked) - len(upper):] |= upper
                    level[grouped(np.logical_or, marked, starts)] = 2
                target[ids] = level
        np.clip(target, 0, int(max_levels), out=target)
        return target

    def topology_seed(self, step_base_mm, width_mm, height_mm):
        """Base cells that must resolve to native pixels for a correct face graph.

        This is deliberately separate from the extra-level R1-R4 targets: even
        while the production ``source.pix`` lock is active, a leaf coarser than
        one raster pixel would hide a blocked edge or an unresolved pixel.
        """
        nx_b = max(1, int(math.ceil(width_mm / step_base_mm - 1e-10)))
        ny_b = max(1, int(math.ceil(height_mm / step_base_mm - 1e-10)))
        seed = np.zeros((ny_b, nx_b), dtype=bool)
        xs, ys = self.pixel_centres()
        bc = np.clip((xs / step_base_mm).astype(np.intp), 0, nx_b - 1)
        br = np.clip((ys / step_base_mm).astype(np.intp), 0, ny_b - 1)
        for k in range(self.layers):
            er, ec = np.nonzero(self.blocked_x[k])
            if er.size:
                seed[br[er], bc[ec]] = True
                seed[br[er], bc[np.minimum(ec + 1, self.nx - 1)]] = True
            er, ec = np.nonzero(self.blocked_y[k])
            if er.size:
                seed[br[er], bc[ec]] = True
                seed[br[np.minimum(er + 1, self.ny - 1)], bc[ec]] = True
            ur, uc = np.nonzero(self.unresolved_mask[k])
            if ur.size:
                seed[br[ur], bc[uc]] = True
        return seed

    def residual_multi_island(self, mesh):
        """Number of thermal leaves still containing >=2 positive copper labels."""
        kernels = getattr(mesh, 'raster_kernels', None)
        if kernels is not None:
            try:
                return kernels.islands(self, mesh)
            except MemoryError as exc:
                raise ValueError('铜岛检查可用空间不足，无法安全准备热网格') from exc
            except (ValueError, OSError) as exc:
                kernels.log['islands_fallback'] = type(exc).__name__
        origin = mesh.origin
        size = mesh.size
        y_origin_m = self.y_origin * 1e-3
        pitch = mesh.pitch
        pixel = self.pitch * 1e-3
        sentinel = np.iinfo(self.labels.dtype).max
        leaf_batch = 1 << 16
        pixel_batch = 1 << 19  # 2 MiB per gathered int32 block
        count = 0
        for first in range(0, len(size), leaf_batch):
            # Preserve the original full-pixel inclusion rule, including its
            # tolerance, before grouping rectangles by actual clipped shape.
            offset = origin[first:first + leaf_batch]
            side = size[first:first + leaf_batch]
            x, y = offset.T
            c0 = np.maximum(0, np.ceil(x * pitch[0] / pixel - 1e-9).astype(np.intp))
            c1 = np.minimum(self.nx, np.floor((x + side) * pitch[0] / pixel + 1e-9).astype(np.intp))
            r0 = np.maximum(0, np.ceil((y * pitch[1] - y_origin_m) / pixel - 1e-9).astype(np.intp))
            r1 = np.minimum(self.ny, np.floor(((y + side) * pitch[1] - y_origin_m) / pixel + 1e-9).astype(np.intp))
            h, w = r1 - r0, c1 - c0
            valid = np.flatnonzero((h > 0) & (w > 0) & ((h > 1) | (w > 1)))
            if not valid.size:
                continue
            shape = h[valid] * (self.nx + 1) + w[valid]
            order = np.argsort(shape, kind='stable')
            keys = shape[order]
            groups = np.flatnonzero(keys[1:] != keys[:-1]) + 1
            for ids in np.split(valid[order], groups):
                nr, nc = h[ids[0]], w[ids[0]]
                # Keep a single very large leaf as a view, without a large
                # integer gather or materializing a list of positive pixels.
                if nr * nc > pixel_batch:
                    for i in ids:
                        for labels in self.labels:
                            part = labels[r0[i]:r1[i], c0[i]:c1[i]]
                            if part.max() > part.min(where=part > 0, initial=sentinel):
                                count += 1
                                break
                    continue
                batch = pixel_batch // (nr * nc)
                for j in range(0, len(ids), batch):
                    leaves = ids[j:j + batch]
                    rr = r0[leaves, None, None] + np.arange(nr)[None, :, None]
                    cc = c0[leaves, None, None] + np.arange(nc)[None, None, :]
                    multi = np.zeros(leaves.size, dtype=bool)
                    for labels in self.labels:
                        # Advanced indexing copies; never mutate topology labels.
                        block = labels[rr, cc].reshape(leaves.size, -1)
                        hi = block.max(axis=1)
                        block[block <= 0] = sentinel
                        multi |= hi > block.min(axis=1)
                        if multi.all():
                            break
                    count += int(np.count_nonzero(multi))
        return count


def inherited_cut_mask(topology, coverage, x0_mm, y0_mm, pix_mm, layer):
    """Apply the main topology's topology cuts to a local top-down coverage.

    ``coverage`` is modified in place; its rows run top-down over a local
    window whose lower-left board coordinate is (x0_mm, y0_mm).  A narrow
    strip along every main blocked edge is cleared so the finer local raster
    cannot silently bridge a decision the main topology made.
    """
    if topology is None or coverage.size == 0:
        return coverage
    rows, cols = coverage.shape
    x = x0_mm + (np.arange(cols) + 0.5) * pix_mm
    y = y0_mm + (rows - np.arange(rows) - 0.5) * pix_mm
    # Both axes increase in this view. Keep the original coordinate arithmetic
    # so a centre on a threshold rounds exactly as in the full-grid predicates.
    axes = (x, (y - topology.y_origin)[::-1])
    bottom_up = coverage[::-1]
    p = topology.pitch
    half = 0.5 * p
    cut = topology.cut_pixels[layer]

    def candidates(axis, count):
        # A full pitch of padding conservatively encloses all half-pitch cuts.
        indices = range(count)
        return slice(bisect_left(indices, axis[0], key=lambda i: (i + 1) * p + p),
                     bisect_right(indices, axis[-1], key=lambda i: i * p - p))

    sx = candidates(axes[0], cut.shape[1])
    sy = candidates(axes[1], cut.shape[0])

    @cache
    def span(dim, i, kind):
        axis = axes[dim]
        end = (i + 1) * p
        if kind == 'edge':
            # abs(coord - end) <= half. Moving half to the other side
            # of the subtraction can change inclusion by one pixel.
            def distance(coord):
                return coord - end
            return slice(bisect_left(axis, -half, key=distance),
                         bisect_right(axis, half, key=distance))
        lo, hi = i * p - half, end + half
        if kind == 'open':
            return slice(bisect_right(axis, lo), bisect_left(axis, hi))
        return slice(bisect_left(axis, lo), bisect_right(axis, hi))

    # Every cut is a Cartesian product of two contiguous spans. Reuse the
    # spans along long barriers without allocating any local 2D work arrays.
    for mask, x_kind, y_kind in ((cut, 'open', 'open'),
                                 (topology.cut_blocked_x[layer], 'edge', 'closed'),
                                 (topology.cut_blocked_y[layer], 'closed', 'edge')):
        rr, cc = np.nonzero(mask[sy, sx])
        for r, c in zip(rr.tolist(), cc.tolist()):
            bottom_up[span(1, sy.start + r, y_kind), span(0, sx.start + c, x_kind)] = 0
    return coverage
