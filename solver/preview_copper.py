"""Compact board-local copper rings for display. The raster importer stays authoritative on fallback."""
import base64
from functools import lru_cache
import json

import numpy as np


def _encode(pieces, origin, limit):
    rings = [r for p in pieces for r in (p.exterior, *p.interiors)]
    sizes = [len(r.coords)-1 for r in rings]
    count = sum(sizes)
    if count > limit:
        return None, 0
    xy = np.empty((count, 2), dtype='<f4')
    offset = 0
    for ring, length in zip(rings, sizes):
        xy[offset:offset+length] = np.asarray(ring.coords)[:-1] - origin
        offset += length
    return dict(rings=sizes, xy=base64.b64encode(xy.tobytes()).decode('ascii')), count


@lru_cache(maxsize=1)
def layers_for_preview(layers, bounds, edge_text, drill_text, plated):
    """Reuse parsed Gerber layers across redraws. A layer is complete or absent."""
    try:
        import shapely as s
        from intake import combined_drills
        from pcbthermal import gerber
        from signal_integrity.geometry_artwork import islands, polygons, QUADRANTS
    except ImportError:
        return None
    # Bound expensive constructive geometry before expanding flashes and drills.
    if sum(len(layer.ops) for layer in layers) > 35000:
        return None
    try:
        polys = gerber.read_outline(edge_text).polygons if edge_text else []
        domain = (s.union_all([s.Polygon(p.outer, p.holes) for p in polys])
                  if polys else s.box(*bounds))
        if not domain.is_valid or domain.is_empty:
            return None
        files = combined_drills(json.loads(drill_text), plated, layers, []) if drill_text else []
        holes = [h for f in files for h in f.holes]
        if len(holes) > 4000:
            return None
        openings = [(s.LineString(h.centreline) if h.is_slot else s.Point(h.x, h.y))
                    .buffer(h.diameter/2, quad_segs=QUADRANTS) for h in holes]
        cut = s.union_all(openings)
        origin = np.asarray(bounds[:2])
        board, board_points = _encode(polygons(domain.difference(cut)), origin, 300000)
    except (ValueError, s.errors.GEOSException):
        return None
    remaining = 600000 - board_points
    results = []
    for layer in layers:
        item = None
        operations = sum(len(args) if kind == 'region' else 96 for kind, _, args in layer.ops)
        if remaining and operations <= 900000:
            try:
                metal = islands(layer, domain, cut)
                item, n = _encode(metal, origin, min(remaining, 300000))
                remaining -= n
            except (ValueError, s.errors.GEOSException):
                pass  # Unsupported apertures and ambiguous contours retain raster coverage.
        results.append(item)
    return (results, board) if any(item is not None for item in results) else None
