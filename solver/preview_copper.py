"""Compact board-local copper rings for display. The raster importer stays authoritative on fallback."""
import base64
from functools import lru_cache
import json
from types import SimpleNamespace

import numpy as np


def _paths(ops):
    """Round strokes along a continuous path share end caps. Never bridge a move."""
    i = 0
    while i < len(ops):
        op = ops[i]
        i += 1
        kind, dark, args = op
        if kind != 'stroke' or args[0].kind != 'C' or len(args[0].p) != 1:
            yield op
            continue
        diameter = args[0].p[0]
        points = [args[1:3], args[3:5]]
        # Bound individual buffers, including self-intersecting polylines.
        while i < len(ops) and len(points) < 256:
            k, polarity, nxt = ops[i]
            if (k != 'stroke' or polarity != dark or nxt[0].kind != 'C' or
                    nxt[0].p != args[0].p or nxt[1:3] != points[-1]):
                break
            points.append(nxt[3:5])
            i += 1
        yield ('path', dark, (diameter, points)) if len(points) > 2 else op


def _display_layer(layer, max_shapes, quadrants):
    """Budget constructive geometry before building it. Keep source ops immutable."""
    ops = []
    remaining = 900000
    for op in _paths(layer.ops):
        kind, _, args = op
        if len(ops) >= max_shapes:
            return None
        if kind == 'region':
            remaining -= len(args)
        elif kind == 'path':
            # Two caps and up to a half-circle of joins per turn.
            remaining -= 4*quadrants + (2*quadrants + 4)*(len(args[1])-1)
        elif kind == 'flash' and args[0].kind == 'M':
            for part in args[0].macro:
                shape, *params = part['vector']
                if shape == 'outline':
                    remaining -= len(params[0])
                else:
                    remaining -= (8 if shape == 'thermal' else 4)*quadrants
                if remaining < 0:
                    return None
        else:
            remaining -= 4*quadrants
        if remaining < 0:
            return None
        ops.append(op)
    return SimpleNamespace(ops=ops, negative=layer.negative, attributes=layer.attributes)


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
        from pcbthermal.raster_topology import _foil_primitive
        from signal_integrity.geometry_artwork import islands, polygons, QUADRANTS
    except ImportError:
        return None

    def draw(op):
        if op[0] == 'path':
            diameter, points = op[2]
            return s.LineString(points).buffer(diameter/2, quad_segs=QUADRANTS)
        # Reuse the importer's aperture-local macro erasures and rotations.
        return _foil_primitive(op)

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
    shapes = 35000
    results = []
    for layer in layers:
        item = None
        display = _display_layer(layer, shapes, QUADRANTS) if remaining and shapes else None
        if display is not None:
            shapes -= len(display.ops)
            try:
                metal = islands(display, domain, cut, draw=draw)
                item, n = _encode(metal, origin, min(remaining, 300000))
                remaining -= n
            except (ValueError, s.errors.GEOSException):
                pass  # Unsupported apertures and ambiguous contours retain raster coverage.
        results.append(item)
    return (results, board) if any(item is not None for item in results) else None
