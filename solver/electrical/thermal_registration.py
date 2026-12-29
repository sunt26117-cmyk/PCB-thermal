"""Cross-resolution checks shared by the solver and V24."""
import math
import numpy as np
from scipy.ndimage import binary_dilation

from .topology import rectangle


def _match_layer(a, b, mask, unresolved, scale, layer, require):
    """Keep only selected island pairs. Validate the reverse relation in a second pass."""
    rows = max(1, min(64, (1 << 18) // (b.shape[1]*scale)))
    selected = set()
    for start in range(0, len(a), rows):
        band = slice(start, start+rows)
        selected.update(np.unique(a[band][mask[band]]).tolist())
    if not selected:
        return {}
    require(min(selected) > 0, 'selected network outside corrected foil')
    labels = np.asarray(sorted(selected), dtype=a.dtype)
    split = f'L{layer} selected network island split or missing at thermal resolution'
    merge = f'L{layer} selected network thermal island bridges distinct DC islands'
    forward = {}
    stride = int(b.max())+1
    for start in range(0, len(a), rows):
        band = a[start:start+rows]
        # Include the entire pre-drill island, even beyond the selected mask.
        live = np.isin(band, labels)
        if not live.any():
            continue
        for y in range(scale):
            for x in range(scale):
                sub = b[start*scale+y:(start+len(band))*scale:scale, x::scale]
                common = live & (sub > 0)
                keys = band[common].astype(np.int64)*stride + sub[common]
                for key in np.unique(keys):
                    left, right = divmod(int(key), stride)
                    require(forward.setdefault(left, right) == right, split)
    require(len(forward) == len(selected), split)
    require(len(set(forward.values())) == len(forward), merge)
    targets = np.asarray(list(forward.values()), dtype=b.dtype)
    for start in range(0, len(a), rows):
        band = a[start:start+rows]
        lo, hi = start*scale, (start+len(band))*scale
        # Include a one-pixel halo for unresolved neighbours across bands.
        edge = max(0, lo-1)
        active = np.isin(b[edge:hi+1], targets)
        own = slice(lo-edge, hi-edge)
        touched = active[own].reshape(len(band), scale, band.shape[1], scale).any(axis=(1, 3))
        # An unrelated DC island may touch the target many bands before
        # the first selected pixel. Checking only forward pairs misses it.
        others = band[touched & (band > 0)]
        require(np.isin(others, labels).all(), merge)
        if unresolved[lo:hi].any():
            require(not np.any(binary_dilation(active)[own] & unresolved[lo:hi]),
                    f'L{layer} unresolved thermal copper at selected network')
    return forward


def _same_contact(region, expected):
    """Reject unexpected labels without retaining a whole large pad's islands."""
    remaining = expected.copy()
    rows = max(1, (1 << 18) // max(1, region.shape[1]))
    for start in range(0, len(region), rows):
        for label in np.unique(region[start:start+rows]):
            if label:
                if label not in expected:
                    return False
                remaining.discard(label)
    return not remaining


def check_connectivity(circuit, thermal, require, *, scales=(1, 2)):
    """Match corrected four-neighbour foil islands touching selected network before drilling.

    Do not compare numeric label IDs between grids. A split or merge, including
    a link to copper outside selected network, invalidates the comparison. Check plated rim
    contacts on the same physical layers separately after matching the islands.
    """
    dc = circuit.topology
    original = dc.raster_topology
    scale = round(dc.pitch / thermal.pitch)
    require(scale in scales and math.isclose(dc.pitch, scale*thermal.pitch)
            and (thermal.layers, thermal.ny, thermal.nx) == (dc.layers, dc.ny*scale, dc.nx*scale)
            and abs(original.y_origin-thermal.y_origin) < 1e-9, 'Raster registration mismatch')
    if thermal is original:
        return dict(scale=1, selected_vias=len(circuit.selected))
    matched = {}
    for k, (a, b) in enumerate(zip(original.labels, thermal.labels, strict=True)):
        matched.update(_match_layer(a, b, circuit.mask[k], thermal.unresolved_mask[k], scale, k+1, require))
    via_ports = {}
    for index, p in enumerate(circuit.cfg['ports'], 1):
        k, iy, ix = dc.contact(p)[1]
        name = p.get('name') or f'port {index}'
        contact = np.unique(original.labels[k, iy, ix])
        require(all(int(i) in matched for i in contact), f'{name} outside selected network')
        expected = {matched[int(i)] for i in contact}
        if 'via_index' in p:
            # dc.contact has validated the index and the requested rim layer.
            via_ports.setdefault(int(float(p['via_index'])), []).append((k, expected, name))
            continue
        _, x, y, w, h = rectangle(p, dc.layers, dc.width, dc.height)
        sx = thermal._span(thermal.x, x, w)
        sy = thermal._span(thermal.y, y, h)
        require(_same_contact(thermal.labels[k, sy, sx], expected), f'{name} contact changed across rasters')
    selected_targets = set(matched.values())
    selected_vias = set(circuit.selected)
    for i, (v, rim) in enumerate(zip(dc.problem.vias, dc.rims, strict=True)):
        x, y, diameter = v.x*1000, v.y*1000, v.diameter*1000
        sx = thermal._span(thermal.x, x, diameter+4*thermal.pitch)
        sy = thermal._span(thermal.y, y, diameter+4*thermal.pitch)
        disk = ((thermal.x[sx][None, :]-x)**2 + (thermal.y[sy][:, None]-y)**2 <= (diameter/2)**2)
        fine_rim = thermal.labels[:, sy, sx][:, binary_dilation(disk) & ~disk]
        for layer, targets, name in via_ports.get(i, ()):
            require(_same_contact(fine_rim[layer:layer+1], targets),
                    f'{name} PTH {i} L{layer+1} contact changed across rasters')
        old = original.labels[:, rim[0], rim[1]]
        expected = {matched[int(j)] for j in np.unique(old) if j in matched}
        if expected or not selected_targets.isdisjoint(fine_rim.flat):
            require(i in selected_vias and _same_contact(fine_rim, expected),
                    f'PTH {i} selected network rim connectivity changed')
    return dict(scale=scale, selected_vias=len(circuit.selected), matched_islands=len(matched))
