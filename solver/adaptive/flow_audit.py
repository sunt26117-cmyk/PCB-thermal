"""Optional isolated-hole halo trial and heat transfer from assembled barrel strips."""
import numpy as np
import shapely as s
from scipy.spatial import cKDTree


def relaxed_vias(case, pitch, preset, cfg, protected):
    """Original via IDs eligible to omit only their background refinement request.

    Distances are in mm. A candidate must be a small, round plated drill,
    isolated from other cuts and footprints, with a continuous circumferential
    copper collar on every layer. These conservative trial distances are not a
    physical bound on steady heat transfer.
    """
    if preset != 'balanced' or not case.vias:
        return set()
    denied = set(case.driven_vias)
    for net in [cfg, *(cfg.get('additional_networks') or ())]:
        denied.update(p['via_index'] for p in net.get('ports') or () if 'via_index' in p)

    footprints = s.STRtree([g for g in protected if not g.is_empty])
    parts = s.get_parts(case.domain)
    rings = [ring for part in parts for ring in part.interiors]
    cuts = s.STRtree([s.Polygon(ring) for ring in rings])
    edges = s.STRtree([part.exterior for part in parts])
    holes = np.asarray(case.vias)
    centers = cKDTree(holes[:, :2])
    eligible = set()
    for n, (idx, (x, y, dia)) in enumerate(zip(case.via_indices, holes)):
        if idx in denied or dia > .6:
            continue
        center = s.Point(x, y)
        isolated = max(2., 6*pitch, 4*dia)
        remote = max(3., 8*pitch) + dia/2
        if (len(centers.query_ball_point((x, y), isolated)) != 1
                or len(footprints.query(center, predicate='dwithin', distance=remote))
                or len(edges.query(center, predicate='dwithin', distance=isolated))):
            continue
        nearby = cuts.query(center, predicate='dwithin', distance=isolated)
        if len(nearby) != 1:
            continue
        cut = cuts.geometries[nearby[0]]
        coords = np.asarray(cut.exterior.coords)[:-1]
        radii = np.linalg.norm(coords - holes[n, :2], axis=1)
        # Allow area-preserving rim compaction. Reject slots and exotic bores.
        if (len(coords) < 12 or not cut.contains(center) or np.ptp(radii) > 1.e-6
                or abs(radii.mean()-dia/2) > .025*dia/2):
            continue
        disk = center.buffer(dia/2 + min(.12, max(.06, pitch)), quad_segs=24)
        collar = disk.difference(cut)
        if all(collar.difference(metal).area <= 1.e-11 for metal in case.copper):
            eligible.add(idx)
    return eligible


def measure(system, theta, *, sink_rise=0.):
    """Signed top-to-bottom and absolute strip exchange on each physical cut.

    A strip bypassing non-contact layers crosses every intervening cut without
    injecting into those layers. Rankings use the largest single cut.
    """
    heat = system.heat
    t = np.asarray(theta, dtype=float)
    if t.shape != heat.C.shape or not np.isfinite(t).all():
        raise ValueError('Expected finite temperature rise on the thermal control mesh')
    ids = system.case.via_indices
    count = len(ids)
    if count and not heat.barrel_strips:
        raise ValueError('Barrel strip operators missing from the assembled thermal mesh')
    net = np.zeros((t.shape[0]-1, count))
    exchange = np.zeros_like(net)
    if heat.barrel_strips:
        field = t.ravel() if heat.prolong is None else heat.prolong @ t.ravel()
        for upper, lower, via, root_g, trace in heat.barrel_strips:
            watts = root_g * (trace @ field)
            net[upper:lower] += np.bincount(via, weights=watts, minlength=count)
            exchange[upper:lower] += np.bincount(via, weights=np.abs(watts), minlength=count)
    sections = [dict(upper_layer=i+1, lower_layer=i+2, net_W=float(n.sum()),
                     absolute_W=float(a.sum())) for i, (n, a) in enumerate(zip(net, exchange))]
    vias = [dict(via_index=int(idx), net_W=net[:,i].tolist(), absolute_W=exchange[:,i].tolist())
            for i, idx in enumerate(ids)]
    maximum = exchange.max(axis=0, initial=0.)
    top = [dict(via_index=int(ids[i]), upper_layer=int(exchange[:,i].argmax())+1,
                max_absolute_W=float(maximum[i])) for i in np.argsort(-maximum, kind='stable')[:10]
           if maximum[i] > 0.]
    # The same TIM goes to ambient on an open board and to the inner
    # shell on an enclosed board. Keep signed backflow if the wall is hotter.
    pads = float(heat.pad_g[0] @ t[0] + heat.pad_g[1] @ t[-1] - sink_rise*heat.pad_g.sum())
    return dict(sections=sections, vias=vias, top_vias=top, pad_W=pads)
