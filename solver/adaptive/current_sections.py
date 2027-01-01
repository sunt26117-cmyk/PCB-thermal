"""Bounded foil diagnostics on a solved, contact-conforming DC mesh.

Lengths are mm. A cut follows the normal to a candidate trace. Its endpoints
are the *first* boundaries of the original copper, including holes. Only the
corresponding cells of one edge-connected electrical network contribute.
"""
from collections import Counter
import math

import numpy as np
from scipy.spatial import cKDTree
import shapely as s


VERSION = 1
_WINDOW = .4


def _flow(xy, v, sheet):
    """j(p) = a + b * (p - xy[0])[::-1] in A/mm, b=0 on triangles."""
    p, q = xy[:, 1]-xy[:, 0], xy[:, -1]-xy[:, 0]
    u, w = v[:, 1]-v[:, 0], v[:, -1]-v[:, 0]
    factor = -sheet/(p[:, 0]*q[:, 1] - p[:, 1]*q[:, 0])
    a = factor[:, None]*np.c_[u*q[:, 1]-w*p[:, 1], w*p[:, 0]-u*q[:, 0]]
    b = factor*(v[:, 2]-v[:, 1]-w) if v.shape[1] == 4 else np.zeros(len(v))
    return a, b


def _distribution(left, right, length):
    """Exact absolute first and second moments and length-weighted P95.

    Each linear piece contributes a uniform distribution over its signed
    range, or a point mass for constant normal flux. Intersecting [-p,p]
    with that range handles a sign change inside a rectangle.
    """
    a, b = np.minimum(left, right), np.maximum(left, right)
    distance = b-a
    change = (a < 0) & (b > 0)
    first = .5*(abs(a)+abs(b))
    first[change] += a[change]*b[change]/distance[change]
    total = float(length @ first)
    second = float(length @ (a*a+a*b+b*b))/3
    if total <= 1.e-12 or second <= 1.e-24:
        return None
    low, high = 0., max(abs(a.min()), abs(b.max()))
    variable = distance > high*1.e-12
    denom = np.where(variable, distance, 1.)
    threshold = .95*length.sum()
    for _ in range(28):
        p = (low+high)*.5
        fraction = np.maximum(0., np.minimum(b, p)-np.maximum(a, -p))/denom
        if length @ np.where(variable, fraction, abs(a) <= p) < threshold:
            low = p
        else:
            high = p
    return total, total*total/second, float(high)*float(length.sum())/total


def _curve_window(net, cell, lower, upper):
    """Integrate sheet loss between a square and one circular-sided triangle."""
    from .hybrid_bores import clipped_integral
    mesh = net.mesh
    c = mesh.curves
    row = c.rows(np.array([cell]))[0]
    nodes = mesh.tri[cell, (c.side[row]+np.arange(3)) % 3]
    xy = mesh.xy[nodes]
    # An outward foil arc can leave a window containing all three vertices.
    # A clockwise drill side lies entirely inside its chord triangle.
    sag = 2*c.radius[row]*math.sin(c.sweep[row]/4)**2 if c.sweep[row] < 0 else 0.
    if np.all(xy >= lower+sag) and np.all(xy <= upper-sag):
        return net.foil_loss[cell]
    sheet = net.foil[cell]/net.foil_rho[cell]
    return sheet*clipped_integral(mesh, cell, lower, upper, voltage=net.voltage)


class _Contour:
    """Spatial index of the uncompressed, oriented edges of active islands."""
    def __init__(self, copper, points):
        parts = s.get_parts(copper)
        _, which = s.STRtree(parts).query(s.points(points), predicate='within')
        rings = s.get_rings(s.orient_polygons(parts[np.unique(which)]))
        xy, ring = s.get_coordinates(rings, return_index=True)
        valid = (np.diff(ring) == 0) & (np.diff(xy, axis=0) != 0.).any(axis=1)
        self.a, self.b = xy[:-1][valid], xy[1:][valid]
        self.ring = ring[:-1][valid]
        if not len(self.a):
            return
        self.tree = s.STRtree(s.linestrings(np.stack([self.a, self.b], axis=1)))
        self.extent = math.dist(copper.bounds[:2], copper.bounds[2:])

    def span(self, point, tangent):
        if not len(self.a):
            return None
        normal = np.array([-tangent[1], tangent[0]])
        # A bounded line avoids scanning an entire pour for a short bridge.
        for reach in (3., self.extent):
            edges = self.tree.query(s.LineString([point-reach*normal, point+reach*normal]))
            a, b = self.a[edges]-point, self.b[edges]-point
            x, y = a @ tangent, b @ tangent
            hit = (x < 0) != (y < 0)
            a, b, x, y = a[hit], b[hit], x[hit], y[hit]
            t = (a + (b-a)*(x/(x-y))[:, None]) @ normal
            if ((t < 0) & (t >= -reach)).any() and ((t > 0) & (t <= reach)).any():
                i = np.argmax(np.where(t < 0, t, -np.inf))
                j = np.argmin(np.where(t > 0, t, np.inf))
                # Copper lies to the left of every directed edge. Reject a
                # point in a void, even between two arms of this same net.
                if y[i] > x[i] and y[j] < x[j]:
                    return point+normal*((t[i]+t[j])*.5), float(t[j]-t[i])
                return None
        return None


class _Plane:
    def __init__(self, net, ids, copper):
        self.net, self.ids = net, ids
        self.centers = net.op.mean[ids] @ net.mesh.xy
        self.curved = None
        self.foil_sag = 0.
        if getattr(net.mesh, 'curves', None) is not None:
            from .hybrid_bores import curved_forward
            self.curved = np.zeros(len(net.op.areas), bool)
            self.curved[net.mesh.curves.cell] = True
            c = net.mesh.curves
            if c.foil is not None:
                self.foil_sag = float((2*c.radius[c.foil]*np.sin(c.sweep[c.foil]/4)**2).max(initial=0.))
            which = self.curved[ids]
            if which.any():
                basis = np.full((which.sum(), 3), 1./3.)
                self.centers[which] = curved_forward(net.mesh, ids[which], basis)[0]
        self.tree = cKDTree(self.centers)
        self.reach = 0.
        for start in range(0, len(ids), 32768):
            for _, nodes, _ in self._blocks(ids[start:start+32768]):
                size = np.ptp(net.mesh.xy[nodes], axis=1)
                self.reach = max(self.reach, float(np.hypot(*size.T).max()))
        # Both the mapped search centre and an extremum can lie off the chord.
        self.reach += 2*self.foil_sag
        self.tied = np.isin(net.groups[:net.n], np.r_[net.terminals, net.groups[net.vias.nodes].ravel()])
        # Sample both spatially distributed cells and hot cells. Bound CAD
        # indexing work independently of the number of inactive islands.
        loss = net.foil_loss[ids]
        hot = np.argpartition(loss, -min(len(ids), 128))[-128:]
        sample = np.r_[hot, np.arange(0, len(ids), max(1, len(ids)//256))]
        self.cad = _Contour(copper, self.centers[sample])

    def _blocks(self, ids, *, stiffness=False):
        first = 0
        for nodes, local in self.net.op.blocks:
            hit = ids[(ids >= first) & (ids < first+len(nodes))]
            if len(hit):
                yield hit, nodes[hit-first], local[hit-first] if stiffness else None
            first += len(nodes)

    def _near(self, xy, radius):
        return self.ids[self.tree.query_ball_point(xy, radius+self.reach)]

    def window(self, xy, side=_WINDOW):
        """Foil-only watts in an axis-aligned, fixed physical square."""
        net = self.net
        lower, upper = np.asarray(xy)-side/2, np.asarray(xy)+side/2
        box = s.box(*lower, *upper)
        watts = 0.
        for idx, nodes, _ in self._blocks(self._near(xy, side/math.sqrt(2))):
            coords = net.mesh.xy[nodes]
            if nodes.shape[1] == 3:
                lo, hi = coords.min(axis=1), coords.max(axis=1)
                keep = ((hi > lower) & (lo < upper)).all(axis=1)
                if self.curved is not None:
                    arcs = self.curved[idx]
                    # Include windows lying wholly in the segment between
                    # chord and arc, then clip against the actual mapping.
                    near = ((hi > lower-self.foil_sag) & (lo < upper+self.foil_sag)).all(axis=1)
                    for cell in idx[near & arcs & (net.foil_loss[idx] > 0.)]:
                        watts += _curve_window(net, cell, lower, upper)
                    keep &= ~arcs
                idx = idx[keep]
                area = s.area(s.intersection(s.polygons(coords[keep]), box))
                watts += area @ (net.foil_loss[idx]/net.op.areas[idx])
            else:
                lo, hi = np.maximum(coords[:, 0], lower), np.minimum(coords[:, 2], upper)
                width = np.maximum(hi-lo, 0.)
                sheet = net.foil[idx]/net.foil_rho[idx]
                a, b = _flow(coords, net.voltage[nodes], sheet)
                mid = a + b[:, None]*((lo+hi)*.5-coords[:, 0])[:, ::-1]
                # Exact E[|j|²] on this clipped rectangle via Var(x)=dx²/12.
                mean2 = (mid*mid).sum(axis=1) + b*b*(width*width).sum(axis=1)/12
                watts += width.prod(axis=1) @ (mean2/sheet)
        return float(watts)

    def section(self, point, tangent):
        """Move cuts off vertices and retry before declaring uncertainty."""
        tangent = np.asarray(tangent, float)/math.hypot(*tangent)
        for shift in (0., 2.3e-6, -4.7e-6):
            span = self.cad.span(np.asarray(point)+shift*tangent, tangent)
            if span is not None:
                result = self._integrate(*span, tangent)
                if result is not None:
                    return result
        return None

    def _integrate(self, center, width, tangent):
        net = self.net
        normal = np.array([-tangent[1], tangent[0]])
        pieces = []
        # Restrict expensive vertex and stiffness gathers to a narrow strip.
        near = self.tree.query_ball_point(center, width/2+self.reach)
        offset = (self.centers[near]-center) @ tangent
        strip = self.ids[near][abs(offset) <= self.reach]
        for ids, nodes, local in self._blocks(strip, stiffness=True):
            xy = net.mesh.xy[nodes]
            if self.foil_sag and nodes.shape[1] == 3:
                # The straight P1 flux formula below does not integrate
                # a curved foil. Retry elsewhere even for a grazing cut
                # which misses its chord triangle entirely.
                c = net.mesh.curves
                at = np.flatnonzero(self.curved[ids])
                rows = c.rows(ids[at])
                foil = c.foil[rows]
                if foil.any():
                    segment = s.LineString([center-.5*width*normal, center+.5*width*normal])
                    rows = rows[foil]
                    sag = 2*c.radius[rows]*np.sin(c.sweep[rows]/4)**2
                    if s.dwithin(s.polygons(xy[at[foil]]), segment, sag+1.e-10).any():
                        return None
            d, h = (xy-center) @ tangent, (xy-center) @ normal
            hit = ((d.min(axis=1) <= 0) & (d.max(axis=1) >= 0)
                   & (h.min(axis=1) < width/2-1.e-8) & (h.max(axis=1) > -width/2+1.e-8))
            if not hit.any():
                continue
            if self.curved is not None and np.any(self.curved[ids[hit]]):
                # A physical cut through a barrel-contact element cannot
                # diagnose a source-free trace. Check the actual clipped
                # segment: a chord proxy alone can include the empty drill.
                curved = hit & self.curved[ids]
                p = s.LineString([center-.5*width*normal, center+.5*width*normal])
                overlap = s.intersection(s.polygons(xy[curved]), p)
                ends, owner = s.get_coordinates(overlap, return_index=True)
                c = net.mesh.curves
                rows = c.rows(ids[curved])[owner]
                if np.any(np.linalg.norm(ends-c.center[rows], axis=1) >= c.radius[rows]-1.e-10):
                    return None
                hit &= ~curved
                if not hit.any():
                    continue
            ids, xy, nodes, d, h = ids[hit], xy[hit], nodes[hit], d[hit], h[hit]
            if np.any(abs(d) < 1.e-8):
                return None
            # The lower crossing of a CCW element runs from upstream to
            # downstream. Save its actual side normal to evaluate flux jumps.
            upstream = d < 0
            transition = upstream.astype(int)-np.roll(upstream, -1, axis=1)
            row = np.arange(len(ids))[:, None]
            i = np.c_[transition.argmax(axis=1), transition.argmin(axis=1)]
            j = (i+1) % nodes.shape[1]
            r = d[row, i]/(d[row, i]-d[row, j])
            ends = h[row, i]*(1-r) + h[row, j]*r
            edge = xy[row[:, 0], j[:, 0]] - xy[row[:, 0], i[:, 0]]
            side_n = np.c_[edge[:, 1], -edge[:, 0]]/np.hypot(*edge.T)[:, None]
            sheet = net.foil[ids]/net.foil_rho[ids]
            v = net.voltage[nodes]
            a, b = _flow(xy, v, sheet)
            delta = center+ends[:, :, None]*normal-xy[:, :1]
            flux = a[:, None, :] + b[:, None, None]*delta[:, :, ::-1]
            # Only straddling cells have a nonzero chi^T K_e V_e. Do not
            # replace this local cut reaction by the network's rated amps.
            amps = sheet*np.einsum('ei,eij,ej->e', upstream, local[hit], v-v[:, :1])
            pieces.append(np.c_[ends, np.ptp(h, axis=1), np.ptp(d, axis=1), amps,
                                self.tied[nodes].any(axis=1), side_n, flux.reshape(-1, 4)])
        if not pieces:
            return None
        part = np.vstack(pieces)
        part = part[(part[:, 1] > -width/2+2.e-8) & (part[:, 0] < width/2-2.e-8)]
        if not len(part):
            return None
        part = part[np.argsort(part[:, 0])]
        lo, hi, span, axial, amps, contact = part[:, :6].T
        if (max(abs(lo[0]+width/2), abs(hi[-1]-width/2)) > 5.e-8
                or np.any(abs(hi[:-1]-lo[1:]) > 5.e-8)):
            return None
        length = hi-lo
        left, right = part[:, 8:10], part[:, 10:12]
        distribution = _distribution(left @ tangent, right @ tangent, length)
        if distribution is None:
            return None
        absolute, effective, crowd = distribution
        integrated = length @ ((left+right)*.5)
        gradient = float(integrated @ tangent)
        jump = ((left[1:]-right[:-1])*part[1:, 6:8]).sum(axis=1)
        rms = math.sqrt(float((length[1:]+length[:-1]) @ (jump*jump))/(2*width))
        return dict(x_mm=float(center[0]), y_mm=float(center[1]), width_mm=width,
                    axis_x=float(tangent[0]), axis_y=float(tangent[1]),
                    section_A=float(amps.sum()), gradient_A=gradient, near_contact=bool(contact.any()),
                    effective_width_mm=effective, crowding_ratio=crowd, flux_jump=rms*width/absolute,
                    transverse_cells=float(width**2/(length @ span)), axial_step_mm=float(length @ axial/width),
                    coherence=abs(gradient)/max(absolute, math.hypot(*integrated)))

    def seeds(self, pitch, count):
        """Two independent searches. Keep short geometric necks even when
        coarse elements have averaged down their apparent power density.
        """
        net = self.net
        a, b = self.cad.a, self.cad.b
        if not len(a):
            return
        delta = b-a
        lengths = np.hypot(*delta.T)
        tangent = delta/lengths[:, None]
        middle = .5*(a+b)
        previous = np.arange(len(a))-1
        starts = np.r_[0, 1+np.flatnonzero(np.diff(self.cad.ring))]
        previous[starts] = np.r_[starts[1:], len(a)]-1
        prior = tangent[previous]
        concave = (prior[:, 0]*tangent[:, 1]-prior[:, 1]*tangent[:, 0]) < -.15
        turns = concave.astype(int)
        turns[previous] += concave
        # Reentrant corners, opposing straight runs and neighboring drill
        # chords compete by spatially separated samples along the raw rim.
        ids = self.ids[self.tree.query(middle)[1]]
        density = net.foil_loss[ids]/net.op.areas[ids]
        score = (1+turns*3)*np.sqrt(np.minimum(lengths/pitch, 1.))*(density+density.max(initial=0.)*.05)
        seen = []
        for i in np.argsort(-score)[:4*count]:
            edge = tangent[i]
            point = middle[i]+np.array([-edge[1], edge[0]])*1.e-6
            span = self.cad.span(point, edge)
            if span is None:
                continue
            center, width = span
            if any(math.dist(center, c) < min(.4, .2*width) and abs(edge @ t) > .95 for c, t in seen):
                continue
            seen.append((center, edge))
            yield center, edge, lengths[i], center, 'outline'
            if len(seen) >= count:
                break

        # Inside bends can concentrate current far from the midpoint of
        # either long arm. Use the local angle bisector and a CAD anchor.
        corners = np.flatnonzero(concave)
        for i in corners[np.argsort(-score[corners])[:count//2]]:
            edge = tangent[i]+prior[i]
            edge /= math.hypot(*edge)
            point = a[i]+np.array([-edge[1], edge[0]])*1.e-5
            yield point, edge, 0., a[i], 'corner'

        # Aggregate foil watts by physical location. A highly distorted
        # element cannot win on peak density alone. Windows stay at fixed
        # bin centers across grids, never at the hottest cell's centroid.
        bins = np.floor(self.centers/_WINDOW).astype(np.int64)
        key = bins[:, 0]*(np.ptp(bins[:, 1])+1)+bins[:, 1]
        _, group = np.unique(key, return_inverse=True)
        power = net.foil_loss[self.ids]
        totals = np.bincount(group, power)
        largest = np.zeros(len(totals))
        np.maximum.at(largest, group, power)
        top = np.flatnonzero(power == largest[group])
        representative = np.zeros(len(totals), int)
        representative[group[top]] = top
        for i in representative[np.argsort(-totals)[:count]]:
            idx = self.ids[i]
            point = self.centers[i]
            _, nodes, _ = next(self._blocks(np.array([idx])))
            coords = net.mesh.xy[nodes]
            if self.curved is not None and self.curved[idx]:
                from .hybrid_bores import curved_forward
                _, grad, _ = curved_forward(net.mesh, np.array([idx]), np.full((1, 3), 1./3.))
                v = net.voltage[nodes[0]]
                flow = -net.foil[idx]/net.foil_rho[idx] * ((v-v[0]) @ grad[0])
            else:
                a, b = _flow(coords, net.voltage[nodes], net.foil[idx]/net.foil_rho[idx])
                flow = a[0]+b[0]*(point-coords[0, 0])[::-1]
            magnitude = math.hypot(*flow)
            if magnitude > 1.e-10:
                yield point, flow/magnitude, 0., (bins[i]+.5)*_WINDOW, 'foil'


def _flank(plane, center, axis, width, edge_length):
    """Find a stable shoulder without leaping across a notch or an aperture."""
    stop = plane.cad.span(center, np.array([axis[1], -axis[0]]))
    if stop is None:
        return None
    end = (stop[0]-center) @ axis+stop[1]/2
    half = edge_length/2
    distances = width*np.array([.15, .35, .7, 1.4, 2.8])
    distances = np.sort(np.r_[distances, half+width*np.array([.1, .35, .5])])
    prior = None
    for distance in distances:
        if distance >= end:
            break
        point = center+axis*distance
        section = plane.cad.span(point, axis)
        if section is None or section[1] < .88*width:
            break
        if section[1] > 1.15*width:
            if prior is not None and abs(prior[1]-section[1]) < .12*section[1]:
                if distance-prior[2] > .08*width:
                    return prior
                continue
            prior = (point, section[1], distance)
        else:
            prior = None
    return None


def _neck_length(plane, center, axis, width, distances):
    """Bracket the 15% widening on each side. A single CAD chord may be
    just a small part of an extended neck, particularly on drilled rims.
    """
    length = 0.
    for sign, high in zip((-1, 1), distances):
        low = 0.
        for _ in range(10):
            mid = .5*(low+high)
            span = plane.cad.span(center+axis*(sign*mid), axis)
            if span is None:
                return None
            if span[1] < 1.15*width:
                low = mid
            else:
                high = mid
        length += high
    return float(length)


def _evaluate(plane, row, axis, edge_length, pitch, fine):
    """Require load, consistent local anomaly, underresolution and error."""
    center = np.array([row['x_mm'], row['y_mm']])
    width, current = row['width_mm'], row['section_A']
    row.update(kind='trace', before_mm=None, after_mm=None, width_ratio=None)
    if row['near_contact']:
        row['kind'] = 'contact'
        return 'contact'
    if abs(current) < .1 or row['window_W'] < 1.5e-5:
        return 'low_load'
    if row['coherence'] < .85:
        return 'direction'
    effective = row['effective_width_mm']/width
    crowded = row['crowding_ratio'] > 1.4 and effective < .8
    if not edge_length and not crowded:
        return 'no_anomaly'
    # Keep the near pair separate from the more distant geometry probes.
    # A local flux mismatch is an estimator, not a failed Kirchhoff check.
    delta = min(.25*width, .55*row['axial_step_mm'])
    neighbors = [plane.section(center+sign*delta*axis, axis) for sign in (-1, 1)]
    if any(n is None for n in neighbors):
        return 'uncertain'
    shoulders, distances = [], []
    if edge_length:
        for sign, key in [(-1, 'before_mm'), (1, 'after_mm')]:
            flank = _flank(plane, center, axis*sign, width, edge_length)
            if flank is not None:
                cut = plane.section(flank[0], axis)
                if cut is None:
                    return 'uncertain'
                row[key] = cut['width_mm']
                shoulders.append(cut)
                distances.append(flank[2])
            else:
                row[key] = neighbors[int(sign > 0)]['width_mm']
    probes = neighbors+shoulders
    if any(n['near_contact'] for n in probes):
        row['kind'] = 'contact'
        return 'contact'
    # In a source-free strip bounded by the two cuts and insulating sides,
    # the two signed reactions must cancel. A branch, barrel or electrode
    # exchanging current invalidates that strip as a common width reference.
    row['balance_error_A'] = max(abs(current-n['section_A']) for n in probes)
    if row['balance_error_A'] > max(.002*abs(current), 2.e-7):
        row['kind'] = 'branch'
        return 'branch'
    if any(n['coherence'] < .8 for n in probes):
        return 'direction'
    if len(shoulders) == 2:
        row['kind'] = 'neck'
        row['width_ratio'] = width/min(row['before_mm'], row['after_mm'])
        row['length_mm'] = _neck_length(plane, center, axis, width, distances)
        if row['length_mm'] is None:
            return 'uncertain'
        row['axial_cells'] = row['length_mm']/row['axial_step_mm']
    elif shoulders:
        row['kind'] = 'step'
    neck = row['width_ratio'] is not None and row['width_ratio'] < .75
    crowded = crowded and any(n['effective_width_mm'] < .85*n['width_mm'] for n in neighbors)
    if not neck and not crowded:
        return 'no_anomaly'
    row['reason'] = 'neck' if neck else 'crowding'
    if crowded and row['kind'] == 'trace':
        row['kind'] = 'crowding'
    target = row['effective_width_mm']/(6 if fine else 4)
    unresolved = row['transverse_cells']*effective < (6 if fine else 4)
    if neck:
        length_cells = 4 if fine else 3
        target = min(target, row['length_mm']/length_cells)
        unresolved |= row['axial_cells'] < length_cells
    if not unresolved:
        return 'resolved'
    # A short contraction can look uniform at its middle while both ends
    # are poorly resolved. Include the adjacent shoulders in that case.
    local = [row, *neighbors]
    if neck and row['length_mm'] < 3*width:
        local.extend(shoulders)
    row['gradient_spread'] = float(np.ptp([n['gradient_A'] for n in local])/abs(current))
    jump = row['max_flux_jump'] = max(n['flux_jump'] for n in local)
    if jump < .08 or (row['gradient_spread'] < .025 and jump < .2):
        return 'weak_evidence'
    # Suppress accidental extra dyadic steps due to sub-ppm variation.
    row['target_mm'] = pitch*round(float(np.clip(target/pitch, .25, 2.)), 5)
    row['radius_mm'] = max(1.5*pitch, min(.8*width, 1.5))
    row['priority'] = float(row['window_W']*jump*(1/max(effective, .1)))
    return 'refine'


def analyze(dc, case, pitch, preset):
    """Return sorted physical refinement requests and bounded JSON evidence.

    The caller owns grading, cost limits and any rebuild. No physical solve,
    power redistribution or mesh change occurs here.
    """
    skipped = Counter()
    candidates = []
    active = []
    for net in dc.members:
        if not net.amps or not net.foil_loss.sum() > 1.e-12:
            skipped['unloaded'] += 1
            continue
        layer = net.rows // dc.heat.fill.shape[1]
        for k, watts in enumerate(np.bincount(layer, net.foil_loss)):
            if watts > 1.e-12:
                active.append((watts, net, k, layer))
    # Bounded work even on many parallel planes. Each plane is released
    # before processing the next one.
    active.sort(key=lambda item: -item[0])
    if len(active) > 16:
        skipped['layer_limit'] += len(active)-16
    checked = 0
    count = max(3, min(12, 40//max(1, len(active))))
    for _, net, k, layer in active[:16]:
        original = getattr(case, 'original_copper', case.copper)[k]
        if original is None or s.is_empty(original):
            skipped['no_outline'] += 1
            continue
        plane = _Plane(net, np.flatnonzero(layer == k), original)
        if not len(plane.cad.a):
            skipped['no_outline'] += 1
        for point, axis, length, anchor, source in plane.seeds(pitch, count):
            checked += 1
            row = plane.section(point, axis)
            if row is None:
                skipped['uncertain'] += 1
                continue
            row.update(network=net.cfg['name'], layer=k+1, reason=None,
                       window_x_mm=float(anchor[0]), window_y_mm=float(anchor[1]),
                       window_W=plane.window(anchor), source=source)
            decision = _evaluate(plane, row, axis, length, pitch, preset == 'fine')
            row['decision'] = decision
            if decision != 'refine':
                skipped[decision] += 1
            candidates.append(row)
        del plane
    candidates.sort(key=lambda r: (r['decision']=='refine', r.get('priority', 0.),
                                   r['reason'] is not None, r['kind'] in ('branch', 'neck', 'step'),
                                   r['window_W']), reverse=True)
    regions = []
    for row in candidates:
        if row['decision'] != 'refine':
            break
        region = {k:row[k] for k in ('x_mm','y_mm','radius_mm','target_mm','reason','layer')}
        if region['reason'] == 'crowding':
            region.update(x_mm=row['window_x_mm'], y_mm=row['window_y_mm'])
        if any(other['layer'] == region['layer'] and
               math.hypot(other['x_mm']-region['x_mm'], other['y_mm']-region['y_mm']) <
               .5*other['radius_mm'] for other in regions):
            row['decision'] = 'overlap'
            skipped['overlap'] += 1
        else:
            regions.append(region)
    return regions, dict(version=VERSION, checked=checked, eligible=len(regions),
                         skipped=dict(skipped), window_mm=_WINDOW, candidates=candidates[:12])
