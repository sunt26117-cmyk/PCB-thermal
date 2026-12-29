"""Finite-resistance plated slot walls for the triangulated SI sheets.

All lengths here are in mm. A node at each contacted mesh vertex is shared
with the wall on that level only. The wall is continuous even on an antipad
level, and has no equipotential constraint except an explicit drive terminal.
"""
from dataclasses import dataclass

import numpy as np
import shapely as s
from scipy.spatial import cKDTree


@dataclass
class Wall:
    slot: object
    ids: np.ndarray             # [layer, perimeter knot], uncompressed nodes
    xy: np.ndarray
    section: np.ndarray         # mm² carried by each axial column
    axial: np.ndarray           # S
    tangent: np.ndarray         # S
    contacts: dict              # layer -> (foil node ids, wall column indices)

    def edges(self):
        yield self.ids[:-1].ravel(), self.ids[1:].ravel(), self.axial.ravel()
        yield self.ids.ravel(), np.roll(self.ids, -1, axis=1).ravel(), self.tangent.ravel()

    def currents(self, voltage):
        v = voltage[self.ids]
        return self.axial*(v[:-1]-v[1:]), self.tangent*(v-np.roll(v, -1, axis=1))

    def report(self, voltage):
        axial, tangent = self.currents(voltage)
        return dict(drill_index=self.slot.index, layers=sorted(self.contacts),
                    segments=len(self.xy), section_mm2=float(self.section.sum()),
                    axial_A=axial.sum(axis=1).tolist(),
                    axial_W=float(np.sum(axial**2/self.axial)),
                    tangential_W=float(np.sum(tangent**2/self.tangent)))


def _boundary(xy, tri):
    """Return mesh edges incident to one face. Point contact cannot add a link."""
    a, b = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
    keys = np.minimum(a, b)*len(xy) + np.maximum(a, b)
    keys, counts = np.unique(keys, return_counts=True)
    edges = np.column_stack(divmod(keys[counts == 1], len(xy)))
    return edges, cKDTree(xy[edges].mean(axis=1))


def _contacts(mesh, slots, grid):
    """Cover every measured arc using complete boundary edges after snapping."""
    matched = [{} for _ in slots]
    for k, (xy, tri, start) in mesh.items():
        active = [(slot, row) for slot, row in zip(slots, matched) if k in slot.contacts]
        if not active:
            continue
        edges, tree = _boundary(xy, tri)
        for slot, row in active:
            arcs = slot.contacts[k]
            lo, hi = np.asarray(arcs.bounds).reshape(2, 2)
            ids = tree.query_ball_point(.5*(lo+hi), .5*np.linalg.norm(hi-lo)+2*grid)
            local = edges[ids]
            # A nearby island or single touching vertex must not establish
            # electrical contact. Only the measured contact curves can do so.
            mask = s.covers(arcs.buffer(2*grid), s.linestrings(xy[local]))
            local = local[mask]
            pieces = s.linestrings(xy[local])
            if (not len(local) or abs(s.length(pieces).sum()-arcs.length) > 4*grid*len(local)
                    or not s.union_all(pieces).buffer(2*grid).covers(arcs)):
                raise ValueError(f'金属化槽孔第 {k+1} 层接触边无法解析，请核查间隙或调整网格')
            nodes = np.unique(local)
            position = s.line_locate_point(slot.rim, s.points(xy[nodes]))
            row[k] = (nodes+start, position)
    return matched


def _knots(slot, contacts, pitch, grid, limit):
    """Common arclength grid, including all levels' actual foil vertices."""
    rim = slot.rim
    lengths = np.linalg.norm(np.diff(s.get_coordinates(rim), axis=0), axis=1)
    count = np.maximum(1, np.ceil(lengths/(.5*pitch))).astype(int)
    if count.sum() > limit:
        raise ValueError('金属化槽壁节点超出网格预算')
    corners = np.r_[0., np.cumsum(lengths)]
    base = np.concatenate([corners[i]+np.arange(n)*lengths[i]/n for i, n in enumerate(count)])
    positions = np.concatenate([base, *(v[1] for v in contacts.values())])
    # Two independently triangulated foils can round a shared corner in
    # opposite directions. Merge only within the triangulation precision.
    positions[positions >= rim.length-2*grid] = 0.
    order = np.argsort(positions)
    columns = np.empty(len(order), dtype=int)
    columns[order] = np.cumsum(np.r_[False, np.diff(positions[order]) > 2*grid])
    knots = positions[order[np.r_[True, np.diff(columns[order]) != 0]]]
    if len(knots) > limit or len(knots) < 3:
        raise ValueError('金属化槽壁网格无法解析或节点超出预算')
    offset = len(base)
    for k, (nodes, _) in contacts.items():
        indices = columns[offset:offset+len(nodes)]
        if len(np.unique(indices)) != len(nodes):
            raise ValueError('金属化槽壁接触点无法区分，请核对极窄铜缝')
        contacts[k] = nodes, indices
        offset += len(nodes)
    return knots


def build(slots, mesh, total, pitch, grid, limit, t, z, plate, rho, thickness):
    if not slots:
        return []
    # Each foil owns its own thickness and half of each adjacent dielectric.
    # For one copper layer the liner still extends through the entire board.
    depth = t.copy()
    if len(t) == 1:
        depth[0] = thickness
    else:
        gaps = np.diff(z)-.5*(t[1:]+t[:-1])
        depth[:-1] += .5*gaps
        depth[1:] += .5*gaps
    result = []
    for slot, contacts in zip(slots, _contacts(mesh, slots, grid)):
        if not contacts or contacts.keys() != slot.contacts.keys():
            raise ValueError('金属化槽孔缺少已核实的同层铜接触边')
        area = slot.liner.copper_area(plate*.001)*1.e6
        knots = _knots(slot, contacts, pitch, grid, (limit-total)//len(t))
        xy = s.get_coordinates(s.line_interpolate_point(slot.rim, knots))
        # Scale the polygon's arclength weights to the actual liner area.
        # For a straight slot the exact area is t*(2*L+pi*(D-t)).
        ds = np.diff(np.r_[knots, slot.rim.length])*(area/(plate*slot.rim.length))
        section = .5*plate*(ds+np.roll(ds, 1))
        axial = section/(rho*np.diff(z)[:, None])
        tangent = (plate*depth[:, None])/(rho*ds)
        ids = np.arange(total, total+len(t)*len(knots)).reshape(len(t), -1)
        total += ids.size
        result.append(Wall(slot, ids, xy, section, axial, tangent, contacts))
    return result
