"""Distributed plated through-slot walls. Geometry in metres, electrical units mm.

Every arclength segment has a node on *each* copper level, including levels
with an antipad. Only certified foil contacts are tied to the wall through
finite conductances. Tangential resistance prevents a long slot acting like
a zero-ohm bus. Circular PTHs retain their independent barrel model.
"""
from copy import copy
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree
import shapely as s
from shapely.affinity import translate

from pcbthermal.geometry import board_region
from pcbthermal.slotwall import segment_footprint
from .topology import require


@dataclass
class SlotContacts:
    index: int
    slot: object
    xy: np.ndarray
    normals: np.ndarray
    pixels: tuple  # parallel arrays (layer, row, col)
    segment: np.ndarray

    def selected(self, mask):
        return bool(np.any(mask[self.pixels]))


def _local_copper(layer, origin, bounds):
    """Apply dark/clear operations in artwork order, in the slot window only."""
    from signal_integrity.geometry_artwork import islands
    x0, y0, x1, y1 = bounds + np.tile(origin, 2)
    a, b, c, d = layer.op_boxes().T
    indices = np.flatnonzero((a <= x1) & (b <= y1) & (c >= x0) & (d >= y0))
    local = copy(layer)
    local.ops = [layer.ops[i] for i in indices]
    try:
        pieces = islands(local, s.box(x0, y0, x1, y1), s.Polygon())
    except (ValueError, s.errors.GEOSException) as exc:
        raise ValueError('无法确认金属化槽壁与铜层的接触，请将附近光圈转换为标准铜区轮廓') from exc
    return translate(s.union_all(pieces), -origin[0], -origin[1])


def _rim(topology, slot, xy, normals):
    """Find the nearest board-side pixel sharing a face with the opening.

    This is independent of the copper pattern. A missing contact must never
    search farther out until a copper pixel beyond a clearance is found.
    """
    pitch = topology.pitch
    # Match the native copper raster's centreline sweep, including centres
    # exactly on the cut. The inscribed thermal polygon alone can leave a
    # spurious contact in the small circular cap between its vertices.
    cutter = s.LineString(slot.path*1000)
    radius = slot.diameter*500 + 1e-8*pitch
    s.prepare(cutter)

    def inside(x, y):
        return s.dwithin(cutter, s.points(x, y), radius)

    cx = np.rint((xy[:, 0] - topology.x[0])/pitch).astype(int)
    cy = np.rint((xy[:, 1] - topology.y[0])/pitch).astype(int)
    best = np.full(len(xy), np.inf)
    rows, cols = np.zeros_like(cy), np.zeros_like(cx)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            row = np.clip(cy+dy, 0, topology.ny-1)
            col = np.clip(cx+dx, 0, topology.nx-1)
            x, y = topology.x[col], topology.y[row]
            vx, vy = x-xy[:, 0], y-xy[:, 1]
            dist = vx**2 + vy**2
            valid = (dist < best) & (vx*normals[:, 0]+vy*normals[:, 1] > 1e-10*pitch)
            valid &= ~inside(x, y)
            valid &= (inside(x-pitch, y) | inside(x+pitch, y)
                      | inside(x, y-pitch) | inside(x, y+pitch))
            best[valid], rows[valid], cols[valid] = dist[valid], row[valid], col[valid]
    return rows, cols, np.isfinite(best)


def _unresolved(start, connected, copper, outline, pitch):
    """Guard against a contact narrower than one arclength sample.

    Project endpoints of the exact contact intervals to the closest attached
    segment. Point tangency alone does not constitute an electrical contact.
    """
    if connected.all():
        return False
    touched = s.contains_xy(copper, *start.T)
    if np.any(touched & ~(connected | np.roll(connected, 1) | np.roll(connected, -1))):
        return True
    intervals = s.get_parts(outline.intersection(copper))
    coords = s.get_coordinates(intervals[s.length(intervals) > 1e-9*pitch])
    if not len(coords):
        return False
    return not connected.any() or np.any(cKDTree(start[connected]).query(coords)[0] > pitch)


def slot_contacts(topology, artwork):
    """Use the same certified contacts for net selection and resistor assembly."""
    slots = getattr(topology.problem.board, 'plated_slots', ())
    if not slots:
        return []
    layers = artwork.get('gerber_layers')
    box = artwork.get('board_box_mm')
    require(layers is not None and len(layers) == topology.layers and box is not None,
            '金属化槽孔的电气接触需要原始 Gerber 铜层，请重新导入')
    pitch = topology.pitch
    region = board_region([np.asarray(r)*1000 for r in topology.problem.board.rings()])
    s.prepare(region)
    counts = [max(16, math.ceil(slot.perimeter*1000/(.5*pitch))) for slot in slots]
    require(sum(counts)*topology.layers <= 600000, '金属化槽壁电节点过多，请检查槽孔数据或调整电气像素')
    result = []
    for index, (slot, count) in enumerate(zip(slots, counts)):
        require(slot.diameter*1000 >= 2*pitch-1e-9, '电气像素过粗，金属化槽宽至少需要 2 格')
        xy, normals = slot.samples(count)
        start = xy*1000 + normals*(1e-8*pitch)
        outline = s.Polygon(slot.ring*1000).buffer(1e-8*pitch).exterior
        rows, cols, valid = _rim(topology, slot, xy*1000, normals)
        centers = np.column_stack((topology.x[cols], topology.y[rows]))
        rays = s.linestrings(np.stack((start, centers), axis=1))
        valid &= s.covers(region, rays)
        bounds = np.array([*start.min(0)-2*pitch, *start.max(0)+2*pitch])
        contacts = np.zeros((topology.layers, count), bool)
        for k, layer in enumerate(layers):
            copper = _local_copper(layer, np.asarray(box[:2]), bounds)
            s.prepare(copper)
            touches = s.contains_xy(copper, *start.T)
            # The complete path must be copper; an anti-aliased neighbour
            # alone cannot distinguish an annulus from a sub-pixel antipad.
            connected = valid & (topology.labels[k, rows, cols] > 0) & touches & s.contains_properly(copper, rays)
            contacts[k] = connected
            if _unresolved(start, connected, copper, outline, pitch):
                raise ValueError(f'金属化槽孔 #{index+1} 与第 {k+1} 层接触无法解析，请减小铜图像素')
        k, segment = np.nonzero(contacts)
        pixels = (k, rows[segment], cols[segment])
        result.append(SlotContacts(index, slot, xy, normals, pixels, segment))
    return result


@dataclass
class Wall:
    contacts: SlotContacts
    ids: np.ndarray
    contact: slice
    tangent: slice
    axial: slice

    def report(self, sol, area):
        gap = sol['amps'][self.axial].reshape(len(self.ids)-1, self.ids.shape[1])
        branches = slice(self.contact.start, self.axial.stop)
        losses = sol['loss']
        return dict(slot_index=self.contacts.index, perimeter_mm=float(self.contacts.slot.perimeter*1000),
                    segments=self.ids.shape[1], axial_A=gap.sum(axis=1).tolist(),
                    contact_W=float(losses[self.contact].sum()), axial_W=float(losses[self.axial].sum()),
                    tangential_W=float(losses[self.tangent].sum()), copper_W=float(losses[branches].sum()),
                    peak_A_mm2=float(np.max(abs(sol['amps'][branches])/area[branches])))


def append_walls(selected, board, nodes, first, edges, pitch, thickness, heights):
    """Arclength × stack finite volumes, with each axial section counted once."""
    walls = []
    offset = sum(len(edge[0]) for edge in edges)
    depth = board.slab_thicknesses()*1000
    for c in selected:
        n = len(c.xy)
        ids = first + np.arange(board.layers*n).reshape(board.layers, n)
        first += ids.size
        ds = c.slot.perimeter*1000/n
        section = c.slot.copper_area(board.via_plating)*1e6/n
        layer = c.pixels[0]
        foil = nodes[c.pixels]
        require(np.all(foil >= 0), '金属化槽壁跨越多个未合并的电气网络')
        edges.append((foil, ids[layer, c.segment], np.full(len(layer), .5*pitch), ds*thickness[layer]))
        contact = slice(offset, offset+len(foil))
        edges.append((ids.ravel(), np.roll(ids, -1, axis=1).ravel(), np.full(ids.size, ds),
                      np.repeat(depth*(section/ds), n)))
        tangent = slice(contact.stop, contact.stop+ids.size)
        edges.append((ids[:-1].ravel(), ids[1:].ravel(), np.repeat(heights, n),
                      np.full(ids[:-1].size, section)))
        axial = slice(tangent.stop, tangent.stop+ids[:-1].size)
        offset = axial.stop
        walls.append(Wall(c, ids, contact, tangent, axial))
    return walls


def projection(walls, net):
    """One board-side thermal support per segment, shared by M and M.T."""
    board = net.problem.board
    if hasattr(net, 'mesh'):
        stride, kwargs = len(net.mesh.size), dict(mesh=net.mesh)
    else:
        stride = net.ny*net.nx
        kwargs = dict(shape=(net.ny, net.nx), pitch=(net.dx, net.dy), active=net.active)
    for wall in walls:
        c = wall.contacts
        require(c.index < len(board.plated_slots)
                and np.array_equal(board.plated_slots[c.index].ring, c.slot.ring),
                '电网和热网的金属化槽孔位置不一致')
        cells = segment_footprint(c.slot, board, c.xy, c.normals, **kwargs)
        rows = np.arange(board.layers)[:, None]*stride + cells
        yield rows.ravel(), wall.ids.ravel(), np.ones(wall.ids.size)
