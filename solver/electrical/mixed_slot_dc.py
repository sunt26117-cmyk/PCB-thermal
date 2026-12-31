"""Distributed plated-slot conductors on shared mixed-mesh boundary edges.

Wall nodes coincide with foil vertices only on an actual copper side. Each
layer retains its own complete ring, even through an antipad. Geometry and
resistivity are SI except for the display raster in mm.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .topology import require


@dataclass
class SlotState:
    voltage: np.ndarray
    current: np.ndarray
    power: np.ndarray  # integrated W per layer and edge, including axial loss


class SlotWall:
    def __init__(self, edge, heat, local, op, first, ties, rho):
        self.edge = edge
        board = heat.board
        layers, stride = local.shape
        n = len(edge.cell)
        self.ids = ids = first + np.arange(layers*n).reshape(layers, n)
        # The foil numbers edge-connected fans separately at a coincident
        # vertex. Identify the two corners via the incident cell and side.
        k, j = np.nonzero(local[:, edge.cell] >= 0)
        cells = local[k, edge.cell[j]]
        start = op.mean.indptr[cells]
        count = op.mean.indptr[cells+1]-start
        ends = op.mean.indices[np.r_[start+edge.side[j], start+(edge.side[j]+1)%count]]
        owners = np.r_[ids[k, j], ids[k, (j+1)%n]]
        require(len(j) and np.array_equal(ties[ends], ends), '金属化槽壁缺少独立铜接触边')
        ties[ends] = owners
        require(np.array_equal(ties[ends], owners), '金属化槽壁接触端点冲突')
        self.contact = np.bincount(k, edge.length_m[j], minlength=layers)/edge.length_m.sum()

        # Axial columns carry half of each adjacent strip. Tangential
        # sections use the same effective thickness as the thermal liner.
        area = edge.area_m2
        section = .5*(area+np.roll(area, 1))
        foil = np.asarray(board.copper_thickness)
        height = board.gap_thicknesses()+.5*(foil[:-1]+foil[1:])
        tangent = board.slab_thicknesses()[:, None]*(area/edge.length_m)
        self.u = np.r_[ids[:-1].ravel(), ids.ravel()]
        self.v = np.r_[ids[1:].ravel(), np.roll(ids, -1, axis=1).ravel()]
        self.cross = np.r_[np.tile(section, layers-1), tangent.ravel()]
        self.r0 = rho*np.r_[np.repeat(height, n), np.tile(edge.length_m, layers)]/self.cross

        # Tangential resistors sample their own incident thermal cell.
        # Axial resistors sample both levels and both neighbouring strips,
        # in proportion to the share of section contributed by each strip.
        self.rows = (np.arange(layers)[:, None]*stride + edge.cell).ravel()
        col = ids-first
        prev = np.roll(col, 1, axis=1)
        cols = np.stack((prev[:-1], col[:-1], prev[1:], col[1:]), axis=-1)
        w = .25*area/section
        weights = np.column_stack((.5-w, w, .5-w, w))
        axial = sp.csr_matrix((np.tile(weights.ravel(), layers-1), cols.ravel(),
                               np.arange(0, cols.size+1, 4)), shape=(ids[:-1].size, ids.size))
        self.sample = sp.vstack((axial, sp.eye(ids.size, format='csr')), format='csr')
        self.xy = heat.integration_mesh.xy[edge.a]

    def solve(self, voltage, resistance, reaction, name):
        dv = voltage[self.u]-voltage[self.v]
        current = dv/resistance
        np.add.at(reaction, self.u, current)
        np.add.at(reaction, self.v, -current)
        loss = dv*current
        nz = self.ids[:-1].size
        row = dict(slot_index=int(self.edge.index), network_name=name,
                   perimeter_mm=float(self.edge.slot.perimeter*1000), segments=self.ids.shape[1],
                   rim_contact=np.minimum(self.contact, 1.).tolist(),
                   axial_A=current[:nz].reshape(self.ids[:-1].shape).sum(axis=1).tolist(),
                   # The common foil/wall vertex has no separate contact resistance.
                   contact_W=0., axial_W=float(loss[:nz].sum()), tangential_W=float(loss[nz:].sum()),
                   copper_W=float(loss.sum()), peak_A_mm2=float(np.max(abs(current)/self.cross)*1.e-6))
        state = SlotState(voltage[self.ids], current, self.sample.T @ loss)
        return state, row, loss

    def raster(self, state, source_V, accum, origin, pitch, nx, ny):
        """Show wall watts on the slot itself, including on antipad levels."""
        layers, n = self.ids.shape
        nz = self.ids[:-1].size
        j = state.current/self.cross*1.e-6
        axial = j[:nz].reshape(layers-1, n)
        vertical = np.zeros_like(state.voltage)
        vertical[:-1] += axial
        vertical[1:] += axial
        vertical[1:-1] *= .5
        density = np.hypot(j[nz:].reshape(layers, n), .5*(vertical+np.roll(vertical, -1, axis=1)))
        # Subdivide the trace for fine display pitches. Split every edge's
        # physical area and watts over its samples exactly once.
        delta = np.roll(self.xy, -1, axis=0)-self.xy
        count = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1)/pitch).astype(int))
        total = count.sum()
        start = np.cumsum(count)-count
        batch = max(1, 65536//layers)
        for lo in range(0, total, batch):
            index = np.arange(lo, min(lo+batch, total))
            j = np.searchsorted(start, index, side='right')-1
            fraction = (index-start[j]+.5)/count[j]
            mid = self.xy[j]+fraction[:, None]*delta[j]
            ix, iy = np.floor((mid-origin)/pitch).astype(int).T
            pixels = (np.arange(layers)[:, None]*ny+iy.clip(0, ny-1))*nx+ix.clip(0, nx-1)
            v = (1.-fraction)*state.voltage[:, j]+fraction*state.voltage[:, (j+1)%n]
            area = np.tile(self.edge.area_m2[j]*1.e6/count[j], (layers, 1))
            watts = state.power.reshape(layers, n)[:, j]/count[j]
            for channel, values in zip(accum, (area, area*density[:, j], area*(source_V-v)*1000, watts)):
                np.add.at(channel, pixels, values)
