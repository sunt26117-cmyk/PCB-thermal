"""Static condensation of loaded, massless via barrels.

The electrical network owns one node at each rim and one axial branch per
gap. The thermal solver already assembled the *passive* inter-layer links.
Only the eliminated load and the driven wall-temperature correction belong
here. No geometry or factorization is repeated during a Picard iteration.
"""
import numpy as np
import scipy.sparse as sp

from pcbthermal.viawell import finite_wells


def reduce_well(gap, well):
    """Return H and P in Tb = H qb + P Ts, where Ts are footprint means."""
    gap = np.asarray(gap, dtype=float)
    well = finite_wells(gap, well)
    if (not np.isfinite(gap).all() or not np.all(gap > 0)
            or not np.isfinite(well).all() or np.any(well < 0) or not np.any(well > 0)):
        raise ValueError('载流过孔无有效孔壁热接触，请检查焊盘和钻孔对齐')
    n = len(well)
    d = np.diff(np.eye(n), axis=0)
    y = np.diag(well) + d.T @ (gap[:, None]*d)
    h = np.linalg.solve(y, np.eye(n))
    p = h*well[None, :]
    if (not np.isfinite(h).all() or np.any(p < 0)
            or not np.allclose(p.sum(axis=1), 1., rtol=0., atol=1e-10)):
        raise ValueError('孔壁热传递系数无效，请检查孔径、镀层及热接触')
    # Remove roundoff without introducing any path to a disconnected layer.
    return h, p/p.sum(axis=1, keepdims=True)


def axial_profile(wall, watts, conductance):
    """Uniform line generation in each thermal gap. Position runs from Lk to Lk+1."""
    a, b = wall[..., :-1], wall[..., 1:]
    rise = watts/conductance
    linear = (a+b)*.5
    pos = np.divide(b-a, rise, out=np.zeros_like(linear), where=rise > 0) + .5
    pos = np.where(rise > 0, pos.clip(0., 1.), (b > a).astype(float))
    peak = a + (b-a)*pos + .5*rise*pos*(1.-pos)
    return linear+rise/8., linear+rise/12., peak, pos


class BarrelModel:
    """Map contiguous electrical barrel DOFs to board layers by P.T and footprint."""
    def __init__(self, circuit, net):
        adaptive = hasattr(net, 'mesh')
        records = net.links.via_records if adaptive else net.via_records
        stride = len(net.mesh.size) if adaptive else net.nx*net.ny
        matrix = circuit.mapping.tocsc()
        first = circuit.foil_count
        end = getattr(circuit, 'slot_start', circuit.size)
        self.via_columns = slice(first, end)
        if not np.all(np.diff(matrix.indptr[first:end+1]) == 1):
            raise ValueError('缺少过孔中心位置')
        self.centers = matrix.indices[matrix.indptr[first:end]].copy()
        gap, response, contact = [], [], []
        rows, cols, values = [], [], []
        for index, via, ids in circuit.barrels:
            if index not in records:
                raise ValueError(f'过孔 #{index} 缺少有效热网格，请检查板框或细化网格')
            original = net.problem.vias[index]
            if (via.x, via.y, via.diameter) != (original.x, original.y, original.diameter):
                raise ValueError(f'过孔 #{index} 电网与热网坐标或孔径不一致')
            (r, c, weights), g, w, shares = records[index]
            try:
                h, p = reduce_well(g, w)
            except ValueError as exc:
                raise ValueError(f'过孔 #{index} {exc}') from exc
            gap.append(g)
            response.append(h)
            contact.append(shares)
            cells = r if adaptive else r*net.nx+c
            i, j = np.nonzero(p)
            rows.append((j[:, None]*stride + cells).ravel())
            cols.append(np.repeat(ids[i]-first, len(weights)))
            values.append((p[i, j, None]*weights).ravel())
        self.gap = np.asarray(gap)
        self.h = np.asarray(response)
        self.contact = np.asarray(contact)
        shape = (matrix.shape[0], end-first)
        loads = sp.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape)
        if not np.allclose(loads.sum(axis=0), 1., rtol=0., atol=1e-12):
            raise ValueError('孔壁热源投影不守恒')
        parts = [matrix[:, :first], loads]
        if end < circuit.size:
            parts.append(matrix[:, end:])
        circuit.mapping = sp.hstack(parts, format='csr')

    def feedback(self, circuit, sol):
        # heat already contains the barrel share of rim contact losses AND
        # both endpoint half loads of every axial branch. Never add them twice.
        q = sol['heat'][self.via_columns].reshape(self.contact.shape)
        wall_rise = (self.h @ q[..., None])[..., 0]
        seg = sol['loss'][circuit.first_barrel:].reshape(self.gap.shape)
        return wall_rise, seg/(12.*self.gap)

    def report(self, circuit, sol, base, ctx):
        board = ctx['state'][self.centers].reshape(self.contact.shape) + ctx['ambient']
        wall = base[self.via_columns].reshape(self.contact.shape) + self.feedback(circuit, sol)[0]
        watts = sol['loss'][circuit.first_barrel:].reshape(self.gap.shape)
        mid, mean, peak, fraction = axial_profile(wall, watts, self.gap)
        return [dict(board_layer_C=board[i].tolist(), barrel_layer_C=wall[i].tolist(),
                     barrel_mid_C=mid[i].tolist(), barrel_mean_C=mean[i].tolist(),
                     barrel_peak_C=peak[i].tolist(), barrel_peak_fraction=fraction[i].tolist(),
                     rim_contact=self.contact[i].tolist(), sample_s=ctx.get('sample_s'))
                for i in range(len(board))]
