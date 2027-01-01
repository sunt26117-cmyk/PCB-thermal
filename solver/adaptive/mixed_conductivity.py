"""Signed updates of the in-plane copper stiffness on a fixed mixed mesh."""
import numpy as np
import scipy.sparse as sp


def _project(nodes, local, prolong):
    """Batch P_e.T @ K_e @ P_e on just the controls touching each element."""
    count, width = nodes.shape
    n = prolong.shape[1]
    p = prolong[nodes.ravel()].tocoo()
    cell, vertex = np.divmod(p.row, width)
    keys, slot = np.unique(cell.astype(np.int64)*n + p.col, return_inverse=True)
    sizes = np.bincount(keys//n, minlength=count)
    start = np.cumsum(sizes)-sizes
    col = slot-start[cell]
    # Pad short stencils within this batch only. A projected vertex is
    # supported on the corners of one control triangle or rectangle.
    ids = np.zeros((count, sizes.max()), dtype=nodes.dtype)
    ids[cell, col] = p.col
    weights = np.zeros((count, width, ids.shape[1]))
    weights[cell, vertex, col] = p.data
    return ids, weights.transpose(0, 2, 1) @ local @ weights


def _edge_map(heat):
    """One sparse map from original cell sheets to reduced upper entries.

    Restrict the original element operators before merging coincident
    entries. Integration cells, including constrained ones, retain their
    own temperatures and material labels. The map is shared by all layers.
    """
    n = heat.C.shape[1]
    # A cell outside the electrical conductor may contain part of a foil
    # on the original thermal artwork. Keep its stiffness stencil too.
    metal = getattr(heat, 'thermal_fill', heat.fill).any(axis=0)
    keys, cells, values = [], [], []
    offset = 0
    for nodes, local in heat.op.blocks:
        for start in range(0, len(nodes), 8192):
            stop = min(start+8192, len(nodes))
            idx = start + np.flatnonzero(metal[offset+start:offset+stop])
            if not len(idx):
                continue
            ids, a = nodes[idx], local[idx]
            if heat.prolong_xy is not None:
                ids, a = _project(ids, a, heat.prolong_xy)
            i, j = np.triu_indices(ids.shape[1], 1)
            value = .5*(a[:, i, j]+a[:, j, i])
            row, col = np.nonzero(value)
            u, v = ids[row, i[col]], ids[row, j[col]]
            keys.append(np.minimum(u, v).astype(np.int64)*n + np.maximum(u, v))
            cells.append((offset + idx[row]).astype(np.int32))
            values.append(value[row, col])
        offset += len(nodes)
    if not keys:
        return np.empty(0, np.int32), np.empty(0, np.int32), sp.csr_matrix((0, metal.size))
    edges, row = np.unique(np.concatenate(keys), return_inverse=True)
    del keys
    mapping = sp.csr_matrix((np.concatenate(values), (row, np.concatenate(cells))),
                            shape=(len(edges), len(metal)))
    return (edges//n).astype(np.int32), (edges % n).astype(np.int32), mapping


class CopperIncrement:
    """Update a fresh copy of the extended reference matrix at every iterate."""

    def __init__(self, heat, board, local):
        self.heat, self.board = heat, board
        self.fill = getattr(heat, 'thermal_fill', heat.fill)
        self.i, self.j, mapping = _edge_map(heat)
        self.mapping = mapping if local else None
        if not local:
            # Unit W/(m K) foil contribution for each layer. Release the
            # cell map when only the area-average temperature is requested.
            self.units = []
            for t, fill in zip(board.copper_thickness, self.fill):
                edge = mapping @ (t*fill)
                self.units.append((edge, self._diagonal(edge)))
        self.base = None

    def _diagonal(self, edge):
        # Enforce K_delta @ 1 = 0 after projection, even for slivers
        # whose original entries dwarf the surface film conductances.
        n = self.heat.C.shape[1]
        if not edge.size:
            return np.zeros(n)
        return -np.bincount(self.i, edge, n)-np.bincount(self.j, edge, n)

    def _prepare(self, matrix):
        """Locate the stencil in the extended operator, including zero slots.

        Sheet terms can cancel in the reference matrix. Keep those entries
        even at zero delta so the sparsity graph is independent of T.
        """
        base = matrix.tocsr()
        if not base.has_canonical_format:
            base = base.copy()
            base.sum_duplicates()
        layers, n = self.heat.C.shape
        diagonal = np.arange(n, dtype=base.indices.dtype)
        rows = np.r_[self.i, self.j, diagonal]
        cols = np.r_[self.j, self.i, diagonal]

        def locate(a):
            # One-based offsets distinguish slot zero from a missing entry.
            offsets = np.arange(1, a.nnz+1, dtype=a.indices.dtype)
            lookup = sp.csr_matrix((offsets, a.indices, a.indptr), shape=a.shape)
            return [np.asarray(lookup[rows+k*n, cols+k*n]).ravel()-1 for k in range(layers)]

        slots = locate(base)
        if any(np.any(ids < 0) for ids in slots):
            # Only needed for exact cancellations. Insert explicit zeroes
            # once, preserving the package rows and any existing zeroes.
            coo = base.tocoo()
            i = np.concatenate([coo.row] + [rows[ids < 0]+k*n for k, ids in enumerate(slots)])
            j = np.concatenate([coo.col] + [cols[ids < 0]+k*n for k, ids in enumerate(slots)])
            data = np.pad(coo.data, (0, len(i)-base.nnz))
            base = sp.csr_matrix((data, (i, j)), shape=base.shape)
            del coo, data, i, j, slots
            slots = locate(base)
        self.reference, self.slots = base, slots
        self.base = matrix

    def apply(self, matrix, kv, film_change):
        if not np.isfinite(kv).all():
            raise ValueError('铜热导率无效')
        if matrix is not self.base:
            self._prepare(matrix)
        result = self.reference.copy()
        m = len(self.i)
        for k, slots in enumerate(self.slots):
            delta = kv[k] - self.board.materials.k_copper
            if self.mapping is None:
                unit, diagonal = self.units[k]
                edge, diag = unit*delta[0], diagonal*delta[0]
            else:
                sheet = delta*self.fill[k]*self.board.copper_thickness[k]
                edge = self.mapping @ sheet
                diag = self._diagonal(edge)
            if film_change is not None:
                diag += film_change[k]
            result.data[slots[:m]] += edge
            result.data[slots[m:2*m]] += edge
            result.data[slots[2*m:]] += diag
        return result
