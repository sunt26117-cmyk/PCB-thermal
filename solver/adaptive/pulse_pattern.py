"""Reuse *only* the graph of a layer-averaged thermal pulse.

One object is scoped to one main PicardStepper. No factor, linearisation,
temperature, load, or output array is shared with a probe or a later step.
"""
import numpy as np
import scipy.sparse as sp

from pcbthermal import memory
from .materials import CopperLaw


class PatternUnavailable(ValueError):
    """The ordinary operator remains authoritative for unsupported patterns."""


def _check(ok, reason):
    if not ok:
        raise PatternUnavailable(reason)


def _positions(base, start, end, layers, faces, cells):
    """Map each in-plane face to both CSR entries; check bijection per layer."""
    n = base.shape[0]
    _check(n <= np.iinfo(np.int32).max and base.nnz <= np.iinfo(np.int32).max, 'index_range')
    diag = np.empty(n, dtype=np.int32)
    forward = np.empty(layers*faces, dtype=np.int32)
    reverse = np.empty_like(forward)
    for layer in range(n//cells):
        lo, hi = layer*cells, (layer+1)*cells
        left, right = int(base.indptr[lo]), int(base.indptr[hi])
        rows = np.arange(lo, hi, dtype=np.int64)
        keys = np.repeat(rows*n, np.diff(base.indptr[lo:hi+1]))
        keys += base.indices[left:right]

        def locate(request):
            pos = np.searchsorted(keys, request)
            _check(pos.max(initial=-1) < len(keys) and np.array_equal(keys[pos], request),
                   'missing_conductance')
            return pos+left

        diag[lo:hi] = locate(rows*(n+1))
        if layer < layers:
            ids = slice(layer*faces, (layer+1)*faces)
            u, v = start[ids].astype(np.int64), end[ids].astype(np.int64)
            _check(np.all((lo <= u) & (u < hi) & (lo <= v) & (v < hi) & (u != v)), 'nonplanar_links')
            a = forward[ids] = locate(u*n+v)
            b = reverse[ids] = locate(v*n+u)
            # Duplicated or reversed parallel faces need the general summation.
            count = np.bincount(np.concatenate((a, b))-left)
            _check(count.max(initial=0) <= 1, 'multiple_faces_per_entry')
    return diag, forward, reverse


class PulsePattern:
    def __init__(self, net, matrix, data, stats):
        cfg = data.get('electrical') or {}
        bc = net.boundary
        law = bc.law
        cpu = (cfg.get('transient_backend', 'cpu') == 'cpu' and not cfg.get('quadtree_gpu')
               and cfg.get('fast_pulse_cpu') is True and cfg.get('variable_copper_amg') is True)
        gpu = (cfg.get('transient_backend') == 'gpu' and cfg.get('quadtree_gpu') is True
               and cfg.get('quadtree_gpu_extended') is True)
        _check((cpu or gpu) and net.iterative and data.get('runMode') == 'pulse'
               and cfg.get('action') == 'coupled' and cfg.get('thermal_mode') == 'smart'
               and not bc.variable and not bc.enclosed and law is not None and not law.local
               and not data.get('ecu') and not data.get('heatsinkBlocks') and not data.get('sources')
               and not cfg.get('additional_networks') and not cfg.get('auto_time_step'),
               'unsupported_pulse')
        n = matrix.shape[0]
        layers = len(law.thickness)
        faces, cells = len(net.mesh.faces), len(net.mesh.size)
        links = layers*faces
        _check(matrix.shape == (net.C.size, net.C.size) and cells and n % cells == 0
               and n >= layers*cells and matrix.dtype == np.float64, 'extended_operator')
        # Include transient setup temporaries, both new value vectors, and
        # a canonical CSR conversion when the input is CSC. No relaxed guard.
        need = memory.process_rss_bytes() + 32*matrix.nnz + 88*links + 48*n
        _check(memory.check_desktop_budget('pulse_pattern', need)[0], 'budget')
        # Only use the exact layer-scaling identity on a fully registered raster.
        # Leave the original law available for independent event probes.
        if law.raster_k0 is None:
            law = CopperLaw(net, data['nonlinear']['copperK'], scale_raster=True)
        _check(law.raster_k0 is not None, 'non_raster_copper')
        self.law = law
        self.source = matrix
        # thermal_ports.extend returns CSC. For this bare board its transpose
        # is already CSR. Match the entire graph and values, not just nnz.
        base = matrix.T if sp.isspmatrix_csc(matrix) else matrix
        _check(sp.isspmatrix_csr(base) and base.has_canonical_format
               and np.isfinite(base.data).all(), 'noncanonical_matrix')
        _check((base != base.T).nnz == 0, 'asymmetric_base')
        self.base = base
        self.start = net.start[:links]
        self.end = net.end[:links]
        self.diag, self.forward, self.reverse = _positions(
            base, self.start, self.end, layers, faces, cells)
        self.indices = base.indices.view()
        self.indptr = base.indptr.view()
        self.indices.flags.writeable = self.indptr.flags.writeable = False
        self.stats = stats
        stats.update(active=True, builds=1, stored_index_bytes=int(
            self.diag.nbytes+self.forward.nbytes+self.reverse.nbytes))

    def _wrap(self, values):
        out = sp.csr_matrix((values, self.indices, self.indptr), shape=self.base.shape, copy=False)
        # The arrays are shared exclusively with the verified canonical base.
        out.has_canonical_format = True
        return out

    def assemble(self, matrix, state):
        _check(matrix is self.source, 'changed_base')
        delta, hanging = self.law.raster_delta(state)
        delta = delta.ravel()
        values = self.base.data.copy()
        values[self.forward] -= delta
        values[self.reverse] -= delta
        # With a graph Laplacian the same edge adds to both diagonal entries.
        n = self.law.net.board_size
        degree = np.bincount(self.start, delta, minlength=n)
        degree += np.bincount(self.end, delta, minlength=n)
        values[self.diag[:n]] += degree
        self.stats['updates'] += 1
        return self._wrap(values), hanging

    def stage(self, k, capacity, dt, weight):
        _check(k.shape == self.base.shape and np.shares_memory(k.indices, self.indices)
               and np.shares_memory(k.indptr, self.indptr), 'changed_stage_graph')
        values = k.data * weight
        values[self.diag] += capacity/dt
        return self._wrap(values)
