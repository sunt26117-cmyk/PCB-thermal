"""Offline P3: one bounded, explicitly owned fixed-board solve sequence."""
from dataclasses import dataclass, fields, is_dataclass
from hashlib import blake2b
from time import perf_counter
from threading import get_ident

import numpy as np
import shapely as s
from pcbthermal import memory

from .mixed_backend import Backend
from .nonmatching_block import BlockSolve
from .nonmatching_direct import build_independent


def _snapshot(value):
    """Exact input snapshot, including mutable arrays and compare=False board fields."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError('Object arrays cannot identify an independent mesh')
        return (value.dtype.str, value.shape, blake2b(value.tobytes(), digest_size=32).digest())
    if isinstance(value, s.Geometry):
        return ('geometry', blake2b(value.wkb, digest_size=32).digest())
    if is_dataclass(value):
        return (type(value), tuple(_snapshot(getattr(value, f.name)) for f in fields(value)))
    if isinstance(value, dict):
        return (dict, tuple((_snapshot(k), _snapshot(v)) for k, v in value.items()))
    if isinstance(value, (tuple, list)):
        return (type(value), tuple(_snapshot(x) for x in value))
    if isinstance(value, (str, bytes, bool, int, float, np.number, np.bool_, type(None))):
        return (type(value), value)
    raise TypeError(f'Unsupported P3 cache input {type(value).__name__}')


@dataclass(frozen=True)
class StepResult:
    rise: np.ndarray
    field: np.ndarray
    stats: dict
    _key: tuple


class IndependentSession:
    """Single-owner, one active geometry, one active dt; no process/global cache.

    Inputs are the already prepared P3 geometry and fixed board. Power changes
    are safe only on the same active set and fixed plan. Callers pass the prior
    accepted state explicitly for backward Euler. No automatic temperature seed.
    """
    def __init__(self, *, coarse_mm=None):
        self._coarse_mm = coarse_mm
        self._backend = Backend('direct')
        self._backend.mesh_tag = 'independent'
        self._transient = None
        self._solver = self._key = None
        self._closed = False
        self._owner = get_ident()
        self._busy = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def fallbacks(self):
        return tuple(self._backend.stats['thermal']['fallbacks'])

    @property
    def model(self):
        """Read the current job's assembled mesh for probe and display operators."""
        self._check_owner()
        if self._solver is None:
            raise RuntimeError('Independent model is not assembled')
        return self._solver.model

    def begin_request(self):
        self._check_owner()
        for solver in (self._solver,self._transient):
            if solver is not None:
                solver.from_prior_job = bool(solver.factors and all(f.solver is not None for f in solver.factors))

    def retained_bytes(self):
        model = self.model
        # CAD, overlap maps, sparse operators, thermal and geometric controls.
        size = (32 << 20) + 1152*sum(len(m.xy) for m in model.meshes) + 48*model.K.nnz
        return int(size + sum(s.factor_bytes() for s in (self._solver,self._transient) if s is not None))

    def separate_transient(self):
        """Do not duplicate a large steady factor on constrained desktops."""
        from .job_cache import _fits
        self._check_owner()
        # The second solver also owns a full transient CSR, unlike steady K.
        K = self.model.K
        csr = sum(a.nbytes for a in (K.data,K.indices,K.indptr)) + 16*K.shape[0]
        if self._transient is None and _fits(self.retained_bytes()+self._solver.factor_bytes()+csr):
            self._transient = BlockSolve(self.model, self._backend, self._coarse_mm)
        return self._transient is not None

    def _drop(self):
        if self._transient is not None:
            self._transient.close()
            self._transient = None
        if self._solver is not None:
            self._solver.close()
        self._solver = self._key = None

    def close(self):
        self._check_owner()
        self._drop()
        self._backend.close()
        self._closed = True

    def _check_owner(self):
        if get_ident() != self._owner or self._busy:
            raise RuntimeError('P3 session requires exclusive ownership by its creating thread')

    def solve(self, board, domain, copper, pitch, *, sources=(), probes=(), dt=None,
              previous=None, maxiter=400, progress=None, packages=(), feedback=None, **geometry):
        self._check_owner()
        if self._closed:
            raise RuntimeError('Independent session is closed')
        start = perf_counter()
        self._busy = True
        try:
            if dt is not None:
                dt = float(dt)
                if not np.isfinite(dt) or dt <= 0.:
                    raise ValueError('Time step must be finite and positive')
            if board.h_mode != 'manual':
                raise ValueError('P3 requires fixed boundary coefficients')
            sources = tuple(sources)
            copper = tuple(copper)
            watts = np.asarray([w for _, _, w in sources], dtype=float)
            if watts.shape != (len(sources),) or not np.isfinite(watts).all() or (watts < 0).any():
                raise ValueError('Invalid P3 source power')
            # On prescribed uniform meshes only positivity affects heated traces.
            # On adaptive meshes the planning radius can depend on power density.
            # A zero-watt device still has a physical contact and thermal mass.
            # Unit weights here only request the geometry maps. coupled() replaces
            # all temporary loads before any solve.
            if packages:
                sources = tuple((k,r,1.) for k,r,_ in sources)
            adaptive = geometry.get('levels') is not None or geometry.get('detail') is not None
            # A time record reserves every declared footprint, including the
            # currently inactive ones. Never change adaptive planning by fiat.
            reserved = geometry.get('reserve_sources', False)
            if reserved and adaptive:
                raise ValueError('P3 scheduled loads require a fixed mesh plan')
            footprints = tuple((i, r, w if adaptive else (reserved or w > 0)) for i, r, w in sources)
            key = _snapshot((board, domain, copper, pitch, footprints, probes, geometry, packages, self._coarse_mm))
            if feedback is not None:
                key = (key, feedback)
            if previous is not None and (dt is None or not isinstance(previous, StepResult)
                                         or previous._key != key):
                raise ValueError('Previous rise belongs to another P3 model or steady request')
            hit = self._key == key
            timing = {}
            if not hit:
                self._drop()
                model = build_independent(board, domain, copper, pitch, sources=sources,
                                          retain_sources=True, backend=self._backend, timing=timing, feedback=feedback, **geometry)
                if feedback is not None:
                    feedback.pad_maps = model.source_maps
                if packages:
                    from .independent_package import coupled
                    model = coupled(model, packages, watts)
                if geometry.get('boundary'):
                    from .independent_enclosure import attach
                    model = attach(model, board, geometry['boundary'])
                if feedback is not None:
                    feedback.bind(model)
                self._solver = BlockSolve(model, self._backend, self._coarse_mm)
                self._key = key
            model = self._solver.model
            # A warm hit still allocates CG vectors, independent residual
            # and the full reconstructed field. Recheck live budget every time.
            extra = 160*model.C.size + 24*sum(len(mesh.xy) for mesh in model.meshes)
            if not memory.check_desktop_budget('nonmatching_vectors', memory.process_rss_bytes()+extra)[0]:
                raise MemoryError('Independent solve workspace exceeds desktop budget')
            power = np.zeros_like(model.C)
            for k, j, unit in model.source_maps:
                np.add.at(power, model.offsets[k]+unit.indices, watts[j]*unit.data)
            if not np.isclose(power.sum(), watts.sum(), rtol=1.e-10, atol=1.e-12):
                raise ValueError('P3 source map does not conserve input power')
            if not hit:
                np.testing.assert_allclose(power, model.power, rtol=1.e-10, atol=1.e-12)
            ready = perf_counter()
            solver = self._transient if dt is not None and self._transient is not None else self._solver
            opts = dict(dt=dt, maxiter=maxiter, progress=progress,
                        previous=None if previous is None else previous.rise, incremental=reserved)
            if feedback is None:
                rise, stats = solver.solve(power, **opts)
                model.power = power
            else:
                rise, stats = feedback.solve(solver, watts, opts)
                power = model.power
            field = model.reconstruct(rise)
            rise.flags.writeable = field.flags.writeable = False
            stats.update(assembly_reused=hit, mesh_s=timing.get('mesh_s',0.), assembly_s=ready-start, elapsed_s=perf_counter()-start,
                         overlap_blocks_reused=len(model.overlap_pairs) if hit else 0,
                         source_maps_reused=len(model.source_maps) if hit else 0,
                         thermal_dofs=len(rise), nnz=model.K.nnz, watts=float(power.sum()),
                         dt_s=dt, mesh_workers=model.mesh_workers, spatial_workers=model.spatial_workers,
                         overlap_workers=model.overlap_workers)
            return StepResult(rise, field, stats, key)
        except BaseException:
            self._drop()
            raise
        finally:
            self._busy = False
