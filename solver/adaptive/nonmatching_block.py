"""Memory-bounded layer-block preconditioned CG, with true residual verification."""
import numpy as np
from scipy.sparse.linalg import LinearOperator,cg


def coarse_prolongation(coords,spacing_mm,max_nodes=512):
    """Shared coarse temperature modes used ONLY as an algebraic preconditioner."""
    import scipy.sparse as sp
    xy=np.concatenate(coords,axis=0)
    lo=xy.min(axis=0);hi=xy.max(axis=0)
    if not np.isfinite(spacing_mm) or spacing_mm<=0. or np.any(hi<=lo):
        raise ValueError('Invalid coarse preconditioner geometry')
    steps=np.maximum(1,np.ceil((hi-lo)/spacing_mm)).astype(int)
    if np.prod(steps+1)>max_nodes:
        raise ValueError('Coarse preconditioner exceeds bounded dense factor budget')
    p=(xy-lo)/(hi-lo)*steps
    cell=np.minimum(np.floor(p).astype(int),steps-1)
    f=p-cell
    ix,iy=cell.T;u,v=f.T
    nx=steps[0]+1
    col=np.stack((iy*nx+ix,iy*nx+ix+1,(iy+1)*nx+ix+1,(iy+1)*nx+ix),axis=1)
    w=np.stack(((1-u)*(1-v),u*(1-v),u*v,(1-u)*v),axis=1)
    P=sp.csr_matrix((w.ravel(),(np.repeat(np.arange(len(xy)),4),col.ravel())),
                    shape=(len(xy),int(np.prod(steps+1))))
    P.eliminate_zeros()
    keep=np.asarray(P.sum(axis=0)).ravel()>0
    P=P[:,keep].tocsr()
    if P.data.min(initial=0)<-1.e-10 or np.any(abs(P.sum(axis=1).A1-1)>1.e-12):
        raise ValueError('Invalid coarse partition of unity')
    return P


class BlockSolve:
    """One live P3 operator. Never share a numeric factor across different matrices."""

    def __init__(self, model, backend, coarse_mm):
        self.model = model
        self.backend = backend
        self.coarse_mm = coarse_mm
        self.factors = []
        self.matrix = self.P = self.coarse = self.dt = None

    def close(self):
        for f in self.factors:
            f.close()
        self.factors.clear()
        self.matrix = self.P = self.coarse = self.dt = None

    def factor_bytes(self):
        from pcbthermal import fvm
        size = 0
        if self.P is not None:
            size += 24*self.P.nnz
        if self.coarse is not None:
            size += self.coarse[0].nbytes
        # The steady CSR is model.K itself, already counted by the session.
        # Account separately for the transient CSR, including its index width.
        if self.matrix is not None and self.matrix is not self.model.K:
            size += sum(a.nbytes for a in (self.matrix.data,self.matrix.indices,self.matrix.indptr))
        for f in self.factors:
            n = f.matrix.shape[0]
            size += 32*f.matrix.nnz + 128*n
            for lu in (f.solver, f.previous_lu):
                if lu is None:
                    continue
                if isinstance(lu, fvm._PardisoFactor):
                    mem = [lu._iparm(i) for i in (15,16,17)]
                    if all(v and v > 0 for v in mem):
                        size += 1024*max(mem[0],mem[1]+mem[2])
                    else:
                        size += f.direct_bytes
                elif hasattr(lu, 'nnz'):
                    size += 24*lu.nnz+(1<<20)
                else:
                    size += f.direct_bytes
        return int(size)

    def _prepare(self, dt):
        from pcbthermal import memory
        import scipy.sparse as sp
        from scipy.linalg import cho_factor
        if self.matrix is not None and dt == self.dt:
            return True
        model = self.model
        # Only the static physical K and one active integration matrix survive.
        self.from_prior_job = False
        self.matrix = self.coarse = None
        K = model.K
        if dt is not None:
            need = memory.process_rss_bytes() + 32*K.nnz + 112*K.shape[0]
            if not memory.check_desktop_budget('nonmatching_mass', need)[0]:
                raise MemoryError('Transient matrix exceeds desktop budget')
            K = (K + sp.diags(model.C/dt)).tocsr()
            if not np.isfinite(K.data).all():
                raise ValueError('Invalid independent transient matrix')
        if self.coarse_mm is not None:
            if self.P is None:
                self.P = coarse_prolongation(model.control_xy, self.coarse_mm)
            P = self.P
            if P.shape[0] != K.shape[0]:
                raise ValueError('Coarse mode/control mismatch')
            estimate = memory.process_rss_bytes()+64*K.nnz+96*K.shape[0]+16*P.shape[1]**2
            if not memory.check_desktop_budget('nonmatching_coarse', estimate)[0]:
                raise MemoryError('Coarse correction exceeds desktop memory budget')
            A = (P.T@K@P).toarray()
            from time import perf_counter
            start = perf_counter()
            self.coarse = cho_factor(.5*(A+A.T), lower=True, check_finite=True)
            self.coarse_s = perf_counter()-start
        for i, (a, b) in enumerate(zip(model.offsets[:-1], model.offsets[1:])):
            if i == len(self.factors):
                self.factors.append(self.backend.factor(K[a:b, a:b], kind='thermal'))
            else:
                # Backend checks the canonical CSR graph and all values. For
                # changed diagonals PARDISO may retain phase 11, never phase 22.
                self.factors[i] = self.backend.factor(K[a:b, a:b], kind='thermal', reuse=self.factors[i])
        self.dt, self.matrix = dt, K
        return False

    def _inverse(self, v):
        from scipy.linalg import cho_solve
        result = np.empty_like(v)
        offsets = self.model.offsets
        for f, a, b in zip(self.factors, offsets[:-1], offsets[1:]):
            result[a:b] = f.solve(np.ascontiguousarray(v[a:b]))
            if f.actual not in ('pardiso', 'superlu'):
                raise ValueError('Block CG requires a fixed direct local preconditioner')
        if self.coarse is not None:
            result += self.P @ cho_solve(self.coarse, self.P.T@v, check_finite=True)
        return result

    def solve(self, power, *, dt=None, previous=None, maxiter=400, progress=None, incremental=False):
        from time import perf_counter
        before = perf_counter()
        model = self.model
        stats = self.backend.stats['thermal']
        numeric, symbolic = stats['factors'], stats.get('symbolic_reuses', 0)
        if dt is not None and (not np.isfinite(dt) or dt <= 0.):
            raise ValueError('Invalid independent time step')
        if previous is not None and (dt is None or previous.shape != power.shape or not np.isfinite(previous).all()):
            raise ValueError('Invalid previous rise')
        factor_start = stats.get('numeric_factor_s',0.)
        self.coarse_s = 0.
        reused = self._prepare(dt)
        K = self.matrix
        # For a short pulse on a hot board, solving for absolute rise makes
        # C*T_old/dt dominate the CG tolerance and can erase the entire pulse.
        # Solve the equivalent backward Euler equation for the change instead.
        rhs = power
        if previous is not None:
            rhs = power - model.K@previous if incremental else power + (model.C/dt)*previous
        if not np.isfinite(rhs).all():
            raise ValueError('Nonfinite heat input')
        prepared = perf_counter()
        M = LinearOperator(K.shape, matvec=self._inverse, dtype=float)
        iteration = 0
        norm = np.linalg.norm(rhs)
        if not np.isfinite(norm) or (norm == 0 and rhs.any()):
            raise ValueError('P3 功率向量超出有效数值范围')
        norm = max(norm, 1.e-300)

        def report(x):
            nonlocal iteration
            iteration += 1
            if progress is not None and iteration % 25 == 0:
                progress(iteration, float(np.linalg.norm(K@x-rhs)/norm))

        result, info = cg(K, rhs, M=M, rtol=1.e-10, atol=0., maxiter=maxiter, callback=report)
        residual = float(np.linalg.norm(K@result-rhs)/norm)
        storage = 0.
        if dt is not None:
            delta = result if previous is None or incremental else result-previous
            if previous is not None and incremental:
                result = previous + delta
            storage = float(model.C@delta/dt)
        balance = float(abs(model.g@result + storage - power.sum()))
        if (info != 0 or not np.isfinite(result).all() or not np.isfinite([residual, balance]).all()
                or residual > 1.e-7 or balance > 1.e-7):
            raise ValueError(f'Block CG rejected: status={info}, iterations={iteration}, residual={residual:g}, balance={balance:g} W')
        built = stats['factors']-numeric
        local_s = stats.get('numeric_factor_s',0.) - factor_start
        prior = bool(iteration and reused and self.from_prior_job and not built)
        if iteration:
            self.from_prior_job = False
        return result, dict(iterations=iteration, residual=residual, balance_W=balance,
                            cross_job_factor_reused=prior, factor_s=local_s+self.coarse_s,
                            local_factor_s=local_s, coarse_factor_s=self.coarse_s,
                            coarse_nodes=0 if self.P is None else self.P.shape[1],
                            matrix_reused=reused, coarse_reused=reused and self.coarse is not None,
                            numeric_builds=built, numeric_reuses=len(self.factors)-built if iteration else 0,
                            symbolic_reuses=stats.get('symbolic_reuses', 0)-symbolic,
                            actual=[f.actual for f in self.factors] if iteration else [],
                            prepare_s=prepared-before, cg_s=perf_counter()-prepared)


def solve_block_cg(model, backend, *, maxiter=400, progress=None, coarse_mm=None):
    """Preserve the original one-shot entry point and resource lifetime."""
    solver = BlockSolve(model, backend, coarse_mm)
    try:
        return solver.solve(model.power, maxiter=maxiter, progress=progress)
    finally:
        solver.close()




