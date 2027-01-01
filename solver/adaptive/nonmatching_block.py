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
def solve_block_cg(model,backend,*,maxiter=400,progress=None,coarse_mm=None):
    K=model.K
    offsets=model.offsets
    factors=[]
    P=None;coarse=None
    if coarse_mm is not None:
        from scipy.linalg import cho_factor,cho_solve
        P=coarse_prolongation(model.control_xy,coarse_mm)
        if P.shape[0]!=K.shape[0]:
            raise ValueError('Coarse mode/control mismatch')
        # Galerkin coarse operator. A bounded 512x512 factor only;
        # no diagonal floors, no change to the physical fine matrix.
        from pcbthermal import memory
        estimate=memory.process_rss_bytes()+64*K.nnz+96*K.shape[0]+16*P.shape[1]**2
        if not memory.check_desktop_budget('nonmatching_coarse',estimate)[0]:
            raise MemoryError('Coarse correction exceeds desktop memory budget')
        A=(P.T@K@P).toarray()
        coarse=cho_factor(.5*(A+A.T),lower=True,check_finite=True)
    try:
        for a,b in zip(offsets[:-1],offsets[1:]):
            f=backend.factor(K[a:b,a:b],kind='thermal')
            factors.append(f)
        def inverse(v):
            result=np.empty_like(v)
            for f,a,b in zip(factors,offsets[:-1],offsets[1:]):
                result[a:b]=f.solve(np.ascontiguousarray(v[a:b]))
                if f.actual not in ('pardiso','superlu'):
                    raise ValueError('Block CG requires a fixed direct local preconditioner')
            if coarse is not None:
                result+=P@cho_solve(coarse,P.T@v,check_finite=True)
            return result
        M=LinearOperator(K.shape,matvec=inverse,dtype=float)
        iteration=0
        norm=max(np.linalg.norm(model.power),1.e-300)
        def report(x):
            nonlocal iteration
            iteration+=1
            if progress is not None and iteration%25==0:
                progress(iteration,float(np.linalg.norm(K@x-model.power)/norm))
        result,info=cg(K,model.power,M=M,rtol=1.e-10,atol=0.,maxiter=maxiter,callback=report)
        residual=float(np.linalg.norm(K@result-model.power)/norm)
        balance=float(abs(model.g@result-model.power.sum()))
        if info!=0 or not np.isfinite(result).all() or residual>1.e-7 or balance>1.e-7:
            raise ValueError(f'Block CG rejected: status={info}, iterations={iteration}, residual={residual:g}, balance={balance:g} W')
        return result,dict(iterations=iteration,residual=residual,balance_W=balance,coarse_nodes=0 if P is None else P.shape[1])
    finally:
        for f in factors:f.close()




