"""Mixed FP64 GPU acceptance uses the actual shared operator, not global L1 alone."""
import argparse,json,os
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.sparse as sp
from adaptive.mixed_backend import Backend,_mixed_gpu_acceptance
from electrical.cudss_backend import _accept_solution

def portable():
    n=10000
    A=sp.eye(n,format='csr')
    b=np.ones(n)
    # Correct to better than mixed's 1e-9 relative tolerance, but large L1.
    y=b+5.e-13
    strict=dict(max_l1_W=0.)
    try:_accept_solution(A,b,y,strict)
    except RuntimeError as e:assert 'residual rejected' in str(e)
    else:raise AssertionError('Legacy strict acceptance changed')
    st=dict(max_l1_W=0.)
    _accept_solution(A,b,y,st,_mixed_gpu_acceptance)
    assert st['last_mixed_validation']['accepted'] and st['max_l1_W']>1.e-10
    try:_accept_solution(A,b,b+.001,st,_mixed_gpu_acceptance)
    except RuntimeError:pass
    else:raise AssertionError('Inaccurate mixed result accepted')
    # A nonzero error on many rows with a small concentrated RHS must
    # still pass total signed power balance, not the norm alone.
    sparse_b=np.r_[1.,np.zeros(n-1)]
    biased=sparse_b+5.e-12
    ok,diag=_mixed_gpu_acceptance(A,sparse_b,biased)
    assert not ok and diag['relative']<1.e-9 and diag['balance']>diag['balance_limit']
    print('Legacy strict and mixed FP64/balance discrimination PASS')

def real(board):
    import engine
    from verify_pcb2_large import payload
    from adaptive import mixed_primary as mp,mixed_board as mb
    d=payload(board,route='multicore',mode='steady',current_A=8.,mos_W=.25,
              heat_s=2.,cool_s=0.,steps=12,load_focus=False,solver='auto')
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',mixed_backend='cudss')
    d['electrical']['enabled']=False
    d=mp._inputs(d,None);mp._check(d,None)
    gpu=Backend.from_project(d)
    try:
        problem,_=engine.board(d);system=mb.build(d,problem,backend=gpu)
        h=system.heat
        assert np.isnan(h.cut_C).all()
        q=(h.mean.T@system.base.T).T.ravel()
        print('same real matrix',h.K.shape,h.K.nnz,flush=True)
        cpu=Backend('direct')
        def solve(backend):
            t=perf_counter();factor=backend.factor(h.K,kind='thermal')
            try:x=factor.solve(q)
            finally:factor.close()
            return x,perf_counter()-t
        try:c,ct=solve(cpu)
        finally:cpu.close()
        g,gt=solve(gpu)
        delta=float(abs(c-g).max())
        stats=gpu.stats['thermal']
        print(json.dumps(dict(cpu_actual=cpu.stats['thermal']['actual'],
                              actual=stats['actual'],fallbacks=stats['fallbacks'],
                              max_node_delta_K=delta,cpu_seconds=ct,gpu_seconds=gt,
                              cpu_balance_W=float(abs(h.g.ravel()@c-q.sum())),
                              gpu_balance_W=float(abs(h.g.ravel()@g-q.sum())),
                              gpu_metrics=stats.get('gpu')),ensure_ascii=True),flush=True)
        if stats['actual']!='cudss':
            raise RuntimeError('Native cuDSS did not complete')
        if delta>.001:
            raise RuntimeError('Native GPU temperature comparison failed')
    finally:gpu.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--board',type=Path)
    a=p.parse_args();portable()
    if a.board:real(a.board)

