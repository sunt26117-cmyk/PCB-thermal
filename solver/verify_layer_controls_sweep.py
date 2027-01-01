"""Same-assembly candidate sweep of experimental P2.1. Local private PCB2."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import psutil
import gc

from adaptive import mixed_primary as mp,mixed_board as mb
from adaptive.mixed_backend import Backend
from adaptive.layer_controls import build_layout,enrich
from verify_pcb2_large import payload
import engine


def solve_matrix(backend,K,q):
    t=perf_counter(); factor=backend.factor(K,kind='thermal')
    try:
        result=factor.solve(q)
        cold=perf_counter()-t
        t=perf_counter()
        repeats=[factor.solve(q*(1+.01*i)) for i in (1,2,3)]
        warm=(perf_counter()-t)/3
        for i,r in enumerate(repeats,1):
            if not np.allclose(r,result*(1+.01*i),rtol=1.e-7,atol=1.e-7):
                raise ValueError('Repeated RHS differs from linear reference')
    finally:
        factor.close()
    return result,cold,warm


def run(board,out,limits,uniform_interior=False):
    d=payload(board,route='multicore',mode='steady',current_A=8.,mos_W=.25,
              heat_s=2.,cool_s=0.,steps=12,load_focus=False,solver='auto')
    d['electrical']['enabled']=False
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',mixed_backend='direct')
    d=mp._inputs(d,None);mp._check(d,None)
    backend=Backend.from_project(d)
    rows=[]
    try:
        t=perf_counter()
        problem,_=engine.board(d)
        system=mb.build(d,problem,backend=backend)
        h=system.heat;K=h.K;c=h.C.ravel();g=h.g.ravel()
        q=(h.mean.T@system.base.T).T.ravel()
        build_s=perf_counter()-t
        ref,ref_cold,ref_warm=solve_matrix(backend,K,q)
        refp=np.asarray(system.probes@ref).ravel()
        print(json.dumps(dict(shared_nodes=int(K.shape[0]),nnz=int(K.nnz),construction_s=build_s,ref_cold_s=ref_cold,ref_warm_s=ref_warm)),flush=True)
        for edge in limits:
            layout,meshes,plan=build_layout(system,d,passes=3,short_edge_mm=edge,uniform_interior=uniform_interior)
            del meshes
            selected=layout
            for iteration in range(3):
                t=perf_counter()
                M,cr,gr,qr=selected.project(K,c,g,q)
                assembly=perf_counter()-t
                y,cold,warm=solve_matrix(backend,M,qr)
                actual=selected.reconstruct(y).ravel()
                err=np.abs(actual-ref)
                residual=q-K@actual
                indicator=(residual/K.diagonal()).reshape(h.C.shape)
                p1=np.asarray(system.probes@actual).ravel()
                row=dict(short_edge_mm=edge,uniform_interior=uniform_interior,iteration=iteration,layer_counts=selected.counts.tolist(),
                         dofs=int(M.shape[0]),nnz=int(M.nnz),planning_s=plan['planning_s'],
                         assembly_s=assembly,cold_factor_solve_s=cold,warm_rhs_s=warm,
                         max_K=float(err.max()),p95_K=float(np.percentile(err,95)),
                         peak_delta_K=float(abs(actual.max()-ref.max())),probe_delta_K=float(np.max(abs(p1-refp),initial=0.)),
                         capacity_relative=float(abs(cr.sum()/c.sum()-1)),
                         balance_W=float(abs(q.sum()-g@actual)),
                         projected_residual_W=float(abs(selected.Q.T@residual).max(initial=0.)))
                gate=row['max_K']<=.5 and row['p95_K']<=.05 and row['peak_delta_K']<=.1 and row['probe_delta_K']<=.1 and row['balance_W']<=1.e-7*max(1.,q.sum()) and row['projected_residual_W']<=1.e-7*max(1.,q.sum())
                row['numerical_gate_passed']=bool(gate)
                rows.append(row)
                print(json.dumps(row),flush=True)
                del M,cr,gr,qr,y,actual,err,residual
                if gate or iteration==2:break
                selected,promoted=enrich(selected,indicator,tol=.005,max_promote=1500)
                row['promoted_for_next']=promoted
                if not promoted:break
            del layout,selected
            gc.collect()
        report=dict(scope='same-assembly pure thermal nested layer-control candidate sweep; no production route',
                    shared=dict(dofs=int(K.shape[0]),nnz=int(K.nnz),capacity=float(c.sum()),build_s=build_s,
                                cold_factor_solve_s=ref_cold,warm_rhs_s=ref_warm,peak_C=float(ref.max()+d['ambient'])),
                    limits=limits,rows=rows,backend=backend.stats)
        out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    finally:backend.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--board',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--limits',nargs='+',type=float,default=[.025,.05,.08,.12])
    p.add_argument('--uniform-interior',action='store_true')
    a=p.parse_args()
    if a.out.exists():p.error('Refusing to overwrite existing report')
    run(a.board,a.out,a.limits,a.uniform_interior)
