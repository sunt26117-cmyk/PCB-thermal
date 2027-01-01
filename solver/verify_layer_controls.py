"""P2.1 independent thermal-only projection verification.

No production dispatch. Run with no argument for analytic and fan tests.
Private PCB2: --board <local ZIP> --out <new local JSON>.
Reports are local; no raw Gerber or full temperature field is exported.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.sparse as sp

from adaptive.layer_controls import LayerLayout,contract,build_layout,enrich,candidate_masks
from adaptive.hybrid_mesh import Mesh


def synthetic():
    # Two independent 3-node sheets, in-plane g=1, matched z-g=2,
    # each node-to-ambient g=1. Both isothermal fields are an exact solution:
    # 3*T1-2*T2=3, -2*T1+3*T2=0 -> 1.8 K, 1.2 K.
    L=sp.csr_matrix([[1,-1,0],[-1,2,-1],[0,-1,1]],dtype=float)
    I=sp.eye(3,format='csr')
    K=sp.bmat([[L+3*I,-2*I],[-2*I,L+3*I]],format='csr')
    c=np.array([1.,2.,3.,4.,5.,6.]);g=np.ones(6);q=np.array([3.,3.,3.,0.,0.,0.])
    p1=sp.csr_matrix([[1.,0.],[.5,.5],[0.,1.]])
    layout=LayerLayout((p1,I))
    R,cr,gr,qr=layout.project(K,c,g,q)
    theta=layout.reconstruct(np.linalg.solve(R.toarray(),qr))
    np.testing.assert_allclose(theta,[[1.8]*3,[1.2]*3],atol=1.e-12)
    np.testing.assert_allclose(R.toarray(),R.toarray().T,atol=1.e-12)
    np.testing.assert_allclose(R@np.ones(R.shape[0]),gr,atol=1.e-12)
    np.testing.assert_allclose([cr.sum(),qr.sum(),gr.sum()],[21.,9.,6.],atol=1.e-12)
    assert np.all(np.linalg.eigvalsh(R.toarray())>0)
    # Nonuniform forcing is not exactly represented; enrichment restores
    # independent middle row without changing other interpolation rows.
    nonuniform=np.array([0.,9.,0.,0.,0.,0.])
    R,_,_,qr=layout.project(K,c,g,nonuniform)
    coarse=layout.reconstruct(np.linalg.solve(R.toarray(),qr)).ravel()
    truth=np.linalg.solve(K.toarray(),nonuniform)
    assert np.max(abs(coarse-truth))>.1
    r=(nonuniform-K@coarse).reshape(2,3)/K.diagonal().reshape(2,3)
    refined,promoted=enrich(layout,r,tol=.001,max_promote=10)
    assert promoted==1
    R,_,_,qr=refined.project(K,c,g,nonuniform)
    np.testing.assert_allclose(refined.reconstruct(np.linalg.solve(R.toarray(),qr)).ravel(),truth,atol=1.e-12)
    # A closed P1 fan whose center is the only candidate. Boundary
    # candidates intentionally included and must remain locked.
    xy=np.array([[0.,0.],[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
    tri=np.array([[0,1,2],[0,2,3],[0,3,4],[0,4,1]])
    m=Mesh(xy,tri,np.empty((0,4),int))
    P,coarse=contract(m,np.ones(5,bool),np.ones(5),passes=2)
    assert P.shape==(5,4)
    np.testing.assert_allclose(P@coarse.xy,xy,atol=1.e-12)
    np.testing.assert_allclose(P@np.ones(4),np.ones(5),atol=1.e-12)
    assert P.data.min()>=0
    from types import SimpleNamespace as NS
    m=Mesh(np.array([[.5,.5],[.505,.5],[.5,.55],[.45,.5],[.5,.45]]),tri,np.empty((0,4),int))
    heat=NS(mesh=m,integration_mesh=m,fill=np.array([[True]*4,[False,True,True,False]]),prolong_xy=None)
    case=NS(bounds=(0.,0.,1.,1.),driven=[],vias=[],passive_vias=[],slot_rims=[])
    sys=NS(heat=heat,case=case,pitch=.1,levels=np.full((10,10),3,np.uint8))
    flags,_=candidate_masks(sys,{},short_edge_mm=.025)
    assert flags[0][0] and not flags[1][0] and flags[0].sum()==1
    protected,_=candidate_masks(sys,{'probes':[['p',1,.5,.5,.02,.02]]})
    assert not protected[0][0]
    print('P2.1 analytic, enrichment, and protected-fan checks passed',flush=True)


def measure(board,out,passes=3,enrich_rounds=2):
    from verify_pcb2_large import payload
    from adaptive import mixed_primary as mp,mixed_board as mb
    from adaptive.mixed_backend import Backend
    import engine, psutil, shapely as s
    d=payload(board,route='multicore',mode='steady',current_A=8.,mos_W=.25,
              heat_s=2.,cool_s=0.,steps=12,load_focus=False,solver='auto')
    # Same private CAD and stack, deliberately pure heat (six 0.25 W sources).
    d['electrical']['enabled']=False
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',mixed_backend='direct')
    d=mp._inputs(d,None); mp._check(d,None)
    backend=Backend.from_project(d)
    try:
        start=perf_counter()
        print('P2.1 pure thermal, fixed k, bare PCB2, available GiB',
              round(psutil.virtual_memory().available/2**30,2),flush=True)
        problem,_=engine.board(d)
        system=mb.build(d,problem,backend=backend)
        h=system.heat;K=h.K;c=h.C.ravel();g=h.g.ravel()
        q=(h.mean.T@system.base.T).T.ravel()
        print('shared nodes',h.C.shape,'power W',q.sum(),'build s',perf_counter()-start,flush=True)
        assert np.isclose(q.sum(),sum(row[6] for row in d['sources']),rtol=0,atol=1.e-10)
        t=perf_counter()
        factor=backend.factor(K,kind='thermal')
        try: ref=factor.solve(q)
        finally:factor.close()
        solve_ref=perf_counter()-t
        ref_balance=abs(q.sum()-float(g@ref))
        if not np.isfinite(ref).all() or ref_balance>1.e-7*max(1.,q.sum()):
            raise ValueError('Shared baseline energy balance failed')
        print('shared solution peak',float(ref.max()+d['ambient']),'s',solve_ref,flush=True)
        t=perf_counter()
        layout,meshes,plan=build_layout(system,d,passes=passes)
        print('per-layer controls',layout.counts.tolist(),'plan s',plan['planning_s'],flush=True)
        rows=[]; selected=layout
        for iteration in range(enrich_rounds+1):
            t1=perf_counter()
            R,cr,gr,qr=selected.project(K,c,g,q)
            assembly=perf_counter()-t1
            t1=perf_counter()
            factor=backend.factor(R,kind='thermal')
            try: reduced=factor.solve(qr)
            finally:factor.close()
            solve_s=perf_counter()-t1
            recovered=selected.reconstruct(reduced).ravel()
            diff=np.abs(recovered-ref)
            residual=q-K@recovered
            local_indicator=(residual/K.diagonal()).reshape(h.C.shape)
            balance=abs(q.sum()-float(g@recovered))
            projected_residual=float(abs(selected.Q.T@residual).max(initial=0.))
            # Reconstruct into the shared control grid, including precisely
            # the same physical probe weights as the baseline; no display
            # pixels used as quantitative oracle.
            p0=np.asarray(system.probes@ref).ravel()
            p1=np.asarray(system.probes@recovered).ravel()
            probe_delta=float(np.max(abs(p1-p0),initial=0.))
            row=dict(iteration=iteration,layer_counts=selected.counts.tolist(),
                     thermal_dofs=int(R.shape[0]),nnz=int(R.nnz),
                     total_capacity_J_K=float(cr.sum()),balance_W=balance,
                     projected_residual_W=projected_residual,
                     max_shared_node_delta_K=float(diff.max()),p95_shared_node_delta_K=float(np.percentile(diff,95)),
                     peak_delta_K=float(abs(recovered.max()-ref.max())),max_probe_delta_K=probe_delta,
                     max_residual_indicator_K=float(abs(local_indicator).max()),
                     assembly_s=assembly,solve_s=solve_s)
            gate=(row['max_shared_node_delta_K']<=.5 and row['p95_shared_node_delta_K']<=.05
                  and row['peak_delta_K']<=.1 and row['max_probe_delta_K']<=.1
                  and balance<1.e-7*max(1.,q.sum()) and projected_residual<1.e-7*max(1.,q.sum()))
            row['numerical_gate_passed']=bool(gate)
            rows.append(row)
            print(json.dumps(row),flush=True)
            if gate or iteration==enrich_rounds:
                break
            selected,promoted=enrich(selected,local_indicator,tol=.005,max_promote=1000)
            row['promoted_for_next']=promoted
            if not promoted:break
            del R,cr,gr,qr,reduced,recovered,residual,local_indicator
        report=dict(scope='P2.1 standalone pure heat nested projection; not production UI or hardware',
                    conditions=dict(source_W=[r[6] for r in d['sources']],ambient_C=d['ambient'],mode='steady',preset='fast'),
                    shared=dict(dofs=int(K.shape[0]),nnz=int(K.nnz),capacity_J_K=float(c.sum()),balance_W=ref_balance,
                                solve_s=solve_ref,peak_C=float(ref.max()+d['ambient']),integration_xy=len(h.integration_mesh.xy)),
                    planning=plan,iterations=rows,backend=backend.stats,total_s=perf_counter()-start)
        out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        return report
    finally:
        backend.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--board',type=Path);ap.add_argument('--out',type=Path)
    ap.add_argument('--passes',type=int,default=3);ap.add_argument('--enrich-rounds',type=int,default=2)
    arg=ap.parse_args()
    if arg.board is None:
        synthetic()
    else:
        if arg.out is None or arg.out.exists():ap.error('New --out path required')
        measure(arg.board,arg.out,arg.passes,arg.enrich_rounds)
