"""P3.2 bridge: independent layer *temperature bases* over existing fine physics.

This test intentionally retains the full shared integration matrix including
original copper/material corrections, holes, plated barrels and slot links.
It does NOT yet replace physical integration with the P3 overlap operator.
It isolates the spatial basis error before a riskier via/arc refactor.
"""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import scipy.sparse as sp

from adaptive.hybrid_mesh import build_mesh
from adaptive.hybrid_fem import sampling
from adaptive.layer_controls import LayerLayout


def remove_roundoff_columns(P,coords,fine_xy,limit=1.e-10):
    """Discard numerically unsupported interpolation columns only.

    This is not a mesh tolerance, diagonal floor, or weak-physics deletion.
    Check lost per-row weight and original affine coordinates independently.
    """
    P=P.tocsr(copy=True)
    P.eliminate_zeros()
    support=np.asarray(P.max(axis=0).toarray()).ravel()
    zero=support==0.
    weak=(support>0.)&(support<=limit)
    keep=~(zero|weak)
    if not keep.any():
        raise ValueError('No supported independent basis')
    P=P[:,keep].tocsr()
    row_sum=P.sum(axis=1).A1
    loss=float(abs(row_sum-1.).max(initial=0.))
    if np.any(row_sum<=0.) or loss>1.e-8:
        raise ValueError('Refuse meaningful partition-weight removal')
    P=(sp.diags(1./row_sum)@P).tocsr()
    if P.data.min(initial=0)<-1.e-10:
        raise ValueError('Signed independent interpolation')
    constant=float(abs(P.sum(axis=1).A1-1.).max(initial=0.))
    affine=float(abs(P@coords[keep]-fine_xy).max(initial=0.))
    if constant>1.e-10 or affine>2.e-8:
        raise ValueError(f'Independent interpolation fails linear patch: {affine:g} mm')
    return P,keep,dict(zero_columns=int(zero.sum()),roundoff_columns=int(weak.sum()),max_lost_row_weight=loss,
                       constant_error=constant,affine_error_mm=affine)


def independent_map(mesh,fine):
    """Conservative point representation; no out-of-domain extrapolation."""
    original=sampling(mesh,fine.xy).tocsr()
    P,used,item=remove_roundoff_columns(original,mesh.xy,fine.xy)
    item.update(mesh_nodes=len(mesh.xy),used_nodes=int(used.sum()),unused_nodes=int((~used).sum()),nnz=int(P.nnz),
                min_column_max=float(np.asarray(P.max(axis=0).toarray()).min()))
    return P,item


def oracle():
    import shapely as s
    area=s.box(0,0,1.2,1.2)
    fine=build_mesh(area,.1)
    a=build_mesh(area,.3);b=build_mesh(area,.4)
    p,_=independent_map(a,fine);q,_=independent_map(b,fine)
    np.testing.assert_allclose(p@np.ones(p.shape[1]),1)
    np.testing.assert_allclose(q@np.ones(q.shape[1]),1)
    dust=sp.csr_matrix([[1-1.e-14,0.,1.e-14],[0.,1.,0.]])
    clean,keep,info=remove_roundoff_columns(dust,np.array([[0.,0.],[1.,0.],[.5,0.]]),np.array([[0.,0.],[1.,0.]]))
    np.testing.assert_array_equal(keep,[True,True,False])
    np.testing.assert_allclose(clean.toarray(),np.eye(2),atol=1.e-12)
    assert info['roundoff_columns']==1
    from adaptive.hybrid_fem import operators
    op=operators(fine);n=len(fine.xy);ar=op.areas*1.e-6
    D=op.stiffness(.01)
    z=sp.diags(op.mean.T@(ar*300))
    g=np.r_[op.mean.T@(ar*10),op.mean.T@(ar*20)]
    K=sp.block_diag([D,D])+sp.bmat([[z,-z],[-z,z]])+sp.diags(g)
    heat=np.r_[op.mean.T@(op.areas/area.area*.003),np.zeros(n)]
    layout=LayerLayout((p,q))
    R,c,gr,rhs=layout.project(K,np.ones(2*n),g,heat)
    from scipy.sparse.linalg import spsolve
    T=layout.reconstruct(spsolve(R,rhs))
    truth=np.linalg.solve([[310,-300],[-300,320]],np.array([.003,0.])/area.area*1.e6)
    np.testing.assert_allclose(T[0],truth[0],atol=1.e-8)
    np.testing.assert_allclose(T[1],truth[1],atol=1.e-8)
    print('Independent basis affine and original-matrix vertical-network oracle passed',flush=True)


def measure(board,out):
    from verify_pcb2_large import payload
    from adaptive import mixed_primary as mp,mixed_board as mb
    from adaptive.hybrid_heat import HeatNetwork
    from adaptive.mixed_backend import Backend
    import engine
    if board is None:
        from benchmark_auto_hybrid import project
        d=project(False)
        d['sources']=[[*r[:-1],.25] for r in d['sources']]
        source='repository BLDC fixture'
    else:
        d=payload(board,route='multicore',mode='steady',current_A=8.,mos_W=.25,
                  heat_s=2.,cool_s=0.,steps=12,load_focus=False,solver='auto')
        source='local private PCB2'
    if d.get('electrical'):
        d['electrical']['enabled']=False
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',mixed_backend='direct')
    d=mp._inputs(d,None);mp._check(d,None)
    captured={}
    old=HeatNetwork.apply_controls
    def save(heat,macro,prolong):
        # Only retain references to original physical arrays before existing
        # production contraction replaces them. No source edits or bypass.
        captured.update(K=heat.K,c=heat.C.ravel(),g=heat.g.ravel(),mesh=heat.mesh,
                        W=mb._probe_matrix(heat,d['probes'],integration=True))
        return old(heat,macro,prolong)
    backend=Backend.from_project(d)
    try:
        t=perf_counter();problem,_=engine.board(d)
        with patch.object(HeatNetwork,'apply_controls',save):
            system=mb.build(d,problem,backend=backend)
        h=system.heat
        if not captured or h.prolong_xy is None or not np.isnan(h.cut_C).all():
            raise ValueError('Expected whole-board shared-constrained heat network')
        fine=captured['mesh'];K=captured['K'];c=captured['c'];g=captured['g']
        W=captured['W'];Pshared=h.prolong_xy
        q=(h.op.mean.T@system.base.T).T.ravel()
        qs=(h.mean.T@system.base.T).T.ravel()
        actual_qs=(Pshared.T@q.reshape(h.board.layers,-1).T).T.ravel()
        np.testing.assert_allclose(actual_qs,qs,rtol=1.e-12,atol=1.e-12)
        n=len(fine.xy);layers=h.board.layers
        assert K.shape==(layers*n,layers*n) and len(q)==len(c)==len(g)==layers*n
        print(json.dumps(dict(shared_control_dofs=h.C.size,original_integration_dofs=K.shape[0],
                              fine_nnz=K.nnz,build_s=perf_counter()-t,power_W=float(q.sum()))),flush=True)
        t=perf_counter()
        factor=backend.factor(h.K,kind='thermal')
        try:ref=factor.solve(qs)
        finally:factor.close()
        baseline_s=perf_counter()-t
        fine_ref=(Pshared@ref.reshape(layers,-1).T).T.ravel()
        refp=np.asarray(W@fine_ref).ravel()
        ref_balance=abs(float(q.sum())-float(g@fine_ref))
        if ref_balance>1.e-7*max(1.,q.sum()):
            raise ValueError('Original physical baseline fails balance')
        print('Shared reference peak C',float(fine_ref.max()+d['ambient']),'solve s',baseline_s,flush=True)
        case=system.case
        if case.domain.geom_type!='Polygon':
            raise ValueError('P3.2 bridge requires single connected board domain')
        _,interfaces,_,_=case.mesh_inputs
        maps=[];rows=[]
        t=perf_counter()
        for k,copper in enumerate(case.copper):
            t1=perf_counter()
            mesh=build_mesh(case.domain,system.pitch,interfaces=(copper,*interfaces),
                            origin=case.bounds[:2],levels=system.levels,detail=system.detail,
                            curved_rims=case.curved_rims,grade_junctions=bool(system.stats['geometry'].get('loaded_fits')))
            mesh_s=perf_counter()-t1;t1=perf_counter()
            P,item=independent_map(mesh,fine)
            item.update(layer=k+1,mesh_s=mesh_s,mapping_s=perf_counter()-t1)
            maps.append(P);rows.append(item)
            print('map',json.dumps(item),flush=True)
            del mesh
        layout=LayerLayout(tuple(maps))
        planning_s=perf_counter()-t
        t=perf_counter();R,cr,gr,qr=layout.project(K,c,g,q);assembly_s=perf_counter()-t
        bad=np.flatnonzero((R.diagonal()<=0)|~np.isfinite(R.diagonal()))
        if len(bad):
            Qbad=layout.Q[:,bad]
            raw=np.asarray(Qbad.multiply(K@Qbad).sum(axis=0)).ravel()
            supports=np.asarray(Qbad.max(axis=0).toarray()).ravel()
            evidence=dict(count=len(bad),min_diag=float(R.diagonal().min()),
                          raw_diag_min=float(raw.min()),raw_diag_max=float(raw.max()),
                          support_min=float(supports.min()),support_max=float(supports.max()),
                          support_below_1e_8=int((supports<=1.e-8).sum()),
                          raw_nonpositive=int((raw<=0).sum()),capacity_min=float(cr[bad].min()),
                          capacity_max=float(cr[bad].max()))
            report=dict(source=source,scope='P3.2 rejected before solving: independent temperature basis projected matrix has invalid diagonal',
                        layers=rows,independent_dofs=int(R.shape[0]),baseline_dofs=int(h.C.size),evidence=evidence,
                        planning_s=planning_s,assembly_s=assembly_s)
            out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            print(json.dumps(report,ensure_ascii=True),flush=True)
            return
        projected_stats=dict(independent_dofs=int(R.shape[0]),independent_nnz=int(R.nnz),
                             baseline_dofs=int(h.C.size),baseline_nnz=int(h.K.nnz),
                             capacity_J_K=float(cr.sum()),planning_s=planning_s,assembly_s=assembly_s)
        print('projected',json.dumps(projected_stats),flush=True)
        t=perf_counter()
        factor=None
        try:
            factor=backend.factor(R,kind='thermal')
            reduced=factor.solve(qr)
        except (ValueError,MemoryError,RuntimeError) as ex:
            report=dict(source=source,scope='P3.2 physical bridge rejected by standard solver',
                        reason=str(ex),layers=rows,backend=backend.stats,**projected_stats)
            out.write_text(json.dumps(report,allow_nan=False,indent=2),encoding='utf-8')
            print(json.dumps(report,ensure_ascii=True),flush=True)
            return
        finally:
            if factor is not None:factor.close()
        solve_s=perf_counter()-t
        recovered=layout.reconstruct(reduced).ravel()
        diff=abs(recovered-fine_ref)
        pp=np.asarray(W@recovered).ravel()
        balance=abs(float(q.sum())-float(g@recovered))
        residual=float(abs(layout.Q.T@(q-K@recovered)).max(initial=0.))
        result=dict(source=source,scope='P3.2 independent control bases over original shared physical matrix; fixed pure heat, no physical P3 overlap or UI dispatch',
                    conditions=dict(source_W=[r[6] for r in d['sources']],ambient_C=d['ambient'],preset='fast'),
                    baseline=dict(original_integration_dofs=K.shape[0],shared_dofs=h.C.size,shared_nnz=h.K.nnz,
                                  solve_s=baseline_s,peak_C=float(fine_ref.max()+d['ambient']),capacity_J_K=float(c.sum()),balance_W=ref_balance),
                    layers=rows,independent_dofs=int(R.shape[0]),independent_nnz=int(R.nnz),capacity_J_K=float(cr.sum()),
                    planning_s=planning_s,assembly_s=assembly_s,solve_s=solve_s,balance_W=balance,
                    projected_residual_W=residual,max_fine_node_delta_K=float(diff.max()),
                    p95_fine_node_delta_K=float(np.percentile(diff,95)),max_probe_delta_K=float(abs(pp-refp).max(initial=0.)),
                    peak_C=float(recovered.max()+d['ambient']),peak_delta_K=float(abs(recovered.max()-fine_ref.max())),
                    backend=backend.stats)
        result['numerical_gate_passed']=bool(result['max_fine_node_delta_K']<=.5 and result['p95_fine_node_delta_K']<=.05
                  and result['peak_delta_K']<=.1 and result['max_probe_delta_K']<=.1 and balance<=1.e-7*max(1.,q.sum())
                  and residual<=1.e-7*max(1.,q.sum()) and np.isclose(cr.sum(),c.sum(),rtol=1.e-9))
        out.write_text(json.dumps(result,allow_nan=False,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in result.items() if k!='backend'},default=str),flush=True)
    finally:backend.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group();src.add_argument('--board',type=Path);src.add_argument('--fixture',choices=['bldc'])
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.board is None and a.fixture is None:oracle()
    else:
        if a.out is None or a.out.exists():p.error('New output path required')
        measure(a.board,a.out)

