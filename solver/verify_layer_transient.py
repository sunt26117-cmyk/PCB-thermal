"""P2.2 fixed-matrix transient A/B with separate per-layer controls.

One original physical assembly, identical 2 s heat + 2 s cool, fixed dt.
Compare lumped and consistent projected heat capacity against shared-node
Backward Euler. This is an offline prototype, not the production UI path.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.sparse as sp

from adaptive.layer_controls import LayerLayout,build_layout


def capacity_matrix(layout,c,consistent):
    c=np.asarray(c,float).ravel()
    if c.shape!=(layout.Q.shape[0],) or not np.isfinite(c).all() or (c<=0).any():
        raise ValueError('Finite strictly positive shared-node heat capacity required')
    cr=layout.project_vector(c)
    if consistent:
        M=(layout.Q.T@sp.diags(c,format='csr')@layout.Q).tocsr()
        M=(M+M.T)*.5
    else:
        M=sp.diags(cr,format='csr')
    if np.any(cr<=0) or not np.allclose(M@np.ones(M.shape[0]),cr,rtol=1.e-11,atol=1.e-13):
        raise ValueError('Heat capacity projection does not conserve row sums')
    return M,cr


def synthetic():
    I=sp.eye(3,format='csr')
    L=sp.csr_matrix([[1,-1,0],[-1,2,-1],[0,-1,1]],dtype=float)
    K=sp.bmat([[L+3*I,-2*I],[-2*I,L+3*I]],format='csr')
    q=np.r_[np.full(3,3.),np.zeros(3)]; c=np.ones(6); g=np.ones(6)
    P1=sp.csr_matrix([[1.,0.],[.5,.5],[0.,1.]])
    layout=LayerLayout((P1,I))
    R,cr,gr,qr=layout.project(K,c,g,q)
    for consistent in (False,True):
        M,cr=capacity_matrix(layout,c,consistent)
        if consistent:
            np.testing.assert_allclose(M[:2,:2].toarray(),[[1.25,.25],[.25,1.25]])
        else:
            np.testing.assert_allclose(M[:2,:2].toarray(),[[1.5,0],[0,1.5]])
        theta=np.linalg.solve((R+2*M).toarray(),qr)
        exact=np.array([[15/21]*3,[6/21]*3])
        np.testing.assert_allclose(layout.reconstruct(theta),exact,atol=1.e-12)
        np.testing.assert_allclose(cr@theta+.5*(gr@theta),.5*q.sum(),atol=1.e-12)
        assert (np.linalg.eigvalsh(M.toarray())>0).all()
    print('P2.2 capacity entries, backward Euler, and energy oracle passed',flush=True)


def history(K,M,c,g,q,dt,heat,cool,backend,layout=None,reference=None,probes=None):
    nsteps=int(round((heat+cool)/dt)); nheat=int(round(heat/dt))
    theta=np.zeros(K.shape[0])
    ref_nodes=K.shape[0] if layout is None else layout.Q.shape[0]
    # Keep full matched shared-node data only in local process memory.
    states=np.empty((nsteps+1,ref_nodes),dtype=np.float64) if reference is None else None
    if states is not None:states[0]=0.
    t0=perf_counter(); factor=backend.factor(K+M/dt,kind='thermal')
    try:
        heat_in=0.; rejected=0.; max_balance=0.; max_resid=0.
        peak_curve=[0.]; probe_curve=[np.zeros(probes.shape[0]).tolist()]
        errors=[]; p95=[]; probe_errors=[]
        for k in range(nsteps):
            load=q if k<nheat else np.zeros_like(q)
            rhs=load+(M@theta)/dt
            theta=factor.solve(rhs)
            if not np.isfinite(theta).all():
                raise ValueError('Nonfinite transient state')
            heat_in+=float(load.sum())*dt
            rejected+=float(g@theta)*dt
            energy=float(c@theta)
            max_balance=max(max_balance,abs(heat_in-rejected-energy))
            residual=(K@theta+(M@theta)/dt)-rhs
            max_resid=max(max_resid,float(abs(residual).max(initial=0)))
            shared=theta if layout is None else layout.reconstruct(theta).ravel()
            probe=np.asarray(probes@shared).ravel()
            peak_curve.append(float(shared.max()))
            probe_curve.append(probe.tolist())
            if states is not None:
                states[k+1]=shared
            else:
                diff=abs(shared-reference['states'][k+1])
                errors.append(float(diff.max()));p95.append(float(np.percentile(diff,95)))
                probe_errors.append(float(abs(probe-reference['probe_curve'][k+1]).max(initial=0.)))
        elapsed=perf_counter()-t0
    finally:
        factor.close()
    final=dict(steps=nsteps,heat_steps=nheat,dt_s=dt,solve_s=elapsed,peak_curve_K=peak_curve,
               probe_curve=probe_curve,peak_rise_K=float(max(peak_curve)),final_stored_J=float(c@theta),
               rejected_J=rejected,input_J=heat_in,max_energy_error_J=max_balance,max_reduced_residual_W=max_resid)
    if reference is None:
        final['states']=states
    else:
        max_peak=float(abs(np.asarray(peak_curve)-reference['peak_curve_K']).max())
        final.update(max_shared_node_delta_K=max(errors),max_step_p95_K=max(p95),
                     max_probe_delta_K=max(probe_errors),max_peak_curve_delta_K=max_peak,
                     per_step_max_delta_K=errors,
                     numerical_gate_passed=bool(max(errors)<=.5 and max(p95)<=.05 and
                                                max(probe_errors)<=.1 and max_peak<=.1 and
                                                max_balance<=1.e-7*max(1.,heat_in) and max_resid<=1.e-7*max(1.,q.sum())))
    return final


def run(board,out,edge,dt):
    from verify_pcb2_large import payload
    from adaptive import mixed_primary as mp,mixed_board as mb
    from adaptive.mixed_backend import Backend
    import engine,psutil
    if not np.isclose(round(2/dt)*dt,2.,atol=1.e-10) or dt<=0:
        raise ValueError('dt must divide 2 seconds exactly')
    # Use fixed-k bare steady assembly to obtain the unchanged physical
    # matrices. The new transient integration is purely offline.
    d=payload(board,route='multicore',mode='steady',current_A=8.,mos_W=.25,
              heat_s=2.,cool_s=0.,steps=12,load_focus=False,solver='auto')
    d['electrical']['enabled']=False
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',mixed_backend='direct')
    d=mp._inputs(d,None);mp._check(d,None)
    backend=Backend.from_project(d)
    try:
        t=perf_counter()
        problem,_=engine.board(d); system=mb.build(d,problem,backend=backend)
        h=system.heat; K=h.K;c=h.C.ravel();g=h.g.ravel()
        q=(h.mean.T@system.base.T).T.ravel()
        build=perf_counter()-t
        if K.shape[0]*(round(4/dt)+1)*8>min(400*2**20,psutil.virtual_memory().available//4):
            raise MemoryError('Fixed-history A/B memory budget exceeded; use larger fixed dt')
        print('P2.2 shared nodes',K.shape[0],'W',q.sum(),'build s',build,flush=True)
        shared=history(K,sp.diags(c,format='csr'),c,g,q,dt,2.,2.,backend,probes=system.probes)
        print('reference',json.dumps({k:shared[k] for k in ['solve_s','peak_rise_K','final_stored_J','rejected_J','input_J','max_energy_error_J']}),flush=True)
        layout,meshes,plan=build_layout(system,d,passes=3,short_edge_mm=edge)
        del meshes
        t=perf_counter();R,cr,gr,qr=layout.project(K,c,g,q); projection_s=perf_counter()-t
        rows=[]
        for consistent in (False,True):
            M,mass_c=capacity_matrix(layout,c,consistent)
            row=history(R,M,mass_c,gr,qr,dt,2.,2.,backend,layout=layout,reference=shared,probes=system.probes)
            row.update(mass='consistent' if consistent else 'lumped',mass_nnz=int(M.nnz),matrix_nnz=int((R+M/dt).nnz))
            rows.append(row)
            print('variant',json.dumps({k:row[k] for k in ['mass','mass_nnz','matrix_nnz','solve_s','max_shared_node_delta_K','max_step_p95_K','max_probe_delta_K','max_peak_curve_delta_K','max_energy_error_J','numerical_gate_passed']}),flush=True)
            del M
        del shared['states']
        report=dict(scope='P2.2 offline pure thermal fixed-step transient; not production dispatch',
                    conditions=dict(heat_s=2.,cool_s=2.,dt_s=dt,sources_W=[r[6] for r in d['sources']],ambient_C=d['ambient'],edge_mm=edge),
                    build_s=build,shared_dofs=int(K.shape[0]),layer_dofs=int(R.shape[0]),planning=plan,projection_s=projection_s,
                    reference=shared,variants=rows,backend=backend.stats,total_s=perf_counter()-t)
        out.write_text(json.dumps(report,allow_nan=False,indent=2),encoding='utf-8')
    finally:backend.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--board',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--edge',type=float,default=.05);p.add_argument('--dt',type=float,default=.05)
    a=p.parse_args()
    if not a.board:synthetic()
    else:
        if not a.out or a.out.exists():p.error('New output path required')
        run(a.board,a.out,a.edge,a.dt)
