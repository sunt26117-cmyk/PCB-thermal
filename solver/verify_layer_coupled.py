"""P2.3 offline steady fixed-thermal-operator DC/Joule coupling.

Use the same original mixed DC solver and shared temperature field in both
arms. Only the thermal unknowns differ. This does NOT yet wire the native
coupled driver, temperature-dependent thermal k, transient or enclosure.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy.sparse as sp

from adaptive.layer_controls import LayerLayout,build_layout


def picard(K, ref_q, load, factor, project, reconstruct, g, *, tolT=1.e-4,tolP=1.e-7,relax=.5,maxiter=80):
    shared=np.zeros(len(ref_q)); previous=None
    for iteration in range(1,maxiter+1):
        heat, report=load(shared)
        value=float(report['copper_W'])
        rhs=project(ref_q+heat)
        solved=np.asarray(reconstruct(factor(rhs))).ravel()
        if not np.isfinite(solved).all():raise ValueError('Nonfinite coupled temperature')
        delta=float(abs(solved-shared).max(initial=0.))
        rel=np.inf if previous is None else abs(value-previous)/max(abs(value),1.e-12)
        if delta<=tolT and rel<=tolP:
            final,check=load(solved)
            # Evaluate heat balance against the electrical solution at the
            # final temperature, not the preceding Picard iteration.
            closure=float(abs(project(final-heat)).max(initial=0.))
            balance=abs(float((ref_q+final).sum())-float(g@solved))
            if closure<=1.e-6 and balance<=1.e-6:
                return solved,dict(iterations=iteration,delta_K=delta,relative_power_delta=rel,
                                   coupling_residual_W=closure,balance_W=balance,**check)
        shared=(1-relax)*shared+relax*solved
        previous=value
    raise ValueError('Fixed-operator electrothermal iteration did not converge')


def synthetic():
    # Two uniform sheets k_z=2, ambient g=1/node; copper heat at layer 1
    # is q_j=0.5+0.05*theta1 per node, external heat=1.0 at layer 1.
    # (3-.05)*T1-2*T2=1.5; -2*T1+3*T2=0.
    # Analytic rise: T1=4.5/4.85, T2=3/4.85 K.
    I=sp.eye(3,format='csr')
    L=sp.csr_matrix([[1,-1,0],[-1,2,-1],[0,-1,1]],dtype=float)
    K=sp.bmat([[L+3*I,-2*I],[-2*I,L+3*I]],format='csr')
    g=np.ones(6);c=np.ones(6);q0=np.r_[np.ones(3),np.zeros(3)]
    P=sp.csr_matrix([[1.,0.],[.5,.5],[0.,1.]])
    layout=LayerLayout((P,I));R,_,_,_=layout.project(K,c,g,q0)
    def load(theta):
        q=np.r_[.5+.05*theta[:3],np.zeros(3)]
        return q,dict(copper_W=float(q.sum()))
    projected,meta=picard(R,q0,load,lambda rhs:np.linalg.solve(R.toarray(),rhs),
                           layout.project_vector,layout.reconstruct,g,tolT=1.e-9,tolP=1.e-9)
    exact=np.r_[np.full(3,4.5/4.85),np.full(3,3./4.85)]
    np.testing.assert_allclose(projected,exact,atol=1.e-9)
    print('P2.3 independent affine electrothermal steady-state oracle passed',flush=True)


def arm(system,d,layout):
    from adaptive import mixed_primary as mp
    from adaptive.mixed_backend import Backend
    h=system.heat; K=h.K;c=h.C.ravel();g=h.g.ravel();ambient=float(d['ambient'])
    q0=(h.mean.T@system.base.T).T.ravel()
    if layout is None:
        R=K;project=lambda q:q;reconstruct=lambda x:x;assembly=0.
    else:
        t=perf_counter();R,_,_,_=layout.project(K,c,g,q0);assembly=perf_counter()-t
        project=layout.project_vector;reconstruct=layout.reconstruct
    backend=Backend.from_project(d)
    factor=None
    try:
        t=perf_counter()
        dc=mp._circuit(system,d,d['electrical'],backend)
        factor=backend.factor(R,kind='thermal')
        def load(theta):
            watts,report=dc.solve(theta.reshape(h.C.shape)+ambient)
            if watts.shape!=system.base.shape or not np.isfinite(watts).all() or np.any(watts< -1.e-12):
                raise ValueError('Invalid actual DC element heat')
            q=(h.mean.T@watts.T).T.ravel()
            power=float(report['copper_W'])
            if abs(q.sum()-power)>1.e-8 or report['kcl_error_A']>1.e-7 or report['power_error_W']>1.e-8:
                raise ValueError('Actual electrical power/KCL projection failed')
            return q,{key:float(report[key]) for key in ('copper_W','max_drop_mV','kcl_error_A','power_error_W','projection_error_W')}
        state,meta=picard(R,q0,load,factor.solve,project,reconstruct,g)
        meta.update(peak_C=float(state.max()+ambient),dofs=int(R.shape[0]),nnz=int(R.nnz),
                    assembly_s=assembly,iterations_with_dc_s=perf_counter()-t,
                    thermal_backend=backend.stats['thermal'],electric_backend=backend.stats['electric'],
                    probes_C=(np.asarray(system.probes@state).ravel()+ambient).tolist())
        if meta['peak_C']>float((d.get('nonlinear') or {}).get('tLimitC',175)):
            meta['temperature_limit_exceeded']=True
        return state,meta
    finally:
        if factor is not None:factor.close()
        backend.close()


def run(board,out,edge):
    from verify_pcb2_large import payload
    from adaptive import mixed_primary as mp,mixed_board as mb
    from adaptive.mixed_backend import Backend
    import engine,gc
    d=payload(board,route='multicore',mode='steady',current_A=8.,mos_W=.25,
              heat_s=2.,cool_s=0.,steps=12,load_focus=False,solver='auto')
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',mixed_backend='direct')
    d['electrical']['maps']=False
    d=mp._inputs(d,d['electrical'])
    mp._check(d,d['electrical'])
    builder=Backend.from_project(d)
    try:
        t=perf_counter();problem,_=engine.board(d);system=mb.build(d,problem,backend=builder)
        build=perf_counter()-t
    finally:builder.close()
    print('P2.3 actual PCB2 thermal shared dofs',system.heat.C.size,'build',build,flush=True)
    ref,a=arm(system,d,None)
    print('reference',json.dumps({k:v for k,v in a.items() if 'backend' not in k}),flush=True)
    gc.collect()
    layout,meshes,plan=build_layout(system,d,short_edge_mm=edge,bare_coupled=True);del meshes
    variant,b=arm(system,d,layout)
    diff=abs(variant-ref)
    compare=dict(max_shared_node_delta_K=float(diff.max()),p95_shared_node_delta_K=float(np.percentile(diff,95)),
                 peak_delta_K=abs(a['peak_C']-b['peak_C']),
                 probe_delta_K=float(abs(np.array(a['probes_C'])-b['probes_C']).max(initial=0.)),
                 copper_relative=abs(b['copper_W']/a['copper_W']-1),
                 drop_relative=abs(b['max_drop_mV']/a['max_drop_mV']-1),
                 dofs=[a['dofs'],b['dofs']],actual_backends=[a['thermal_backend']['actual'],b['thermal_backend']['actual'],a['electric_backend']['actual'],b['electric_backend']['actual']])
    compare['numerical_gate_passed']=bool(compare['max_shared_node_delta_K']<=.5 and compare['p95_shared_node_delta_K']<=.05
              and compare['peak_delta_K']<=.1 and compare['probe_delta_K']<=.1 and compare['copper_relative']<=.001
              and compare['drop_relative']<=.001 and a['balance_W']<=1.e-6 and b['balance_W']<=1.e-6
              and compare['actual_backends'][0]==compare['actual_backends'][1] and compare['actual_backends'][2]==compare['actual_backends'][3])
    print('compare',json.dumps(compare),flush=True)
    report=dict(scope='P2.3 independent offline fixed-thermal-operator coupled Picard; not the native driver',
                conditions=dict(current_A=8.,source_W=[r[6] for r in d['sources']],ambient_C=d['ambient'],edge_mm=edge),
                initial_build_s=build,planning=plan,reference=a,layer_control=b,comparison=compare)
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--board',type=Path);p.add_argument('--out',type=Path);p.add_argument('--edge',type=float,default=.05)
    a=p.parse_args()
    if a.board is None:synthetic()
    else:
        if a.out is None or a.out.exists():p.error('New output path required')
        run(a.board,a.out,a.edge)
