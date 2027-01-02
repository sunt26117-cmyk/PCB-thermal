"""Render verified existing shared-grid full-board thermal result on real BLDC."""
from pathlib import Path
from time import perf_counter
import json
import sys
import numpy as np
from benchmark_auto_hybrid import project
from adaptive import mixed_primary as mp,mixed_board as mb
from adaptive.mixed_backend import Backend
from adaptive.hybrid_mesh import triangulated
import engine

d=project(False)
d['sources']=[[*r[:-1],.25] for r in d['sources']]
if d.get('electrical'):d['electrical']['enabled']=False
d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',mixed_backend='direct')
d=mp._inputs(d,None);mp._check(d,None)
backend=Backend.from_project(d)
try:
    start=perf_counter()
    problem,_=engine.board(d)
    system=mb.build(d,problem,backend=backend)
    h=system.heat
    assert np.isnan(h.cut_C).all()
    q=(h.mean.T@system.base.T).T.ravel()
    print('Existing whole-board build',h.C.size,'DOF',perf_counter()-start,flush=True)
    factor=backend.factor(h.K,kind='thermal')
    try:rise=factor.solve(q)
    finally:factor.close()
    residual=float(np.linalg.norm(h.K@rise-q)/np.linalg.norm(q))
    balance=abs(float(h.g.ravel()@rise-q.sum()))
    if residual>1.e-7 or balance>1.e-7:raise ValueError('Invalid reference solution')
    print('Existing full board solved:',residual,balance,flush=True)
    m=h.integration_mesh
    L=h.board.layers
    temp=((h.prolong_xy@rise.reshape(L,-1).T).T if h.prolong_xy is not None else rise.reshape(L,-1))+d['ambient']
    out=Path(sys.argv[1])
    if out.exists():raise ValueError('Refusing overwrite')
    np.savez_compressed(out,xy=m.xy,tri=m.tri,quad=m.quad,temp=temp,watts=q.sum(),dofs=h.C.size)
    print(json.dumps(dict(peak_C=float(temp.max()),dofs=h.C.size,nodes=len(m.xy),W=float(q.sum()),residual=residual,balance_W=balance,elapsed_s=perf_counter()-start)),flush=True)
finally:backend.close()

