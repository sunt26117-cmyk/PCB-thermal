"""Verify exact-overlap accelerated integration, including real board pair A/B."""
import argparse,gc,json
from pathlib import Path
from time import perf_counter
import numpy as np
from adaptive.hybrid_mesh import Mesh,triangulated
from adaptive.nonmatching_heat import assemble_overlap
from verify_nonmatching_heat import rectangular

def small():
    for a,b in [(rectangular([0,1,2],[0,1,3]),rectangular([0,1,2],[0,1,3])),
                (triangulated(rectangular([0,1,2],[0,1,3])),triangulated(rectangular([0,1,2],[0,1,3]))),
                (rectangular([0,1,2],[0,1,3]),rectangular([0,1,1.5,2],[0,1,3]))]:
        old=assemble_overlap(a,b,gap_m=.001,kz=.5)
        fast=assemble_overlap(a,b,gap_m=.001,kz=.5,exact_matching=True)
        assert fast.exact_matching_pairs>0
        np.testing.assert_allclose(old.K.toarray(),fast.K.toarray(),rtol=1e-12,atol=1e-14)
        print('analytic pairs',fast.exact_matching_pairs,'matrix delta',abs(old.K-fast.K).max())
    a=triangulated(rectangular([0,.4,2],[0,1,3]))
    b=triangulated(rectangular([0,.7,2],[0,1.2,3]))
    old=assemble_overlap(a,b,gap_m=.001,kz=.5)
    fast=assemble_overlap(a,b,gap_m=.001,kz=.5,exact_matching=True,degree2=True)
    np.testing.assert_allclose(old.K.toarray(),fast.K.toarray(),rtol=1.e-12,atol=1.e-14)
    print('Exact degree-two P1/P1 overlap PASS')
    a=rectangular([0,1],[0,1]);b=Mesh(a.xy,a.tri,np.vstack([a.quad,a.quad]))
    try:assemble_overlap(a,b,gap_m=.001,kz=.5,exact_matching=True)
    except ValueError as e:print('duplicate rejected',e)
    else:raise AssertionError('Duplicate cell not rejected')

def real(file,degree2=False):
    import engine
    from benchmark_auto_hybrid import project
    from adaptive import mixed_primary as mp,mixed_board as mb
    from adaptive.hybrid_quality import compact_rims
    from adaptive.hybrid_heat import copper_fill
    from adaptive.hybrid_fem import operators
    z=np.load(file)
    d=project(False)
    d['sources']=[[*r[:-1],.25] for r in d['sources']]
    if d.get('electrical'):d['electrical']['enabled']=False
    d=mp._inputs(d,None);mp._check(d,None)
    problem,_=engine.board(d)
    case,*_=mb._outline(d,problem)
    _,interfaces=mb._footprints(d,case)
    case.sources=[(0,r,0.) for r in interfaces]
    case,walls,info=compact_rims(case,float(z['pitch']),adaptive=True,protected=(),reservations=None)
    board=case.board_template
    mesh=[Mesh(z[f'xy{k}'],z[f'tri{k}'],z[f'quad{k}']) for k in range(int(z['layers']))]
    bare=[]
    for k,m in enumerate(mesh):
        f=copper_fill(m,operators(m),[case.copper[k]],case.domain,check_islands=True)[0]
        bare.append(board.copper_thickness[k]*(1.-f)*.5)
    for k in range(len(mesh)-1):
        args=dict(gap_m=board.gap_thicknesses()[k],kz=board.gap_properties()[0][k],
                  half_a_m=bare[k],half_b_m=bare[k+1])
        t=perf_counter();old=assemble_overlap(mesh[k],mesh[k+1],**args);a=perf_counter()-t
        t=perf_counter();new=assemble_overlap(mesh[k],mesh[k+1],**args,exact_matching=True,degree2=degree2);b=perf_counter()-t
        diff=old.K-new.K
        maxdiff=float(abs(diff).max())
        np.testing.assert_allclose([new.conductance_W_K,new.area_mm2],[old.conductance_W_K,old.area_mm2],rtol=1e-10)
        if maxdiff>1.e-12+1.e-10*float(abs(old.K).max()):
            raise ValueError('Real board exact shortcut changes matrix')
        print(json.dumps(dict(pair=f'L{k+1}/L{k+2}',old_seconds=a,fast_seconds=b,matching=new.exact_matching_pairs,
                              total_pairs=new.overlap_pairs,max_matrix_delta_W_K=maxdiff,
                              old_nnz=old.K.nnz,fast_nnz=new.K.nnz)),flush=True)
        del old,new,diff
        gc.collect()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--real',type=Path);p.add_argument('--degree2',action='store_true')
    a=p.parse_args()
    if a.real is None:small()
    else:real(a.real,a.degree2)



