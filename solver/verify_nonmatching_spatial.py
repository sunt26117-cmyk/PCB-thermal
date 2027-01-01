"""Same real physical layer pair: 1/2/4/8 spatial worker benchmark."""
import argparse,gc,json
from pathlib import Path
from time import perf_counter
import numpy as np
import psutil
from adaptive.hybrid_mesh import Mesh
from adaptive.nonmatching_heat import assemble_overlap
from adaptive.hybrid_quality import compact_rims
from adaptive.nonmatching_direct import compact_layer_arcs
from adaptive.hybrid_heat import copper_fill
from adaptive.hybrid_fem import operators
from adaptive import mixed_primary as mp,mixed_board as mb
from benchmark_auto_hybrid import project
import engine

def run(file,k,strict):
    z=np.load(file)
    d=project(False);d['sources']=[[*r[:-1],.25] for r in d['sources']]
    if d.get('electrical'):d['electrical']['enabled']=False
    d=mp._inputs(d,None);mp._check(d,None)
    problem,_=engine.board(d)
    case,*_=mb._outline(d,problem)
    _,interfaces=mb._footprints(d,case)
    case.sources=[(0,r,0.) for r in interfaces]
    case,walls,_=compact_rims(case,float(z['pitch']),adaptive=True,protected=(),reservations=None)
    if strict:case,_=compact_layer_arcs(case,float(z['pitch']),protected=interfaces)
    board=case.board_template
    meshes=[Mesh(z[f'xy{j}'],z[f'tri{j}'],z[f'quad{j}']) for j in (k,k+1)]
    bare=[]
    for j,m in zip((k,k+1),meshes):
        fill=copper_fill(m,operators(m),[case.copper[j]],case.domain,check_islands=True)[0]
        bare.append(board.copper_thickness[j]*(1.-fill)*.5)
    kwargs=dict(gap_m=board.gap_thicknesses()[k],kz=board.gap_properties()[0][k],
                half_a_m=bare[0],half_b_m=bare[1],exact_matching=True,degree2=True)
    print('Physical/logical CPU count',psutil.cpu_count(False),psutil.cpu_count(True),flush=True)
    reference=None
    for threads in (1,2,4,8):
        gc.collect()
        t=perf_counter()
        try:r=assemble_overlap(*meshes,**kwargs,spatial_workers=threads)
        except MemoryError as e:
            print(json.dumps(dict(threads=threads,rejected=str(e))),flush=True)
            continue
        elapsed=perf_counter()-t
        if reference is None:reference=r.K
        delta=float(abs(r.K-reference).max())
        if delta!=0:raise ValueError('Spatial parallel merge changed exact matrix')
        print(json.dumps(dict(pair=f'L{k+1}/L{k+2}',threads=threads,seconds=elapsed,
                              nnz=r.K.nnz,matching=r.exact_matching_pairs,max_matrix_delta=delta)),flush=True)
        del r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('file',type=Path);p.add_argument('--pair',type=int,default=0);p.add_argument('--strict',action='store_true')
    a=p.parse_args();run(a.file,a.pair,a.strict)

