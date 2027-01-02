"""Run direct independent physical heat on repository BLDC artwork; local plot."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from adaptive.nonmatching_direct import build_independent
from adaptive import mixed_primary as mp,mixed_board as mb
from adaptive.mixed_backend import Backend
from adaptive.hybrid_mesh import triangulated
from benchmark_auto_hybrid import project
import engine

def prepare_fixture(pitch,compact=False,controls=False,adaptive=False,halo=None,arcs=False,fast_match=False,workers=1,board_path=None,spatial_workers=1,mesh_workers=1,geometry_pitch=None):
    if board_path is None:
        d=project(False)
        d['sources']=[[*r[:-1],.25] for r in d['sources']]
        fixture='repository BLDC Gerber'
    else:
        from verify_pcb2_large import payload
        d=payload(board_path,route='multicore',mode='steady',current_A=8.,mos_W=.25,
                  heat_s=2.,cool_s=0.,steps=12,load_focus=False,solver='auto')
        fixture='local PCB2 Gerber'
    if d.get('electrical'):d['electrical']['enabled']=False
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',mixed_backend='direct')
    d=mp._inputs(d,None);mp._check(d,None)
    problem,_=engine.board(d)
    case,outline,indices,reused=mb._outline(d,problem)
    driven,driven_vias,original_copper=case.driven,case.driven_vias,case.copper
    electric,interfaces=mb._footprints(d,case)
    if case.contacts or d.get('ecu') or d.get('packages') or d.get('packagePaths'):
        raise ValueError('Unsupported physical enclosure/contact/package in direct experiment')
    geometry_pitch=pitch if geometry_pitch is None else geometry_pitch
    walls=None
    if compact:
        from adaptive.hybrid_quality import compact_rims
        case.sources=[(0,area,0.) for area in interfaces]
        case,walls,info=compact_rims(case,geometry_pitch,adaptive=True,protected=(),reservations=None)
        case.sources=[]
        print('Certified rim compression:',json.dumps(info),flush=True)
    if arcs:
        from adaptive.nonmatching_direct import compact_layer_arcs
        case.sources=[(0,area,0.) for area in interfaces]
        case,info=compact_layer_arcs(case,geometry_pitch,protected=interfaces)
        case.sources=[]
        print('Strict independent arc reduction:',json.dumps(info),flush=True)
    case.via_indices=indices
    case.driven,case.driven_vias=driven,driven_vias
    case.original_copper=original_copper
    case.curved_rims={}
    case.relaxed_vias=set()
    mb._loads(d,case)
    print('Raw artwork:',len(case.copper),'layers',len(case.vias),'active vias',len(case.slot_rims),'slots',flush=True)
    backend=Backend.from_project(d)
    t=perf_counter()
    levels=detail=None
    if adaptive:
        pitch,levels,detail,plan=mb._plan(case,pitch,'fast',electric,interfaces,d.get('electrical') or {},backend,None)
        if halo is not None:
            import shapely as s
            # Physical source-based guard; no fixture-specific coordinates.
            levels=np.minimum(levels,4)
            x,y=np.meshgrid((np.arange(levels.shape[1])+.5)*pitch,
                            (np.arange(levels.shape[0])+.5)*pitch)
            pts=s.points(x.ravel(),y.ravel())
            keep=np.zeros(len(pts),bool)
            for _,region,w in case.sources:
                if w>0.:keep|=s.dwithin(pts,region,halo+pitch*np.sqrt(2)/2)
            levels.ravel()[keep]=1
            print('Protected source halo mm',halo,'finest cells',int(keep.sum()),'max pitch',pitch*int(levels.max()),flush=True)
        print('Adaptive plan',pitch,json.dumps(plan),flush=True)
    options=dict(board=case.board_template,domain=case.domain,copper=case.copper,pitch=pitch,
                            sources=case.sources,vias=case.vias,passive_vias=case.passive_vias,
                            slot_rims=case.slot_rims,walls=walls,origin=case.bounds[:2],controls=controls,levels=levels,detail=detail,fast_matching=fast_match,overlap_workers=workers,spatial_workers=spatial_workers,mesh_workers=mesh_workers)
    return options,d,fixture,backend,geometry_pitch,t


def run(pitch,out,compact=False,block=False,controls=False,adaptive=False,halo=None,arcs=False,fast_match=False,workers=1,coarse_mm=None,board_path=None,spatial_workers=1,mesh_workers=1,geometry_pitch=None):
    options,d,fixture,backend,geometry_pitch,t=prepare_fixture(pitch,compact,controls,adaptive,halo,arcs,fast_match,workers,board_path,spatial_workers,mesh_workers,geometry_pitch)
    pitch=options['pitch']
    model=build_independent(backend=backend,**options)
    build=perf_counter()-t
    print('Direct matrix',model.K.shape,model.K.nnz,'assembly seconds',build,'power',model.power.sum(),flush=True)
    try:
        t=perf_counter()
        if block:
            from adaptive.nonmatching_block import solve_block_cg
            rise,block_stats=solve_block_cg(model,backend,
               progress=lambda it,res: print('block CG',it,res,flush=True),coarse_mm=coarse_mm)
            print('block CG accepted',json.dumps(block_stats),flush=True)
        else:
            factor=backend.factor(model.K,kind='thermal')
            try:rise=factor.solve(model.power)
            finally:factor.close()
        solve=perf_counter()-t
        res=float(np.linalg.norm(model.K@rise-model.power)/np.linalg.norm(model.power))
        balance=float(abs(model.g@rise-model.power.sum()))
        if res>1.e-7 or balance>1.e-7:
            raise ValueError(f'Refused invalid solution: residual {res}, balance {balance} W')
        print('Solved peak C',float(rise.max()+d['ambient']),'residual',res,'balance W',balance,'seconds',solve,flush=True)
        T=model.reconstruct(rise)+d['ambient'];vmax=float(T.max())
        physical_off=np.r_[0,np.cumsum([len(m.xy) for m in model.meshes])]
        arrays={}
        for k,m in enumerate(model.meshes):
            arrays.update({f'xy{k}':m.xy,f'tri{k}':m.tri,f'quad{k}':m.quad,
                           f'temp{k}':T[physical_off[k]:physical_off[k+1]]})
        np.savez_compressed(out.with_suffix('.npz'),**arrays,layers=len(model.meshes),
                            watts=model.power.sum(),dofs=len(rise),pitch=pitch)
        report=dict(fixture=fixture,compact_rims=compact,block_cg=block,controls=controls,adaptive_plan=adaptive,halo_mm=halo,strict_arcs=arcs,fast_matching=fast_match,overlap_workers=model.overlap_workers,spatial_workers=model.spatial_workers,mesh_workers=model.mesh_workers,coarse_mm=coarse_mm,pitch_mm=pitch,geometry_pitch_mm=geometry_pitch,source_W=float(model.power.sum()),dofs=len(rise),
                    nodes=[len(m.xy) for m in model.meshes],nnz=model.K.nnz,capacity_J_K=float(model.C.sum()),
                    peak_C=vmax,residual=res,balance_W=balance,build_s=build,solve_s=solve,backend=backend.stats)
        out.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report),flush=True)
    finally:backend.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pitch',type=float,default=.6);p.add_argument('--out',type=Path,required=True);p.add_argument('--compact-rims',action='store_true');p.add_argument('--block-cg',action='store_true');p.add_argument('--controls',action='store_true');p.add_argument('--adaptive-plan',action='store_true');p.add_argument('--halo-mm',type=float);p.add_argument('--strict-arcs',action='store_true');p.add_argument('--fast-match',action='store_true');p.add_argument('--overlap-workers',type=int,default=1);p.add_argument('--coarse-mm',type=float);p.add_argument('--board',type=Path);p.add_argument('--spatial-workers',type=int,default=1);p.add_argument('--mesh-workers',type=int,default=1);p.add_argument('--geometry-pitch',type=float)
    a=p.parse_args()
    if a.out.exists() or a.out.with_suffix('.json').exists() or a.out.with_suffix('.npz').exists():p.error('use new output path')
    run(a.pitch,a.out,a.compact_rims,a.block_cg,a.controls,a.adaptive_plan,a.halo_mm,a.strict_arcs,a.fast_match,a.overlap_workers,a.coarse_mm,a.board,a.spatial_workers,a.mesh_workers,a.geometry_pitch)
















