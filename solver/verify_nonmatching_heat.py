"""Independent P3 overlap oracles and private PCB2 geometry-only benchmark."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import shapely as s

from adaptive.hybrid_mesh import Mesh,build_mesh,triangulated,element_geometry
from adaptive.hybrid_fem import operators
from adaptive.nonmatching_heat import assemble_overlap,_quadrature


def rectangular(xs,ys):
    x,y=np.meshgrid(xs,ys)
    xy=np.c_[x.ravel(),y.ravel()]
    row=np.arange(len(xs)*len(ys)).reshape(len(ys),len(xs))
    quad=np.stack([row[:-1,:-1],row[:-1,1:],row[1:,1:],row[1:,:-1]],axis=2).reshape(-1,4)
    return Mesh(xy,np.empty((0,3),int),quad)


def oracles():
    # 2x3 mm, independent rectangular grids with nonmatching cuts.
    a=rectangular([0,2],[0,3])
    b=rectangular([0,.7,2],[0,1.2,3])
    c=assemble_overlap(a,b,gap_m=.001,kz=1.)
    np.testing.assert_allclose([c.area_mm2,c.conductance_W_K],[6.,.006],atol=1.e-12)
    n=len(a.xy)
    t=np.r_[np.full(n,25.),np.zeros(len(b.xy))]
    q=c.K@t
    np.testing.assert_allclose([q[:n].sum(),q[n:].sum()],[.15,-.15],atol=1.e-12)
    np.testing.assert_allclose(c.K.toarray(),c.K.toarray().T,atol=1.e-12)
    alternate=assemble_overlap(a,b,gap_m=.001,kz=1.,batch=1,pair_batch=1,merge='linear')
    tree=assemble_overlap(a,b,gap_m=.001,kz=1.,batch=1,pair_batch=1,merge='tree')
    np.testing.assert_allclose(tree.K.toarray(),alternate.K.toarray(),atol=1.e-14)
    np.testing.assert_allclose(tree.K.toarray(),c.K.toarray(),atol=1.e-14)
    assert np.linalg.eigvalsh(c.K.toarray()).min()>-1.e-12
    # Equal continuous affine fields must have zero vertical heat exchange,
    # not merely zero global net sum. Bilinear x*y difference squared
    # integrates analytically: 1000*1e-6*(8/3)*9 = 0.024 W*K.
    affine=lambda xy:2*xy[:,0]+3*xy[:,1]+1
    np.testing.assert_allclose(c.K@np.r_[affine(a.xy),affine(b.xy)],0,atol=1.e-12)
    jump=np.r_[a.xy[:,0]*a.xy[:,1],np.zeros(len(b.xy))]
    np.testing.assert_allclose(float(jump@(c.K@jump)),.024,atol=1.e-12)
    # GEOS-style mixed components: zero-area line cannot carry heat, but
    # both positive-area components must retain the same material-pair id.
    collection=s.GeometryCollection([s.box(0,0,1,1),s.box(2,0,3,1),s.LineString([(1,1),(2,1)])])
    owner,points,areas=_quadrature(np.array([collection],dtype=object),np.array([2.]))
    assert np.all(owner==0)
    np.testing.assert_allclose(areas.sum(),2.,atol=1.e-12)
    # Different triangles and rectangles, same physical affine field.
    p=triangulated(rectangular([0,.4,2],[0,1.,3]))
    c2=assemble_overlap(p,b,gap_m=.001,kz=1.)
    np.testing.assert_allclose(c2.K@np.r_[affine(p.xy),affine(b.xy)],0,atol=1.e-12)
    np.testing.assert_allclose(c2.conductance_W_K,.006,atol=1.e-12)
    # Four 1-mm2 material overlaps; calculate the series thickness of each
    # material pair explicitly, not average copper percentage.
    x=rectangular([0,1,2],[0,2]); y=rectangular([0,2],[0,1,2])
    aextra=np.array([0.,.0001]);bextra=np.array([.00005,0.])
    c3=assemble_overlap(x,y,gap_m=.001,kz=.3,half_a_m=aextra,half_b_m=bextra)
    truth=sum(.3/(.001+i+j)*1.e-6 for i in aextra for j in bextra)
    np.testing.assert_allclose(c3.conductance_W_K,truth,atol=1.e-12)
    try:
        assemble_overlap(a,rectangular([0,1],[0,3]),gap_m=.001,kz=1.)
        raise AssertionError('Missing coverage accepted')
    except ValueError as ex:
        assert 'coverage' in str(ex)
    # Complete two-sheet steady thermal solve using existing P1/Q1 sheet
    # operators on independent production mesher output. Uniform imposed
    # power and films have a closed-form two-node vertical network.
    domain=s.box(0,0,1.2,1.2)
    a=build_mesh(domain,.4);b=build_mesh(domain,.3)
    c=assemble_overlap(a,b,gap_m=.001,kz=.3)
    oa,ob=operators(a),operators(b)
    width=domain.area*1.e-6
    h1,h2=10.,20.
    G1,G2,Gz=h1*width,h2*width,300.*width
    Qa=.003
    g=np.r_[oa.mean.T@(oa.areas*1.e-6*h1),ob.mean.T@(ob.areas*1.e-6*h2)]
    q=np.r_[oa.mean.T@(oa.areas/domain.area*Qa),np.zeros(len(b.xy))]
    K=sp.block_diag([oa.stiffness(.014),ob.stiffness(.01)],format='csr')+c.K+sp.diags(g)
    actual=spsolve(K,q)
    truth=np.linalg.solve([[G1+Gz,-Gz],[-Gz,G2+Gz]],[Qa,0.])
    np.testing.assert_allclose(actual[:len(a.xy)],truth[0],atol=1.e-8)
    np.testing.assert_allclose(actual[len(a.xy):],truth[1],atol=1.e-8)
    np.testing.assert_allclose(g@actual,Qa,atol=1.e-12)
    # Variable layer counts and nonmatching grid resolutions: analytical
    # vertical conduction network for uniform heat. This is not tuned to
    # PCB2 coordinates, layer count or CAD.
    for nlayer in (2,4,6,8,12):
        meshes=[rectangular(np.linspace(0,2,2+k%3),np.linspace(0,3,2+(k+1)%3)) for k in range(nlayer)]
        ops=[operators(m) for m in meshes]
        offsets=np.r_[0,np.cumsum([len(m.xy) for m in meshes])]
        K=sp.block_diag([o.stiffness(.01) for o in ops],format='csr')
        G=np.zeros(nlayer);G[0]=10*6.e-6;G[-1]=20*6.e-6
        g=np.concatenate([o.mean.T@(o.areas/6*G[k]) for k,o in enumerate(ops)])
        K+=sp.diags(g)
        reference=np.diag(G)
        for k in range(nlayer-1):
            coefficient=.3/(.001+.0001*k)
            coupling=assemble_overlap(meshes[k],meshes[k+1],gap_m=.001+.0001*k,kz=.3)
            local=coupling.K.tocoo()
            K+=sp.csr_matrix((local.data,(local.row+offsets[k],local.col+offsets[k])),shape=K.shape)
            Gz=coefficient*6.e-6
            reference[k:k+2,k:k+2]+=Gz*np.array([[1.,-1.],[-1.,1.]])
        loads=np.zeros(nlayer);loads[nlayer//2]=.003
        q=np.concatenate([o.mean.T@(o.areas/6*loads[k]) for k,o in enumerate(ops)])
        actual=spsolve(K,q); truth=np.linalg.solve(reference,loads)
        for k,z in enumerate(truth):
            np.testing.assert_allclose(actual[offsets[k]:offsets[k+1]],z,atol=1.e-7)
        np.testing.assert_allclose(g@actual,loads.sum(),atol=1.e-12)
    print('P3 independent 2, 4, 6, 8, and 12-layer thermal network oracles passed',flush=True)
    print('P3 exact-area, signed flux, affine patch, Q1 quadratic energy, material pair, missing coverage, and independent mesh thermal oracles passed')
    print('Analytical sheets rise K',truth.tolist(),flush=True)


def geometry_only(board,out,overlap,merge_benchmark=False):
    from verify_pcb2_large import payload
    from adaptive import mixed_primary as mp,mixed_board as mb
    from adaptive.mixed_backend import Backend
    import engine
    d=payload(board,route='multicore',heat_s=2.,cool_s=0.,current_A=8.,mos_W=1.,
              steps=12,auto_time_step=True,load_focus=False,solver='auto')
    d.update(hybrid_primary=True,auto_hybrid=True,hybrid_quality='fast',mixed_backend='direct')
    d=mp._inputs(d,d['electrical']);backend=Backend.from_project(d)
    try:
        t=perf_counter();problem,_=engine.board(d)
        system=mb.build(d,problem,backend=backend)
        case=system.case; pitch=system.pitch; levels=system.levels;detail=system.detail
        shared=dict(nodes_xy=len(system.heat.integration_mesh.xy),tri=len(system.heat.integration_mesh.tri),
                    quad=len(system.heat.integration_mesh.quad),thermal_control_dofs=system.heat.C.size,
                    integration_dofs=system.heat.integration_mesh.xy.shape[0]*len(case.cu),
                    build_s=perf_counter()-t)
        grade=bool(system.stats['geometry'].get('loaded_fits'))
        # The same protected footprint outlines, physical domain, hole guides,
        # nominal pitch and grading. Do not include other foil outlines.
        interfaces=case.mesh_inputs[1]
        del system
    finally:backend.close()
    gc.collect()
    print('shared',json.dumps(shared),flush=True)
    meshes=[];rows=[]
    for layer,copper in enumerate(case.copper):
        t=perf_counter()
        mesh=build_mesh(case.domain,pitch,interfaces=(copper,*interfaces),
                        origin=case.bounds[:2],levels=levels,detail=detail,
                        curved_rims=case.curved_rims,grade_junctions=grade)
        meshes.append(mesh)
        row=dict(layer=layer+1,xy=len(mesh.xy),tri=len(mesh.tri),quad=len(mesh.quad),
                 mesh_s=perf_counter()-t,
                 chord_area_mm2=float(s.area(element_geometry(mesh)).sum()))
        rows.append(row)
        print('independent',json.dumps(row),flush=True)
    report=dict(scope='PCB2 geometry count only, same preprocessed chord contours and grading; no via physics, no thermal/electric solve',
                note='Independent layers omit shared material-patch transition support and do not attach analytic arc elements. Counts are geometry potential, not production accuracy or full timing.',
                pitch_mm=pitch,layers=len(meshes),shared=shared,independent=rows,
                total_independent_nodes=sum(r['xy'] for r in rows),
                total_independent_mesh_s=sum(r['mesh_s'] for r in rows))
    if overlap:
        # Numerical scalability of straight polygon overlap for L2/L3.
        # g = 1 W/m2/K, arbitrary constant; no actual impedance or PCB solve.
        try:
            modes=[('linear',512),('tree',512),('tree',2048)] if merge_benchmark else [('tree',512)]
            timings=[]; reference=None
            for mode,batch in modes:
                t=perf_counter()
                c=assemble_overlap(meshes[1],meshes[2],gap_m=1.,kz=1.,merge=mode,batch=batch)
                measured=dict(mode=mode,batch=batch,area_mm2=c.area_mm2,pairs=c.overlap_pairs,
                     quadrature_triangles=c.quadrature_triangles,nnz=int(c.K.nnz),
                     assembly_s=perf_counter()-t,max_row_error_W_K=c.max_row_error_W_K,
                     max_area_error_mm2=c.max_area_error_mm2)
                if reference is None:reference=c.K
                delta=c.K-reference
                measured['max_matrix_delta_W_K']=float(abs(delta.data).max(initial=0.))
                if measured['max_matrix_delta_W_K']>1.e-13:
                    raise ValueError('Sparse merge changed physical coupling')
                timings.append(measured)
                print('overlap',json.dumps(measured),flush=True)
            report['straight_L2_L3_scalability']=timings[-1]
            report['merge_benchmark']=timings
        except (ValueError,MemoryError) as ex:
            report['straight_L2_L3_scalability']=dict(rejected=str(ex))
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--board',type=Path)
    p.add_argument('--out',type=Path);p.add_argument('--overlap',action='store_true');p.add_argument('--merge-benchmark',action='store_true')
    a=p.parse_args()
    if a.board is None:oracles()
    else:
        if a.out is None or a.out.exists():p.error('New local output path required')
        geometry_only(a.board,a.out,a.overlap,a.merge_benchmark)

