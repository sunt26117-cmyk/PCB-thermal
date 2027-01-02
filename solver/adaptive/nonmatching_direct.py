"""Offline direct independent-layer fixed-property bare PCB assembly (P3.3).

Only board sheets, static face/edge films, physical barrel/slot liners,
and prescribed nonnegative heat regions. No enclosure/electrical/package
dispatch or curved-element approximation is hidden in this entry point.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import shapely as s
from .hybrid_mesh import build_mesh,element_geometry
from .hybrid_fem import operators
from .hybrid_heat import copper_fill,_full_board_edges,_check_budget
from .nonmatching_heat import assemble_overlap
from .nonmatching_barrels import from_board
from .nonmatching_slots import assemble_slots

@dataclass
class IndependentHeat:
    meshes: tuple
    K: sp.csr_matrix
    C: np.ndarray
    g: np.ndarray
    power: np.ndarray
    offsets: np.ndarray
    overlap_pairs: tuple
    via_capacity: float
    slot_capacity: float
    maps: tuple = ()
    overlap_workers: int = 1
    control_xy: tuple = ()
    spatial_workers: int = 1
    mesh_workers: int = 1
    source_maps: tuple = ()
    contact_maps: tuple = ()
    boundary_names: tuple = ()
    boundary_ids: tuple = ()
    boundary_info: dict = None

    def reconstruct(self, temperature):
        if not self.maps:
            return np.asarray(temperature)[:self.offsets[len(self.meshes)]]
        return np.concatenate([P@temperature[a:b] for P,a,b in zip(self.maps,self.offsets[:-1],self.offsets[1:])])

def build_independent(board,domain,copper,pitch,*,sources=(),vias=(),passive_vias=(),
                      slot_rims=(),walls=None,origin=None,levels=None,detail=None,meshes=None,backend=None,controls=False,fast_matching=False,overlap_workers=1,spatial_workers=1,mesh_workers=1,
                      retain_sources=False, boundary=None, reserve_sources=False, timing=None, feedback=None):
    from time import perf_counter
    mesh_start = perf_counter()
    if feedback is not None and not controls:
        raise ValueError('P3 nonlinear feedback needs physical controls')
    L=board.layers
    if len(copper)!=L or L<2:
        raise ValueError('Prototype requires one geometry per plane, at least two layers')
    sources=tuple(sources)
    if any(not 0<=k<L or not np.isfinite(w) or w<0 or r.is_empty for k,r,w in sources):
        raise ValueError('Invalid prescribed heat region')
    if not isinstance(mesh_workers,int) or not 1<=mesh_workers<=8:
        raise ValueError('Invalid independent mesh worker count')
    mw=1
    if meshes is None:
        def layer_mesh(k):
            cu=copper[k]
            patches = [r for _,i,r,_ in (boundary or {}).get('items',()) if i==k]
            return build_mesh(domain,pitch,interfaces=(cu,*patches,*(r for i,r,w in sources if i==k)),
                              origin=origin,levels=levels,detail=detail,grade_junctions=levels is not None)
        mw=min(mesh_workers,L)
        if mw>1:
            from pcbthermal import memory
            from .hybrid_mesh import PLAN_NODE_BYTES
            w,h=np.asarray(domain.bounds[2:])-np.asarray(domain.bounds[:2])
            grid=int(np.ceil(w/pitch)*np.ceil(h/pitch))
            footprints=sorted((int(PLAN_NODE_BYTES)*(int(s.get_num_coordinates(domain))+int(s.get_num_coordinates(cu))+grid)
                               for cu in copper),reverse=True)
            while mw>1 and not memory.check_desktop_budget('nonmatching_parallel_mesh',memory.process_rss_bytes()+sum(footprints[:mw]))[0]:
                mw-=1
        if mw==1:
            meshes=tuple(layer_mesh(k) for k in range(L))
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=mw) as pool:
                meshes=tuple(pool.map(layer_mesh,range(L)))
    else:
        meshes=tuple(meshes)
    if len(meshes)!=L or any(getattr(m,'curves',None) is not None for m in meshes):
        raise ValueError('Only independent straight P1/Q1 cells are supported')
    from .nonmatching_repair import repair_collinear
    fixed=[repair_collinear(m) for m in meshes]
    meshes=tuple(m for m,n in fixed)
    if timing is not None:
        timing['mesh_s'] = perf_counter()-mesh_start
    counts=[len(m.xy) for m in meshes]
    off=np.r_[0,np.cumsum(counts)]
    if backend is None:
        _check_budget(off[-1])
    else:
        # Same staged assembly admission as the production mixed backend;
        # factorization will separately check the actual CSR nonzero count.
        backend.check_assembly(off[-1],layered=True)
    mat=board.materials
    slab=board.slab_thicknesses()
    foil=np.asarray(board.copper_thickness,float)
    gap=board.gap_thicknesses()
    kz=board.gap_properties()[0]
    kxy,rho_cp=board.layer_laminate()
    blocks=[];caps=[];films=[];watts=[];bare=[];maps=[];control_counts=[];control_xy=[]
    source_maps=[]
    contact_maps=[]
    for k,m in enumerate(meshes):
        op=operators(m)
        fill=copper_fill(m,op,[copper[k]],domain,check_islands=True)[0]
        metal=foil[k]*fill
        resin=slab[k]-metal
        if np.any(resin<0):
            raise ValueError('Negative laminate thickness')
        bare.append((foil[k]-metal)*.5)
        sheet=mat.k_copper*metal+kxy[k]*resin
        area=op.areas*1.e-6
        caps.append(op.mean.T@(area*(mat.rho_copper*mat.cp_copper*metal+rho_cp[k]*resin)))
        projected=[]
        g=np.zeros(counts[k])
        if k==0 or k==L-1:
            face=0 if k==0 else -1
            h=board.h_top if k==0 else board.h_bottom
            exposed=area
            if boundary:
                from .independent_enclosure import face as contact_face
                exposed,projected=contact_face(m,op,k,area,boundary)
            g+=op.mean.T@(exposed*board.face_film_h(h,face,fill))
        if board.h_side:
            _,length=_full_board_edges(m,[*vias,*passive_vias])
            g+=board.h_side*slab[k]*length
        q=np.zeros(counts[k])
        rows=[(j,r,w) for j,(i,r,w) in enumerate(sources) if i==k and (reserve_sources or w>0.)]
        projections=[]
        if rows:
            elements=element_geometry(m)
            tree=s.STRtree(elements)
            for j,region,w in rows:
                ids=tree.query(region)
                a=s.area(s.intersection(elements[ids],region))
                covered=float(a.sum())
                expected=region.intersection(domain).area
                if expected<=0 or not np.isclose(covered,expected,rtol=1.e-7,atol=1.e-10):
                    raise ValueError('Source footprint not covered by independent mesh')
                q+=op.mean[ids].T@(a*(w/covered))
                if retain_sources:
                    from pcbthermal import memory
                    # CSR row, conversion scratch and the eventual projection
                    # through up to four controls per element vertex.
                    need=memory.process_rss_bytes()+512*len(ids)+32*counts[k]
                    if not memory.check_desktop_budget('nonmatching_source_map',need)[0]:
                        raise MemoryError('Independent source projection exceeds desktop budget')
                    projections.append((j,sp.csr_matrix((a/covered)[None,:]) @ op.mean[ids]))
        local=op.stiffness(sheet)+sp.diags(g)
        if controls:
            from .mixed_board import _control_mesh
            local_sources=[(0,r,1. if reserve_sources else w) for i,r,w in sources if i==k]
            macro,P=_control_mesh(m,fill[None,:],min(.001,.16*pitch),
                                  sources=local_sources,guard_gaps=True,
                                  remote=None if levels is None else (pitch,levels,[r for _,r,_ in local_sources],True))
            if P is None:
                P=sp.eye(counts[k],format='csr')
            if P.data.min(initial=0)<-1.e-10 or np.any(abs(P.sum(axis=1).A1-1)>1.e-10):
                raise ValueError('Independent control map loses positive partition of unity')
            if np.max(abs(P@macro.xy-m.xy),initial=0)>1.e-8:
                raise ValueError('Independent control map fails linear patch')
            maps.append(P)
            control_counts.append(P.shape[1])
            control_xy.append(macro.xy)
            local=(P.T@local@P).tocsr()
            g=P.T@g;q=P.T@q
        else:
            control_xy.append(m.xy)
        if feedback is not None:
            feedback.layer(op, P, metal, exposed if k in (0,L-1) else None,
                           board.materials.k_copper)
        for owner,row,expected in projected:
            contact_maps.append((owner,k,row@P if controls else row,expected))
        for j,unit in projections:
            if controls:
                unit=unit@P
            if not np.isclose(unit.sum(),1.,rtol=1.e-10,atol=1.e-12):
                raise ValueError('Independent heat injection lost unit power')
            source_maps.append((k,j,unit))
        watts.append(q);films.append(g)
        blocks.append(local)
    if controls:
        off=np.r_[0,np.cumsum(control_counts)]
    K=sp.block_diag(blocks,format='csr')
    del blocks
    pairs=[]
    def pair(k):
        return assemble_overlap(meshes[k],meshes[k+1],gap_m=gap[k],kz=kz[k],
                                half_a_m=bare[k],half_b_m=bare[k+1],
                                exact_matching=fast_matching,degree2=fast_matching,spatial_workers=spatial_workers)
    if not isinstance(overlap_workers,int) or not 1<=overlap_workers<=4:
        raise ValueError('Invalid independent overlap worker count')
    if not isinstance(spatial_workers,int) or not 1<=spatial_workers<=8:
        raise ValueError('Invalid spatial worker count')
    if overlap_workers>1 and spatial_workers>1:
        raise ValueError('Use pair OR spatial parallelism, not nested worker pools')
    workers=min(overlap_workers,L-1)
    if workers>1:
        from pcbthermal import memory
        # Check additional live pair geometry, sparse local workspaces and
        # result matrices before starting multiple GEOS/CSR assemblies.
        footprints=sorted((4800*(counts[k]+counts[k+1]) for k in range(L-1)),reverse=True)
        need=memory.process_rss_bytes()+sum(footprints[:workers])
        if not memory.check_desktop_budget('nonmatching_parallel_overlap',need)[0]:
            workers=1
    def insert(k,c):
        if controls:
            P=sp.block_diag((maps[k],maps[k+1]),format='csr')
            x=(P.T@c.K@P).tocoo()
        else:
            x=c.K.tocoo()
        return sp.csr_matrix((x.data,(x.row+off[k],x.col+off[k])),shape=K.shape)
    if workers==1:
        for k in range(L-1):
            c=pair(k);K=K+insert(k,c)
            pairs.append(c.overlap_pairs)
            del c
    else:
        from concurrent.futures import ThreadPoolExecutor
        # Bounded submission (not all pair results queued at once).
        # Consume in layer order for deterministic summation.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending={k:pool.submit(pair,k) for k in range(workers)}
            for k in range(L-1):
                c=pending.pop(k).result()
                K=K+insert(k,c);pairs.append(c.overlap_pairs)
                del c
                next_pair=k+workers
                if next_pair<L-1:pending[next_pair]=pool.submit(pair,next_pair)
    barrel=from_board(board,meshes,domain,copper,vias,walls=walls,passive_vias=passive_vias,
                      receiver=feedback)
    slots=assemble_slots(board,meshes,slot_rims)
    liner=barrel.K+slots.K
    capacities=[a+b+c for a,b,c in zip(caps,barrel.capacity,slots.capacity)]
    if controls:
        P=sp.block_diag(maps,format='csr')
        liner=(P.T@liner@P).tocsr()
        capacities=[P.T@c for P,c in zip(maps,capacities)]
    K=(K+liner).tocsr()
    K=((K+K.T)*.5).tocsr()
    C=np.concatenate(capacities)
    g=np.concatenate(films);q=np.concatenate(watts)
    if (not np.isfinite(K.data).all() or not np.isfinite(C).all() or np.any(C<=0)
            or np.any(K.diagonal()<=0) or np.any(g<0) or not np.isfinite(q).all()):
        raise ValueError('Invalid independent physical coefficients')
    error=abs(K@np.ones(off[-1])-g)
    if np.any(error>1.e-11+1.e-10*np.asarray(abs(K).sum(axis=1)).ravel()):
        raise ValueError('Independent board matrix violates energy conservation')
    np.testing.assert_allclose(q.sum(),sum(w for k,r,w in sources),rtol=1.e-10,atol=1.e-12)
    return IndependentHeat(meshes,K,C,g,q,off,tuple(pairs),barrel.capacity_J_K,
                           float(sum(a.sum() for a in slots.capacity)),tuple(maps),workers,tuple(control_xy),spatial_workers,mw,
                           tuple(source_maps),tuple(contact_maps))







def compact_layer_arcs(case,pitch,protected=()):
    """Strict isolated circle-chain reduction, no cross-layer contour merging.

    Keep actual drilled domain and heat footprints. The existing reference
    implementation enforces area, clearance and topology before moving
    a chord. No approximate active-curve material correction is omitted.
    """
    from dataclasses import replace
    from .hybrid_arcs import compact_arcs
    copper=[];stats=[]
    for k,original in enumerate(case.copper):
        local=replace(case,copper=[original])
        updated,info=compact_arcs(local,pitch,protected=protected,adaptive=False)
        new=updated.copper[0]
        if not np.isclose(original.area,new.area,rtol=1.e-10,atol=1.e-9):
            raise ValueError('Strict per-layer arc cleanup lost copper area')
        copper.append(new)
        info=dict(info,layer=k+1,delta_mm2=float(new.area-original.area),
                  xor_mm2=float(new.symmetric_difference(original).area))
        stats.append(info)
    return replace(case,copper=copper),stats





