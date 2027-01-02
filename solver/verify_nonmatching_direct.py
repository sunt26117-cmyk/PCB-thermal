"""Direct physical assembly and uniform multilayer oracle."""
import numpy as np
import shapely as s
from scipy.sparse.linalg import spsolve
from adaptive.hybrid_heat import build_heat,Via
from adaptive.hybrid_mesh import build_mesh
from adaptive.nonmatching_direct import build_independent
from pcbthermal import viawell
from pcbthermal.slotwall import PlatedSlot

def uniform():
    domain=s.box(0,0,3,2)
    for L in (2,4,6,8,12):
        cu=[domain]*L
        gaps=[.12]*(L-1)
        ref=build_heat(domain,.45,cu,thickness_um=[35]*L,dielectric_mm=gaps,h=20.,ambient_C=25.,cut_C=None)
        board=ref.board
        meshes=[build_mesh(domain,.37 if k%2 else .52,interfaces=(domain,)) for k in range(L)]
        model=build_independent(board,domain,cu,.5,meshes=meshes,sources=((0,domain,.01),))
        t=spsolve(model.K,model.power)
        # Solve independent analytical 1D network using actual face film and foil/gap dimensions.
        n=np.zeros((L,L))
        ar=6.e-6
        for l,face in [(0,0),(L-1,-1)]:
            n[l,l]+=ar*float(board.face_film_h(20.,face,np.array([1.]))[0])
        for k,(d,kz) in enumerate(zip(board.gap_thicknesses(),board.gap_properties()[0])):
            G=ar*kz/d
            n[k:k+2,k:k+2]+=G*np.array([[1.,-1.],[-1.,1.]])
        f=np.r_[.01,np.zeros(L-1)]
        answer=np.linalg.solve(n,f)
        for k,v in enumerate(answer):
            np.testing.assert_allclose(t[model.offsets[k]:model.offsets[k+1]],v,rtol=1e-7,atol=1e-7)
        np.testing.assert_allclose(model.g@t,.01,rtol=1e-9)
        np.testing.assert_allclose(model.C.sum(),ref.C.sum(),rtol=1.e-9)
        print('Direct uniform',L,'layers, DOF',len(t),'peak rise',max(t),'PASS',flush=True)

def holes():
    path=np.array([[1.7,1.],[2.4,1.]])
    cut=s.LineString(path).buffer(.18,quad_segs=8)
    rim=cut.exterior
    slot=PlatedSlot(np.asarray(rim.coords)[:-1]*.001,path*.001,.00036)
    via=(.8,1.,.3)
    domain=s.box(0,0,3,2).difference(cut.union(s.Point(*via[:2]).buffer(via[2]/2,quad_segs=16)))
    cu=[domain]*2
    ref=build_heat(domain,.2,cu,thickness_um=[35,35],dielectric_mm=[1.53],thickness_mm=1.6,
                   h=20.,ambient_C=25.,cut_C=None,vias=[via],slot_rims=((slot,rim),),plating_um=20.)
    model=build_independent(ref.board,domain,cu,.23,sources=((0,s.box(0.,0.,.5,.5),.02),),
                            vias=[via],slot_rims=((slot,rim),))
    t=spsolve(model.K,model.power)
    np.testing.assert_allclose(model.g@t,.02,rtol=1e-8)
    np.testing.assert_allclose(model.C.sum(),ref.C.sum(),rtol=1.e-8)
    np.testing.assert_allclose(model.via_capacity,ref.via_capacity_J_K,rtol=1.e-9)
    assert model.slot_capacity>0 and np.isfinite(t).all()
    print('Direct board with via+slot: DOF',len(t),'peak rise',max(t),'capacity',model.C.sum(),'PASS')
if __name__=='__main__':
    uniform();holes()

