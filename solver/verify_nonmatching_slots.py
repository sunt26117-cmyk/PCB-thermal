"""Real mismatched capsule-rim oracle."""
import numpy as np
import shapely as s
from adaptive.hybrid_mesh import build_mesh
from adaptive.hybrid_heat import build_heat
from adaptive.nonmatching_slots import assemble_slots
from pcbthermal.slotwall import PlatedSlot
from pcbthermal import viawell

def main():
    path=np.array([[1.,1.],[2.,1.]])
    cut=s.LineString(path).buffer(.2,quad_segs=8)
    rim=cut.exterior
    slot=PlatedSlot(np.asarray(rim.coords)[:-1]*.001,path*.001,.0004)
    domain=s.box(0,0,3,2).difference(cut)
    copper=[domain]*2
    ref=build_heat(domain,.2,copper,thickness_um=[35,35],dielectric_mm=[1.53],
                   thickness_mm=1.6,h=10.,ambient_C=25.,cut_C=None,
                   plating_um=20.)
    meshes=[build_mesh(domain,p,interfaces=(domain,)) for p in (.18,.27)]
    model=assemble_slots(ref.board,meshes,((slot,rim),))
    m,n=[len(x.xy) for x in meshes]
    G=ref.board.materials.k_copper*slot.copper_area(ref.board.via_plating)/viawell.barrel_length(ref.board,ref.board.gap_thicknesses())[0]
    q=model.K@np.r_[np.ones(m),np.zeros(n)]
    np.testing.assert_allclose([q[:m].sum(),q[m:].sum()],[G,-G],rtol=1e-9,atol=1e-12)
    np.testing.assert_allclose(model.K@np.ones(m+n),0.,atol=1e-10)
    T=np.r_[meshes[0].xy[:,0],meshes[1].xy[:,0]]
    # Axial cross-block alone must reproduce an equal affine trace:
    # total ring energy is independently checked by summing local ring terms.
    from adaptive.mixed_slots import slot_edges
    energy=0.
    for j,mesh in enumerate(meshes):
        edge=slot_edges(mesh,((slot,rim),),ref.board.via_plating)[0]
        energy+=np.sum(ref.board.materials.k_copper*ref.board.slab_thicknesses()[j]*edge.area_m2/edge.length_m**2*(mesh.xy[edge.a,0]-mesh.xy[edge.b,0])**2)
    np.testing.assert_allclose(T@(model.K@T),energy,rtol=1e-8,atol=1e-10)
    print('Nonmatching capsule slot: G W/K',G,'overlap intervals',model.axial_intervals,'constant/affine/storage PASS')
if __name__=='__main__':main()

