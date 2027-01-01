"""Fixed block and two-level preconditioner: exact physical solution oracle."""
import numpy as np
import shapely as s
from scipy.sparse.linalg import spsolve
from adaptive.hybrid_heat import build_heat
from adaptive.hybrid_mesh import build_mesh
from adaptive.nonmatching_direct import build_independent
from adaptive.nonmatching_block import solve_block_cg
from adaptive.mixed_backend import Backend

domain=s.box(0,0,3,2)
cu=[domain]*4
ref=build_heat(domain,.45,cu,thickness_um=[35]*4,dielectric_mm=[.12]*3,h=20.,ambient_C=25.,cut_C=None)
meshes=[build_mesh(domain,.37 if k%2 else .52,interfaces=(domain,)) for k in range(4)]
base=build_independent(ref.board,domain,cu,.5,meshes=meshes,sources=((0,domain,.01),))
model=build_independent(ref.board,domain,cu,.5,meshes=meshes,sources=((0,domain,.01),),
                        controls=True,fast_matching=True,overlap_workers=2)
truth=spsolve(base.K,base.power)
backend=Backend('direct')
try:
    result,info=solve_block_cg(model,backend,coarse_mm=.75)
    np.testing.assert_allclose(model.reconstruct(result),truth,rtol=1.e-8,atol=1.e-7)
    print('Fixed direct block/coarse and parallel overlap oracle PASS',info)
finally:backend.close()

