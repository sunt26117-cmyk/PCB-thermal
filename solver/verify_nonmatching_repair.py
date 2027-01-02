import numpy as np
from adaptive.hybrid_mesh import Mesh
from adaptive.nonmatching_repair import repair_collinear
from adaptive.hybrid_fem import operators
from adaptive.nonmatching_heat import assemble_overlap

# Two real triangles on one side of a straight seam, one on the other.
# The ghost is mathematically collinear, including at true CAD coordinates.
xy=np.array([[46.30005128,69.45101224],[46.30005123,69.45101223],
             [46.30005118,69.45101222],[46.2,69.6],[46.4,69.3]])
def ccw(ids):
    t=xy[ids]
    if np.linalg.det(np.stack((t[1]-t[0],t[2]-t[0])))<0:return ids[::-1]
    return ids
m=Mesh(xy,np.array([ccw([0,1,2]),ccw([0,1,3]),ccw([1,2,3]),ccw([0,2,4])]),np.empty((0,4),int))
r,count=repair_collinear(m)
assert count==1 and len(r.tri)==4
# Original long interface disappears and the retained middle node is
# connected by matching pairs on both sides of the interface.
edges=np.sort(np.stack((r.tri,np.roll(r.tri,-1,axis=1)),axis=-1).reshape(-1,2),axis=1)
e,c=np.unique(edges,axis=0,return_counts=True)
assert not np.any(np.all(e==[0,2],axis=1))
assert all(c[np.all(e==pair,axis=1)][0]==2 for pair in ([0,1],[1,2]))
assert np.all(operators(r).areas>0)
print('Exact collinear lattice seam stitch PASS')


# A ghost can also bridge a Q1 face to subdivided P1 edges.
xy=np.array([[0.,0.],[.5,0.],[1.,0.],[.5,1.],[0.,-1.],[1.,-1.]])
mesh=Mesh(xy,np.array([[0,1,2],[0,1,3],[1,2,3]]),np.array([[4,5,2,0]]))
fixed,n=repair_collinear(mesh)
assert n==1 and len(fixed.tri)==5 and len(fixed.quad)==0
np.testing.assert_allclose(operators(fixed).areas.sum(),1.5,atol=1e-12)
print('Exact ghost adjoining Q1/P1 interface PASS')
