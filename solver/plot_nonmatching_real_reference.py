import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from matplotlib.collections import LineCollection
from pathlib import Path
data=np.load(sys.argv[1])
xy=data['xy'];tr=data['tri'];qu=data['quad'];temp=data['temp'];L=len(temp)
fig,axs=plt.subplots((L+1)//2,2,figsize=(14,6*((L+1)//2)),constrained_layout=True,squeeze=False)
tt=np.concatenate((tr,qu[:,[0,1,2]],qu[:,[0,2,3]]),axis=0)
p=tri.Triangulation(xy[:,0],xy[:,1],tt)
edges=[]
for cell in (tr,qu):
    if len(cell):edges.append(np.stack((cell,np.roll(cell,-1,axis=1)),axis=-1).reshape(-1,2))
edge=np.unique(np.sort(np.concatenate(edges),axis=1),axis=0)
for k,ax in enumerate(axs.ravel()[:L]):
    plot=ax.tripcolor(p,temp[k],shading='gouraud',cmap='inferno',vmin=temp.min(),vmax=temp.max(),rasterized=True)
    ax.add_collection(LineCollection(xy[edge],colors='white',linewidths=.12,alpha=.23,rasterized=True))
    ax.set_title(f'L{k+1} | shared XY: {len(xy):,} nodes')
    ax.set_aspect('equal');ax.set_xlabel('x [mm]');ax.set_ylabel('y [mm]')
for ax in axs.ravel()[L:]:ax.set_visible(False)
fig.colorbar(plot,ax=list(axs.ravel()[:L]),label='Temperature [deg C]',shrink=.82)
fig.suptitle(f'Actual BLDC Gerber | EXISTING SHARED-GRID REFERENCE (not P3)\n{float(data["watts"]):.2f} W, peak {temp.max():.2f} C | {int(data["dofs"]):,} thermal DOF | steady state')
out=Path(sys.argv[2])
if out.exists():raise ValueError('Refusing overwrite')
fig.savefig(out,dpi=170)
print(out,flush=True)


