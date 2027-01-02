"""Render the accepted direct independent-layer NPZ from verify_nonmatching_real."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from matplotlib.collections import LineCollection

def plot(source,out):
    data=np.load(source)
    L=int(data['layers'])
    vmin=min(float(data[f'temp{k}'].min()) for k in range(L))
    vmax=max(float(data[f'temp{k}'].max()) for k in range(L))
    fig,axs=plt.subplots((L+1)//2,2,figsize=(14,6*((L+1)//2)),constrained_layout=True,squeeze=False)
    for k,ax in enumerate(axs.ravel()[:L]):
        xy=data[f'xy{k}'];tr=data[f'tri{k}'];qu=data[f'quad{k}'];T=data[f'temp{k}']
        tt=np.concatenate((tr,qu[:,[0,1,2]],qu[:,[0,2,3]]),axis=0)
        p=tri.Triangulation(xy[:,0],xy[:,1],tt)
        plot=ax.tripcolor(p,T,shading='gouraud',cmap='inferno',vmin=vmin,vmax=vmax,rasterized=True)
        edge=np.unique(np.sort(np.concatenate([np.stack((cell,np.roll(cell,-1,axis=1)),axis=-1).reshape(-1,2)
                      for cell in (tr,qu) if len(cell)]),axis=1),axis=0)
        ax.add_collection(LineCollection(xy[edge],colors='white',linewidths=.14,alpha=.28,rasterized=True))
        ax.set_title(f'L{k+1} | {len(xy):,} nodes | {len(tr):,} triangles + {len(qu):,} quads')
        ax.set_aspect('equal');ax.set_xlabel('x [mm]');ax.set_ylabel('y [mm]')
    for ax in axs.ravel()[L:]:ax.set_visible(False)
    fig.colorbar(plot,ax=list(axs.ravel()[:L]),label='Temperature [deg C]',shrink=.82)
    fig.suptitle(f'Actual BLDC Gerber | INDEPENDENT LAYER DIRECT PROTOTYPE\n{float(data["watts"]):.2f} W, nominal pitch {float(data["pitch"]):g} mm | peak {vmax:.2f} C | {int(data["dofs"]):,} thermal DOF')
    fig.savefig(out,dpi=170)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    if a.output.exists():p.error('Refusing overwrite')
    plot(a.source,a.output)

