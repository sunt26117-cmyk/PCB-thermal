"""Intersect an axis-aligned port, high-resolution top-origin copper raster and FVM cells."""
import numpy as np
import scipy.sparse as sp

def fragments(lo,hi,step,n,pixel,count):
    i=max(0,int(np.floor(lo/pixel)))
    j=min(count,int(np.ceil(hi/pixel)))
    a=max(0,int(np.floor(lo/step)))
    b=min(n,int(np.ceil(hi/step)))
    if i>=j or a>=b:raise ValueError('区域处于铜图以外')
    bounds=np.unique(np.clip(np.r_[lo,hi,np.arange(i,j+1)*pixel,np.arange(a,b+1)*step],lo,hi))
    mids=(bounds[1:]+bounds[:-1])/2
    c=np.clip((mids/step).astype(int),a,b-1)
    p=np.clip((mids/pixel).astype(int),i,j-1)
    return slice(i,j),sp.csr_matrix((np.diff(bounds),(c,p-i)),shape=(n,j-i))

def contact(raster,pix,width,height,nx,ny,x,y,w,h):
    sx,X=fragments(x-w/2,x+w/2,width/nx,nx,pix,raster.shape[1])
    sy,Y=fragments(height-y-h/2,height-y+h/2,height/ny,ny,pix,raster.shape[0])
    return (X@(Y@raster[sy,sx]).T).T[::-1]/255.
