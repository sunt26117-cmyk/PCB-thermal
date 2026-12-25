"""Explicitly adapt index counts to 32-bit numpy.intp on WebAssembly."""
import numpy as np
from pcbthermal import geometry,copper,viawell,memory

class ArrayAPI:
    def __getattr__(self,key):
        return getattr(np,key)
    def indices(self,x):
        a=np.asarray(x)
        if a.dtype.itemsize>np.dtype(np.intp).itemsize:
            if a.dtype.kind not in 'iu' or (a.size and (a.min()<0 or a.max()>2147483647)):
                raise ValueError('索引超过浏览器上限，请增大网格')
            return a.astype(np.intp)
        return x
    def repeat(self,a,repeats,axis=None):
        return np.repeat(a,self.indices(repeats),axis=axis)
    def bincount(self,a,*args,**kwargs):
        return np.bincount(self.indices(a),*args,**kwargs)
if np.dtype(np.intp).itemsize==4:
    geometry.np=copper.np=viawell.np=ArrayAPI()
    memory.ram_bytes=lambda: 2300000000
