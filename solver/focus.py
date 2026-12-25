"""Optional Galerkin reduction of the full upstream finite-volume operator."""
import numpy as np
import scipy.sparse as sp

def axis(n):
    anchors=np.unique(np.r_[np.arange(0,n,3),n-1])
    x=np.arange(n)
    hi=np.minimum(np.searchsorted(anchors,x),len(anchors)-1)
    lo=np.maximum(hi-1,0)
    alpha=(x-anchors[lo])/np.maximum(1,anchors[hi]-anchors[lo])
    P=sp.csr_matrix((np.r_[1-alpha,alpha],(np.tile(x,2),np.r_[anchors[lo],anchors[hi]])),shape=(n,n))
    P.eliminate_zeros()
    return P

def build(net,d,info,extra):
    radius=float(d['focus'])
    if not 0.5<=radius<=500:raise ValueError('精细区外扩须为 0.5 至 500 mm，填 0 关闭')
    ny,nx=net.active.shape
    dx,dy=info['w']/nx,info['h']/ny
    x=(np.arange(nx)+.5)*dx
    y=(np.arange(ny)[:,None]+.5)*dy
    fine=np.zeros((ny,nx),bool)
    def keep(u,v,w,h):
        fine[:]|=(abs(x-u)<=w/2+radius+dx/2)&(abs(y-v)<=h/2+radius+dy/2)
    for _,_,u,v,w,h,*_ in d['sources']+d['probes']:keep(u,v,w,h)
    for _,u,v,w,h,_ in d.get('pads',[]):keep(u,v,w,h)
    interp=sp.kron(axis(ny),axis(nx),format='csr')
    # A row near a hole, boundary or missing laminate corner stays independent.
    from scipy.ndimage import maximum_filter
    blocks=[]
    for pins in net.g_pin:
        live=(pins==0)
        fixed=(fine | maximum_filter(~live,size=7,mode='constant',cval=True)).ravel()
        mat=sp.diags((~fixed).astype(float))@interp+sp.diags(fixed.astype(float))
        ids=np.flatnonzero((mat.diagonal()>0)&live.ravel())
        blocks.append(mat.tocsc()[:,ids])
    if extra:blocks.append(sp.eye(extra))
    P=sp.block_diag(blocks,format='csr')
    total=int((net.g_pin==0).sum())+extra
    info['reduction']=[total,P.shape[1]]
    info['notes'].append(f'局部精细区外扩 {radius:g} mm，独立节点 {total} → {P.shape[1]}。远区插值可能改变传热，请和同网格全板对照。')
    return P
