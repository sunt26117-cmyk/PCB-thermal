"""Geometry-only PTH checks. No change to viawell or the conductance matrix."""
import numpy as np

def scan(problem,net,d,info):
    if not d.get('files') or not problem.vias:return []
    ports=d['sources']+d['probes']
    xy=np.array([[v.x*1e3,v.y*1e3] for v in problem.vias])
    dist=np.full(len(xy),np.inf)
    nearest=np.zeros(len(xy),int)
    for j,(_,l,x,y,w,h,*_) in enumerate(ports):
        delta=np.maximum(np.abs(xy-[x,y])-[w/2,h/2],0)
        r=np.hypot(*delta.T)
        nearest[r<dist]=j
        dist=np.minimum(dist,r)
    ids=np.flatnonzero(dist<=2)
    ids=ids[np.argsort(dist[ids],kind='stable')]
    if not len(ids):return []
    if len(ids)>250:info['notes'].append('近端孔超过 250 个，按距离显示前 250 个。')
    ids=ids[:250]
    v=[problem.vias[i] for i in ids]
    dia=np.array([a.diameter*1000 for a in v])
    ang=np.arange(64)*np.pi/32
    # Two rings at fixed radial offsets from the drill edge.
    rad=dia[:,None,None]/2+np.array([.05,.15])[None,:,None]
    pix=net.copper.pix*1000
    xx=np.floor((xy[ids,0,None,None]+rad*np.cos(ang))/pix).astype(int)
    yy=np.floor((info['h']-xy[ids,1,None,None]-rad*np.sin(ang))/pix).astype(int)
    out=[[ports[nearest[i]][0],float(dist[i]),*xy[i].tolist(),float(dia[j]),
          float(v[j].copper_area(problem.board.via_plating)*1e6)] for j,i in enumerate(ids)]
    count=np.zeros(len(ids),bool)
    for k in range(problem.board.layers):
        mask=net.copper.raster(k)
        inside=(xx>=0)&(xx<mask.shape[1])&(yy>=0)&(yy<mask.shape[0])
        samples=np.zeros_like(xx,dtype=float)
        samples[inside]=mask[yy[inside],xx[inside]]/255.
        cov=samples.mean(axis=2)
        count|=np.any((cov>.1)&(cov<.9),axis=1)
        for row,c in zip(out,cov):row.extend((100*c).round(2).tolist())
    if count.any():info['notes'].append(f'近端有 {count.sum()} 个孔在部分采样环上呈 10%～90% 覆铜。请核对热焊盘、间隙和层连接，环采样不能判定电气连接。')
    if np.any(dia<=d['plate']*.002):info['notes'].append('近端存在孔径不超过两倍孔铜厚度的孔，模型按实心铜截面处理，请核对钻径。')
    return out
