"""Extend the upstream board matrix with passive thermal branches, SI units."""
import numpy as np
import scipy.sparse as sp
from pcbthermal import fvm

def positive(value,name,allow_zero=False):
    v=float(value)
    if not np.isfinite(v) or v<0 or (not allow_zero and v==0):
        raise ValueError(name+' 数值无效')
    return v

class Bordered:
    """Keep globally coupled air and wall nodes out of the board LU ordering."""
    def __init__(self,A,count):
        self.lu=fvm.lu_factor(A[:-count,:-count].tocsc())
        self.b=A[:-count,-count:].toarray()
        self.y=self.lu.solve(self.b)
        self.S=A[-count:,-count:].toarray()-self.b.T@self.y
        self.n=count
    def solve(self,q):
        x=self.lu.solve(q[:-self.n])
        y=np.linalg.solve(self.S,q[-self.n:]-self.b.T@x)
        return np.vstack([x-self.y@y,y])

def extend(net,d,Q,info):
    K=net.K.tocsc()
    n=K.shape[0]
    C=list(net.C.ravel())
    env=d.get('environment') or {}
    mode=env.get('mode','bare')
    if mode not in ('bare','metal','plastic'):raise ValueError('散热场景无效')
    rows=[];cols=[];data=[];outputs={};injections=[]
    def node(cap,name=None):
        i=len(C)
        C.append(positive(cap,'热容'))
        if name:outputs[name]=i
        return i
    def link(i,j,g):
        rows.extend([i,j,i,j]);cols.extend([i,j,j,i]);data.extend([g,g,-g,-g])
    models=d.get('packages',{})
    names=[s[0] for s in d['sources']]
    if set(models)-set(names):raise ValueError('封装中存在无对应热源的位号，请检查')
    for j,name in enumerate(names):
        if name not in models:continue
        stages=models[name]
        if not 1<=len(stages)<=12:raise ValueError('Cauer 每个热源需 1 至 12 级')
        prev=None
        for i,(res,cap) in enumerate(stages):
            k=node(cap,'Tj_'+name if i==0 else None)
            if prev is None:injections.append((j,k))
            else:link(prev,k,conductance)
            conductance=1/positive(res,'封装热阻')
            prev=k
        # Last resistance is distributed across the rectangular PCB terminal.
        for idx in np.flatnonzero(Q[:,j]):link(prev,idx,conductance*Q[idx,j])
    if models:info['notes'].append('已接 Cauer 的端口从结点注热，末级电阻按面积并联至焊盘。请确认热模型终点及焊料热阻。')
    border=0
    ground=net.g_amb.ravel()
    if mode!='bare':
        def get(k):return positive(env[k],k)
        dims=np.array([get(k) for k in ('length','width','height')])*.001
        t=get('wall')*.001
        inner=dims-2*t
        if min(inner)<=0 or max(info['w'],info['h'])>max(inner[:2])*1000+.001 or min(info['w'],info['h'])>min(inner[:2])*1000+.001 or inner[2]*1000<=d['thick']:
            raise ValueError('壳体净尺寸不足，请检查外形、壁厚和板厚')
        def area(v):return 2*float(v@np.roll(v,1))
        mass=positive(env.get('grams',0),'壳重',True)*.001 or (dims.prod()-inner.prod())*get('density')
        cm=mass*get('specific')
        air=node((inner.prod()-info['w']*info['h']*d['thick']*1e-9)*1200,'Air')
        inside=node(cm*.5,'Shell_in');outside=node(cm*.5,'Shell_out')
        border=3
        gcase=get('conductivity')*area(dims-t)/t
        link(air,inside,get('inside')*area(inner))
        link(inside,outside,gcase)
        gou=get('outside')*area(dims)+positive(env.get('base',0),'基座热导',True)
        rows.append(outside);cols.append(outside);data.append(gou)
        pad=net.g_heatsink.ravel()
        ground=net.g_pin.ravel()
        for target,g in [(air,(net.g_top+net.g_bottom+net.g_side).ravel()),(inside,pad)]:
            ids=np.flatnonzero(g)
            # Board diagonal already contains these conductances.
            rows.extend(ids);cols.extend([target]*len(ids));data.extend(-g[ids])
            rows.extend([target]*len(ids));cols.extend(ids);data.extend(-g[ids])
            rows.append(target);cols.append(target);data.append(g.sum())
        info['shell']=dict(grams=mass*1000,capacity=cm,external_W_K=gou)
        info['notes'].append('密闭壳为集中参数近似。板面 h 接壳内空气，附加散热区直接接内壁，基座与外界同温。')
    extra=len(C)-n
    if extra:
        K=sp.block_diag((K,sp.csc_matrix((extra,extra))),format='csc')+sp.csc_matrix((data,(rows,cols)),shape=(len(C),len(C)))
        Q=np.pad(Q,((0,extra),(0,0)))
        ground=np.pad(ground,(0,extra))
        if border:ground[-1]=gou
        for j,k in injections:Q[:,j]=0;Q[k,j]=1
    info['aux_names']=list(outputs)
    return K,np.asarray(C),Q,ground,list(outputs.values()),border
