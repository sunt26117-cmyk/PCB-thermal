from intake import candidates,attach_pins,combined_drills
"""Linear board thermal port analysis. All public dimensions in mm except cu/plating (um)."""
from port_area import contact
from thermal_ports import extend,Bordered
import re
import numpy as np
import scipy.sparse as sp
from pcbthermal import fvm, gerber, copper, memory
from pcbthermal.geometry import part_weights
from pcbthermal.model import Problem, Dielectric

def check(ok, message):
    if not ok: raise ValueError(message)

def vals(a, low, high):
    x=np.asarray(a,float)
    check(np.isfinite(x).all() and (x>=low).all() and (x<=high).all(),f'参数超出范围 {low} ~ {high}')
    return x

def board(d,meta=None):
    cu=vals(d['cu'],1,500)
    L=len(cu)
    check(2<=L<=12,'请输入 2 至 12 层铜厚')
    h,cell=vals([d['thick'],d['cell']],.1,10)
    files=d.get('files',[])
    notes=[]
    if files:
        check(len(files)==L,'铜层文件数与铜厚数量不符')
        layers=[gerber.parse_layer(a['text'],a['name']) for a in files]
        edge=gerber.read_outline(d['edge']['text']) if d.get('edge') else None
        drills=combined_drills(d['drill'],d.get('pth'),layers,notes) if d.get('drill') else []
        pixel=d.get('rasterMM',0)
        if pixel:
            vals([pixel],.005,.2)
            check(pixel<=cell/10+1e-9,'锁定的铜图像素太粗，请设为最细网格的 1/10 或更小')
            if pixel>min([t for t in (a.thinnest_feature_mm() for a in layers) if t] or [1]):
                notes.append('铜图像素大于最小图元，请减小像素或恢复自动')
        imp=copper.import_copper(layers,edge,drills,cell_mm=cell,pixel_mm=pixel or None)
        notes.extend(imp.warnings)
        check(not any('blind' in n for n in notes),'不支持盲埋孔，请检查钻孔文件')
        p=imp.to_problem(thickness_mm=h)
        if meta is not None:
            flashes,linked=attach_pins(candidates(layers,imp.box_mm),d.get('parts',{}),imp.box_mm,L)
            holes={(round(v.x*1000,3),round(v.y*1000,3)) for v in p.vias}
            flashes=[f for f in flashes if f[5] or f[7]!='C' or (round(f[1],3),round(f[2],3)) not in holes]
            meta.update(origin=imp.box_mm[:2],flashes=flashes,linked=linked)
    else:
        width,height=vals([d['width'],d['height']],1,500)
        p=Problem.new(width,height,L,h).add_full_copper()
        notes.append('手动板采用整层满铜，无自动过孔。')
    b=p.board
    b.copper_thickness=list(cu*1e-6)
    b.ambient,b.h_top,b.h_bottom,b.h_side,b.via_plating=map(float,[d['ambient'],d['top'],d['bottom'],d['side'],d['plate']*1e-6])
    vals([b.h_top,b.h_bottom,b.h_side],0,1e5)
    check(b.h_top+b.h_bottom>0,'请设置至少一个板面换热系数')
    vals([d['plate']],1,150)
    vals([b.ambient],-100,300)
    kz,kxy,rho,cp=vals([d['kz'],d['kxy'],d['rho'],d['cp']],.001,30000)
    gaps=d['gaps'] or [(h-sum(cu)*.001)/(L-1)]*(L-1)
    check(len(gaps)==L-1 and abs(sum(gaps)+sum(cu)*.001-h)<.00001,'介质厚度数量应等于层数减一，介质与铜厚之和须等于板厚')
    b.dielectrics=[Dielectric(x*.001,'FR4',kz,kxy,rho,cp) for x in vals(gaps,.001,10)]
    for row in d.get('vias',[]): p.add_via(*vals(row,0,500))
    b.validate()
    return p,notes

def run(d,preview=False):
    meta={}
    p,notes=board(d,meta if preview else None)
    b=p.board
    w,h=b.width*1000,b.height*1000
    cell=d['cell']
    check(w*h/cell**2*b.layers<650000,'网格过密，请增大单元尺寸')
    n,L,nx,ny=fvm.unknowns(p,cell)
    info=dict(**meta,w=w,h=h,nx=nx,ny=ny,notes=notes,vias=[[v.x*1000,v.y*1000] for v in p.vias],nodes=n)
    if d.get('files'):
        src0=copper.resolve(None,p)
        info['pixel_um']=src0.pix*1e6
        info['face_px']=src0.pixels_per_cell(b.width/nx,b.height/ny)
        notes.append(f"铜图 {info['pixel_um']:.3g} µm/像素，单元面计算每边 {info['face_px']} 像素。")
    if preview:
        src=copper.resolve(None,p)
        cover=b.cover(nx,ny,b.width/nx,b.height/ny)
        info['fill']=[np.where(cover>0,np.rint(255*src.fill(k,ny,nx,b.width,b.height)) if src else 255,-1).astype(int).tolist() for k in range(b.layers)]
        return info
    limit=min(memory.limit_bytes(),(memory.available_bytes() or 8e9)*.8)
    estimate=memory.estimate_bytes('fvm',L*nx*ny,nx*ny,factor=1.9)+memory.copper_run_bytes(p)
    check(estimate<limit,f'内存估算 {estimate/1e9:.1f} GB，建议加大网格尺寸')
    for key in ['sources','probes']:
        rows=d[key]
        check(1<=len(rows)<=24 and len(set(r[0] for r in rows))==len(rows),'热源和测点需各有 1~24 个，名称不可重复')
        for name,layer,x,y,a,c,*pw in rows:
            check(re.fullmatch(r'[A-Za-z0-9_\u4e00-\u9fff-]+',name) and not name.startswith('-'),'名称请使用中英文、数字或下划线')
            check(layer==int(layer) and 1<=layer<=b.layers,'层号无效')
            vals([a,c],.001,500)
            check(x-a/2>=-1e-8 and x+a/2<=w+1e-8 and y-c/2>=-1e-8 and y+c/2<=h+1e-8,name+' 超出板框')
            if key=='sources':
                vals(pw,0,1000)
                if min(a,c)<cell*3: notes.append(name+' 热源不足 3 格宽，建议细化网格比较')
                p.add_heater(int(layer),1,rect=(x-a/2,y-c/2,x+a/2,y+c/2),name=name)
    seenpads=[]
    for l,x,y,a,c,extra in d.get('pads',[]):
        check(l in (1,b.layers) and a>0 and c>0 and 0<=x-a/2<x+a/2<=w and 0<=y-c/2<y+c/2<=h and extra>0,'检查散热接触区域、外层层号与附加换热系数')
        for old in seenpads:
            m,u,v,w0,h0=old
            check(m!=l or abs(x-u)>=(a+w0)/2-1e-7 or abs(y-v)>=(c+h0)/2-1e-7,'同层散热区重叠，请核对，避免重复计热导')
        seenpads.append((l,x,y,a,c))
        p.add_heatsink(int(l),extra,rect=(x-a/2,y-c/2,x+a/2,y+c/2))
    net=fvm.Network(p,nx,ny)
    # Area averages on a fixed set of board cells, independent of which source is active.
    dx,dy=w/nx,h/ny
    masks={}
    copper_only=d.get('copperOnly',False)
    def weights(row):
        name,l,x,y,a,c,*_=row
        poly=np.array([[x-a/2,y-c/2],[x+a/2,y-c/2],[x+a/2,y+c/2],[x-a/2,y+c/2]])*.001
        mat=part_weights(poly,b.outline,nx,ny,dx*.001,dy*.001,cover=net.cover)*net.active
        check(mat.sum()*dx*dy>0.99*a*c,name+' 区域超出有效板框')
        frac=float((net.fill[int(l)-1]*mat).sum()/mat.sum())
        actual=frac
        if d.get('files'):
            key=int(l)-1
            if key not in masks:masks[key]=net.copper.raster(key)
            overlap=contact(masks[key],net.copper.pix*1000,w,h,nx,ny,x,y,a,c)*net.active
            actual=float(overlap.sum()/(a*c))
            if copper_only:
                check(actual>.01,name+' 几乎未接触铜，请重新定位')
                mat=overlap
            if abs(actual-frac)>.1:notes.append(f'{name} 铜图和网格覆盖差 {abs(actual-frac)*100:.1f} 个百分点，建议加密')
        if actual<.5:notes.append(name+' 区域铜覆盖率低于 50%')
        span=min(a/dx,c/dy)
        info['ports'].append(dict(role=role,name=name,cells=span,fill=frac,raw=actual))
        if span<3 and role=='probe':notes.append(name+' 测温区短边不足 3 格')
        return mat.ravel()/mat.sum()
    info['ports']=[]
    role='source'
    Q=net.Qw_matrix.toarray()
    for i,row in enumerate(d['sources']):
        vec=weights(row)
        if copper_only:
            j=(int(row[1])-1)*nx*ny
            Q[j:j+nx*ny,i]=vec

    role='probe'
    W=sp.lil_matrix((len(d['probes']),net.K.shape[0]))
    for i,row in enumerate(d['probes']):
        j=(int(row[1])-1)*nx*ny
        W[i,j:j+nx*ny]=weights(row)
    W=W.tocsr()
    masks.clear()
    check(d['mode'] in ('load','unit'),'未知激励模式')
    check(np.allclose(Q.sum(axis=0),1,atol=1e-10,rtol=0),'热源分配未归一化')
    size=net.K.shape[0]
    K,C,Q,ambient_g,aux,border=extend(net,d,Q,info)
    def factor(A):return Bordered(A,border) if border else fvm.lu_factor(A)
    if d['mode']=='load': Q=Q@np.array([[row[6]] for row in d['sources']])
    W=sp.hstack([W,sp.csr_matrix((W.shape[0],len(C)-size))],format="csr")
    P=None
    if d.get('focus',0):
        from focus import build
        P=build(net,d,info,len(C)-size)
        # P preserves constants on all live rows; lump the projected mass by row sums.
        K=(P.T@(K@P)).tocsc()
        K=((K+K.T)*.5).tocsc()
        C=P.T@C
        Q=P.T@Q
        W=W@P
        ambient_g=P.T@ambient_g
        aux=[i-size+P.shape[1]-(P.shape[0]-size) for i in aux]
        check(np.allclose(Q.sum(axis=0),np.ones(Q.shape[1]) if d['mode']=='unit' else sum(r[6] for r in d['sources']),rtol=1e-10,atol=1e-10),'降阶后热源功率不守恒')
    if d.get('auditOnly'):
        from via_review import scan
        info['viaReview']=scan(p,net,d,info)
        info.update(estimateMB=round(estimate/1e6),actual_grid=[dx,dy])
        return info
    steady=factor(K).solve(Q)
    info["aux_steady"]=steady[aux].T.tolist()
    info['power_W']=Q.sum(axis=0).tolist()
    info['residual_W']=float(np.max(abs(K@steady-Q)))
    info.update(steady=(W@steady).T.tolist(),balance=float(np.max(abs(ambient_g@steady-Q.sum(0)))))
    layer=int(d.get('mapLayer',1))-1
    check(0<=layer<b.layers,'检查显示层号')
    def field(state):
        if d.get('checkOnly'):return []
        if P is not None:state=P@state
        return state[:size].reshape(net.nl,ny,nx,-1)[layer].transpose(2,0,1).round(6).tolist()
    info['maps']=[field(steady)]
    vals([d['heat']],.001,1e6)
    vals([d['cool']],0,1e6)
    steps=int(vals([d['steps']],4,60)[0])
    check(steps==d['steps'],'时间步数必须为整数')
    x=np.zeros_like(Q)
    time=[0.]
    extra=[x[aux].T.tolist()]
    loss=ambient_g@x
    energy_error=0.
    def audit(before,after,out):
        sink=ambient_g@after
        err=(C/dt)@(after-before)+.5*(out+sink)-source.sum(axis=0)
        return sink,float(np.max(abs(err)))

    z=[(W@x).T.tolist()]
    # Use shared sparse factors for independent power columns. Restart at switch-off.
    for duration,source in [(d['heat'],Q),(d['cool'],np.zeros_like(Q))]:
        if not duration: continue
        count=max(2,int(np.ceil(np.log2(duration/.01+1))))
        start=time[-1]
        for stage in range(count):
            dt=duration*2**stage/((2**count-1)*steps)
            D=sp.diags(C/dt)
            lu=factor((D+.5*K).tocsc())
            B=(D-.5*K).tocsr()
            for i in range(steps):
                before=x
                if stage==i==0:
                    mid=lu.solve((C/dt)[:,None]*x+.5*source)
                    x=lu.solve((C/dt)[:,None]*mid+.5*source)
                    loss,err=audit(before,x,ambient_g@mid)
                else:
                    x=lu.solve(B@x+source)
                    loss,err=audit(before,x,loss)
                energy_error=max(energy_error,err)
                extra.append(x[aux].T.tolist())
                time.append(time[-1]+dt)
                z.append((W@x).T.tolist())
            del lu
        time[-1]=start+duration
        info["maps"].append(field(x))
    if np.min(z)<-1e-6:
        notes.append('出现负温升，请关闭局部降阶并加倍时间步数复核，勿直接用于设计。')
    info.update(t=time,z=z,aux=extra,transient_balance_W=energy_error)
    return info
