"""Fixed P3 face contacts and the production lumped enclosure network."""
from types import SimpleNamespace
import math

import numpy as np
import scipy.sparse as sp
import shapely as s

from pcbthermal import memory
from thermal_ports import contacts, extend


def _check_pads(pads):
    if not isinstance(pads,(tuple,list)) or any(
            not isinstance(p,(tuple,list)) or len(p)!=6
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in p)
            or min(p[3:])<=0 for p in pads):
        raise ValueError('P3 接触区域需要外层编号、中心、正尺寸和有效热导')


def _check_block(block):
    pads = block.get('pads')
    if not pads or type(block.get('dynamic')) is not bool:
        raise ValueError('P3 散热块需要有效接触区和明确的静态或动态模式')
    _check_pads(pads)
    keys = set(block)-{'pads','dynamic','name'}
    if (keys-{'area_mm2','tim_thick_mm','tim_k','tim_contact_r','block_height_mm',
             'block_k','mass_g','cp','r_sink_K_W'}
            or any(type(block[k]) not in (int,float) or not math.isfinite(block[k]) for k in keys)):
        raise ValueError('P3 不支持该散热块参数或非有限数值')
    area = sum(p[3]*p[4] for p in pads)
    if not math.isclose(block.get('area_mm2',area),area,rel_tol=1.e-8):
        raise ValueError('散热块接触面积和矩形之和不符')
    if block['dynamic'] and not all(k in block for k in ('mass_g','cp','r_sink_K_W')):
        raise ValueError('动态块需要质量、比热和出口热阻')
    # Legacy projects may specify the contact coefficient directly.
    keys = ('tim_thick_mm','tim_k','tim_contact_r')
    if not any(k in block for k in keys):
        if not block['dynamic'] and any(k in block for k in ('r_sink_K_W','block_height_mm')):
            raise ValueError('静态散热块请使用完整参数或仅填写总等效 h')
        return
    if not all(k in block for k in (*keys,'block_height_mm','block_k','r_sink_K_W')):
        raise ValueError('P3 散热块热阻参数不完整')
    t,k,rc,height,bk,exit_r = (block[x] for x in (*keys,'block_height_mm','block_k','r_sink_K_W'))
    if min(t,rc,height,exit_r)<0 or min(k,bk)<=0:
        raise ValueError('TIM 或散热块厚度、导热率、热阻无效')
    # mm² K/W. The dynamic path has a single shared exit after its base.
    ra = 1000*t/k + rc
    if not block['dynamic']:
        ra += 1000*height/bk + exit_r*area
    if ra<=0 or not math.isfinite(ra) or any(abs(p[5]-1.e6/ra)>.0050001 for p in pads):
        raise ValueError('TIM 等效 h 与厚度、材料、接触及出口热阻不一致，请重新保存散热块')


def plan(d, board, domain):
    env = d.get('environment') or {'mode':'bare'}
    blocks = d.get('heatsinkBlocks',[])
    if env.get('mode') == 'bare' and set(env)-{'mode'}:
        raise ValueError('P3 裸板模式不能附带其他外壳边界')
    if env.get('mode') == 'bare' and not blocks and not d.get('pads'):
        return None
    if env.get('mode') not in ('bare','metal','plastic'):
        raise ValueError('P3 仅支持裸板、集中金属壳或塑料壳')
    if not isinstance(blocks,(tuple,list)) or any(not isinstance(b,dict)
            or not isinstance(b.get('pads'),(tuple,list)) for b in blocks):
        raise ValueError('P3 散热块格式无效')
    _check_pads(d.get('pads',[]))
    if len(blocks)>24 or len(d.get('pads',[]))+sum(len(b.get('pads',[])) for b in blocks)>64:
        raise ValueError('P3 最多 24 个散热块、64 个接触区')
    if env['mode']!='bare':
        required = 'length width height wall density specific conductivity inside outside'.split()
        if any(type(env.get(k)) not in (int,float) or not math.isfinite(env[k]) or env[k]<=0 for k in required):
            raise ValueError('壳体尺寸、材料和内外换热系数必须为有限正值')
        if set(env)-set(required)-{'mode','grams','topGap','botGap','base'}:
            raise ValueError('P3 不支持该壳体边界参数')
        for key in ('topGap','botGap','base','grams'):
            if key in env and (type(env[key]) not in (float,int) or not math.isfinite(env[key]) or env[key]<0):
                raise ValueError('壳体净空、质量或基座热导无效')
        free = env['height']-2*env['wall']-d['thick']
        top = env.get('topGap',free-env.get('botGap',free/2))
        bottom = env.get('botGap',free-top)
    for b in blocks:
        _check_block(b)
        if env['mode']!='bare':
            depth = b.get('tim_thick_mm',0)+b.get('block_height_mm',0)
            if any(depth>(top if p[0]==1 else bottom)+.001 for p in b['pads']):
                raise ValueError('P3 散热块及 TIM 厚度超出相应板面净空')
    items = []
    for owner,k,x,y,w,h,coeff in contacts(d,board):
        rect = s.box(x-w/2,y-h/2,x+w/2,y+h/2)
        if not domain.covers(rect):
            raise ValueError('P3 导热接触区必须完整位于有效板材上，不能跨孔槽')
        items.append((owner,k,rect,coeff))
    if type((d.get('nonlinear') or {}).get('deductTimOcclusion',True)) is not bool:
        raise ValueError('P3 导热垫遮挡须为明确开关')
    return dict(environment=env,heatsinkBlocks=blocks,thick=d['thick'],items=items,
                deduct=(d.get('nonlinear') or {}).get('deductTimOcclusion',True))


def face(m, op, layer, area, boundary):
    """Integrate the covered face on this layer only, before control projection."""
    from .hybrid_mesh import element_geometry
    items = [(owner,r,h) for owner,k,r,h in boundary['items'] if k==layer]
    if not items:
        return area, []
    elements = element_geometry(m)
    tree = s.STRtree(elements)
    exposed = area.copy()
    projected = []
    for owner,rect,h in items:
        ids = tree.query(rect)
        covered = s.area(s.intersection(elements[ids],rect))*1.e-6
        if not math.isclose(covered.sum(),rect.area*1.e-6,rel_tol=1.e-8,abs_tol=1.e-18):
            raise ValueError('P3 导热垫面积未被独立层网格完整覆盖')
        if boundary['deduct']:
            exposed[ids] -= covered
        row = sp.csr_matrix((covered*h)[None,:]) @ op.mean[ids]
        projected.append((owner,row,rect.area*h*1.e-6))
    if exposed.min(initial=0.) < -1.e-16:
        raise ValueError('P3 导热垫面积重叠')
    return np.maximum(exposed,0.), projected


def attach(model, board, boundary):
    # Assemble only the lumped subsystem through the production routine.
    # All spatial coupling is added below in sparse form, exactly once.
    n = len(model.C)
    if not memory.check_desktop_growth('p3_boundary', 72*model.K.nnz+384*n)[0]:
        raise MemoryError('P3 壳体连接矩阵超过本机预算')
    env = boundary['environment']
    enclosed = env['mode']!='bare'
    blocks = boundary['heatsinkBlocks']
    dynamic = [i for i,b in enumerate(blocks) if b['dynamic']]
    empty = np.zeros(0)
    net = SimpleNamespace(K=sp.csc_matrix((0,0)),C=empty,g_amb=empty,g_heatsink=empty,
                          problem=SimpleNamespace(board=board),mesh=None,
                          boundary=SimpleNamespace(air=empty,radiation=empty,blocks={i:[] for i in dynamic}))
    info = dict(w=board.width*1000,h=board.height*1000,notes=[])
    data = dict(environment=env,thick=boundary['thick'],heatsinkBlocks=blocks,sources=[])
    small,cap,_,ground,indices,_ = extend(net,data,np.empty((0,0)),info)
    size = len(cap)
    if size != len(dynamic)+3*int(enclosed) or indices != list(range(size)):
        raise ValueError('P3 壳体温度节点与热网络不匹配')
    model.boundary_names = tuple(info['aux_names'])
    model.boundary_ids = np.arange(n,n+size)
    model.boundary_info = info
    diag = np.zeros(n)
    base = np.zeros(n) if enclosed else model.g.copy()
    entries = []
    if enclosed:
        ids = np.flatnonzero(model.g)
        entries.append((ids,len(dynamic),model.g[ids]))
    targets = []
    for owner,k,row,expected in model.contact_maps:
        weights = row.data
        if np.any(weights < -1.e-12) or not math.isclose(weights.sum(),expected,rel_tol=1.e-8):
            raise ValueError('接触投影丢失热导')
        ids = model.offsets[k]+row.indices
        weights = np.maximum(weights,0.)
        np.add.at(diag,ids,weights)
        if owner is None and not enclosed:
            np.add.at(base,ids,weights)
            targets.append(None)
        else:
            target = len(dynamic)+1 if owner is None else dynamic.index(owner)
            targets.append(n+target)
            entries.append((ids,target,weights))
    info['targets'] = targets
    K = model.K + sp.diags(diag)
    if size:
        a = np.concatenate([ids for ids,_,_ in entries])
        b = np.concatenate([np.full(len(ids),j) for ids,j,_ in entries])
        g = np.concatenate([v for _,_,v in entries])
        links = sp.csr_matrix((-g,(a,b)),shape=(n,size))
        small = small+sp.diags(np.bincount(b,weights=g,minlength=size))
        K = sp.bmat([[K,links],[links.T,small]],format='csr')
        model.C = np.r_[model.C,cap]
        model.power = np.r_[model.power,np.zeros(size)]
        model.offsets = np.r_[model.offsets,n+size]
        # Algebraic coarse modes only. No physical XYZ location for lumped nodes.
        model.control_xy = (*model.control_xy,np.tile([board.width*500,board.height*500],(size,1)))
    model.K = K.tocsr()
    model.g = np.r_[base,ground]
    if (not np.isfinite(K.data).all() or not np.isfinite(model.C).all() or not model.g.sum()>0
            or np.any(abs(K@np.ones(n+size)-model.g)>1.e-11+1.e-10*abs(K).sum(axis=1).A1)):
        raise ValueError('P3 边界热网络未通过守恒或散热路径检查')
    return model
