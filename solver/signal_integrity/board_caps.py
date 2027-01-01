"""Whole-artwork quasi-static capacitance screening on a layered finite-volume mesh.

Dirichlet data are net potentials, never DC excitation currents. The maximum
principle and charge checks concern this discrete problem, not CAD accuracy.
"""
import math
import numpy as np
import scipy.sparse as sp
import shapely as sh
from scipy.ndimage import maximum_filter
from scipy.sparse.linalg import cg

import progress
from adaptive.quadtree import _balance
from pcbthermal import memory, fvm
from . import screen
from .ground import _number, _stack

_EPS = 8.8541878128e-3  # vacuum permittivity, pF/mm
_MAX_LEAVES = 85000
_MAX_ROWS = 880000


def _guard(phase, extra):
    if not memory.check_desktop_budget(phase, memory.process_rss_bytes()+extra)[0]:
        raise ValueError('全板电场计算超出可用内存预算，请减少网对或调整网格')


def _paint(plane, polygon, tag, pitch, offset):
    if polygon.is_empty:
        return
    x0,y0,x1,y1 = polygon.bounds
    xi, yi = offset
    a = max(0, int((x0-xi)/pitch))
    b = min(plane.shape[1], math.ceil((x1-xi)/pitch))
    c = max(0, int((y0-yi)/pitch))
    d = min(plane.shape[0], math.ceil((y1-yi)/pitch))
    if b <= a or d <= c:
        return
    mask = sh.contains_xy(polygon, xi+(np.arange(a,b)+.5)*pitch, yi+(np.arange(c,d)[:,None]+.5)*pitch)
    plane[c:d,a:b][mask] = tag


def _slot_pixels(rim, pitch, offset):
    """Trace each edge in order. Only the wall is metal, never the bore."""
    xy = sh.get_coordinates(rim)
    delta = np.diff(xy, axis=0)
    counts = np.maximum(1, np.ceil(4*np.linalg.norm(delta, axis=1)/pitch)).astype(int)
    if counts.sum() > 500000:
        raise ValueError('金属化槽孔轮廓过长，超出全板电场预算')
    indices = np.repeat(np.arange(len(counts)), counts)
    t = (np.arange(len(indices))-(counts.cumsum()-counts)[indices])/counts[indices]
    pixels = np.floor((xy[indices]+delta[indices]*t[:, None]-offset)/pitch).astype(int)
    col, row = np.unique(pixels, axis=0).T
    return row, col


def _mesh(board, labels, pitch, margin, ref):
    from scipy.ndimage import binary_dilation
    count = len(board['layers'])
    pad = math.ceil(margin/pitch)
    root = 8
    nx,ny = [root*math.ceil((v/pitch+2*pad)/root) for v in (board['width_mm'],board['height_mm'])]
    if nx*ny > 2200000:
        raise ValueError('板图过大，请增大全板电场网格间距')
    _guard('si_raster', nx*ny*(40+count*4))
    offset = -pad*pitch
    planes = np.full((count,ny,nx),-1,np.int16)
    ref_pixels = np.full((ny,nx),-1,np.int8)
    for foil in board['nets'][ref]:
        _paint(ref_pixels,foil,0,pitch,(offset,offset))
    if not (ref_pixels==0).any():
        raise ValueError('参考网未在电场网格中解析，请减小间距')
    if '_indexes' in board:
        x0,y0 = board['origin_mm']
        for k,(tree,names) in enumerate(board['_indexes']):
            for poly, name in zip(tree.geometries, names):
                _paint(planes[k],poly,labels.get(name,0),pitch,(x0+offset,y0+offset))
    else:
        for name,stack in board['nets'].items():
            for layer,poly in zip(planes,stack):
                _paint(layer,poly,labels.get(name,0),pitch,(offset,offset))
    # Barrel walls are a one-pixel ring at the hole perimeter. Do not replace
    # an unrelated electrode when an antipad is narrower than the raster.
    barrels = np.full((ny,nx),-1,np.int16)
    conflicts = set()

    def wall_pixels(row, col, tag):
        old = np.vstack((barrels[row,col],planes[:,row,col]))
        bad = (old>=0) & (old!=tag)
        if bad.any():
            conflicts.add(tag)
            conflicts.update(map(int,old[bad]))
        valid = ~bad.any(axis=0)
        barrels[row[valid],col[valid]] = tag

    for name, vias in board.get('vias',{}).items():
        for x,y,dia in vias:
            tag = labels.get(name,0)
            cx,cy = (x-offset)/pitch-.5,(y-offset)/pitch-.5
            r = dia/(2*pitch)
            if not 0 < r <= max(nx,ny):
                raise ValueError('钻孔尺寸不合法')
            yy,xx = np.ogrid[max(0,int(cy-r-1)):min(ny,int(cy+r+2)),
                             max(0,int(cx-r-1)):min(nx,int(cx+r+2))]
            row,col = np.nonzero(abs(np.hypot(xx-cx,yy-cy)-r) <= .55)
            row,col = yy[row,0],xx[0,col]
            if not len(row):
                row,col = np.array([round(cy)]),np.array([round(cx)])
            wall_pixels(row, col, tag)
    for name, rim, width in board.get('_slot_rims', ()):
        if width < 2*pitch-1.e-9:
            raise ValueError('金属化槽孔宽度不足两个全板电场网格，请减小间距')
        row, col = _slot_pixels(rim, pitch, offset)
        wall_pixels(row, col, labels.get(name, 0))
    # Keep the full resolution at every selected edge and around barrels.
    near = binary_dilation(np.any(planes>0,axis=0) | (barrels>0),iterations=3)
    active = np.zeros((ny,nx),bool)
    for plane in [*planes,barrels]:
        dx = plane[:,1:]!=plane[:,:-1]
        dy = plane[1:]!=plane[:-1]
        active[:,1:] |= dx
        active[:,:-1] |= dx
        active[1:] |= dy
        active[:-1] |= dy
    focus = maximum_filter((near & active).astype('u1'),3)
    leaves = {}
    x,y = np.meshgrid(np.arange(0,nx,root),np.arange(0,ny,root))
    x,y = x.ravel(),y.ravel()
    size = root
    while len(x):
        if len(x)+len(leaves)>_MAX_LEAVES:
            raise ValueError('全板电场网格过密，请减少选网或增大间距')
        split = np.zeros(len(x),bool)
        if size>1:
            hot = focus.reshape(ny//size,size,nx//size,size).max(axis=(1,3))
            split = hot[y//size,x//size]>0
            if size>4:
                edge = active.reshape(ny//size,size,nx//size,size).max(axis=(1,3))
                split |= edge[y//size,x//size]
        leaves.update({(int(a),int(b),size):[] for a,b in zip(x[~split],y[~split])})
        size //= 2
        x = (x[split,None]+[0,size,0,size]).ravel()
        y = (y[split,None]+[0,0,size,size]).ravel()
    leaves,faces = _balance(leaves,root,_MAX_LEAVES,nx=nx,ny=ny)
    if len(leaves)>_MAX_LEAVES:
        raise ValueError('全板平衡网格超出预算')
    x,y,size = np.asarray(list(leaves),np.int32).T
    xc,yc = (x+.5*size)*pitch+offset,(y+.5*size)*pitch+offset
    inside = (xc>=0)&(yc>=0)&(xc<board['width_mm'])&(yc<board['height_mm'])
    if '_domain' in board:
        inside &= sh.contains_xy(board['_domain'],xc,yc)
    if '_drill_cut' in board:
        inside &= ~sh.contains_xy(board['_drill_cut'],xc,yc)
    col,row = x+size//2,y+size//2
    if not (ref_pixels[row,col]==0).any():
        raise ValueError('自适应网格未保留参考铜，请减小间距')
    return size*pitch,faces,inside,planes[:,row,col],barrels[row,col],conflicts


def _layers(gaps, thickness):
    # Collapse copper thickness onto equipotential sheets. Retain actual
    # face-to-face dielectric gaps, plus a graded air volume on both sides.
    z = [-3.8,-.85,-.16,0.]
    sheets = [3]
    for gap in gaps:
        steps = min(5, max(1, math.ceil(gap/.38)))
        z.extend(z[-1]+np.arange(1,steps+1)*gap/steps)
        sheets.append(len(z)-1)
    if not gaps:
        z.extend([thickness*.5, thickness])
    end = len(z)-1
    z.extend(z[-1]+np.array([.16,.85,3.8]))
    return np.diff(z),sheets,end


def _matrix(mesh,gaps,thickness,er,count):
    w,faces,inside,planes,via,_ = mesh
    dz,sheets,end = _layers(gaps,thickness)
    n = len(w)
    total = n*(len(dz)+1)
    if total>_MAX_ROWS:
        raise ValueError('全板电场自由度过多，请减少网对或增大网格间距')
    _guard('si_field_matrix',total*730+(32<<20))
    marks = np.full((len(dz)+1,n),-1,np.int32)
    marks[sheets] = planes
    # On single-sided boards the through-wall reaches the bare rear face.
    marks[sheets[0]:end+1,via>=0] = via[via>=0]
    free = marks<0
    m = int(free.sum())
    marks[~free] += m
    marks[free] = np.arange(m,dtype=np.int32)
    # The same transmissibility yields both dielectric balance and terminal charge.
    # Horizontal faces have two half-columns in series on each side of the sheet.
    a,b = faces[:,:2].astype('i4').T
    eps = np.where(inside,er,1.)
    area = w*w
    g_air = 2*np.minimum(w[a],w[b])/(w[a]+w[b])
    g_board = 2*np.minimum(w[a],w[b])/(w[a]/eps[a]+w[b]/eps[b])
    pairs,weights = [],[]
    for k,row in enumerate(marks):
        g = 0.
        for slab in [k-1,k]:
            if 0<=slab<len(dz):
                g = g+.5*dz[slab]*(g_board if sheets[0]<=slab<end else g_air)
        pairs.append((row[a],row[b]))
        weights.append(g)
        if k<len(dz):
            pairs.append((row,marks[k+1]))
            weights.append(area/dz[k]*(eps if sheets[0]<=k<end else 1.))
    shape = (m+count,)*2
    edges = sp.csr_matrix((np.concatenate(weights),
                           (np.concatenate([i for i,j in pairs]),np.concatenate([j for i,j in pairs]))),
                          shape=shape)
    del pairs,weights
    edges.setdiag(0.)
    edges.eliminate_zeros()
    edges = edges+edges.T
    edges.data *= -1
    edges.setdiag(-np.asarray(edges.sum(axis=1)).ravel())
    edges.sort_indices()
    return edges,m


def _solve(matrix, n, nsrc):
    import pyamg
    a = matrix[:n,:n].tocsr()
    terminal = matrix[n:,:n]
    charges = matrix[n:,n:].toarray()
    if n<1 or np.any(a.diagonal()<=0):
        raise ValueError('无有效介质节点')
    _guard('si_field_cg',130*a.nnz+144*n)
    with fvm.mkl_threads(1):
        levels = pyamg.ruge_stuben_solver(a,max_coarse=40,max_levels=12,
            coarse_solver=('gauss_seidel',dict(sweep='symmetric',iterations=3)))
        if levels.operator_complexity()>4:
            raise ValueError('电场多重网格层次过大')
        precond = levels.aspreconditioner()
        result = []
        residual = balance = 0.
        for k in range(1,nsrc+1):
            progress.emit_now(message=f'全板电场，单位激励 {k}/{nsrc}')
            rhs = -terminal.getrow(k).toarray().ravel()
            u,status = cg(a,rhs,M=precond,rtol=1e-10,atol=1e-13,maxiter=250)
            err = np.linalg.norm(a@u-rhs)/max(1.,np.linalg.norm(rhs))
            if status or not err<=1.e-8 or not (u.min()>=-1e-7 and u.max()<=1+1e-7):
                raise ValueError('全板电场电势或残差校验未通过')
            q = charges[:,k]+terminal@u
            norm = max(1e-15,abs(q[k]))
            loss = abs(q.sum())/norm
            if not loss<=1e-6 or np.delete(q,k).max()>1e-7*norm:
                raise ValueError('全板电场电荷守恒或符号校验失败')
            residual,balance = max(residual,err),max(balance,loss)
            result.append(q*_EPS)
    return np.asarray(result),dict(unknowns=n,residual=float(residual),charge_error=float(balance))


def _one(board, gaps, thickness, er, pitch, names, nsrc, ref, margin):
    labels = {name:i+1 for i,name in enumerate(names)}
    mesh = _mesh(board,labels,pitch,margin,ref)
    w,faces,inside,planes,via,conflicts = mesh
    unresolved = set()
    for name,tag in labels.items():
        for k,shape in enumerate(board['nets'][name]):
            if shape.is_empty:
                continue
            area = float((w[planes[k]==tag]**2).sum())
            if not area or abs(area-shape.area)>.30*shape.area:
                unresolved.add(name)
    if not any(np.any(planes==i) for i in range(1,len(names)+1)):
        raise ValueError('未解析到所选铜面，请减小网格间距')
    matrix,n = _matrix(mesh,gaps,thickness,er,len(names)+1)
    charges,meta = _solve(matrix,n,nsrc)
    meta.update(pitch_mm=pitch,leaves=len(w),area_unresolved=sorted(unresolved),
                barrel_conflicts=sorted(name for name,i in labels.items() if i in conflicts))
    return charges,meta


def extract(d, board, cfg, *, extra_victims=(), references=()):
    sources,victims,_,ref,ports = screen._selection(board,cfg,references=references)
    if not ref:
        raise ValueError('全板提取需要指定参考网')
    if extra_victims:
        # Validated series paths can each expose one more physical electrode.
        # Include these before optional resistor neighbors, even for a virtual
        # link or a truncated component chain. All share one field solution.
        if (not isinstance(extra_victims, list) or len(extra_victims) > len(victims) or
                any(not isinstance(v, dict) or not v.get('pin') or not v.get('reference_pin')
                    for v in extra_victims)):
            raise ValueError('每条串阻路径须指定另一侧的测量脚及参考脚')
        more = [v.get('net') for v in extra_victims]
        _, extra, _, _, pins = screen._selection(board, dict(cfg, victims=more, endpoints=extra_victims),
                                                 references=references)
        if set(extra) & set(victims):
            raise ValueError('串阻另一侧不能复用已选受扰网')
        victims.extend(extra)
        ports.update(pins)
    er = _number(cfg.get('er'),1,15,'相对介电常数 Dk')
    pitch = _number(cfg.get('pitch_mm',.16),.10,.5,'全板电场网格 mm')
    margin = _number(cfg.get('margin_mm',4.),1,20,'侧向空气域 mm')
    nl = len(board['layers'])
    if not 1<=nl<=6:
        raise ValueError('全板互容筛查支持 1 至 6 个铜层')
    cu,z,_ = _stack(d,nl)
    gaps = list(np.diff(z)-.5*(cu[1:]+cu[:-1]))
    links = screen._components(d,board)
    chains = [screen._chain(board,links,b,ports[b]) for b in victims]
    # Ordinary screening also offers adjacent R nets. For an explicit series
    # circuit the caller already supplied both electrodes. Do not recursively
    # refine around unrelated neighbors of its measurement node.
    names = sources+victims
    if not extra_victims:
        for chain in chains:
            for edge in chain['links']:
                adj = edge['to_net']
                if edge['kind']=='R' and adj not in names and adj!=ref and adj not in references and len(names)<24:
                    names.append(adj)
    # Keep a distinct zero-potential terminal for each return in a multi-net
    # solve so their areas and any raster shorts are screened separately.
    checked = list(references) if len(references) > 1 else []
    field_ref = ref if ref in references or not references else references[0]
    matrices,meshes = [],[]
    for h in (1.5*pitch,pitch):
        progress.emit_now(message=f'全板互容筛查，XY 最小网格 {h:.3g} mm')
        m,meta = _one(board,gaps,d['thick'],er,h,names+checked,len(sources),field_ref,margin)
        matrices.append(m)
        meshes.append(meta)
    cells = []
    for i,src in enumerate(sources):
        for j,victim in enumerate(names[len(sources):],len(sources)+1):
            coarse,fine = [-float(m[i,j]) for m in matrices]
            flags = []
            if any(set(checked).intersection(mesh['area_unresolved'] + mesh['barrel_conflicts'])
                   for mesh in meshes):
                flags.append('参考铜网面积或孔壁未在网格中独立解析')
            if any(sh.dwithin(a,b,1.5*pitch) for a,b in
                   zip(board['nets'][src],board['nets'][victim])
                   if not a.is_empty and not b.is_empty):
                flags.append('同层最小铜间距不足 1.5 个细格')
            if any(src in mesh['area_unresolved'] or victim in mesh['area_unresolved'] for mesh in meshes):
                flags.append('所选铜面面积在网格中未充分解析')
            if any(src in mesh['barrel_conflicts'] or victim in mesh['barrel_conflicts'] for mesh in meshes):
                flags.append('孔壁与异网在网格中重合')
            if min(coarse,fine)<=1e-8:
                flags.append('低于当前网格可辨识量级')
            delta = abs(coarse-fine)/max(abs(fine),1e-12)
            if delta>.35:
                flags.append('两档网格差异超过 35%')
            cells.append(dict(aggressor=src,victim=victim,cm_pF=None if flags else fine,
                              status='unresolved' if flags else 'estimated',
                              coarse_pF=coarse,fine_pF=fine,relative_change=delta,warnings=flags))
    notes = ['本次按全板静电场筛查，未激励的铜网和无名铜均钳到交流地。浮空、供电阻抗与真实回流可改变结果。',
             '零厚等位铜面保留层间介厚，孔壁离散近似。空气域外侧零通量，未计入阻焊、外壳和板外线束。',
             '两档 XY 网格差仅为敏感性指标，不代表误差上界。未解析网对不能当作零干扰。']
    if board.get('_slot_rims'):
        notes.append('金属化槽孔沿实际轮廓取一格宽的等势壁，开口内部为空气。两档网格均要求槽宽至少两格。')
    if not d.get('gaps') and nl>1:
        notes.append('未提供生产介厚，按均匀介厚试算。')
    return dict(aggressors=sources,victims=victims,reference=field_ref,references=list(references) or [ref],
                er=er,chains=chains,cells=cells,
                meshes=meshes,margin_mm=margin,method='board_electrostatic_fvm',warnings=notes)
