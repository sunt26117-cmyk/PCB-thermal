"""Local lossless displacement currents on the pinned PEEC grid.

Physical neighbours only. Do not stamp the transient Cm or attach unselected
metal to a reference. All geometry in mm, all circuit quantities in SI.
"""
import math

import numpy as np
import scipy.sparse as sp
import shapely as s

from .ground import _check, _number
from .loop_inductance import _budget


EPS0 = 8.8541878128e-12


def validate(cfg, settings, opts):
    pair = opts['mode'] == 'pair'
    if pair:
        _check(opts['distributed'] is True, '双回路分布电容需明确启用')
        hz = opts['pair']['hz']
    else:
        _check(opts.get('confirmed') is True, '请确认闭合路径、介质与分布电容预览边界')
        hz = opts.get('hz')
    _check(isinstance(hz, list) and 1 <= len(hz) <= 8 and
           all(type(f) in (float, int) and (f == 0 or 1e3 <= f <= 5.e8) for f in hz)
           and hz[-1] > 0 and all(a < b for a,b in zip(hz, hz[1:])),
           '分布电容需 1 至 8 个递增频点，直流或 1 kHz 至 500 MHz，至少一个交流点')
    rows = settings['sources'] + settings['receivers']
    _check(len(settings['sources']) == len(settings['receivers']) == 1
           and len(settings['references']) == 1 and not settings['reference_link']
           and opts.get('branches', []) == [] and len({r['net'] for r in rows}) == 2,
           '分布电容仅支持单一施扰与受扰铜网、同一参考网，不支持外加跨接')
    _check(not any(r['loop'].get('harness') or r['loop'].get('bridge') for r in rows)
           and not any(cfg['receivers'][0].get(k) for k in ('ladder', 'series', 'component', 'extra_component')),
           '分布电容预览需直接闭合路径，请移除线束、串联件、附加元件与滤波器')
    _number(settings.get('er'), 1., 15., '相对介电常数 Dk')
    return hz


def _cells(grid, geom, i, j):
    """Clip copper in its own node-centred cells, in bounded spatial tiles.

    A node labels just one piece. If several disjoint same-net pieces occupy
    a cell we cannot tell which one was retained, so omit that ambiguous area.
    """
    result = np.empty(len(i), dtype=object)
    tile = (i//16)*(grid.ny//16+1)+j//16
    order = np.argsort(tile)
    for indices in np.split(order, np.flatnonzero(np.diff(tile[order]))+1):
        x,y = grid.xy(i[indices], j[indices])
        r = .5*grid.d
        bound = s.box(x.min()-r, y.min()-r, x.max()+r, y.max()+r)
        clipped = geom.intersection(bound)
        if clipped.is_empty:
            continue
        pieces = s.intersection(s.box(x-r,y-r,x+r,y+r), clipped)
        good = (s.get_type_id(pieces)==3) & (s.area(pieces)>0)
        result[indices[good]] = pieces[good]
    return result


def _interface(board, top, bottom, k, gap, er):
    share = top.node & bottom.node
    pairs, cells = [], []
    for a,name in enumerate(top.nets):
        g = board['nets'][name][k]
        if g is None or g.is_empty:
            continue
        for b,other in enumerate(bottom.nets):
            h = board['nets'][other][k+1]
            if h is None or h.is_empty:
                continue
            total = float(g.intersection(h).area)
            if not total:
                continue
            i,j = np.nonzero(share & (top.label==a) & (bottom.label==b))
            if len(i):
                first, second = _cells(top,g,i,j), _cells(bottom,h,i,j)
                area = s.area(s.intersection(first,second))
                valid = np.isfinite(area) & (area > 1.e-12)
                i,j,area = i[valid],j[valid],area[valid]
            else:
                area = np.empty(0)
            mapped = float(area.sum())
            _check(mapped <= total + max(1.e-9,1.e-8*total), '分布电容重复覆盖了铜面')
            cap = (EPS0*er*.001/gap)*area
            if len(i):
                cells.append(np.column_stack((np.full(len(i),k), np.full(len(i),k+1),
                                              i, j, cap, np.zeros(len(i)))))
            pairs.append(dict(top_net=name,bottom_net=other,count=len(i),overlap_mm2=total,
                              mapped_mm2=mapped,total_pF=float(cap.sum()*1e12)))
    return cells,dict(upper=k+1,lower=k+2,gap_mm=gap,pairs=pairs,**_summary(pairs))


def _summary(rows):
    return {key:sum(r[key] for r in rows) for key in ('count','overlap_mm2','mapped_mm2','total_pF')}


def _stack(p, dc, table):
    # Pinned fb4bde8 calls _components after indexing strips and branches,
    # before gauges, inductance kernels or factorisations. Insert exact local
    # capacitances at its native [strips | C | branches] boundary. This avoids
    # min(fill1,fill2), a fictitious path for laterally disjoint copper, and
    # keeps conductive connectivity independent of capacitive connectivity.
    class ProjectedStack(p.PlaneStack):
        def _components(self):
            _check(not self.ncap and not self.pairs and self.ns==dc.ns
                   and np.array_equal(self.nid,dc.nid), '分布电容拓扑与原导体不一致')
            self.cap = table
            self.ncap = len(table)
            k,l,i,j = table[:,:4].astype(int).T
            a,b = self.nid[k,i,j], self.nid[l,i,j]
            _check((a>=0).all() and (b>=0).all(), '分布电容端点缺少铜节点')
            self.a_nodes = np.r_[self.a_nodes[:self.ns],a,self.a_nodes[self.ns:]]
            self.b_nodes = np.r_[self.b_nodes[:self.ns],b,self.b_nodes[self.ns:]]
            self.nb += self.ncap
            idx = np.arange(self.ncap)
            B = sp.csr_matrix((np.r_[np.ones(self.ncap),-np.ones(self.ncap)],
                               (np.r_[idx,idx],np.r_[a,b])),shape=(self.ncap,self.n_nodes))
            self.A = sp.vstack((self.A[:self.ns],B,self.A[self.ns:]),format='csr')
            super()._components()

        def solve(self, f, *args, **kw):
            _check(f > 0, '直流须使用独立无电容拓扑')
            if len(args)<3:
                kw.setdefault('tol',1.e-8)
            return super().solve(f,*args,**kw)

        def with_branches(self, extra):
            _check(not extra, '分布电容不可再追加集中支路')
            return self

    ac = ProjectedStack(dc.layers,dc.branches,sigma=dc.sigma,
                        precond=dc.precond_mode,screen=dc.screen)
    _check(ac.nbr==dc.nbr and np.array_equal(ac.cond_label,dc.cond_label),
           '加入位移电流改变了导电拓扑')
    return ac


def assemble(p, dc, board, gaps_mm, er):
    er = _number(er,1.,15.,'相对介电常数 Dk')
    _check(not dc.ncap and dc.N >= 2 and isinstance(gaps_mm,(tuple,list))
           and len(gaps_mm)==dc.N-1, '分布电容需要至少两层铜及明确的相邻层介质厚度')
    _budget(64*1024**2+dc.n_nodes*6000)
    cells, interfaces = [], []
    for k,gap in enumerate(gaps_mm):
        _number(gap,.001,10.,'介质厚度 mm')
        a,b = dc.layers[k].grid,dc.layers[k+1].grid
        _check((a.x0,a.y0)==(b.x0,b.y0) and a.label is not None and b.label is not None,
               '分布电容需要同原点网格与实际铜网标签')
        chunks,meta = _interface(board,a,b,k,gap,er)
        cells.extend(chunks)
        interfaces.append(meta)
    info = dict(er=er,interfaces=interfaces,**_summary(interfaces))
    _check(info['overlap_mm2']>0, '相邻铜层无正投影交叠，边缘场不在此模型范围')
    _check(cells, '无可映射的相邻层交叠，请细化网格')
    table = np.concatenate(cells)
    _check(len(table)<=85000 and np.isfinite(table).all() and np.min(table[:,4])>0,
           '局部电容数值或数量超限')
    return _stack(p,dc,table),info


def extend(p, d, dc, board, settings, info):
    ac, meta = assemble(p,dc,board,d.get('gaps'),settings['er'])
    info['distributed'] = meta
    return ac


def checks(p, drive, f, currents, potentials, z):
    """1 A peak passive drop. Audit the ungrounded KCL and true dissipative terms."""
    st = drive.stack
    ns = st.ns
    _,z_strip,z_tail = st._impedances(f)
    loss = float(np.dot(z_strip.real,abs(currents[:ns])**2)
                 + np.dot(z_tail.real,abs(currents[ns:])**2))
    if len(st.tw_b):
        loss += 2*float(st._twin_z(f).real @ (currents[st.tw_a].conj()*currents[st.tw_b]).real)
    loss += p._trace_resistance(drive.trace,f,st.sigma,drive.trace_t)
    weight = .5 if f else 1.  # 1 A peak phasor or 1 A DC
    err = abs(loss-z.real)*weight
    _check(z.real>=0 and loss>=0 and err<1.e-8+1.e-5*loss, '分布电容回路有功损耗不闭合')
    cap = currents[ns:ns+st.ncap]
    island = law = 0.
    if st.ncap:
        B = st.A[ns:ns+st.ncap]
        expected = 2j*math.pi*f*st.cap[:,4]*(B@potentials)
        law = float(np.max(abs(cap-expected)))
        # Every connected conductor has zero net excitation, including
        # floating fragments. Do not suppress the dropped gauge equations.
        flow = B.T@cap
        net = np.bincount(st.cond_label,flow.real)+1j*np.bincount(st.cond_label,flow.imag)
        island = float(np.max(abs(net)))
        _check(law<1.e-7 and island<1.e-6, '位移电流或浮铜电荷守恒残差超限')
    # Each voltage difference stays within one galvanically closed path,
    # independent of the arbitrary potential constant of each component.
    def drop(offset):
        a,b = [item[0] for item in drive.injections[offset:offset+2]]
        dv = (potentials[a]-potentials[b])*1.e3
        return dict(real=float(dv.real),imag=float(dv.imag))
    return dict(return_drop_mV=drop(0), signal_drop_mV=drop(2),
                cap_abs_A=float(abs(cap).sum()),cap_law_error_A=law,
                conductor_balance_A=island,loss_W=float(weight*loss),power_error_W=float(err),
                z_loop_mOhm=dict(real=float(z.real*1e3),imag=float(z.imag*1e3)))
