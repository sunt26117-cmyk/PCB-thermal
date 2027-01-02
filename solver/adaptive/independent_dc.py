"""Single current-driven production raster network on independent P3 control volumes."""
import numpy as np
from scipy import sparse as sp

from electrical.multinet import build_circuit
from electrical.topology import Topology, require
from pcbthermal import fvm, memory, viawell
from .hybrid_fem import sampling
from .independent_feedback import number


def validate_dc(d, cfg):
    allowed = {'ports','current_A','alpha_per_K','rho_ohm_m','reference_C','pixel_mm',
               'cell_mm','return_mode','name'}
    require(isinstance(cfg, dict) and not set(cfg)-allowed and d['runMode'] in ('steady','pulse'),
            'P3 仅支持一个恒流铜损网络和稳态或单脉冲，不支持恒压、时变电流或多段叠加')
    require(d.get('sources') or d.get('probes'), 'P3 铜损分析至少需要一个测点或热源')
    number(cfg.get('current_A'),1.e-9,1.e6,'恒流输入 A')
    pitch = number(cfg.get('pixel_mm'),.005,.2,'电像素 mm')
    number(cfg.get('cell_mm',max(.2,pitch)),pitch,2,'电单元 mm')
    number(cfg.get('alpha_per_K',.00393),0,.02,'电阻温度系数')
    number(cfg.get('rho_ohm_m',1.724e-8),1.e-10,1.e-5,'电阻率')
    number(cfg.get('reference_C',20),-100,300,'电阻参考温度')
    ports = cfg.get('ports')
    require(isinstance(ports,list) and 2 <= len(ports) <= 64, 'P3 需要一个入口及至少一个出口')
    for i,p in enumerate(ports):
        require(isinstance(p,dict) and 'layer' in p and
                (('via_index' in p) != ({'x_mm','y_mm','w_mm','h_mm'} <= set(p))),
                'P3 电端口需要完整矩形或过孔层号')
        keys = {'via_index'} if 'via_index' in p else {'x_mm','y_mm','w_mm','h_mm'}
        require(not set(p)-keys-{'layer','name','role','share'} and
                all(type(p[k]) in (int,float) and np.isfinite(p[k]) for k in keys|{'layer'}),
                'P3 电端口含不支持的参数或非有限坐标')
        if 'share' in p:
            require(i>0 and cfg.get('return_mode')=='split','P3 仅分流出口允许指定电流份额')
        require(p.get('role', 'out' if i else 'in') == ('out' if i else 'in'), 'P3 电端口顺序错误')
        if i and cfg.get('return_mode') == 'split':
            number(p.get('share'),1.e-12,1.,'出口电流份额')


class DC:
    def __init__(self, d, case, cfg, notes):
        import engine
        artwork = {}
        problem,_ = engine.board(d, artwork=artwork)
        self.indices = {i:j for j,i in enumerate(case.via_indices)}
        self.current = cfg['current_A']
        top = Topology(problem,artwork,cfg)
        self.c = c = build_circuit(top,dict(cfg,action='coupled',_sources=d['sources']))
        c.refactor_on_resistance_change = True
        require(not c.slot_walls,'P3 尚未验证载流镀槽的热投影')
        if c.size > 200000 or len(c.pixel_node)>2000000:
            raise MemoryError('P3 电热超过 20 万电节点或 200 万活跃像素')
        notes.extend(c.topology_warnings)
        notes.append(f'P3 恒流 {self.current:g} A，电阻随铜温更新。电像素中心投影到本层热网格，'
                     '端口等电位，压降取最大端口差。器件手填功耗须排除已计入的铜损。')
        self.ring = {}
        if c.barrels:
            b = problem.board
            area = np.array([v.copper_area(b.via_plating) for _,v,_ in c.barrels])
            self.gap = b.materials.k_copper*area[:,None]/viawell.barrel_length(b,b.gap_thicknesses())
            c.wall = self
            notes.append('载流圆孔要求逐层全环接触。孔端取真实孔环平均温度，轴向均温计入焦耳热修正。')

    def feedback(self, circuit, sol):
        # End temperatures already come from P3 rims. Only the unresolved
        # axial parabolic mean is added to the resistance calculation.
        seg = sol['loss'][circuit.first_barrel:].reshape(self.gap.shape)
        return np.zeros((len(seg),self.gap.shape[1]+1)), seg/(12.*self.gap)

    def rims(self,traces,contacts,n):
        for i,via,ids in self.c.barrels:
            require(i in self.indices,'P3 电过孔未匹配实际导热孔')
            j = self.indices[i]
            section = slice(j*n,(j+1)*n)
            hit = self.c.topology.via_contacts[i][0]
            for k,node in enumerate(ids):
                require(k in hit and np.all(contacts[k][section]),
                        'P3 载流孔需每层完整铜环，暂不支持半环或避空')
                self.ring[node] = k, sp.csr_matrix(traces[k][section].mean(axis=0))

    def bind(self, model):
        c,t = self.c,self.c.topology
        need = 800*len(c.pixel_node)+3000*c.size+256*len(model.C)
        if not memory.check_desktop_growth('p3_electrical',need)[0]:
            raise MemoryError('P3 电热投影超过可用内存')
        layers,y,x = np.nonzero(c.mask)
        counts = np.bincount(c.pixel_node)
        parts = []
        for k,mesh in enumerate(model.meshes):
            keep = layers==k
            ids = c.pixel_node[keep]
            xy = np.column_stack((t.x[x[keep]],t.y[y[keep]]))
            M = sp.csr_matrix((1./counts[ids],(ids,np.arange(len(ids)))),shape=(c.size,len(ids)))
            try:
                part = M @ sampling(mesh,xy) if len(ids) else sp.csr_matrix((c.size,len(mesh.xy)))
            except ValueError as exc:
                raise ValueError('P3 电像素落在板外或孔内，请细化电像素并检查钻孔') from exc
            nodes = [idx for idx,(layer,_) in self.ring.items() if layer==k]
            if nodes:
                rows = sp.vstack([self.ring[idx][1] for idx in nodes],format='coo')
                part += sp.csr_matrix((rows.data,(np.asarray(nodes)[rows.row],rows.col)),shape=part.shape)
            parts.append(part@model.maps[k])
        parts.append(sp.csr_matrix((c.size,len(model.C)-model.offsets[len(model.meshes)])))
        self.S = sp.hstack(parts, format='csr')
        require(self.S.data.min(initial=0.)>=-1.e-10 and
                np.allclose(self.S.sum(axis=1),1.,rtol=0.,atol=1.e-10), 'P3 电热映射权重无效')
        self.ring.clear()

    def load(self,T,meta):
        c = self.c
        temperatures = self.S@T
        sol = c.solve(self.current,temperatures)
        watts = sol['power_W']
        via = float(sol['loss'][c.first_barrel:].sum())
        heat = self.S.T@sol['heat']
        require(np.isclose(heat.sum(),watts,rtol=1.e-9,atol=1.e-12)
                and np.isclose(heat@T,sol['heat']@temperatures,rtol=1.e-9,atol=1.e-10),
                'P3 焦耳热总量或温度投影不守恒')
        meta.update(joule_W=watts,via_W=via,drop_mV=c.drop_mv(self.current),
                    kcl_error_A=sol['kcl_error_A'],power_error_W=sol['power_error_W'],
                    port_A=sol['port_i'].tolist(),port_V=sol['port_v'].tolist())
        return heat

    def close(self):
        self.c.wall = None
        fvm._close_factor(self.c._factor)
        self.c._factor = None
