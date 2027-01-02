"""Independent constant-current circuits exchanging heat through one P3 board."""
import math

import numpy as np
from scipy import sparse as sp

from electrical.multinet import constant_members
from electrical.topology import Topology, require
from pcbthermal import fvm, memory, viawell
from .hybrid_fem import sampling
from .independent_feedback import number


def validate_dc(d, cfg):
    network_keys = {'name', 'ports', 'current_A', 'return_mode'}
    allowed = network_keys | {'alpha_per_K', 'rho_ohm_m', 'reference_C', 'pixel_mm',
                              'cell_mm', 'additional_networks'}
    require(isinstance(cfg, dict) and not set(cfg)-allowed and d['runMode'] in ('steady','pulse'),
            'P3 铜损仅支持恒流稳态或单脉冲，不支持恒压、时变电流或多段叠加')
    require(d.get('sources') or d.get('probes'), 'P3 铜损分析至少需要一个测点或热源')
    pitch = number(cfg.get('pixel_mm'),.005,.2,'电像素 mm')
    number(cfg.get('cell_mm',max(.2,pitch)),pitch,2,'电单元 mm')
    number(cfg.get('alpha_per_K',.00393),0,.02,'电阻温度系数')
    number(cfg.get('rho_ohm_m',1.724e-8),1.e-10,1.e-5,'电阻率')
    number(cfg.get('reference_C',20),-100,300,'电阻参考温度')
    extra = cfg.get('additional_networks', [])
    require(isinstance(extra, list) and len(extra) <= 7, 'P3 最多支持 8 路独立网络')
    names = set()
    active = False
    for i, row in enumerate([cfg, *extra]):
        require(isinstance(row, dict) and (not i or not set(row)-network_keys),
                'P3 附加网络只接受名称、恒流、端口和出口模式')
        name = row.get('name', '' if extra else '主网络')
        require(isinstance(name,str) and 0 < len(name.strip()) <= 64 and name.strip() not in names,
                'P3 网络名不能为空、重复或超过 64 字符')
        name = name.strip()
        names.add(name)
        amps = number(row.get('current_A'),-1.e6,1.e6,name+' 恒流输入 A')
        require(not amps or abs(amps)>=1.e-9, f'{name} 非零电流幅值须至少 1 nA')
        active |= amps != 0.
        try:
            _ports(row)
        except ValueError as exc:
            raise ValueError(f'{name} · {exc}') from exc
    require(active, 'P3 铜损网络至少一路电流须非零。仅计算器件功耗请取消叠加铜损')


def _ports(cfg):
    require(cfg.get('return_mode','shared') in ('shared','split'), '出口模式应为 shared 或 split')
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
    if cfg.get('return_mode') == 'split':
        require(abs(math.fsum(p['share'] for p in ports[1:])-1.)<1.e-10,'出口电流份额之和应为 1')


class DC:
    """Topology, masks and contacts are validated even for switched-off circuits."""

    def __init__(self, d, case, cfg, notes):
        import engine
        artwork = {}
        problem, _ = engine.board(d, artwork=artwork)
        topo = Topology(problem, artwork, cfg)
        circuits = constant_members(topo, dict(cfg, action='coupled', net_class='power',
                                              _sources=d['sources']), max_pixels=2000000)
        if sum(c.size for _, c in circuits) > 200000:
            raise MemoryError('P3 电热合计超过 20 万电节点')
        self.members = []
        indices = {i:j for j,i in enumerate(case.via_indices)}
        for name, c in circuits:
            require(not c.slot_walls, f'{name} · P3 尚未验证载流镀槽的热投影')
            notes.extend(c.topology_warnings)
            self.members.append(_Member(name, c, indices, problem.board))
        if any(m.c.barrels for m in self.members):
            notes.append('载流圆孔要求逐层全环接触。孔端取真实孔环平均温度，轴向均温计入焦耳热修正。')
        notes.append('P3 恒流 · ' + '，'.join(f'{m.name} {m.current:g} A' for m in self.members)
                     + '。每路以首个 OUT 为独立零电势，端口电流流入铜为正。负值反向，零电流不发热。'
                     '电像素中心投影到本层热网格。压降为入口到各出口的最大绝对差。器件功耗须排除板铜损。')

    def rims(self, traces, contacts, n):
        for member in self.members:
            try:
                member.rims(traces, contacts, n)
            except ValueError as exc:
                raise ValueError(f'{member.name} · {exc}') from exc

    def bind(self, model):
        need = sum(800*len(m.c.pixel_node)+3000*m.c.size for m in self.members) + 256*len(model.C)
        if not memory.check_desktop_growth('p3_electrical',need)[0]:
            raise MemoryError('P3 电热投影超过可用内存')
        for member in self.members:
            member.bind(model)

    def load(self, T, meta, guard):
        heat = np.zeros_like(T)
        rows = []
        for member in self.members:
            if guard:
                guard()
            try:
                q, row = member.load(T)
            except ValueError as exc:
                raise ValueError(f'{member.name} · {exc}') from exc
            heat += q
            rows.append(row)
        for key in ('joule_W','via_W','terminal_W','branch_W','power_error_W'):
            meta[key] = math.fsum(r[key] for r in rows)
        require(math.isclose(heat.sum(), meta['joule_W'], rel_tol=1.e-9, abs_tol=1.e-12),
                'P3 多网络焦耳热映射不守恒')
        meta.update(networks=rows, drop_mV=max(r['drop_mV'] for r in rows),
                    kcl_error_A=max(r['kcl_error_A'] for r in rows))
        # Legacy consumers read one pair of terminal arrays. Never concatenate
        # voltages measured against different references.
        if len(rows)==1:
            meta.update(port_A=rows[0]['port_A'], port_V=rows[0]['port_V'])
        return heat

    def close(self):
        for member in self.members:
            member.close()


class _Member:
    def __init__(self, name, circuit, indices, board):
        self.name, self.c, self.indices = name, circuit, indices
        self.current = float(circuit.cfg['current_A'])
        circuit.refactor_on_resistance_change = True
        self.ring = {}
        if circuit.barrels:
            area = np.array([v.copper_area(board.via_plating) for _,v,_ in circuit.barrels])
            self.gap = board.materials.k_copper*area[:,None]/viawell.barrel_length(board,board.gap_thicknesses())
            circuit.wall = self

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

    def load(self,T):
        c = self.c
        if not self.current:
            # Connectivity, electrode and rim checks still ran. No voltage
            # solve or numeric factor is needed for a homogeneous RHS.
            zeros = [0.]*len(c.terminals)
            return np.zeros_like(T), dict(name=self.name, current_A=0., joule_W=0., via_W=0.,
                                          terminal_W=0., branch_W=0., drop_mV=0., resistance_ohm=None,
                                          kcl_error_A=0., power_error_W=0., port_A=zeros, port_V=zeros.copy())
        temperatures = self.S@T
        sol = c.solve(self.current,temperatures)
        watts = sol['power_W']
        via = float(sol['loss'][c.first_barrel:].sum())
        heat = self.S.T@sol['heat']
        require(np.isclose(heat.sum(),watts,rtol=1.e-9,atol=1.e-12)
                and np.isclose(heat@T,sol['heat']@temperatures,rtol=1.e-9,atol=1.e-10),
                'P3 焦耳热总量或温度投影不守恒')
        # Integrated J² rho on the actual branches. Use the converged
        # resistance including the axial self-heating correction for PTHs.
        branch = float(np.square(sol['amps']) @ c._last_resistance)
        currents, volts = sol['port_i'], sol['port_v']
        terminal = float(currents @ volts)
        kcl = max(sol['kcl_error_A'], abs(float(currents.sum())), abs(float(currents[0])-self.current))
        if c.cfg.get('return_mode') == 'split':
            targets = np.array([p['share'] for p in c.cfg['ports'][1:]])*(-self.current)
            kcl = max(kcl, float(np.max(abs(currents[1:]-targets))))
        require(kcl <= max(1.e-12,abs(self.current)*1.e-7), 'P3 端口电流不守恒')
        error = max(abs(terminal-watts),abs(branch-watts))
        require(error <= max(1.e-12, watts*1.e-7) and watts>0.,
                'P3 端口功率与支路积分不一致或端口短路')
        row = dict(name=self.name, current_A=self.current, joule_W=watts, via_W=via,
                   terminal_W=terminal, branch_W=branch, drop_mV=c.drop_mv(self.current),
                   resistance_ohm=watts/self.current**2,
                   kcl_error_A=kcl, power_error_W=error,
                   port_A=currents.tolist(), port_V=volts.tolist())
        return heat, row

    def close(self):
        self.c.wall = None
        fvm._close_factor(self.c._factor)
        self.c._factor = None
