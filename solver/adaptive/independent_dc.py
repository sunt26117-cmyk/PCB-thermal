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
    network_keys = {'name', 'ports', 'current_A', 'return_mode', 'waveform'}
    allowed = network_keys | {'alpha_per_K', 'rho_ohm_m', 'reference_C', 'pixel_mm',
                              'cell_mm', 'additional_networks'}
    require(isinstance(cfg, dict) and not set(cfg)-allowed and d['runMode'] in ('steady','pulse','multistage'),
            'P3 铜损仅支持指定电流与已验证的热工况')
    require(d.get('sources') or d.get('probes'), 'P3 铜损分析至少需要一个测点或热源')
    pitch = number(cfg.get('pixel_mm'),.005,.2,'电像素 mm')
    number(cfg.get('cell_mm',max(.2,pitch)),pitch,2,'电单元 mm')
    number(cfg.get('alpha_per_K',.00393),0,.02,'电阻温度系数')
    number(cfg.get('rho_ohm_m',1.724e-8),1.e-10,1.e-5,'电阻率')
    number(cfg.get('reference_C',20),-100,300,'电阻参考温度')
    extra = cfg.get('additional_networks', [])
    require(isinstance(extra, list) and len(extra) <= 7, 'P3 最多支持 8 路独立网络')
    names = set()
    active = timed = False
    for i, row in enumerate([cfg, *extra]):
        require(isinstance(row, dict) and (not i or not set(row)-network_keys),
                'P3 附加网络只接受名称、恒流、端口和出口模式')
        name = row.get('name', '' if extra else '主网络')
        require(isinstance(name,str) and 0 < len(name.strip()) <= 64 and name.strip() not in names,
                'P3 网络名不能为空、重复或超过 64 字符')
        name = name.strip()
        names.add(name)
        try:
            _ports(row)
            if 'waveform' in row:
                from .independent_current import validate
                require('current_A' not in row and d['runMode'] in ('pulse','multistage'),
                        'I(t) 仅用于瞬态且须替代该路恒流')
                validate(row)
                timed = True
            else:
                amps = number(row.get('current_A'),-1.e6,1.e6,'恒流输入 A')
                require(not amps or abs(amps)>=1.e-9, '非零电流幅值须至少 1 nA')
                active |= amps != 0.
        except ValueError as exc:
            raise ValueError(f'{name} · {exc}') from exc
    require(timed or d['runMode']!='multistage','P3 多段功率与铜损同时使用需明确导入 I(t)')
    require(active or timed, 'P3 铜损网络至少一路电流须非零。仅计算器件功耗请取消叠加铜损')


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
        # The nominal current is not used in a prescribed waveform solve.
        rows = [cfg, *cfg.get('additional_networks',())]
        drives = [{**{k:v for k,v in row.items() if k != 'waveform'},
                   'current_A':row.get('current_A',0.)} for row in rows]
        cfg = dict(drives[0], additional_networks=drives[1:])
        topo = Topology(problem, artwork, cfg)
        circuits = constant_members(topo, dict(cfg, action='coupled', net_class='power',
                                              _sources=d['sources']), max_pixels=2000000)
        if sum(c.size for _, c in circuits) > 200000:
            raise MemoryError('P3 电热合计超过 20 万电节点')
        self.members = []
        indices = {i:j for j,i in enumerate(case.via_indices)}
        for (name,c), row in zip(circuits,rows,strict=True):
            require(not c.slot_walls, f'{name} · P3 尚未验证载流镀槽的热投影')
            notes.extend(c.topology_warnings)
            self.members.append(_Member(name, c, indices, problem.board, row.get('waveform')))
        if any(m.c.barrels for m in self.members):
            notes.append('载流圆孔要求逐层全环接触。孔端取真实孔环平均温度，轴向均温计入焦耳热修正。')
        notes.append('P3 电流 · ' + '，'.join(f'{m.name} I(t)' if m.wave else f'{m.name} {m.current:g} A'
                                       for m in self.members)
                     + '。每路以首个 OUT 为独立零电势，端口电流流入铜为正。全端口电流均为零时无铜损，入口均值为零仍可能发热。'
                     '电像素中心投影到本层热网格。压降为入口到各出口的最大绝对差。器件功耗须排除板铜损。')

    def rims(self, traces, contacts, n):
        for member in self.members:
            try:
                member.rims(traces, contacts, n)
            except ValueError as exc:
                raise ValueError(f'{member.name} · {exc}') from exc

    def bind(self, model):
        need = sum(800*len(m.c.pixel_node)+3000*m.c.size for m in self.members) + 256*len(model.C)
        need += max((128*len(m.c.u) for m in self.members if m.wave and m.wave['mode']=='ports'), default=0)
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
                if member.moment is None:
                    q, row = member.load(T)
                else:
                    q, row = member.timed_load(T,guard)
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
    def __init__(self, name, circuit, indices, board, wave):
        self.wave = wave
        self.moment = None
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

    def timed_load(self,T,guard):
        from .independent_current import port_solve
        c, m = self.c, self.moment
        rms = np.linalg.norm(m.modes,axis=0)
        if self.wave['mode']=='total':
            # All drives are collinear. One RMS solve gives the exact mean
            # loss at the present temperature, even when mean current is zero.
            heat,row = self.load(T,float(rms[0]))
            scale = float(rms[0]) or 1.
            unit = np.asarray(row['port_A'])/scale
            volts = np.asarray(row['port_V'])*(m.modes[0,0]/scale)
            currents = unit*m.modes[0,0]
            row.update(port_rms_A=np.abs(row['port_A']).tolist())
            if m.start is not None:
                row.update(port_start_A=(unit*m.start[0]).tolist(),port_end_A=(unit*m.end[0]).tolist())
        else:
            temperatures = self.S@T
            sol = port_solve(c,temperatures,m,getattr(self,'gap',None),guard)
            heat = self._project(T,temperatures,sol)
            currents,volts = sol['port_i'],sol['port_v']
            row = dict(name=self.name,joule_W=sol['power_W'],via_W=float(sol['loss'][c.first_barrel:].sum()),
                       kcl_error_A=sol['kcl_error_A'],power_error_W=sol['power_error_W'],
                       terminal_W=sol['terminal_W'],branch_W=sol['branch_W'],resistance_ohm=None,
                       port_rms_A=rms.tolist())
            if m.start is not None:
                row.update(port_start_A=m.start.tolist(),port_end_A=m.end.tolist())
        row.update(waveform=True, mode=self.wave['mode'],interpolation=self.wave['interpolation'],
                   current_A=float(m.modes[0,0]),rms_A=float(rms[0]),
                   port_A=currents.tolist(),port_V=volts.tolist(),
                   drop_mV=float(np.max(abs(volts[0]-volts[1:]))*1000))
        return heat,row

    def _project(self,T,temperatures,sol):
        heat = self.S.T@sol['heat']
        require(np.isclose(heat.sum(),sol['power_W'],rtol=1.e-9,atol=1.e-12)
                and np.isclose(heat@T,sol['heat']@temperatures,rtol=1.e-9,atol=1.e-10),
                'P3 焦耳热总量或温度投影不守恒')
        return heat

    def load(self,T,current=None):
        c = self.c
        if current is None:
            current = self.current
        if not current:
            # Connectivity, electrode and rim checks still ran. No voltage
            # solve or numeric factor is needed for a homogeneous RHS.
            zeros = [0.]*len(c.terminals)
            return np.zeros_like(T), dict(name=self.name, current_A=0., joule_W=0., via_W=0.,
                                          terminal_W=0., branch_W=0., drop_mV=0., resistance_ohm=None,
                                          kcl_error_A=0., power_error_W=0., port_A=zeros, port_V=zeros.copy())
        temperatures = self.S@T
        sol = c.solve(current,temperatures)
        watts = sol['power_W']
        via = float(sol['loss'][c.first_barrel:].sum())
        heat = self._project(T,temperatures,sol)
        # Integrated J² rho on the actual branches. Use the converged
        # resistance including the axial self-heating correction for PTHs.
        branch = float(np.square(sol['amps']) @ c._last_resistance)
        currents, volts = sol['port_i'], sol['port_v']
        terminal = float(currents @ volts)
        kcl = max(sol['kcl_error_A'], abs(float(currents.sum())), abs(float(currents[0])-current))
        if c.cfg.get('return_mode') == 'split':
            targets = np.array([p['share'] for p in c.cfg['ports'][1:]])*(-current)
            kcl = max(kcl, float(np.max(abs(currents[1:]-targets))))
        require(kcl <= max(1.e-12,abs(current)*1.e-7), 'P3 端口电流不守恒')
        error = max(abs(terminal-watts),abs(branch-watts))
        require(error <= max(1.e-12, watts*1.e-7) and watts>0.,
                'P3 端口功率与支路积分不一致或端口短路')
        row = dict(name=self.name, current_A=current, joule_W=watts, via_W=via,
                   terminal_W=terminal, branch_W=branch, drop_mV=c.drop_mv(current),
                   resistance_ohm=watts/current**2,
                   kcl_error_A=kcl, power_error_W=error,
                   port_A=currents.tolist(), port_V=volts.tolist())
        return heat, row

    def close(self):
        self.c.wall = None
        fvm._close_factor(self.c._factor)
        self.c._factor = None
