"""Implicit, fixed-mesh P3 coupling. Each accepted state closes the full balances."""
import math
from time import perf_counter

import numpy as np
from scipy import sparse as sp
from scipy.linalg import lstsq

from pcbthermal import memory
from physics_nonlinear import (copper_k_at_temp, eval_component_powers, eval_piecewise_kr,
                               local_radiation_h, lookup_power, validate_power_table)


class TemperatureRange(ValueError):
    pass


def iterate(C, previous, dt, evaluate, linear, *, ambient, limit, tol_t, tol_p, relax, max_iter, guard=None, accelerate=False, set_ground=None):
    """Damped Picard. Only the last fully re-evaluated, undamped solution is eligible."""
    old = np.zeros_like(C, dtype=float) if previous is None else np.asarray(previous, float)
    if not (0 < relax <= 1 and 0 < tol_t and 0 < tol_p and
            (dt is None or math.isfinite(dt) and dt > 0) and np.all(C > 0)):
        raise ValueError('P3 非线性步长、热容或收敛条件无效')

    def checked(x):
        if guard:
            guard()
        if not np.isfinite(x).all() or x.min()+ambient <= -273.15 or x.max()+ambient >= limit:
            raise TemperatureRange('P3 可能热失控或温度超出求解范围，停止迭代')
        K, g, q, meta = evaluate(x)
        if not (np.isfinite(q).all() and np.isfinite(g).all() and np.isfinite(K.data).all()):
            raise ValueError('P3 非线性热路出现非有限值')
        return K, g, q, meta

    guess = old
    K, ground, q, at_guess = checked(guess)
    accepted = attempts = 0
    history = []
    accelerate = accelerate and memory.check_desktop_growth('p3_anderson', 256*len(C))[0]

    def norm(x, state):
        op, g, power, _ = state
        storage = 0. if dt is None else C*((x-old)/dt)
        return max(float(np.linalg.norm(op@x+storage-power, np.inf)),
                   abs(float(g@x+np.sum(storage)-power.sum())))

    for i in range(1, max_iter+1):
        if set_ground is not None:
            set_ground(ground)
        candidate = linear(K, q)
        new_K, g, new_q, meta = checked(candidate)
        change = float(np.max(abs(candidate-guess)))
        scale = max(float(np.linalg.norm(new_q, 1)), float(np.linalg.norm(q, 1)), 1.e-12)
        # A dominant rail or opposing changes at one thermal control must
        # not conceal an unconverged weak network.
        rail_change = 0.
        if 'networks' in meta:
            power_change = 0.
            for a,b in zip(meta['networks'], at_guess['networks'], strict=True):
                delta = abs(a['joule_W']-b['joule_W'])
                power_change += delta
                rail_change = max(rail_change,delta/max(a['joule_W'],b['joule_W'],1.e-12))
        else:
            power_change = abs(meta.get('joule_W',0.)-at_guess.get('joule_W',0.))
        power_change += sum(abs(a-b) for a,b in zip(meta.get('source_W',()),at_guess.get('source_W',())))
        dp = float(max(rail_change, max(power_change,np.linalg.norm(new_q-q, 1))/scale))
        storage = 0. if dt is None else C*((candidate-old)/dt)
        residual = float(np.linalg.norm(new_K@candidate+storage-new_q, np.inf))
        balance = abs(float(g@candidate+np.sum(storage)-new_q.sum()))
        # A small relaxed update alone is insufficient. Use raw corrections,
        # true power at the proposed state and the implicit heat equation.
        if (change <= tol_t and dp <= min(tol_p, 1.e-8)
                and residual <= min(1.e-7, 1.e-8*max(1.,scale))
                and balance <= min(1.e-7, 1.e-8*max(1.,scale))):
            return candidate, meta, dict(accepted_accelerations=accepted, acceleration_trials=attempts,
                                         iterations=i, max_dT_K=change, rel_dP_pct=100.*dp,
                                         residual_W=residual, balance_W=balance)
        if i == max_iter:
            break
        raw = candidate-guess
        step = guess+relax*raw
        state = (new_K,g,new_q,meta) if relax==1. else checked(step)
        if accelerate and history and change>1.e-12:
            # Type-II Anderson with at most two columns. Never accept an
            # extrapolated state by a predicted residual or small step alone.
            delta = np.column_stack([r-raw for _,r in history])
            coeff = lstsq(delta,raw,cond=1.e-8,lapack_driver='gelsy')[0]
            diff = np.column_stack([x-guess for x,_ in history])
            jump = relax*raw - (diff+relax*delta)@coeff
            if (np.max(abs(jump)) <= 2.*change and jump@raw>0.
                    and np.max(abs(coeff))<=10.):
                trial = guess+jump
                attempts += 1
                try:
                    trial_state = checked(trial)
                except TemperatureRange:
                    trial_state = None
                if trial_state is not None and norm(trial,trial_state)<norm(step,state):
                    step, state = trial, trial_state
                    accepted += 1
        if accelerate:
            history = [*history[-1:],(guess,raw)]
        guess = step
        K,ground,q,at_guess = state
    raise ValueError(f'P3 非线性未收敛，可能热失控或振荡，{max_iter} 次迭代后 '
                     f'ΔT={change:.4g} K，ΔP={dp:.3g}，残差={residual:.3g} W')


def number(v, low, high, label):
    if type(v) not in (int,float) or not math.isfinite(v) or not low <= v <= high:
        raise ValueError(f'P3 {label}须为 {low} 至 {high} 的有限数值')
    return float(v)


def validate(d):
    nl = d.get('nonlinear') or {}
    if not isinstance(nl,dict):
        raise ValueError('P3 非线性配置无效')
    rad, cu = nl.get('radiation') or {}, nl.get('copperK') or {}
    models = nl.get('powerModels') or {}
    dc = d['independent_thermal'].get('dc')
    if nl.get('autoNaturalConv'):
        raise ValueError('P3 暂不支持自动自然对流，请明确给出换热系数')
    if not isinstance(models, dict) or not isinstance(cu,dict) or not isinstance(rad,dict):
        raise ValueError('P3 非线性模型格式无效')
    if any(type(row.get('enabled',False)) is not bool for row in (cu,rad,nl)):
        raise ValueError('P3 非线性选项需明确开启或关闭')
    if not nl.get('enabled'):
        if models or cu.get('enabled') or rad.get('enabled') or dc is not None:
            raise ValueError('P3 需明确开启非线性求解后才能使用温变模型或铜损')
        return
    known = {'enabled','powerModels','orientation','autoNaturalConv','autoRadiation',
             'convectionInputMode','radiation','copperK','deductTimOcclusion',
             'maxIter','tolT','tolP','relax','tLimitC','runawayTempC'}
    if (set(nl)-known or set(cu)-{'enabled','kRef','aK','tRef','level'}
            or set(rad)-{'enabled','emissivity'}):
        raise ValueError('P3 非线性求解含未支持的材料、热边界或控制选项')
    if nl['enabled'] is not True or not (rad.get('enabled') or cu.get('enabled') or
            dc is not None or any(isinstance(m,dict) and m.get('enabled',True) for m in models.values())):
        raise ValueError('P3 请至少选择一个有效温变模型、辐射或恒流铜损')
    if rad.get('enabled'):
        if nl.get('convectionInputMode') != 'conv_only':
            raise ValueError('P3 辐射要求表面系数只计对流，避免重复计入')
        number(rad.get('emissivity',.9),0.,1.,'发射率')
    if cu.get('enabled'):
        number(cu.get('kRef',398.),200,450,'参考铜热导率')
        number(cu.get('aK',-.13),-5,5,'热导率温度系数')
        number(cu.get('tRef',25.),-100,300,'铜热导参考温度')
        if cu.get('level',1) not in (1,2):
            raise ValueError('P3 铜箔温变需按层或按单元')
    if type(nl.get('maxIter',50)) is not int or not 1 <= nl.get('maxIter',50) <= 1000:
        raise ValueError('P3 最大迭代次数须为 1 至 1000 的整数')
    number(nl.get('tolT',.02),1.e-14,100,'温度容差')
    number(nl.get('tolP',.001),1.e-14,100,'功率容差')
    number(nl.get('relax',.5),1.e-6,1,'松弛系数')
    if nl.get('runawayTempC') is not None:
        number(nl['runawayTempC'],-100,2000,'热失控温度')
    if dc is not None:
        from .independent_dc import validate_dc
        validate_dc(d,dc)
    for name,m in models.items():
        if not isinstance(m,dict) or type(m.get('enabled',True)) is not bool:
            raise ValueError('P3 功耗模型开关无效')
        if not m.get('enabled',True):
            continue
        if name not in {r[0] for r in d['sources']} or m.get('tempNode','Junction') not in ('Pad','Junction'):
            raise ValueError('P3 温变模型需匹配真实热源和反馈节点')
        kind = m.get('kind','alpha')
        if kind not in ('mos_split','alpha','beta','power_table'):
            raise ValueError(f'P3 不支持 {name} 的功耗模型')
        supported = {'kind','enabled','tempNode','tRef','validMinC','validMaxC',
                     'r2','maxResidual','pointsCount'}
        supported.update({'alpha': {'alpha','beta','p0'}, 'beta': {'alpha','beta','p0'},
                          'power_table': {'powerTable'},
                          'mos_split': {'pCond','pSw','pOther','alpha','krTable'}}[kind])
        if set(m)-supported:
            raise ValueError(f'P3 {name} 含未支持的功率模型参数')
        if kind=='alpha' and 'beta' in m:
            number(m['beta'],-5000,5000,'beta')
            if not math.isclose(m['beta'],m.get('p0',0.)*m.get('alpha',0.),abs_tol=1.e-10):
                raise ValueError(f'P3 {name} 的 α 与附带的 β 不一致')
        if kind=='mos_split' and d['runMode']=='multistage' and 'pCond' not in m:
            raise ValueError(f'P3 {name} 多段 MOS 需要明确的参考导通损耗')
        if kind=='mos_split' and 'alpha' in m:
            number(m['alpha'],-1,1,'MOS alpha')
        ref = number(m.get('tRef',25.),-100,300,'器件参考温度')
        for key in ('pCond','pSw','pOther') if kind=='mos_split' else ('p0',):
            if key in m:
                number(m[key],0,5000,key)
        lo = number(m.get('validMinC',-273.14),-273.14,2000,'适用温度下限')
        hi = number(m.get('validMaxC',2000),-273.14,2000,'适用温度上限')
        if lo >= hi:
            raise ValueError('P3 功耗模型温区为空')
        if kind == 'power_table':
            validate_power_table(name,m)
        elif kind=='mos_split' and m.get('krTable'):
            pts = m['krTable']
            validate_power_table(name, dict(powerTable=pts))
            if (min(r[1] for r in pts)<.05 or not pts[0][0]<=ref<=pts[-1][0]
                    or abs(eval_piecewise_kr(ref,pts)-1.)>.01):
                raise ValueError('P3 MOS 倍率须为正且参考温度处归一到 1')
        elif kind == 'beta':
            number(m.get('beta',0.),-5000,5000,'beta')
        else:
            number(m.get('alpha',0.),-1,1,'alpha')


def _projection(maps, offsets, n, count):
    result = sp.lil_matrix((n,count))
    for k,j,row in maps:
        result[offsets[k]+row.indices,j] = row.data[:,None]
    Q = result.tocsr()
    if not np.allclose(Q.sum(axis=0), 1., atol=1.e-10, rtol=0.):
        raise ValueError('P3 功率映射未归一化')
    return Q


class Feedback:
    """Per-request mutable numerical state. Only immutable spatial maps survive iterations."""

    def __init__(self, d, case, notes):
        self.d = d
        self.nl = d['nonlinear']
        self.law = self.nl.get('copperK') or {}
        self.rad = (self.nl.get('radiation') or {}).get('enabled')
        self.ambient = float(d['ambient'])
        from nonlinear_step import fuse_temp_limit
        self.limit = min(500., fuse_temp_limit(self.nl))
        self.frames, self.layers, self.faces = [], [], []
        self.notes = notes
        self.dc = self.current_record = None
        cfg = d['independent_thermal'].get('dc')
        if cfg:
            from .independent_dc import DC
            self.dc = DC(d, case, cfg, notes)
        for name, m in (self.nl.get('powerModels') or {}).items():
            if (m.get('enabled',True) and m.get('tempNode','Junction')=='Junction'
                    and name not in (d.get('packages') or {})):
                notes.append(f'{name} 未绑定结节点，按注热区加权温度反馈。')

    def close(self):
        if self.dc is not None:
            self.dc.close()

    def layer(self, op, P, metal, exposed, k0):
        if self.law.get('enabled'):
            if not memory.check_desktop_growth('p3_copper_law', 4096*len(metal))[0]:
                raise MemoryError('P3 温变铜箔组装超出内存预算')
            unit = (P.T @ op.stiffness(metal) @ P).tocsr()
            self.layers.append((op, P, metal, unit, k0))
        if self.rad:
            self.faces.append(P.T@(op.mean.T@exposed) if exposed is not None else np.zeros(P.shape[1]))

    def rims(self, traces, contacts, n):
        if self.dc is not None:
            self.dc.rims(traces,contacts,n)

    def bind(self, model):
        n = len(model.C)
        if n > 240000 or not memory.check_desktop_growth('p3_nonlinear', 120*model.K.nnz+720*n)[0]:
            raise MemoryError('P3 非线性超过 24 万控制量或工作内存预算，请增大间距')
        self.K, self.g = model.K, model.g
        self.m = model
        self.pad = _projection(self.pad_maps,model.offsets,n,len(self.d['sources']))
        self.inject = _projection(model.source_maps,model.offsets,n,len(self.d['sources']))
        self.tj = {'Tj_'+self.d['sources'][j][0]:int(model.offsets[k]+row.indices[0])
                   for k,j,row in model.source_maps if k==len(model.meshes)}
        if self.rad:
            area = np.concatenate(self.faces)
            self.surface = np.flatnonzero(area)
            self.area = area[self.surface]
            self.wall = dict(zip(model.boundary_names,model.boundary_ids)).get('Shell_in')
            if (self.d.get('environment') or {}).get('mode','bare')!='bare' and self.wall is None:
                raise ValueError('P3 辐射未找到壳体内壁')
        if self.dc is not None:
            self.dc.bind(model)

    def coefficients(self, temperature):
        K, g = self.K, self.g
        if self.layers:
            changes = []
            for k,(op,P,metal,unit,k0) in enumerate(self.layers):
                cell = op.mean @ (P @ temperature[self.m.offsets[k]:self.m.offsets[k+1]])
                local = self.law.get('level',1)==2
                temp = cell if local else float(np.average(cell,weights=op.areas))
                kv = copper_k_at_temp(temp,self.law.get('kRef',398.),
                                      self.law.get('aK',-.13),self.law.get('tRef',25.))
                change = P.T@op.stiffness(kv*metal)@P - k0*unit if local else unit*(kv-k0)
                # Round-off in the difference must not create ambient conductance.
                change = ((change+change.T)*.5).tocsr()
                change -= sp.diags(change.sum(axis=1).A1)
                changes.append(change)
            extra = len(g)-self.m.offsets[len(self.layers)]
            if extra:
                changes.append(sp.csr_matrix((extra,extra)))
            K = K + sp.block_diag(changes,format='csr')
        if self.rad:
            a = self.surface
            sink = self.ambient if self.wall is None else temperature[self.wall]
            h = self.area*local_radiation_h(temperature[a],sink,self.nl)
            if self.wall is None:
                g = g.copy()
                g[a] += h
                K = K + sp.diags(g-self.g)
            else:
                b = np.full(len(a),self.wall)
                K = K + sp.csr_matrix((np.r_[h,h,-h,-h],(np.r_[a,b,a,b],np.r_[a,b,b,a])),shape=K.shape)
        return K,g

    def powers(self, T, rated):
        scheduled = self.d['runMode']=='multistage'
        models = self.nl.get('powerModels') or {}
        values, temps, _ = eval_component_powers(
            self.d['sources'], models, T, self.pad, self.tj, self.ambient,
            scheduled_W=rated if scheduled else None)
        for j,row in enumerate(self.d['sources']):
            name, t = row[0], temps[j]
            m = models.get(name)
            if not m or not m.get('enabled',True) or (scheduled and rated[j]==0):
                continue
            ref = float(m.get('tRef',25.))
            if not m.get('validMinC',-273.14)<=t<=m.get('validMaxC',2000.):
                raise TemperatureRange(f'P3 {name} 温度超出器件适用区间')
            kind = m.get('kind','alpha')
            p0 = rated[j] if scheduled else m.get('p0',rated[j])
            if kind == 'mos_split':
                pts = m.get('krTable')
                if pts and not pts[0][0]<=t<=pts[-1][0]:
                    raise TemperatureRange(f'P3 {name} 超出 MOS 倍率表，拒绝外推')
                kr = eval_piecewise_kr(t,pts) if pts else 1.+m.get('alpha',.004)*(t-ref)
                if kr < .05:
                    raise ValueError(f'P3 {name} 导通电阻倍率超出范围')
                # The reference split is independent of the current time slice.
                cond = m.get('pCond',row[6])
                fixed = m.get('pSw',0.)+m.get('pOther',0.)
                if scheduled and cond+fixed<=0.:
                    raise ValueError(f'P3 {name} 多段 MOS 需要有效的参考损耗分配')
                raw = (rated[j]*(cond*kr+fixed)/(cond+fixed) if scheduled else cond*kr+fixed)
            elif kind == 'power_table':
                pts = m['powerTable']
                if not pts[0][0]<=t<=pts[-1][0]:
                    raise TemperatureRange(f'P3 {name} 超出温度功率表，拒绝外推')
                raw = lookup_power(pts,t)
                if scheduled:
                    raw *= rated[j]/lookup_power(pts,ref)
            else:
                slope = m.get('beta',0.) if kind=='beta' else p0*m.get('alpha',0.)
                raw = p0+slope*(t-ref)
            if (not 0. <= raw <= 5000. or
                    not math.isclose(values[j],raw,rel_tol=1.e-10,abs_tol=1.e-12)):
                raise ValueError(f'P3 {name} 功耗无效或超出适用范围')
        return values,temps

    def solve(self, solver, rated, opts):
        m, nl = self.m, self.nl
        if self.current_record is not None:
            for member, series in zip(self.dc.members,self.current_record,strict=True):
                member.moment = series[len(self.frames)] if series else None
        pieces = []
        start = perf_counter()

        def evaluate(x):
            T = self.ambient+x
            K,g = self.coefficients(T)
            p,temps = self.powers(T,rated)
            q = self.inject@p
            meta = dict(source_W=p.tolist(),temperatures_C=temps.tolist(),joule_W=0.,
                        via_W=0.,drop_mV=0.,kcl_error_A=0.,power_error_W=0.)
            if self.dc is not None:
                q += self.dc.load(T,meta,opts['progress'])
            meta['total_W'] = math.fsum(p)+meta['joule_W']
            if not math.isclose(q.sum(),meta['total_W'],rel_tol=1.e-10,abs_tol=1.e-12):
                raise ValueError('P3 电热功率投影不守恒')
            m.power,m.g = q,g
            self.final_K = K
            return K,g,q,meta

        def linear(K,q):
            if K is not m.K:
                # Never reuse a temperature-dependent numeric operator by dt
                # alone. Backend.factor compares actual CSR graph and values.
                solver.matrix = solver.coarse = None
                m.K = K
            x,s = solver.solve(q, **opts)
            pieces.append(s)
            return x

        rise,meta,metrics = iterate(m.C,opts['previous'],opts['dt'],evaluate,linear,
            ambient=self.ambient,limit=self.limit,tol_t=nl.get('tolT',.02),tol_p=nl.get('tolP',.001),
            relax=nl.get('relax',.5),max_iter=nl.get('maxIter',50),guard=opts['progress'],
            accelerate=nl.get('relax',.5)<1., set_ground=lambda g: setattr(m,'g',g))
        if self.final_K is not m.K:
            solver.matrix = solver.coarse = None
            m.K = self.final_K
        frame = dict(meta,**metrics,elapsed_s=perf_counter()-start)
        self.frames.append(frame)
        stats = dict(pieces[-1])
        for k in ('factor_s','local_factor_s','coarse_factor_s','prepare_s','cg_s',
                  'numeric_builds','numeric_reuses','symbolic_reuses','iterations'):
            stats[k] = sum(s[k] for s in pieces)
        stats.update(balance_W=metrics['balance_W'],actual=sorted({v for s in pieces for v in s['actual']}))
        return rise,stats
