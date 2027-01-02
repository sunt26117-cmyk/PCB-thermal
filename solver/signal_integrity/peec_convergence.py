"""Explicit, sequential sampling of one PEEC loop on fixed spatial grids.

No transient solve, auto-refinement, transfer replacement or field cache.
"""
import gc
from hashlib import sha256
from itertools import combinations
import json
import math
from time import monotonic

import numpy as np

import progress
from . import board_transient, peec, peec_model as model, peec_distributed
from .ground import _check, _number


_LIMITS = dict(z_pct=3., z_abs_mOhm=.001, cut_pp=.5)
_POS_TOL = 1.e-9  # mm, coordinate roundoff only


def _zt(f):
    return complex(f['re_mOhm'],f['im_mOhm'])


def _good_frame(f):
    z = _zt(f)
    if not math.isfinite(abs(z)) or not 0 <= f['kcl_error_A'] < 1.e-4:
        return False
    if f.get('cut') is not None:
        if not 0 <= f['cut']['error_A'] < 1.e-4:
            return False
        for row in f['layers']:
            if not math.isfinite(abs(_current(row))):
                return False
    return True


def _current(row):
    return complex(row['cut_real_A'],row['cut_imag_A'])


def _cut_delta(left, right):
    x,y = left.get('cut'),right.get('cut')
    if not x or not y:
        return None,'没有可用的共同物理截面'
    if (x['axis'] != y['axis'] or x['direction'] != y['direction']
            or not math.isclose(x['at_mm'],y['at_mm'],rel_tol=0.,abs_tol=_POS_TOL)):
        return None,'截面位置、轴或回流方向不同'
    a,b = left['layers'],right['layers']
    def labels(rows):
        return [(r['index'],r['name']) for r in rows]
    if not a or labels(a)!=labels(b) or len({r['index'] for r in a})!=len(a):
        return None,'铜层与层号不匹配'
    # Relative to 1 A, NOT percentages of the sum of current magnitudes.
    return 100*max(abs(_current(i)-_current(j)) for i,j in zip(a,b)),''


def _pair(i, j, a, b):
    reasons = []
    if (a['geometry_subsamples']!=b['geometry_subsamples'] or
            not np.allclose(a['origin_mm'],b['origin_mm'],atol=_POS_TOL,rtol=0.)):
        reasons.append('原点或子采样不同，不能分离网格敏感性')
    if a.get('closure_geometry')!=b.get('closure_geometry'):
        reasons.append('外部闭合几何模型不同')
    if a['topology_id']!=b['topology_id'] or a['fragments']!=b['fragments']:
        reasons.append('端口或孔的层内连通、浮岛、屏蔽面或电容连接变化')
    for left,right in zip(a['frames'],b['frames'],strict=True):
        z,w = _zt(left),_zt(right)
        delta = abs(z-w)
        scale = max(abs(z),abs(w))
        floor = _LIMITS['z_abs_mOhm']
        rel = _LIMITS['z_pct']/100
        pct = 100*delta/scale if scale > floor/rel else None
        phase = None
        if min(abs(z),abs(w))>floor:
            phase = math.remainder(math.degrees(math.atan2(w.imag,w.real)-math.atan2(z.imag,z.real)),360.)
        diff,why = _cut_delta(left,right)
        # Same physical section can still reveal a problem when connectivity
        # changed. Report the observation separately from any pass/fail gate.
        layers = []
        if diff is not None:
            for before,after in zip(left['layers'],right['layers'],strict=True):
                change = 100*(_current(after)-_current(before))
                layers.append(dict(index=before['index'],re_pp=change.real,im_pp=change.imag))
        valid = not reasons and not why
        yield dict(a=i,b=j,frequency_Hz=left['frequency_Hz'],z_abs_mOhm=delta,
                   z_relative_pct=pct,phase_delta_deg=phase,z_ok=delta<=max(floor,rel*scale)+4*math.ulp(scale),
                   observed_cut_pp=diff,layer_deltas=layers,
                   cut_comparable=valid,max_cut_pp=diff if valid else None,
                   cut_ok=diff<=_LIMITS['cut_pp']+4*math.ulp(100.) if valid else None,
                   reason='，'.join(reasons+([why] if why else [])))


def _trend(rows):
    for x,y,z in zip(*(s['frames'] for s in rows),strict=True):
        def reversal(a,b,c,tol):
            return (b-a)*(c-b)<0 and min(abs(b-a),abs(c-b))>tol
        values = [_zt(r) for r in (x,y,z)]
        if any(reversal(*(fn(v) for v in values),1.e-10) for fn in (abs,lambda v:v.real,lambda v:v.imag)):
            return True
        if _cut_delta(x,y)[0] is None or _cut_delta(y,z)[0] is None:
            continue
        for group in zip(x['layers'],y['layers'],z['layers']):
            if any(reversal(*(p[k] for p in group),1.e-10) for k in ('cut_real_A','cut_imag_A')):
                return True
    return False


def compare(samples, hz):
    """All pairwise differences, including coarse vs fine. No extrapolation."""
    _check(1<=len(hz)<=3 and 2<=len(samples)<=3, '需要有效的频点和至少两档网格')
    warnings, comparisons, valid = [], [], []
    seen, pitches = set(), set()
    for i,row in enumerate(samples):
        if row['status']=='ok':
            if row['mesh_id'] in seen or row['mesh_mm'] in pitches:
                row.update(status='duplicate',reason='实际重复网格，不作为独立样本')
            elif ([f['frequency_Hz'] for f in row['frames']]!=hz or
                  not all(_good_frame(f) for f in row['frames'])):
                row.update(status='failed',frames=[],reason='实际频率不匹配、非有限值或 KCL 残差超限')
            elif row['mesh_mm']!=row['requested_mesh_mm']:
                row.update(status='failed',reason='实际间距与指定固定网格不符')
            else:
                valid.append(i)
                seen.add(row['mesh_id'])
                pitches.add(row['mesh_mm'])
        if row['status']!='ok':
            warnings.append(f"第 {i+1} 档 · {row.get('reason') or '建网或求解失败'}")
    incomplete = len(valid)<2 or len(valid)!=len(samples)
    for i,j in combinations(valid,2):
        a,b = samples[i],samples[j]
        if a['physics_id']!=b['physics_id']:
            warnings.append('物理输入、端口或激励不一致，跳过比较')
            incomplete = True
            continue
        for pair in _pair(i,j,a,b):
            comparisons.append(pair)
            if pair['reason']:
                warnings.append(pair['reason']+'，不能据此确认网格一致')
                incomplete = True
    if len(valid)==3 and len(comparisons)==3*len(hz) and _trend([samples[i] for i in valid]):
        warnings.append('三档阻抗或截面分量非单调，局部接近不代表继续细化后仍一致')
    if any(s.get('via_contacts',{}).get('poorly_mapped_contacts') for s in samples):
        warnings.append('有孔壁实体接触弧映射率低于 90%，请展开各档检查。样本接近也不能确认局部电流扩散精度。')
    if any(s.get('fragments') for s in samples):
        warnings.append('存在与主铜区分离的浮置碎片，请复核拓扑和网格原点敏感性')
    failed = any(not c['z_ok'] or c['cut_ok'] is False for c in comparisons)
    status = 'disagreement' if failed else 'incomplete' if incomplete else 'agreement'
    warnings.append('仅检验所取网格，未证明全局收敛或实板精度。固定原点未扫描其它平移位置。')
    return dict(status=status,warnings=list(dict.fromkeys(warnings)),samples=samples,
                comparisons=comparisons,thresholds=dict(_LIMITS))


def _digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,
                             separators=(',',':')).encode()).hexdigest()


def _plane(source, pitches):
    """Choose one plane before building ANY mesh, without using solved data."""
    a,b = source['contacts'][2:4]
    axis = max(('x','y'),key=lambda k:abs(a[k]-b[k]))
    length = b[axis]-a[axis]
    if not length:
        return None
    center = .5*(a[axis]+b[axis])
    # Avoid cutting exactly through nodes on nominal zero-origin grids.
    # No per-grid nudges. A future translated grid is checked again below.
    for fraction in (0.,.125,-.125,.25,-.25,.0625,-.0625):
        x = center + fraction*min(min(pitches),abs(length))
        if all(abs(math.remainder(x,p))>_POS_TOL for p in pitches):
            return axis,float(x),1 if length>0 else -1
    return None


def _flux(drive, currents, plane, masks):
    """Oriented current exiting the reference half-space at a fixed physical plane."""
    if plane is None:
        return None,[],'无法确定共同截面'
    st = drive.stack
    axis,x,sign = plane
    k = 0 if axis=='x' else 1
    grid = st.layers[0].grid
    positions = (grid.x0,grid.y0)[k]+grid.d*np.arange((st.nx,st.ny)[k])
    if np.min(abs(positions-x))<=_POS_TOL:
        return None,[],'共同截面与节点重合'
    before = (positions-x)*sign < 0.
    ref = np.stack(masks)
    selected = ref & (before[:,None] if not k else before[None,:])
    inside = np.zeros(st.n_nodes,dtype=np.int8)
    inside[st.nid[selected]] = 1
    if [int(inside[n]) for n,_ in drive.injections]!=[1,0,0,0]:
        return None,[],'共同截面未隔开实际回流端点'
    # Full incidence accounts for both face sheets, offset via contacts and
    # outward displacement. No density interpolation or absolute layer shares.
    signed = currents*(inside[st.a_nodes]-inside[st.b_nodes])
    levels = np.zeros(st.n_nodes,dtype=int)
    for j in range(st.N):
        levels[st.nid[j][st.node[j]]] = j
    strips = signed[:st.ns]
    layer_index = levels[st.a_nodes[:st.ns]]
    layers = []
    for j,layer in enumerate(st.layers):
        value = strips[layer_index==j].sum()
        layers.append(dict(name=layer.name,index=j,cut_real_A=float(value.real),cut_imag_A=float(value.imag)))
    cap = signed[st.ns:st.ns+st.ncap].sum()
    branches = signed[st.ns+st.ncap:].sum()
    err = float(abs(signed.sum()-1.))
    _check(err<1.e-4,'共同截面 KCL 残差超限')
    return dict(axis=axis,at_mm=x,direction=sign,error_A=err,
                branch_real_A=float(branches.real),branch_imag_A=float(branches.imag),
                displacement_real_A=float(cap.real),displacement_imag_A=float(cap.imag)),layers,''


def _identity(dc, ac, loops, rows, info, row):
    grid = dc.layers[0].grid
    origin = [float(grid.x0),float(grid.y0)]
    _check(all([l.grid.x0,l.grid.y0]==origin and l.grid.d==grid.d for l in dc.layers),
           '各铜层网格原点或间距不一致')
    row.update(mesh_mm=float(grid.d),geometry_subsamples=int(info['geometry_subsamples']),
               origin_mm=origin,nx=dc.nx,ny=dc.ny,nodes=int(dc.n_nodes))
    # Keep grid identity separate from circuit topology. Numeric component
    # labels change with raster size and have no physical meaning across runs.
    digest = sha256()
    digest.update(_digest([origin,grid.d,dc.nx,dc.ny]).encode())
    for a in (dc.nid,dc.a_nodes,dc.b_nodes,ac.cap):
        digest.update(np.ascontiguousarray(a).tobytes())
    # Compare membership of physical terminals, never raster component numbers.
    labels = [model.peec_via.components(layer.grid) for layer in dc.layers]
    groups = {}
    def terminal(node, key):
        k,i,j = node
        groups.setdefault((int(k),int(labels[k][i,j])),set()).add(key)

    contacts,shift = [],0.
    for role,(loop,path) in enumerate(zip(loops,rows,strict=True)):
        pins = path['contacts']
        coords = []
        for (node,amps),pin in zip(loop.extra,[pins[2],pins[3],pins[0],pins[1]],strict=True):
            k,i,j = map(int,node)
            x,y = map(float,grid.xy(i,j))
            terminal(node,('pad',role,len(coords)))
            coords.append((k,amps))
            shift = max(shift,math.hypot(x-pin['x'],y-pin['y']))
            digest.update(_digest([k,i,j,amps]).encode())
        contacts.append(coords)
    islands = [(v['net'],int(v['islands'])) for v in info['mesh_fragments']]
    faces = [int(k)+1 for k in dc.twin_parent]
    # A barrel may split into a different number of angular shares as the
    # mesh changes. Keep weights in mesh identity only.
    vias = set()
    for branch in dc.branches:
        key = (branch.kind,branch.name,tuple(branch.cad_axis_mm))
        vias.add(key)
        for node in (branch.a,branch.b):
            terminal(node,key)
        digest.update(_digest([key,float(branch.weight)]).encode())
    _check(len(vias)==info['via_contacts']['segments'],'实体孔段与孔壁分支不匹配')
    connectivity = sorted((k,sorted(members)) for (k,_),members in groups.items())
    row['closure_geometry'] = [dict(net=r['net'],model=l.closure_geometry)
                               for r,l in zip(rows,loops,strict=True)]
    pairs = [(layer['upper'],item['top_net'],item['bottom_net'])
             for layer in info.get('distributed',{}).get('interfaces',[])
             for item in layer['pairs'] if item['count']]
    components = len(np.unique(ac.full_label))
    topology = [contacts,sorted(islands),faces,sorted(vias),sorted(pairs),components,connectivity,row['closure_geometry']]
    row.update(mesh_id=digest.hexdigest(),topology_id=_digest(topology),port_shift_mm=shift,
               fragments=sum(v for _,v in islands),
               topology_note='浮岛 '+('、'.join(f'{n} × {v}' for n,v in islands) or '无')+
               ' · 双面屏蔽层 '+('、'.join(f'L{k}' for k in faces) or '无')+
               f' · 实体孔段 {len(vias)} · 已映射层间网对 {len(pairs)} · 交流连通分量 {components}')
    if 'distributed' in info:
        meta = info['distributed']
        row['topology_note'] += f" · 相邻层覆盖 {100*meta['mapped_mm2']/meta['overlap_mm2']:.3f}%"


def _sample(p,d,board,settings,opts,hz,sub,plane,row):
    pitch = row['requested_mesh_mm']
    # Use the unchanged fixed builder, never the preview retry ladder. All
    # original node, memory, connectivity, port and via guards stay active.
    dc,ac,contact,masks,strips,info = model._build_once(p,d,board,settings,opts,len(hz),pitch,sub)
    row.update(mesh_mm=float(dc.layers[0].grid.d),geometry_subsamples=int(info['geometry_subsamples']),
               via_contacts=info['via_contacts'],
               origin_mm=[float(dc.layers[0].grid.x0),float(dc.layers[0].grid.y0)],
               nx=dc.nx,ny=dc.ny,nodes=int(dc.n_nodes))
    _check(row['mesh_mm']==pitch and row['geometry_subsamples']==sub,'实际网格与指定的固定间距或子采样不符')
    distributed = opts['mode']=='distributed'
    if distributed:
        ac = peec_distributed.extend(p,d,dc,board,settings,info)
    paths = settings['sources']+settings['receivers']
    loops = [model.excitation(p,dc,contact,path,settings['closure_mm'],cad_anchor=distributed)
             for path in paths]
    _identity(dc,ac,loops,paths,info,row)
    mutual = model.closure_mutual(*loops)
    active = [loop.on(ac) for loop in loops] if ac is not dc else loops
    for f in hz:
        progress.emit_now(message=f'PEEC 网格验证 · {pitch:g} mm · {f:g} Hz')
        drive,probe = active if f else loops
        st = drive.stack
        sol = drive.solve(f)
        currents = sol.state_for(st)[:st.nb]
        residual = st.A.T@currents
        for node,amps in drive.injections:
            residual[node] -= amps
        error = float(np.max(abs(residual)))
        _check(error<1.e-4,'节点 KCL 残差超限')
        # Keep the original native-section guard as a separate check.
        native = peec._cut(drive,sol,masks,strips,[{} for _ in st.layers])
        if distributed:
            _check(native is not None,'分布电容回流截面需要不同位置的两个参考接点')
            peec_distributed.checks(p,drive,f,currents,sol.V[st.node],sol.Z_loop)
        z = model.transfer(probe,sol,currents,mutual)
        _check(math.isfinite(abs(z)),'非有限转移阻抗')
        cut,layers,reason = _flux(drive,currents,plane,masks)
        row['frames'].append(dict(frequency_Hz=f,re_mOhm=z.real,im_mOhm=z.imag,magnitude_mOhm=abs(z),
            phase_deg=math.degrees(math.atan2(z.imag,z.real)) if abs(z)>_LIMITS['z_abs_mOhm'] else None,
            kcl_error_A=error,cut=cut,layers=layers,cut_reason=reason))
    row.update(status='ok',reason='')


def solve(d,board,cfg):
    opts = cfg.get('peec')
    rule = cfg.get('convergence')
    _check(isinstance(rule,dict) and not set(rule)-{'pitches_mm','sub','hz'},'请指定验证网格和频率')
    pitches,hz,sub = rule.get('pitches_mm'),rule.get('hz'),rule.get('sub',7)
    _check(isinstance(pitches,list) and len(pitches) in (2,3) and type(sub) is int and sub in (5,7),
           '需要 2 至 3 档间距和 5 或 7 子采样')
    pitches = sorted((_number(v,.05,1.5,'PEEC 网格 mm') for v in pitches),reverse=True)
    _check(all(a-b>_POS_TOL for a,b in zip(pitches,pitches[1:])),'验证网格不能重复或在坐标容差内重合')
    _check(isinstance(hz,list) and 1<=len(hz)<=3 and
           all(type(f) in (float,int) and (f==0 or 1000<=f<=5.e8) for f in hz) and
           all(x<y for x,y in zip(hz,hz[1:])), '需要 1 至 3 个递增频率，直流或 1 kHz 至 500 MHz')
    _check(isinstance(opts,dict) and opts.get('mode') in ('preview','distributed')
           and not set(opts)-{'mode','branches','mesh_mm','hz','confirmed'},'仅支持单回路 PEEC 预览或分布电容预览')
    settings,_ = board_transient._validate(d,board,cfg)
    if opts['mode']=='distributed':
        peec_distributed.validate(cfg,settings,dict(opts,hz=hz))
    else:
        _check(not set(opts)-{'mode','mesh_mm','branches'} and opts.get('branches',[])==[]
               and len(settings['sources'])==len(settings['receivers'])==1
               and len(settings['references'])==1 and not settings['reference_link']
               and not any(r['loop'].get('harness') or r['loop'].get('bridge')
                           for r in settings['sources']+settings['receivers'])
               and not any(cfg['receivers'][0].get(k) for k in ('component','extra_component','ladder','series')),
               '仅支持一条施扰、一条受扰、同一参考网且不含外接器件和线束的直接闭合路径')
    source,probe = settings['sources'][0],settings['receivers'][0]
    _check(source['reference']==settings['reference'],'请将两路回程设置为同一默认参考网')
    plane = _plane(source,pitches)
    physics = _digest([board_transient._board_id(d),settings,opts['mode'],hz,model.REVISION])
    samples = []
    remaining = 1200000
    from threadpoolctl import threadpool_limits
    p = model.backend()
    with threadpool_limits(limits=1,user_api='blas'),p.thread_budget(1):
        for pitch in pitches:
            row = dict(requested_mesh_mm=pitch,physics_id=physics,geometry_subsamples=sub,
                       status='failed',frames=[],reason='')
            samples.append(row)
            size = math.prod(max(3,math.ceil(board[k]/pitch)+1) for k in ('width_mm','height_mm'))*len(board['layers'])
            if size>160000 or size*len(hz)>remaining:
                row['reason'] = '网格或多档总频点格数超过预算，未执行'
                continue
            remaining -= size*len(hz)
            progress.emit_now(message=f'PEEC 固定建网 · {pitch:g} mm · {sub}×{sub} 子采样')
            start = monotonic()
            try:
                _sample(p,d,board,settings,dict(opts,mesh_mm=pitch),hz,sub,plane,row)
            except InterruptedError:
                raise
            except Exception as exc:
                row['reason'] = str(exc).strip()[:500] or type(exc).__name__
            finally:
                row['elapsed_s'] = monotonic()-start
                # GT uses weak stack references. Collect dependent DC/AC
                # closures before the next mesh is allocated.
                gc.collect()
    result = compare(samples,hz)
    result.update(mode=opts['mode'],source=source['net'],receiver=probe['net'],reference=source['reference'],
                  unit_current_A=1.,revision=model.REVISION)
    json.dumps(result,allow_nan=False)
    return result
