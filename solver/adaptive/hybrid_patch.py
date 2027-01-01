"""Opt-in, board-local electrothermal patch, independent of full-board solves.

A two-terminal sheet can exchange Joule heat and temperature with a separately
meshed multilayer laminate. All planar coordinates in this module are mm.
"""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import shapely as s
from shapely.affinity import translate

from electrical.hybrid import build_electric
from signal_integrity import ground
from signal_integrity.geometry_artwork import polygons
from .hybrid_heat import build_heat
from .hybrid_mesh import element_geometry


@dataclass
class Patch:
    bounds: tuple
    domain: object
    copper: list
    cu: list
    gaps: list
    plating: float
    thickness: float
    vias: list
    sources: list
    layer: int
    foil: object
    source: object
    sink: object
    electric_options: dict = field(default_factory=dict)
    board_template: object = None
    layer_k: object = None
    device_count: int = 0
    contacts: tuple = ()
    slot_rims: tuple = ()  # (SI slot, board-local mm rim), whole board only
    h_bottom: float | None = None
    passive_vias: tuple = ()
    curved_vias: bool = True


def _box(bounds):
    a = np.asarray(bounds, float)
    if a.shape != (4,) or not np.isfinite(a).all() or not (a[2:] > a[:2]).all():
        raise ValueError('窗口或热源需给出有效的 [xmin,ymin,xmax,ymax]，单位 mm')
    return s.box(*a)


def _metal(shape):
    return s.union_all(list(polygons(shape))) if shape.area else s.Polygon()


def geometry_patch(d, board, cfg):
    """Reuse SI's exact board-domain, aperture, drill and net-name resolution."""
    window = _box(cfg['bounds_mm'])
    if not board['_domain'].covers(window):
        raise ValueError('局部切边需位于板内，请避开板外、缺口和开槽')
    x0, y0 = board['origin_mm']
    absolute = translate(window, x0, y0)
    cut = board['_drill_cut']
    if window.boundary.intersects(cut):
        raise ValueError('窗口边缘切过钻孔，请平移或扩大窗口')
    if any(window.intersects(rim) for _, rim, _ in board['_slot_rims']):
        raise ValueError('局部混合网格暂不支持金属化槽壁')
    domain = window.difference(cut)
    copper = []
    for tree, _ in board['_indexes']:
        hits = tree.geometries[tree.query(absolute)]
        region = s.union_all(s.intersection(hits, absolute))
        copper.append(_metal(translate(region, -x0, -y0)))
    ground._stack(d, len(copper))
    cu = d['cu']
    gaps = d.get('gaps') or ([(d['thick'] - sum(cu)*.001)/(len(cu)-1)]*(len(cu)-1)
                             if len(cu) > 1 else [])
    vias, passive = [], []
    tree = board['_drill_index']
    for i in tree.query(absolute, predicate='intersects'):
        if board['_drill_owners'][i] == '':
            continue
        a, b, c, e = tree.geometries[i].bounds
        if abs(c-a-(e-b)) > 1.e-7:
            raise ValueError('局部混合网格暂不支持金属化槽壁')
        group = vias if len(board['_drill_layers'].get(i, ())) >= 2 else passive
        group.append(((a+c)/2-x0, (b+e)/2-y0, c-a))

    sources = []
    for spec in cfg.get('heaters', []):
        region = _box(spec['bounds_mm'])
        watts = float(spec['power_W'])
        k = spec['layer']
        if (type(k) is not int or not 0 <= k < len(cu) or
                not window.covers(region) or not np.isfinite(watts) or watts < 0):
            raise ValueError('检查热源层号、功率和窗口范围')
        sources.append((k, region, watts))

    net = cfg.get('net')
    layer, foil, src, dst = 0, None, None, None
    if net is not None:
        if net not in board['nets']:
            raise ValueError('局部电网需要可唯一识别的网络')
        diameter = ground._number(cfg.get('contact_mm', .6), .01, 25, '接触直径')
        a, b = [ground._locate(cfg[k], k, board, net, diameter) for k in ('source', 'sink')]
        if a['layer'] != b['layer'] or 'region' not in a or 'region' not in b:
            raise ValueError('局部电流只能在同层两个面接触之间施加，不支持跨孔电流')
        layer, src, dst = a['layer'], a['region'], b['region']
        if not window.covers(src) or not window.covers(dst):
            raise ValueError('请将两个电极完整置于窗口内')
        foil = _metal(board['nets'][net][layer].intersection(window))
    elif any(k in cfg for k in ('source', 'sink', 'current_A')):
        raise ValueError('电流与端口需要指定网络')
    return Patch(window.bounds, domain, copper, cu, gaps, d['plate'], d['thick'], vias, sources,
                 layer, foil, src, dst, passive_vias=tuple(passive),
                 curved_vias=d.get('mixed_curved_vias', True) and d.get('hybrid_quality') != 'fine')


def transfer(electric, heat, layer):
    """Conservative element watts to thermal element watts; transpose for °C.

    P1 has constant loss density. Q1 uses the integrated loss per cell and a
    constant cell-average density for the transfer between independent meshes.
    Check actual geometric coverage *before* normalizing floating point error.
    """
    a, b = element_geometry(electric.mesh), element_geometry(heat.integration_mesh)
    boxes_a, boxes_b = s.bounds(a), s.bounds(b)
    active = np.flatnonzero(heat.fill[layer])
    tree = s.STRtree(b[active])
    blocks = []
    for start in range(0, len(a), 4096):
        j, k = tree.query(a[start:start+4096])
        i = active[k]
        j += start
        lo = np.maximum(boxes_b[i, :2], boxes_a[j, :2])
        hi = np.minimum(boxes_b[i, 2:], boxes_a[j, 2:])
        keep = (hi > lo).all(axis=1)
        i, j = i[keep], j[keep]
        area = (hi[keep] - lo[keep]).prod(axis=1)
        cut = (j < len(electric.mesh.tri)) | (i < len(heat.integration_mesh.tri))
        area[cut] = s.area(s.intersection(a[j[cut]], b[i[cut]]))
        blocks.append((i, j, area))
    i, j, area = map(np.concatenate, zip(*blocks))
    covered = np.bincount(j, area, minlength=len(a))
    if (np.any(covered <= 0) or
            np.any(abs(covered-electric.op.areas) > 3.e-8*s.length(a)+1.e-14)):
        raise ValueError('电热网格铜区覆盖不一致，请检查材料和孔边界')
    M = sp.csr_matrix((area / covered[j], (i, j)), shape=(len(b), len(a)))
    M.eliminate_zeros()
    if np.max(abs(M.sum(axis=0).A1 - 1)) > 1.e-12:
        raise ValueError('局部焦耳热映射不守恒')
    return M


def heater_power(heat, sources):
    power = np.zeros(heat.fill.shape)
    if sources:
        pieces = element_geometry(heat.integration_mesh)
        tree = s.STRtree(pieces)
        for k, region, watts in sources:
            ii = tree.query(region)
            area = s.area(s.intersection(pieces[ii], region))
            if not area.sum() > 0:
                raise ValueError('热源未覆盖板材')
            power[k, ii] += watts*area/area.sum()
    return power


class CoupledPatch:
    """One geometry and transfer operator for all nonlinear/time iterations."""

    def __init__(self, case, pitch, *, electric_pitch=None, h=10., ambient_C=25.,
                 cut_C='ambient', triangulate=False, load_current_A=None, horizon_s=None, min_edge_mm=0.,
                 backend=None):
        start = perf_counter()
        ep = pitch if electric_pitch is None else electric_pitch
        args = dict(h=h, ambient_C=ambient_C, cut_C=cut_C, triangulate=triangulate)
        self.backend = backend
        self.grading = None
        self.layer = case.layer
        self.design_current = load_current_A
        if load_current_A is None:
            self._assemble(case, pitch, ep, **args)
        else:
            from .hybrid_grading import grid_shape, indicators, targets
            from .hybrid_quality import compact_rims, triangle_quality
            grid_shape(case, pitch)
            if case.foil is not None:
                grid_shape(case, ep)
            finest = min(pitch, ep) if case.foil is not None else pitch
            # An independent foil mesh still needs exact polygon-polygon
            # overlap. Use circular integration only on a shared thermal mesh.
            use_curves = bool(case.curved_vias and case.vias and case.foil is None)
            protected = [region for _, region, _, _ in case.contacts]
            reservations = {}
            case, walls, geometry = compact_rims(case, finest, adaptive=use_curves,
                                                protected=protected, reservations=reservations)
            if reservations:
                from .bore_plan import plan_bores
                case.via_indices = list(range(len(case.vias)))
                case.driven_vias = set()
                case, walls, curves = plan_bores(case, walls, protected+[area for _, area, _ in case.sources],
                                                  'balanced', {}, finest, geometry, reservations)
                args['curved_rims'] = curves
            args.update(origin=case.bounds[:2], walls=walls)
            x, y, right, top = case.bounds
            coarse = max(finest, min(8*finest, (right-x)/5, (top-y)/5))
            # Both pilot meshes use the same origin. No temperature-dependent
            # regridding inside Picard or between implicit time steps.
            self._assemble(case, coarse, coarse, **args)
            loss, gradient, info = indicators(case, self, coarse, load_current_A, horizon_s)
            del self.heat, self.electric, self.base
            if case.foil is not None:
                del self.M
            info.update(pilot_s=perf_counter()-start, electric=None, geometry=geometry)
            heat_levels, info['thermal'] = targets(case, pitch, coarse, loss, gradient,
                                                    electric=False, current_A=load_current_A)
            if case.device_count:
                from .hybrid_grading import loaded_resin
                pitch, heat_levels, info['thermal'] = loaded_resin(case, pitch, heat_levels, info['thermal'])
            electric_levels = None
            if case.foil is not None:
                electric_levels, info['electric'] = targets(case, ep, coarse, loss, gradient,
                                                            electric=True, current_A=load_current_A)
            self._assemble(case, pitch, ep, heat_levels=heat_levels, electric_levels=electric_levels, **args)
            # Preserve separate traces if their pilot temperature difference
            # could exceed 0.02 K. This is a mesh indicator, not an error bound.
            ij = np.floor((self.heat.mesh.xy-case.bounds[:2])/coarse).astype(int)
            i, j = np.clip(ij, 0, np.array(gradient.shape[::-1])-1).T
            threshold = min(.04, .2*pitch, max(.16*pitch, min_edge_mm))
            geometry['thermal_edge_target_mm'] = threshold
            geometry['via_capacity_J_K'] = self.heat.via_capacity_J_K
            geometry['constrained_xy'] = self.heat.reduce_slivers(threshold, gradient[j, i])
            quality = [triangle_quality(self.heat.mesh, pitch)]
            if self.electric is not None:
                quality.append(triangle_quality(self.electric.mesh, ep))
            shortest = min((q['min_edge_mm'] for q in quality if q['triangles']), default=None)
            geometry.update(min_edge_mm=shortest, short_triangles=sum(q['short_triangles'] for q in quality))
            if shortest is not None and shortest < min_edge_mm-1.e-8:
                raise ValueError(f'三角形最短边 {shortest:.6g} mm 小于设定下限 {min_edge_mm:g} mm，'
                                 '已停止求解。请检查孔边、窄缝和层间轮廓或降低下限')
            self.grading = info
        self.build_s = perf_counter() - start

    def _assemble(self, case, pitch, ep, *, h, ambient_C, cut_C, triangulate, origin=None,
                  walls=None, heat_levels=None, electric_levels=None, curved_rims=None):
        start = perf_counter()
        self.heat = build_heat(case.domain, pitch, case.copper, thickness_um=case.cu,
                               dielectric_mm=case.gaps, thickness_mm=case.thickness, h=h,
                               ambient_C=ambient_C, cut_C=cut_C, origin=origin, levels=heat_levels,
                               vias=case.vias, passive_vias=case.passive_vias,
                               curved_rims=curved_rims,
                               plating_um=case.plating, walls=walls, triangulate=triangulate,
                               board_template=case.board_template, layer_k=case.layer_k,
                               contacts=case.contacts, backend=self.backend, h_bottom=case.h_bottom)
        self.electric = None
        if case.foil is not None:
            self.electric = build_electric(case.foil, ep, case.source, case.sink, origin=origin,
                                           levels=electric_levels, thickness_um=case.cu[case.layer],
                                           triangulate=triangulate, backend=self.backend, **case.electric_options)
        self.mesh_s = perf_counter() - start
        self.base = heater_power(self.heat, case.sources)
        if self.electric is not None:
            self.M = transfer(self.electric, self.heat, case.layer)

    def solve(self, current_A=0., *, previous_C=None, dt=None, within_design=False):
        """Steady or one implicit step. The last accepted state stays frozen."""
        from nonlinear_step import solve_steady_picard
        if (self.grading is not None and abs(current_A) != abs(self.design_current)
                and not (within_design and dt is not None and abs(current_A) <= abs(self.design_current))):
            raise ValueError('电流已改变，请按实际负载重新生成分级网格')
        net, el = self.heat, self.electric
        amb = net.board.ambient
        if el is None and current_A != 0:
            raise ValueError('施加电流前需选择实际铜面和两个电极')
        if el is None:
            T = net.solve(self.base, previous_C, dt)
            return T, self.metrics(T, None, 1, 0.)

        def step(theta, iteration):
            temp = self.M.T @ (net.mean @ (theta[self.layer] + amb))
            dc = el.solve(current_A, temp)
            P = self.base.copy()
            P[self.layer] += self.M @ dc.power_W
            T = net.solve(P, previous_C, dt)
            return dict(theta_new=T-amb, powers=np.array([dc.power_W.sum()]), dc=dc)

        initial = (np.zeros_like(net.C) if previous_C is None else np.asarray(previous_C)-amb)
        if initial.shape != net.C.shape:
            raise ValueError('局部初始温度场尺寸错误')
        out = solve_steady_picard(initial, np.zeros(1),
                                  dict(tolT=1.e-7, tolP=1.e-8, relax=1., maxIter=40), amb, step)
        if not out['converged']:
            raise ValueError('局部电热迭代未收敛 ' + out['status'])
        self.voltage_V = out['info']['dc'].voltage_V
        T = out['info']['theta_new'] + amb
        return T, self.metrics(T, out['info']['dc'], out['iterations'], out['max_dT_K'])

    def metrics(self, T, dc, iterations, delta):
        h, e = self.heat, self.electric
        joule = float(dc.power_W.sum()) if dc else 0.
        error = abs(float((self.M @ dc.power_W).sum())-joule) if dc else 0.
        if (not np.isfinite(T).all() or error > 1.e-12*max(1., joule)
                or h.balance_W > 1.e-8*max(1., joule + self.base.sum())):
            raise ValueError('局部电热平衡超出容差')
        layer, i = np.unravel_index(np.argmax(T), T.shape)
        return dict(**({'backend': self.backend.stats} if self.backend is not None else {}),
                    **({'load_adaptive': self.grading} if self.grading is not None else {}),
                    peak_C=float(T.max()), peak_layer=int(layer), peak_xy_mm=h.mesh.xy[i].tolist(),
                    thermal_nodes=T.size, electric_nodes=len(e.mesh.xy) if e else 0,
                    thermal_xy_tri=len(h.mesh.tri), thermal_xy_quad=len(h.mesh.quad),
                    electric_tri=len(e.mesh.tri) if e else 0, electric_quad=len(e.mesh.quad) if e else 0,
                    cut_W=h.cut_W, convection_W=h.convection_W, storage_W=h.storage_W,
                    heat_capacity_J_K=float(h.C.sum()), balance_W=h.balance_W, residual_W=h.residual_W,
                    drop_V=dc.drop_V if dc else None, joule_W=joule, heater_W=float(self.base.sum()),
                    projection_error_W=error, iv_error_W=dc.power_error_W if dc else 0.,
                    kcl_error_A=dc.kcl_error_A if dc else 0., iterations=iterations,
                    delta_K=delta, mesh_s=self.mesh_s, build_s=self.build_s)


def mapped_cut(case, profile):
    """A frozen global field, sampled at the slab centres along the four cuts."""
    x0, y0, x1, y1 = case.bounds
    if not isinstance(profile, dict):
        raise ValueError('需要逐层切边温度')
    sides = {}
    for axis, start, end, names in [('x', x0, x1, ('bottom', 'top')),
                                    ('y', y0, y1, ('left', 'right'))]:
        knots = np.asarray(profile.get(axis), float)
        if (knots.ndim != 1 or not 2 <= len(knots) <= 16384
                or knots[0] != start or knots[-1] != end or not np.all(np.diff(knots) > 0)):
            raise ValueError('切边采样坐标与窗口不符')
        for name in names:
            values = np.asarray(profile.get(name), float)
            if values.shape != (len(case.cu), len(knots)) or not np.isfinite(values).all():
                raise ValueError('整板切边缺少有效的逐层温度')
            sides[name] = knots, values
    for i, horizontal in ((0, 'bottom'), (-1, 'top')):
        for j, vertical in ((0, 'left'), (-1, 'right')):
            if not np.allclose(sides[horizontal][1][:, j], sides[vertical][1][:, i],
                               rtol=0., atol=1.e-6):
                raise ValueError('切边拐角处温度不一致')

    def interpolate(layer, xy):
        out = np.full(len(xy), np.nan)
        for name, axis, v in [('bottom', 1, y0), ('top', 1, y1), ('left', 0, x0), ('right', 0, x1)]:
            mask = abs(xy[:, axis] - v) <= 1.e-8
            grid, temps = sides[name]
            out[mask] = np.interp(xy[mask, 1-axis], grid, temps[layer])
        if not np.all(np.isfinite(out)):
            raise ValueError('局部切边超出整板温度场')
        return out
    return interpolate


def _project_surface(case, board, cfg):
    """Apply only constant bare-board films and static contacts to this window."""
    from types import SimpleNamespace
    from thermal_ports import contacts
    surface = cfg['project_surface']
    allowed = {'top', 'bottom', 'pads', 'heatsinkBlocks', 'deductTimOcclusion'}
    if not isinstance(surface, dict) or set(surface) - allowed or 'h' in cfg:
        raise ValueError('局部复核仅支持项目裸板固定换热与静态 TIM，不支持叠加其他边界')
    top = ground._number(surface.get('top'), 0, 1.e5, '上表面换热系数')
    case.h_bottom = ground._number(surface.get('bottom'), 0, 1.e5, '下表面换热系数')
    deduct = surface.get('deductTimOcclusion', True)
    if type(deduct) is not bool:
        raise ValueError('请检查 TIM 遮挡设置')
    size = SimpleNamespace(layers=len(case.cu), width=board['width_mm']*.001, height=board['height_mm']*.001)
    pads = []
    for owner, k, x, y, w, h, extra in contacts(surface, size):
        rect = s.box(x-w/2, y-h/2, x+w/2, y+h/2)
        if rect.intersection(case.domain).area:
            if owner is not None:
                raise ValueError('局部复核不支持窗内动态散热块，请使用整板求解')
            pads.append((k, rect, extra, deduct))
    case.contacts = tuple(pads)
    return top


def run(d):
    """Explicit desktop /run request. Never overwrite a full-board result."""
    from signal_integrity import patch_geometry
    cfg = d['local_hybrid']
    if not isinstance(cfg, dict):
        raise ValueError('请提供局部混合网格参数')
    if 'signal_integrity' in d or (d.get('electrical') or {}).get('enabled'):
        raise ValueError('请单独运行局部混合网格复核')
    number = ground._number
    ambient = number(d.get('ambient', 25.), -100, 250, '环境温度 °C')
    h = number(cfg.get('h', 10.), 0, 1.e5, '上下表面对流系数')
    cut = cfg.get('cut_C', ambient)
    if cut is not None:
        cut = number(cut, -100, 350, '窗口切边温度 °C')
    pitch = number(cfg.get('pitch_mm', .25), .005, 10, '热网格 mm')
    ep = number(cfg.get('electric_pitch_mm', pitch), .005, 10, '电网格 mm')
    current = number(cfg.get('current_A', 0.), -5000, 5000, '电流 A')
    graded = cfg.get('load_adaptive', False)
    minimum = number(cfg.get('min_edge_mm', 0.), 0., 10., '三角形最短边下限 mm')
    if type(graded) is not bool or (minimum and not graded):
        raise ValueError('请检查负载驱动分级加密开关与三角形最短边下限')
    steps = cfg.get('steps', 1)
    dt = cfg.get('dt_s')
    if type(steps) is not int or not 1 <= steps <= 500 or (dt is None and steps != 1):
        raise ValueError('瞬态需指定步长和 1–500 个时间步')
    if dt is not None:
        dt = number(dt, 1.e-9, 1.e6, '时间步长 s')
    start = perf_counter()
    board, reused = patch_geometry(d)
    case = geometry_patch(d, board, cfg)
    project = 'project_surface' in cfg
    if project:
        nl = d.get('nonlinear') or {}
        if (d.get('ecu') or (d.get('environment') or {}).get('mode', 'bare') != 'bare'
                or (nl.get('enabled') and (nl.get('autoNaturalConv')
                    or (nl.get('convectionInputMode') == 'conv_only' and (nl.get('radiation') or {}).get('enabled'))))):
            raise ValueError('局部复核不支持外壳耦合、自动自然对流或独立辐射模型，请使用整板求解')
        h = _project_surface(case, board, cfg)
    from_field = 'cut_profile' in cfg
    if from_field:
        if dt is not None or 'cut_C' in cfg:
            raise ValueError('逐层温度切边仅适用于独立的稳态复核，不能同时指定恒温切边')
        cut = mapped_cut(case, cfg['cut_profile'])
    import_s = perf_counter() - start
    from contextlib import closing
    from .mixed_backend import Backend
    with closing(Backend.from_project(d)) as backend:
        system = CoupledPatch(case, pitch, electric_pitch=ep, ambient_C=ambient, h=h, cut_C=cut,
                              load_current_A=current if graded else None, min_edge_mm=minimum, backend=backend,
                              horizon_s=None if dt is None else dt*steps)
        T = None
        start = perf_counter()
        history = []
        for i in range(steps):
            T, result = system.solve(current, previous_C=T, dt=dt)
            if dt is not None:
                history.append(dict(time_s=(i+1)*dt, **{k: result[k] for k in
                                    ('peak_C', 'joule_W', 'drop_V', 'balance_W', 'iterations')}))
        result.update(solve_s=perf_counter()-start, import_s=import_s, history=history,
                      vias=len(case.vias), geometry_reused=reused, warnings=list(board['warnings']), bounds_mm=case.bounds,
                      layer=case.layer, cut_C=None if from_field else cut, mapped_cut=from_field, current_A=current)
        heat = system.heat
        result['surface_boundary'] = dict(mode='project' if project else 'manual',
                                          top=h, bottom=heat.board.h_bottom, ambient_C=ambient,
                                          tim_count=len(case.contacts), tim_W_K=float(heat.pad_g.sum()))
        # The heat solver includes both films and contact losses in convection_W.
        result['tim_W'] = float(np.sum(heat.pad_g * (T[[0, -1]] - ambient)))
        result['convection_W'] -= result['tim_W']
        result['warnings'].append('独立局部复核未耦合外壳、动态散热块或单独的辐射模型。'
                                  + ('整板温度仅约束切边。' if from_field else '')
                                  + ('' if project else '使用手动换热系数，未引入项目 TIM。'))
        if cfg.get('view') is True:
            add_view(result, system, T)
        return result


def add_view(result, system, T):
    """Shared display format for manual and automatically selected patches."""
    def view(mesh):
        from .hybrid_bores import curve_payload
        return dict(xy=mesh.xy.tolist(), tri=mesh.tri.tolist(), quad=mesh.quad.tolist(),
                    **curve_payload(mesh))
    result['thermal'] = dict(view(system.heat.mesh), temperature_C=T.tolist())
    if system.electric is not None:
        result['electric'] = dict(view(system.electric.mesh), voltage_V=system.voltage_V.tolist())
