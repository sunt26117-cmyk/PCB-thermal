"""Extend the upstream board matrix with passive thermal branches, dynamic heatsink blocks, and enclosure nodes (SI units)."""
import numpy as np
import scipy.sparse as sp
from pcbthermal import fvm
from pcbthermal.geometry import board_region, tim_fraction


def block_name(block, index):
    return str(block.get('name') or f'HS{index + 1}')


def contacts(data, board, *, check_profile=False):
    """Yield validated, non-overlapping contacts and their dynamic block index."""
    groups = [(None, data.get('pads', []))]
    names = set()
    for index, block in enumerate(data.get('heatsinkBlocks', [])):
        pads = block.get('pads', [])
        if block.get('dynamic') and pads:
            name = block_name(block, len(names))
            if name in names:
                raise ValueError(f'动态散热块名称重复：{name}')
            names.add(name)
        groups.append((index if block.get('dynamic') else None, pads))
    seen = []
    region = None
    rings = board.rings() if check_profile else ()
    for owner, rows in groups:
        for pad in rows:
            layer, x, y, w, h, coefficient = map(float, pad)
            if (not np.isfinite([layer, x, y, w, h, coefficient]).all()
                    or layer not in (1, board.layers) or min(w, h, coefficient) <= 0
                    or not 0 <= x-w/2 < x+w/2 <= board.width*1000
                    or not 0 <= y-h/2 < y+h/2 <= board.height*1000):
                raise ValueError('散热接触区尺寸、层号或换热系数无效，或超出板框')
            for k, u, v, a, b in seen:
                if k == layer and abs(x-u) < (w+a)/2-1e-7 and abs(y-v) < (h+b)/2-1e-7:
                    raise ValueError('同层散热接触区重叠')
            if rings:
                import shapely
                if region is None:
                    region = board_region(rings)
                    shapely.prepare(region)
                footprint = shapely.box((x-w/2)*.001, (y-h/2)*.001, (x+w/2)*.001, (y+h/2)*.001)
                if not region.covers(footprint):
                    raise ValueError('导热垫超出有效板框或覆盖孔槽')
            seen.append((layer, x, y, w, h))
            yield owner, int(layer)-1, x, y, w, h, coefficient


def positive(value, name, allow_zero=False):
    v = float(value)
    if not np.isfinite(v) or v < 0 or (not allow_zero and v == 0):
        raise ValueError(name + ' 数值无效')
    return v


def block_resistance(block):
    """Base-to-exit conduction of one lumped block, shared by all its contacts."""
    # Legacy explicit h + R_sink blocks have no slab geometry. Do not invent
    # a thickness or infer it from a material preset during project loading.
    if 'block_height_mm' not in block:
        return 0.
    height = positive(block['block_height_mm'], '散热块厚度', allow_zero=True)
    if not height:
        return 0.
    if block.get('block_k') is None:
        raise ValueError('请提供散热块导热率')
    k = positive(block['block_k'], '散热块导热率')
    area = block.get('area_mm2')
    if area is None:
        area = sum(float(pad[3])*float(pad[4]) for pad in block['pads'])
    return positive(height*1.e3/(k*positive(area, '散热块接触面积')), '散热块自身热阻')


class Bordered:
    """Keep globally coupled air, wall, and heatsink-block nodes out of the board LU ordering."""
    def __init__(self, A, count):
        self.lu = fvm.lu_factor(A[:-count, :-count].tocsc())
        self.b = A[:-count, -count:].toarray()
        self.y = self.lu.solve(self.b)
        self.S = A[-count:, -count:].toarray() - self.b.T @ self.y
        self.n = count

    def solve(self, q):
        x = self.lu.solve(q[:-self.n])
        try:
            y = np.linalg.solve(self.S, q[-self.n:] - self.b.T @ x)
        except np.linalg.LinAlgError as exc:
            raise ValueError('辅助热网络奇异，请检查外壳与散热器的连接和环境边界') from exc
        if not np.isfinite(y).all():
            raise ValueError('辅助热网络温度无效')
        return np.vstack([x - self.y @ y, y])


def extend(net, d, Q, info):
    K = net.K.tocsc()
    n = K.shape[0]
    C = list(net.C.ravel())
    env = d.get('environment') or {}
    mode = env.get('mode', 'bare')
    if mode not in ('bare', 'metal', 'plastic', 'ecu'):
        raise ValueError('散热场景无效')
    rows = []
    cols = []
    data = []
    outputs = {}
    injections = []

    def node(cap, name=None):
        i = len(C)
        C.append(positive(cap, '热容'))
        if name:
            if name in outputs:
                raise ValueError(f'热节点名称重复：{name}')
            outputs[name] = i
        return i

    def link(i, j, g):
        rows.extend([i, j, i, j])
        cols.extend([i, j, j, i])
        data.extend([g, g, -g, -g])

    models = d.get('packages', {})
    names = [s[0] for s in d['sources']]
    if set(models) - set(names):
        raise ValueError('封装中存在无对应热源的位号，请检查')
    for j, name in enumerate(names):
        if name not in models:
            continue
        stages = models[name]
        if not 1 <= len(stages) <= 12:
            raise ValueError('Cauer 每个热源需 1 至 12 级')
        prev = None
        for i, (res, cap) in enumerate(stages):
            k = node(cap, 'Tj_' + name if i == 0 else None)
            if prev is None:
                injections.append((j, k))
            else:
                link(prev, k, conductance)
            conductance = 1 / positive(res, '封装热阻')
            prev = k
        for idx in np.flatnonzero(Q[:, j]):
            link(prev, idx, conductance * Q[idx, j])
    if models:
        info['notes'].append('Cauer 热源从结点注热，末级热导按接触权重并联至焊盘。请确认热模型终点及焊料热阻。')

    branches = d.get('packagePaths', {})
    if branches:
        # Shared junction is the sole source. Each independent passive path
        # terminates on its own PCB footprint; do not rectify negative flux.
        net.path_terminals = {}
        for name, package in branches.items():
            junction = node(package['junction_J_K'], 'Tj_' + name)
            injections.append((names.index(name), junction))
            terminals = net.path_terminals[name] = {}
            for label, path in package['paths'].items():
                prev = junction
                for r, c in path.get('stages', []):
                    child = node(c)
                    link(prev, child, 1. / r)
                    prev = child
                r = path['r_K_W']
                indices, weights = net.path_contacts[name][label]
                for idx, weight in zip(indices, weights):
                    link(prev, int(idx), float(weight) / r)
                terminals[label] = (prev, r)
        info['notes'].append('多热路封装共用结点，支路按温差双向传热。正热流流入 PCB，负值为回灌。')

    border = 0
    ground = net.g_amb.ravel().copy()
    block_ground = {}

    # Dynamic heatsink blocks (shared thermal capacitance C_block = m * cp)
    dyn_blocks = [(i, blk) for i, blk in enumerate(d.get('heatsinkBlocks', []))
                  if blk.get('dynamic') and blk.get('pads')]
    block_nodes = []
    dynamic = {}
    if not hasattr(net, 'mesh'):
        net.block_contacts = []
    b = net.problem.board
    if dyn_blocks and not hasattr(net, 'mesh'):
        cell_area = net.cover * (net.dx * net.dy)
    if dyn_blocks:
        info['heatsink_paths'] = []
    for bi, (owner, blk) in enumerate(dyn_blocks):
        bname = block_name(blk, bi)
        mass_kg = positive(blk.get('mass_g', 20.0), '散热块质量') * 1e-3
        cp = positive(blk.get('cp', 900.0), '散热块比热')
        bnode = node(mass_kg * cp, 'HS_' + bname)
        # The heat capacity sits at the common base after the parallel TIM
        # contacts. Add slab resistance once on its shared exit branch only.
        slab = block_resistance(blk)
        external = positive(blk.get('r_sink_K_W', 5. if mode == 'bare' else .2), '散热块外部热阻', allow_zero=True)
        exit_r = positive(slab + external, '散热块与外部串联热阻')
        info['heatsink_paths'].append(dict(name=bname, block_K_W=slab, external_K_W=external,
                                          exit_K_W=exit_r, target=mode))
        block_nodes.append((bnode, exit_r))
        if mode == 'ecu':
            # ECU distributes this one total exit resistance over its wall tiles.
            dynamic[owner] = (bnode, dict(blk, r_sink_K_W=exit_r))
            continue
        border += 1
        if hasattr(net, 'mesh'):
            for ids, conductance in net.boundary.blocks[owner]:
                for i, g in zip(ids, conductance):
                    link(int(i), bnode, float(g))
        else:
            for pad in blk['pads']:
                l, x, y, a, c, h_tim = (
                    int(pad[0]),
                    float(pad[1]),
                    float(pad[2]),
                    float(pad[3]),
                    float(pad[4]),
                    positive(pad[5], '导热垫等效h'),
                )
                if l not in (1, b.layers):
                    raise ValueError('散热块导热垫仅支持顶层或底层')
                poly = np.array([
                    [x - a / 2, y - c / 2],
                    [x + a / 2, y - c / 2],
                    [x + a / 2, y + c / 2],
                    [x - a / 2, y + c / 2],
                ]) * 0.001
                cov = tim_fraction(poly, net) * net.active
                g_pad = h_tim * cell_area * cov
                offset = (l - 1) * net.ny * net.nx
                hit = np.flatnonzero(g_pad.ravel())
                net.block_contacts.append((bnode,offset+hit,g_pad.ravel()[hit]))
                for cell_idx in hit:
                    link(offset + int(cell_idx), bnode, float(g_pad.ravel()[cell_idx]))
        if mode == 'bare':
            g_sink = 1.0 / exit_r
            rows.append(bnode)
            cols.append(bnode)
            data.append(g_sink)
            block_ground[bnode] = g_sink

    if mode == 'ecu':
        from ecu_thermal import Network
        if not hasattr(net, 'ecu'):
            net.ecu = Network(net, d, len(C), dynamic)
        plan = net.ecu
        extra = len(C)-n
        if extra:
            K = sp.block_diag((K, sp.csc_matrix((extra, extra))), format='csc') + sp.csc_matrix(
                (data, (rows, cols)), shape=(len(C), len(C)))
        K = plan.assemble(net, K)
        ground = np.zeros(K.shape[0])
        if not hasattr(net, 'mesh'):
            ground[:n] = net.g_pin.ravel()
        ground[len(C):] = plan.ground
        Q = np.pad(Q, ((0, K.shape[0]-n), (0, 0)))
        for j, k in injections:
            Q[:, j] = 0
            Q[k, j] = 1
        outputs['Air'] = plan.air
        info['aux_names'] = list(outputs)
        note = 'ECU 分区等效壳体，实际体积计热容，顶底面按等效矩形壁厚扩散，散热接触由用户指定。'
        if note not in info['notes']:
            info['notes'].append(note)
        return K, np.r_[C, plan.cap], Q, ground, list(outputs.values()), 1

    if mode != 'bare':
        def get(k):
            return positive(env[k], k)

        dims = np.array([get(k) for k in ('length', 'width', 'height')]) * 0.001
        t = get('wall') * 0.001
        inner = dims - 2 * t
        if (
            min(inner) <= 0
            or max(info['w'], info['h']) > max(inner[:2]) * 1000 + 0.001
            or min(info['w'], info['h']) > min(inner[:2]) * 1000 + 0.001
            or inner[2] * 1000 <= d['thick']
        ):
            raise ValueError('壳体净尺寸不足，请检查外形、壁厚和板厚')

        inner_h_mm = inner[2] * 1000.0
        has_top_gap = env.get('topGap') is not None
        has_bot_gap = env.get('botGap') is not None
        free_h = max(0.0, inner_h_mm - float(d['thick']))
        if has_top_gap or has_bot_gap:
            top_gap_mm = positive(env['topGap'], '顶净空', True) if has_top_gap else 0.
            bot_gap_mm = positive(env['botGap'], '底净空', True) if has_bot_gap else 0.
            # A missing side has no explicit clearance, unlike an entered zero.
            if not has_top_gap:
                top_gap_mm = max(0., free_h - bot_gap_mm)
            if not has_bot_gap:
                bot_gap_mm = max(0., free_h - top_gap_mm)
            if top_gap_mm + d['thick'] + bot_gap_mm > inner_h_mm + 0.001:
                raise ValueError(
                    f'壳体内部净高不足（{inner_h_mm:.2f} mm < 顶净空 {top_gap_mm:.2f} + 板厚 {d["thick"]:.2f} + 底净空 {bot_gap_mm:.2f} mm），请调整壳高、壁厚或净空'
                )
        else:
            top_gap_mm = free_h * 0.5
            bot_gap_mm = free_h * 0.5
        if min(top_gap_mm, bot_gap_mm) <= 1.e-12:
            raise ValueError('顶净空和底净空必须大于零。接触面请单独定义导热垫或接触热阻，不能用零净空空气层代替。')

        def area(v):
            return 2 * float(v @ np.roll(v, 1))

        mass = positive(env.get('grams', 0), '壳重', True) * 0.001 or (dims.prod() - inner.prod()) * get('density')
        cm = mass * get('specific')
        # Effective air height accounts for explicit topGap/botGap clearance envelope
        eff_cavity_h_m = min(inner[2], max(d['thick'] * 0.001, (top_gap_mm + d['thick'] + bot_gap_mm) * 0.001)) if (has_top_gap or has_bot_gap) else inner[2]
        air_vol_m3 = max(1e-9, inner[0] * inner[1] * eff_cavity_h_m - info['w'] * info['h'] * d['thick'] * 1e-9)
        air = node(air_vol_m3 * 1200.0, 'Air')
        inside = node(cm * 0.5, 'Shell_in')
        outside = node(cm * 0.5, 'Shell_out')
        border += 3
        gcase = get('conductivity') * area(dims - t) / t
        # Confinement correction when top/bottom clearance is very tight (pure air conduction floor k_air/gap)
        h_in_base = get('inside')
        k_air = 0.026
        # The crossover is k_air / h_in_base. Retain the 0.2 mm modelling floor.
        def air_film(gap_mm):
            return max(h_in_base, k_air / (max(gap_mm, .2) * .001))

        h_in_top = air_film(top_gap_mm)
        h_in_bot = air_film(bot_gap_mm)
        area_face = inner[0] * inner[1]
        area_side = max(0.0, area(inner) - 2.0 * area_face)
        g_air_wall = area_face * (h_in_top + h_in_bot) + area_side * h_in_base
        link(air, inside, g_air_wall)
        link(inside, outside, gcase)
        gou = get('outside') * area(dims) + positive(env.get('base', 0), '基座热导', True)
        rows.append(outside)
        cols.append(outside)
        data.append(gou)
        pad = net.g_heatsink.ravel()
        if hasattr(net, 'mesh'):
            ground = np.zeros(n)
            films = net.boundary.air.ravel(), net.boundary.radiation.ravel()
        else:
            ground = net.g_pin.ravel().copy()
            films = ((net.g_top + net.g_bottom + net.g_side).ravel(),
                     getattr(net, 'g_rad_shell', np.zeros_like(net.g_top)).ravel())
        for target, g in ((air, films[0]), (inside, pad + films[1])):
            ids = np.flatnonzero(g)
            rows.extend(ids)
            cols.extend([target] * len(ids))
            data.extend(-g[ids])
            rows.extend([target] * len(ids))
            cols.extend(ids)
            data.extend(-g[ids])
            rows.append(target)
            cols.append(target)
            data.append(g.sum())
        for bnode, r_to_shell in block_nodes:
            link(bnode, inside, 1.0 / r_to_shell)
        info['shell'] = dict(
            mode=mode,
            grams=round(mass * 1000, 3),
            capacity=round(cm, 3),
            external_W_K=round(gou, 5),
            internal_W_K=round(g_air_wall, 5),
            inside_h=round(h_in_base, 3),
            eff_inside_top_h=round(h_in_top, 3),
            eff_inside_bot_h=round(h_in_bot, 3),
            outside_h=round(get('outside'), 3),
            wall_k=round(get('conductivity'), 3),
            wall_density=round(get('density'), 2),
            wall_cp=round(get('specific'), 2),
            base_W_K=round(positive(env.get('base', 0), '基座热导', True), 5),
            top_gap_mm=round(top_gap_mm, 3),
            bot_gap_mm=round(bot_gap_mm, 3),
            inner_height_mm=round(inner_h_mm, 3),
            air_volume_cm3=round(air_vol_m3 * 1e6, 3),
        )
        mode_lbl = '塑料壳' if mode == 'plastic' else '金属壳'
        info['notes'].append(
            f'密闭{mode_lbl}（集中参数近似，顶净空 {top_gap_mm:.1f} / 底净空 {bot_gap_mm:.1f} mm，腔内空气 {air_vol_m3 * 1e6:.1f} cm³）。板面 h 接壳内空气，辐射与散热区接内壁，基座与外界同温。'
        )
        if h_in_top > h_in_base or h_in_bot > h_in_base:
            info['notes'].append(
                f'壳内空气到内壁已计入空气导热下限（顶 {h_in_top:.2f} / 底 {h_in_bot:.2f} W/(m²·K)）。'
            )
        if min(top_gap_mm, bot_gap_mm) < .2:
            info['notes'].append('净空不足 0.2 mm 的面按 0.2 mm 空气层估算换热。实际接触请另设导热垫或接触热阻。')

    if dyn_blocks:
        info['notes'].append(f'已启用 {len(dyn_blocks)} 个动态散热块热容节点（C = m·cp），参与 0~2 s 瞬态吸热计算。')

    extra = len(C) - n
    if extra:
        K = sp.block_diag((K, sp.csc_matrix((extra, extra))), format='csc') + sp.csc_matrix(
            (data, (rows, cols)), shape=(len(C), len(C))
        )
        Q = np.pad(Q, ((0, extra), (0, 0)))
        ground = np.pad(ground, (0, extra))
        for bnode, g_val in block_ground.items():
            ground[bnode] = g_val
        if mode != 'bare':
            ground[-1] = gou
        for j, k in injections:
            Q[:, j] = 0
            Q[k, j] = 1
    info['aux_names'] = list(outputs)
    return K, np.asarray(C), Q, ground, list(outputs.values()), border
