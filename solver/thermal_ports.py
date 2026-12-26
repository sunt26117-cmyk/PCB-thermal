"""Extend the upstream board matrix with passive thermal branches, dynamic heatsink blocks, and enclosure nodes (SI units)."""
import numpy as np
import scipy.sparse as sp
from pcbthermal import fvm
from pcbthermal.geometry import coverage_fraction


def positive(value, name, allow_zero=False):
    v = float(value)
    if not np.isfinite(v) or v < 0 or (not allow_zero and v == 0):
        raise ValueError(name + ' 数值无效')
    return v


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
    if mode not in ('bare', 'metal', 'plastic'):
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
        info['notes'].append('已接 Cauer 的端口从结点注热，末级电阻按面积并联至焊盘。请确认热模型终点及焊料热阻。')

    border = 0
    ground = net.g_amb.ravel().copy()
    block_ground = {}

    # Dynamic heatsink blocks (shared thermal capacitance C_block = m * cp)
    dyn_blocks = [blk for blk in d.get('heatsinkBlocks', []) if blk.get('dynamic') and blk.get('pads')]
    block_nodes = []
    b = net.problem.board
    cell_area = net.cover * (net.dx * net.dy)
    for bi, blk in enumerate(dyn_blocks):
        bname = str(blk.get('name') or f'HS{bi + 1}')
        mass_kg = positive(blk.get('mass_g', 20.0), '散热块质量') * 1e-3
        cp = positive(blk.get('cp', 900.0), '散热块比热')
        bnode = node(mass_kg * cp, 'HS_' + bname)
        block_nodes.append((bnode, blk))
        border += 1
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
            cov = coverage_fraction(poly, net.nx, net.ny, net.dx, net.dy, samples=4) * net.active
            g_pad = h_tim * cell_area * cov
            offset = (l - 1) * net.ny * net.nx
            for cell_idx in np.flatnonzero(g_pad.ravel()):
                link(offset + int(cell_idx), bnode, float(g_pad.ravel()[cell_idx]))
        if mode == 'bare':
            r_sink = positive(blk.get('r_sink_K_W', 5.0), '散热块到环境热阻')
            g_sink = 1.0 / r_sink
            rows.append(bnode)
            cols.append(bnode)
            data.append(g_sink)
            block_ground[bnode] = g_sink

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

        def area(v):
            return 2 * float(v @ np.roll(v, 1))

        mass = positive(env.get('grams', 0), '壳重', True) * 0.001 or (dims.prod() - inner.prod()) * get('density')
        cm = mass * get('specific')
        air = node((inner.prod() - info['w'] * info['h'] * d['thick'] * 1e-9) * 1200, 'Air')
        inside = node(cm * 0.5, 'Shell_in')
        outside = node(cm * 0.5, 'Shell_out')
        border += 3
        gcase = get('conductivity') * area(dims - t) / t
        link(air, inside, get('inside') * area(inner))
        link(inside, outside, gcase)
        gou = get('outside') * area(dims) + positive(env.get('base', 0), '基座热导', True)
        rows.append(outside)
        cols.append(outside)
        data.append(gou)
        pad = net.g_heatsink.ravel()
        g_rad_shell = getattr(net, 'g_rad_shell', np.zeros_like(net.g_top)).ravel()
        ground = net.g_pin.ravel().copy()
        for target, g in [
            (air, (net.g_top + net.g_bottom + net.g_side).ravel()),
            (inside, pad + g_rad_shell),
        ]:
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
        for bnode, blk in block_nodes:
            r_to_shell = positive(blk.get('r_sink_K_W', 0.2), '散热块到壳体内壁热阻')
            link(bnode, inside, 1.0 / r_to_shell)
        info['shell'] = dict(grams=mass * 1000, capacity=cm, external_W_K=gou)
        info['notes'].append('密闭壳为集中参数近似。板面 h 接壳内空气，辐射与散热区接内壁，基座与外界同温。')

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
