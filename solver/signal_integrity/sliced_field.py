"""Electrostatic sensitivity of one measured interval on a multilayer PCB.

The transverse Laplace problem retains all named foils, guards and through
holes in the window. No axial fields, no magnetic model, no absolute verdict.
All dimensions in mm except the returned C matrices (F/m, then pF).
"""
from math import ceil, sqrt

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import shapely as s
from shapely.errors import GEOSException

from pcbthermal import memory
from .geometry_artwork import artwork, polygons
from si_geometry_extract import extract, _gaps
from si_parasitics import _EPS0


class _Restricted(ValueError):
    pass


def _portions(shape, line):
    """Line.project gives positive distances also for reversed or oblique cuts."""
    if shape.is_empty:
        return
    if shape.geom_type in ('LineString', 'LinearRing'):
        v = s.get_coordinates(shape)
        a, b = sorted(float(line.project(s.Point(p))) for p in (v[0], v[-1]))
        if b-a > 1.e-7:
            yield a, b
    elif hasattr(shape, 'geoms'):
        for part in shape.geoms:
            yield from _portions(part, line)


def _axis(bounds, density, *, focus=None):
    """Resolve both conductor corners without filling remote air uniformly.

    Near the selected gap keep an approximately fixed edge resolution as
    the box widens. Remote copper boundaries are retained at every level.
    """
    x = np.unique(np.round(bounds, 8))
    if len(x) > 125 or not np.all(np.diff(x) >= 1.e-6):
        raise _Restricted('截面边界过密或存在无法分辨的窄缝')
    parts = []
    for a, b in zip(x, x[1:]):
        if focus is None and (a == x[0] or b == x[-1]):
            # One-sided growth from either outer copper face into air.
            n = max(4, ceil(density*np.log1p((b-a)/.009)/1.42))
            offsets = .009*np.expm1(np.linspace(0, np.log1p((b-a)/.009), n+1))
            nodes = b-offsets[::-1] if a == x[0] else a+offsets
            nodes[0] = a
            parts.append(nodes[:-1])
            continue
        scale = 3.
        if focus is not None:
            distance = max(focus[0]-b, a-focus[1], 0.)
            scale = 3. if distance < .55 else 1.35 if distance < 2. else .52
        count = max(2, ceil(density*scale*sqrt(min(b-a, .85)/.25)))
        parts.append(a+(b-a)*.5*(1-np.cos(np.arange(count)*(np.pi/count))))
    return np.concatenate([*parts, x[-1:]])


def _span(axis, a, b):
    lo, hi = np.round([a, b], 8)
    i, j = axis.searchsorted([lo, hi])
    if j >= len(axis) or axis[i] != lo or axis[j] != hi:
        raise _Restricted('网格与铜边未对齐')
    return slice(i, j+1)


def _maxwell(x, z, labels, eps, count):
    """Condense dielectric potentials. Four exterior faces have zero flux."""
    free = labels < 0
    n = int(free.sum())
    if not n or count < 2:
        raise _Restricted('截面介质区或有效导体不足')
    ids = labels.copy()+n
    ids[free] = np.arange(n, dtype=np.int32)
    dx, dz = np.diff(x), np.diff(z)
    # Each face has two adjacent half cells, possibly of different material.
    wx = .5*eps*dz[:, None]/dx
    wz = .5*eps*dx/dz[:, None]
    gx = np.pad(wx, ((1, 0), (0, 0))) + np.pad(wx, ((0, 1), (0, 0)))
    gz = np.pad(wz, ((0, 0), (1, 0))) + np.pad(wz, ((0, 0), (0, 1)))
    a = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
    b = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
    weights = np.r_[gx.ravel(), gz.ravel()]
    keep = a != b
    adj = sp.csr_matrix((weights[keep], (a[keep], b[keep])), shape=(n+count, n+count))
    adj = adj + adj.T
    K = sp.diags(np.asarray(adj.sum(axis=1)).ravel(), format='csr') - adj
    Kff = K[:n, :n].tocsc()
    rhs = -K[:n, n:].toarray()
    potential = splu(Kff, permc_spec='MMD_AT_PLUS_A').solve(rhs)
    residual = np.max(np.abs(Kff @ potential-rhs))/max(1., np.max(abs(rhs)))
    if not (residual <= 1.e-9 and potential.min() >= -1.e-8 and potential.max() <= 1.+1.e-8):
        raise _Restricted('截面电势或真实残差检查失败')
    raw = K[n:, n:].toarray()+K[n:, :n] @ potential
    norm = float(abs(raw).max())
    if not norm > 0.:
        raise _Restricted('截面无可分辨电荷')
    asym = float(abs(raw-raw.T).max()/norm)
    charge = float(abs(raw.sum(axis=1)).max()/norm)
    C = (raw+raw.T)*.5
    if (not max(asym, charge) < 1.e-8 or np.linalg.eigvalsh(C)[0] < -norm*1.e-8
            or (C-np.diag(C.diagonal())).max() > norm*1.e-8):
        raise _Restricted('截面电荷守恒、互易或能量检查失败')
    return C*_EPS0, (asym, charge, float(residual))


def _slice(line, board, via_index, planes, density, air, er):
    intervals, bores = [], []
    boundaries = [0., line.length]
    for k, (tree, names) in enumerate(board['_indexes']):
        for i in tree.query(line, predicate='intersects'):
            for a, b in _portions(tree.geometries[i].intersection(line), line):
                if names[i] is None:
                    raise _Restricted('切片穿过未命名或连通性存疑的铜岛')
                intervals.append((a, b, *planes[k], names[i]))
                boundaries.extend([a, b])
    discs, owners = via_index
    for i in discs.query(line, predicate='intersects'):
        if board.get('_slot_rims') and owners[i] and line.intersection(discs.geometries[i].boundary).length > 1.e-8:
            raise _Restricted('切片与金属化孔壁重合，无法辨认开口两侧')
        for a, b in _portions(discs.geometries[i].intersection(line), line):
            if a < 1.e-7 or line.length-b < 1.e-7:
                raise _Restricted('横向窗口切到钻孔，不能在截断面虚构孔壁')
            if owners[i] is None:
                raise _Restricted('切片经过未确认连接的金属化孔')
            boundaries.extend([a, b])
            bores.append((a, b))
            if owners[i]:
                for pos in (a, b):
                    intervals.append((pos, pos, 0., planes[-1, 1], owners[i]))
    nets = sorted({v[-1] for v in intervals})
    if len(nets) > 24:
        raise _Restricted('局部横截面导体超过 24 个')
    x = _axis(boundaries, density, focus=(air, line.length-air))
    z = _axis([-air, *planes.ravel(), planes[-1, 1]+air], density)
    if x.size*z.size > 32000:
        raise _Restricted('截面超过 32000 个节点，需缩小问题范围或改用独立场求解')
    labels = np.full((z.size, x.size), -1, dtype=np.int32)
    for a, b, lo, hi, name in intervals:
        pos, j = (_span(z, lo, hi), _span(x, a, b)), nets.index(name)
        if np.any((labels[pos] >= 0) & (labels[pos] != j)):
            raise _Restricted('不同网络切片接触，请复核钻孔和铜间隙')
        labels[pos] = j
    mid_z, mid_x = (z[1:]+z[:-1])/2, (x[1:]+x[:-1])/2
    eps = np.ones((len(mid_z), len(mid_x)))
    eps[(mid_z > planes[0, 1]) & (mid_z < planes[-1, 0])] = er
    for a, b in bores:
        eps[:, (mid_x > a) & (mid_x < b)] = 1.
    C, checks = _maxwell(x, z, labels, eps, len(nets))
    return nets, C, checks, labels.size, bool(bores)


def _reduce(C, names, ports, *, loads=None):
    """Ground reference, then choose either V=0 or total Q=0 on neighbours."""
    order = [names.index(p) for p in ports] + [i for i, n in enumerate(names) if n not in ports]
    c = C[np.ix_(order, order)]
    reduced = np.delete(np.delete(c, 2, axis=0), 2, axis=1)
    np.linalg.cholesky(reduced)
    pair = reduced[:2, :2]
    floating = pair
    if len(reduced) > 2:
        free, coupling = reduced[2:, 2:], reduced[2:, :2]
        volts = np.linalg.solve(free, -coupling)
        if not np.max(abs(free @ volts + coupling)) < 1.e-9*abs(reduced).max():
            raise _Restricted('浮空邻网电荷约束未收敛')
        floating = pair + coupling.T @ volts
        np.linalg.cholesky(floating)
    result = dict(grounded=float(-pair[0, 1]), floating=float(-floating[0, 1]))
    if loads is not None:
        loads.update(grounded=float(pair[1, 1]), floating=float(floating[1, 1]))
    if not all(v > 1.e-8*abs(reduced).max() for v in result.values()):
        raise _Restricted('互容小于可分辨范围，不能按零耦合处理')
    return result


def _coverage(board, domain, vias, left, right, lines):
    """Check the whole strip before quadrature, including gaps between cuts.

    Test each connected piece after clipping. Merely checking the set of
    net names would miss a narrow second branch on a well sampled net.
    """
    strip = s.Polygon([*left, *right[::-1]])
    if not domain.covers(strip):
        raise _Restricted('窗口延伸到板边或槽外，需用局部三维场复核')
    samples = s.STRtree(lines)
    counts = dict(copper_pieces=0, bores=0)
    for layer, (tree, names) in enumerate([*board['_indexes'], vias]):
        bore = layer == len(board['_indexes'])
        for j in tree.query(strip, predicate='intersects'):
            for piece in polygons(tree.geometries[j].intersection(strip)):
                if piece.area <= 0.:
                    continue
                if names[j] is None:
                    raise _Restricted('窗口内有未确认的镀孔' if bore else '窗口内有未命名或连通性存疑的铜岛')
                indices = samples.query(piece, predicate='intersects')
                if not any(next(_portions(piece.intersection(lines[i]), lines[i]), None)
                           for i in indices):
                    kind = '钻孔' if bore else f'L{layer+1} 层铜片'
                    raise _Restricted(f'{len(lines)} 个切片漏过{kind}，暂不输出互容，需加密或三维复核')
                counts['bores' if bore else 'copper_pieces'] += 1
    return counts


def _integrate(board, domain, vias, planes, segment, ports, er, cuts, density, margin):
    ea, eb = (np.asarray(segment[key])+board['origin_mm'] for key in ('a_edge_mm', 'b_edge_mm'))
    direction = (eb[0]-ea[0])/segment['gap_mm']
    # Enlarge the whole strip consistently if either side would clip a bore.
    # A clipped interval endpoint is not a conducting barrel wall.
    requested = margin
    tree = vias[0]
    for _ in range(12):
        outside = []
        for edge, outward in ((ea, -direction), (eb, direction)):
            boundary = s.LineString(edge + margin*outward)
            for i in tree.query(boundary, predicate='intersects'):
                xy = s.get_coordinates(tree.geometries[i])
                outside.append(float(np.max((xy-edge[0]) @ outward)))
        if not outside:
            break
        margin = max(outside)+.02
        if margin-requested > 3.:
            raise _Restricted('窗口边界孔槽密集，无法稳定外扩')
    else:
        raise _Restricted('窗口边界连续切孔，请改用三维场复核')
    left, right = ea-margin*direction, eb+margin*direction
    lines = [s.LineString([left[0]+t*(left[1]-left[0]), right[0]+t*(right[1]-right[0])])
             for t in (np.arange(cuts)+.5)/cuts]
    coverage = _coverage(board, domain, vias, left, right, lines)
    total = {}
    checks = np.zeros(3)
    largest = hole_slices = 0
    for line in lines:
        names, C, errors, size, hole = _slice(line, board, vias, planes, density, margin, er)
        if not all(net in names for net in ports):
            raise _Restricted('选定导体或回流网未贯穿各个截面')
        largest = max(largest, size)
        hole_slices += int(hole)
        checks = np.maximum(checks, errors)
        for i, left in enumerate(names):
            for j, right in enumerate(names):
                total[left, right] = total.get((left, right), 0.)+C[i, j]
    # Merge equal potentials FIRST. A floating conductor has zero net charge
    # over the whole interval, not necessarily on each individual cut.
    names = sorted({k[0] for k in total})
    if len(names) > 64:
        raise _Restricted('窗口内网络超过 64 个')
    matrix = np.array([[total.get((a, b), 0.) for b in names] for a in names])
    matrix *= 1.e9*segment['length_mm']/cuts  # F/m times mm to pF
    loads = {}
    return dict(cuts=cuts, density=density, margin_mm=margin, requested_mm=requested, hole_slices=hole_slices,
                coverage=coverage, max_nodes=largest, names=names, matrix_pF=matrix.tolist(),
                cm_pF=_reduce(matrix, names, ports, loads=loads), victim_pF=loads, reciprocity=checks[0],
                charge_imbalance=checks[1], residual=checks[2])


def _study(d, board, segment, ports, er):
    gaps = _gaps(d, len(board['layers']))
    if (not gaps or len(gaps) > 7 or not d.get('edge') or len(gaps) < 1
            or not all(.001 <= v <= 10 for v in gaps)
            or not all(1. <= v <= 500. for v in d['cu'])):
        raise _Restricted('请核对板框、2 至 8 层铜厚和逐层介质厚度')
    if not memory.check_desktop_budget('si_slices', memory.process_rss_bytes()+256*2**20)[0]:
        raise _Restricted('内存预算不足，已跳过局部场试算')
    cu = np.asarray(d['cu'])*.001
    top = np.r_[0., np.cumsum(cu[:-1]+gaps)]
    planes = np.column_stack([top, top+cu])
    _, domain, holes, discs, _ = artwork(d, [])
    # The drill sequence is deterministic. A slot's initial cutter point
    # is not a pad centre and cannot serve as a round-via lookup key.
    if len(holes) != len(board['_drill_owners']):
        raise _Restricted('钻孔和槽壁网络与铜图不匹配')
    vias = s.STRtree(discs), board['_drill_owners']
    margin = max(2., min(10., 6.*float(d['thick'])))
    runs = []
    # Change one variable at a time while keeping the final other two fixed.
    levels = ((16, 4, 1.25), (32, 2, 1.25), (32, 4, .75), (24, 4, 1.25),
              (32, 3, 1.25), (32, 4, 1.), (32, 4, 1.25))
    for n, density, factor in levels:
        import progress
        progress.emit_now(message=f'局部电场截面复核 {len(runs)+1}/{len(levels)}')
        runs.append(_integrate(board, domain, vias, planes, segment, ports, er,
                               n, density, margin*factor))
    if runs[-1]['margin_mm']-runs[-2]['margin_mm'] < .1*margin:
        raise _Restricted('孔区外扩后两档窗口近似重合，不能判断截断误差')
    # Compare the last two levels of each axis, holding the other two fixed.
    change = {name: {key+'_'+k:abs(row[key][k]-v)/v
                     for key in ('cm_pF','victim_pF') for k, v in runs[-1][key].items()}
              for name, row in zip(('slices', 'mesh', 'window'), runs[-4:-1])}
    return runs, change


def analyze(d, board, cfg):
    """Rebuild the measured segment from the active board. Never use submitted copper."""
    index, er, slew = cfg.get('section_index'), cfg.get('er'), cfg.get('slew_V_ns')
    if type(er) not in (int, float) or not 1. <= er <= 30.:
        raise ValueError('请填写统一介电常数假设（1 至 30）')
    if slew is not None and (type(slew) not in (int, float) or not 0. <= slew <= 1.e6):
        raise ValueError('请核对电压变化率幅值 V/ns')
    measured = extract(d, board, cfg)
    if type(index) is not int or not 0 <= index < len(measured['segments']) or not measured['reference']:
        raise ValueError('请指定参考网和当前板图中的平行段')
    segment = measured['segments'][index]
    if cfg.get('edge_mm') != segment['a_edge_mm']:
        raise ValueError('板图或截面已变更，请重新检查网对')
    ports = measured['aggressor'], measured['victim'], measured['reference']
    warnings = [*board.get('warnings', []),
                '仅本段二维切片。镀孔壁按零厚等势面，忽略阻焊、沿线场和端部。未计磁场与共地。',
                '逐档检查窗口内独立铜片和孔是否采到。片内细颈、缺口或局部变宽仍可能欠采样。',
                '两种邻网假设用于敏感性对照，不构成上下界。注入电流按受扰端交流短路估算，不能代替接收电压。']
    result = dict(aggressor=ports[0], victim=ports[1], reference=ports[2], section_index=index,
                  status='review', scope='electrostatic_segment_only', er=er, slew_V_ns=slew, warnings=warnings)
    try:
        runs, change = _study(d, board, segment, ports, er)
        worst = max(v for row in change.values() for v in row.values())
        result.update(change=change, worst_change=worst)
        if worst > .05:
            raise _Restricted('截面网格、切片数或窗口的末两档变化超过 5%，暂不输出互容，需局部三维复核')
    except _Restricted as exc:
        warnings.insert(0, str(exc))
    except (GEOSException, RuntimeError, MemoryError, np.linalg.LinAlgError):
        warnings.insert(0, '几何、矩阵或内存检查未通过，需要独立场复核')
    else:
        result.update(status='sensitivity', runs=runs, cases={
            name:dict(cm_pF=v, victim_pF=runs[-1]['victim_pF'][name],
                      injection_mA=None if slew is None else v*slew)
            for name, v in runs[-1]['cm_pF'].items()})
    return result
