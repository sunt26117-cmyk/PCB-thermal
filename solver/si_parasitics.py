"""Quasi-static external coupling of one verified pair of outer microstrips.

The geometry extractor is the sole source of segment records. Never infer
port polarity or trace current from artwork direction or a phase current.
Finite-thickness perfect conductors, uncoated isotropic substrate, air above,
and one ideal adjacent return plane. No end, via or circuit contributions.
"""
import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from pcbthermal import memory


_EPS0 = 8.8541878188e-12  # F/m
_C0 = 299792458.          # m/s
_MAX_NODES = 24000
_TOL = .05


class _Unavailable(ValueError):
    """An unresolved physical or numerical condition, never a zero coupling."""


def _valid(x, lo, hi):
    return type(x) in (int, float) and lo <= x <= hi


def _axis(a, b, level):
    """Include exact interfaces and concentrate edge nodes at copper corners."""
    count = max(3, math.ceil(level*math.sqrt(b-a)))
    return a + (b-a)*(.5-.5*np.cos(np.arange(count+1)*np.pi/count))


def _outer(step, level, radius):
    """Growing intervals with fixed inner nodes during the window sweep."""
    rate = 2.5 / level
    count = math.ceil(math.log1p(radius*rate/step) / math.log1p(rate))
    dist = step*np.expm1(np.arange(1, count+1)*math.log1p(rate))/rate
    if count > 1 and radius-dist[-2] < .25*(dist[-1]-dist[-2]):
        dist = dist[:-1]
    dist[-1] = radius
    return dist


def _grid(a, b, gap, t, level, radius):
    # In units of the dielectric spacing h. A 2-D capacitance per length
    # is scale invariant. t=0 is used only for the thin-strip benchmark.
    step = min(1., a, b, gap, math.sqrt(t) if t else 1.) / level**2
    far = _outer(step, level, radius)
    xa, xgap, xb = _axis(0., a, level), _axis(a, a+gap, level), _axis(a+gap, a+gap+b, level)
    x = np.concatenate((-far[::-1], xa, xgap[1:], xb[1:], a+gap+b+far))
    substrate = _axis(0., 1., level)
    copper = _axis(1., 1.+t, level)[1:] if t else np.empty(0)
    y = np.concatenate((substrate, copper, 1.+t+far))
    count = len(x)*len(y)
    if count > _MAX_NODES:
        raise _Unavailable('截面网格超过 24000 节点上限，需单独场求解')
    # Include a fixed allowance for first-use native library workspaces and
    # virtual commit as well as node storage and sparse direct factorisation.
    reserve = memory.process_rss_bytes() + 128*1024**2 + 4096*count
    if not memory.check_desktop_budget('si_cross_section', reserve)[0]:
        raise _Unavailable('可用内存不足，未进行截面求解')
    # Fixed zero potential on the bottom plane and the distant truncation.
    ids = np.full((len(y), len(x)), -1, dtype=np.int32)
    ids[[0, -1], :] = 2
    ids[:, [0, -1]] = 2
    ys = slice(len(substrate)-1, len(substrate)+len(copper))
    ids[ys, len(far):len(far)+len(xa)] = 0
    start = len(far)+len(xa)+len(xgap)-2
    ids[ys, start:start+len(xb)] = 1
    free = ids < 0
    n = np.count_nonzero(free)
    ids[~free] += n
    ids[free] = np.arange(n, dtype=np.int32)
    return x, y, ids, n


def _dual(v):
    return .5*(np.r_[0., v] + np.r_[v, 0.])


def _capacitance(grid, er):
    """Two unit-potential excitations. Return the Maxwell matrix in F/m."""
    x, y, ids, n = grid
    dx, dy = np.diff(x), np.diff(y)
    eps = np.where(y[1:] <= 1., er, 1.)
    # Integrated flux through dual faces. A horizontal edge on the interface
    # carries parallel dielectric and air contributions, weighted by half-cells.
    gx = _dual(eps*dy)[:, None] / dx
    gy = (eps/dy)[:, None] * _dual(dx)
    i = np.concatenate((ids[:, :-1].ravel(), ids[:-1, :].ravel()))
    j = np.concatenate((ids[:, 1:].ravel(), ids[1:, :].ravel()))
    g = np.concatenate((gx.ravel(), gy.ravel()))
    mask = i != j
    adj = sp.csr_matrix((g[mask], (i[mask], j[mask])), shape=(n+3, n+3))
    adj = adj + adj.T
    K = sp.diags(np.asarray(adj.sum(axis=1)).ravel(), format='csr') - adj
    Kff = K[:n, :n].tocsc()
    rhs = -K[:n, n:n+2].toarray()
    phi = splu(Kff, permc_spec='MMD_AT_PLUS_A').solve(rhs)
    residual = np.max(abs(Kff @ phi - rhs)) / max(1., np.max(abs(rhs)))
    if not residual <= 1.e-9 or not (phi.min() >= -1.e-9 and phi.max() <= 1.+1.e-9):
        raise _Unavailable('截面电势残差或边界值校验失败')
    raw = K[n:n+2, n:n+2].toarray() + K[n:n+2, :n] @ phi
    # Test reciprocity on the small mutual terms before symmetrising.
    diff = abs(raw[0, 1]-raw[1, 0]) / max(abs(raw[0, 1]), abs(raw[1, 0]), 1.e-30)
    C = .5*(raw + raw.T)
    if (not diff <= 1.e-6 or not np.all(C.sum(axis=1) > 0.)
            or not -C[0, 1] > 1.e-9*max(C[0, 0], C[1, 1])):
        raise _Unavailable('互容低于数值分辨率或电容矩阵未通过互易与正定校验')
    return C*_EPS0, float(diff)


def _section(a, b, gap, t, er, level, radius):
    grid = _grid(a, b, gap, t, level, radius)
    air, err0 = _capacitance(grid, 1.)
    C, err = _capacitance(grid, er) if er != 1. else (air, err0)
    # PEC, nonmagnetic quasi-TEM external inductance, in H/m.
    L = np.linalg.inv(air) / _C0**2
    if not 0. < L[0, 1] < math.sqrt(L[0, 0]*L[1, 1]):
        raise _Unavailable('外部电感矩阵未通过耦合界限校验')
    return C, L, dict(level=level, radius_h=radius, nodes=grid[2].size,
                      reciprocity=max(err0, err), cm_pF_m=float(-C[0, 1]*1.e12),
                      m_abs_nH_m=float(L[0, 1]*1.e9))


def _converged(a, b, gap, t, er):
    # Three levels and three windows, sharing the final solve.
    unit = max(1., gap/2, a/2, b/2)
    runs = []
    for level, radius in ((6, 32), (9, 32), (13, 8), (13, 16), (13, 32)):
        C, L, row = _section(a, b, gap, t, er, level, radius*unit)
        runs.append(row)
    changes = {}
    for name, other in (('mesh', runs[1]), ('window', runs[3])):
        changes[name] = {k: abs(other[k]/runs[-1][k]-1.)
                         for k in ('cm_pF_m', 'm_abs_nH_m')}
    if any(v > _TOL for step in changes.values() for v in step.values()):
        raise _Unavailable('互容或互感的网格细化、外域扩张变化超过 5%，需进一步场求解')
    return dict(runs=runs, relative_change=changes, c_pF_m=(C*1.e12).tolist(),
                l_same_direction_nH_m=(L*1.e9).tolist())


def _stack(d, segment):
    cu, gaps, thick = d.get('cu'), d.get('gaps'), d.get('thick')
    if (not isinstance(cu, list) or not 2 <= len(cu) <= 32
            or not all(_valid(v, 1., 500.) for v in cu)
            or not isinstance(gaps, list) or len(gaps) != len(cu)-1
            or not all(_valid(v, .001, 10.) for v in gaps)
            or not _valid(thick, .1, 10.) or abs(.001*sum(cu)+sum(gaps)-thick) >= .0005
            or ('files' in d and (not isinstance(d['files'], list) or len(d['files']) != len(cu)))):
        raise _Unavailable('请填写与板层及总厚匹配的铜厚 μm 和每层介质厚度 mm')
    k, ref = segment.get('layer'), segment.get('reference_layer')
    if (type(k) is not int or type(ref) is not int
            or (k, ref) not in ((0, 1), (len(cu)-1, len(cu)-2))):
        raise _Unavailable('仅支持外层双线与其相邻的连续参考面')
    return cu[k]*.001, gaps[min(k, ref)]


def extract_segment(d, segment, *, er=None, direction=None, stack_confirmed=False):
    """Estimate a verified segment only. Signed M needs an explicit port convention.

    d uses the SI board schema. er is the relative permittivity of this
    particular gap. direction is +1 for parallel positive port directions,
    -1 for antiparallel, None for unknown. No current or voltage is inferred.
    """
    missing = []
    result = dict(status='unsupported', confidence='none', cm_pF=None, m_abs_nH=None,
                  m_nH=None, missing=missing, warnings=[], detail=None)
    if not isinstance(d, dict) or not isinstance(segment, dict):
        missing.append('需提供板叠层与已核实的平行线段')
        return result
    if (segment.get('grade') != 'uniform' or segment.get('restricted') or segment.get('reasons')
            or segment.get('between') or segment.get('unnamed_fraction')
            or segment.get('reference_continuous') is not True):
        missing.append('需两段等截面直线、连续参考面且无旁铜或过孔干扰')
    if stack_confirmed is not True:
        missing.append('请确认实际叠层和相邻参考面')
    if not _valid(er, 1., 30.):
        missing.append('请提供该层间介质在目标频段的相对介电常数 Dk（1 至 30）')
    if direction is not None and (type(direction) not in (int, float) or direction not in (-1, 1)):
        missing.append('互感方向须为 +1、−1 或未指定')
    try:
        copper, h = _stack(d, segment)
    except _Unavailable as exc:
        missing.append(str(exc))
        return result
    margin = segment.get('reference_margin_mm')
    if not _valid(margin, 3*h-1.e-9, 1.e4):
        missing.append('参考面须在两侧各连续延伸至少三倍介质厚度')
    a, b, gap, length = (segment.get(key) for key in
                         ('width_a_mm', 'width_b_mm', 'gap_mm', 'length_mm'))
    if not all(_valid(v, 1.e-5, 1.e4) for v in (a, b, gap, length)):
        missing.append('请核对两根线宽、铜边净间距和有效平行长度')
    if missing:
        return result
    span = max(a, b, gap, h, copper)
    if length < 5*span:
        missing.append('平行段不足最大横向特征尺寸的五倍，需考虑端部三维场')
    if (min(a, b, gap) < .02*h or max(a, b, gap) > 12*h
            or not .0001 <= copper/h <= 2.):
        missing.append('线宽、间距或铜厚与介质厚度之比超出截面求解范围')
    if missing:
        return result
    try:
        detail = _converged(a/h, b/h, gap/h, copper/h, er)
    except _Unavailable as exc:
        missing.append(str(exc))
        return result
    except (RuntimeError, np.linalg.LinAlgError, MemoryError):
        missing.append('截面线性求解失败，需复核网格和内存')
        return result
    detail.update(height_mm=h, copper_um=1000*copper, er=er, direction=direction,
                  model='quasi_tem_bare_microstrip_2d')
    last = detail['runs'][-1]
    cm, mutual = last['cm_pF_m']*length*.001, last['m_abs_nH_m']*length*.001
    worst = max(v for step in detail['relative_change'].values() for v in step.values())
    confidence = 'medium' if length >= 10*span and worst <= .02 else 'low'
    result.update(status='estimated', confidence=confidence, cm_pF=cm,
                  m_abs_nH=mutual, m_nH=None if direction is None else direction*mutual,
                  detail=detail)
    result['warnings'].append('仅估算该段裸微带的准静态耦合，按理想连续参考面回流。'
                              '未计阻焊、端部、过孔、损耗、板外回路和分支电流。')
    if direction is None:
        missing.append('需确认两条支路的正向及参考回路，当前只提供互感幅值')
    return result
