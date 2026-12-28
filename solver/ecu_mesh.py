"""Geometry and validation for the desktop equivalent-wall ECU model.

All input geometry is in board-local millimetres. Thermal coefficients use SI.
STEP solids provide mass and placement. A user-assigned equivalent thickness
homogenizes holes, ribs and flanges. These are not CAD volume elements.
"""
import math
from dataclasses import dataclass

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError('ECU 外壳 · ' + message)


def number(item, key, lo, hi):
    v = item.get(key)
    require(type(v) in (int, float) and lo <= v <= hi, f'{key} 应在 {lo:g} 到 {hi:g} 范围内')
    return float(v)


def vec(value, n, name):
    require(isinstance(value, (list, tuple)) and len(value) == n and
            all(type(v) in (int, float) and abs(v) <= 1.e7 for v in value), name + ' 数值无效')
    return np.asarray(value, dtype=float)


@dataclass
class Part:
    id: str
    name: str
    role: str
    low: np.ndarray
    high: np.ndarray
    k: float
    thickness: float
    density: float
    cp: float
    volume: float
    nx: int
    ny: int

    @property
    def mass(self):
        return self.density*self.volume

    @property
    def count(self):
        return self.nx*self.ny


def layout(d, board):
    cfg = d.get('ecu')
    require(isinstance(cfg, dict) and cfg.get('enabled') is True and
            (d.get('environment') or {}).get('mode') == 'ecu', '请同时启用 ECU 与匹配的独立外壳边界')
    require(board.layers >= 2, '板面接触要求至少两个铜层')
    require(d.get('mode') == 'load' and not d.get('focus') and d.get('runMode', 'pulse') in ('steady', 'pulse'),
            '请选择实际功率的稳态或单脉冲工况并关闭 Focus 降阶')
    parts = cfg.get('parts')
    require(isinstance(parts, list) and 2 <= len(parts) <= 256, '需选择独立的上盖和底壳')
    offset = vec(cfg.get('offset_mm'), 3, '装配平移')
    ang = cfg.get('rotation_deg')
    require(ang in (0, 90, 180, 270), '只支持绕 Z 轴整 90° 的装配旋转')
    pitch = number(cfg, 'pitch_mm', .25, 100.)
    number(cfg, 'inside', .01, 1.e5)
    number(cfg, 'outside', .01, 1.e5)
    number(cfg, 'base_W_K', 0., 1.e5)
    number(cfg, 'seam_W_K', 0., 1.e5)
    number(cfg, 'air_cm3', 1.e-6, 1.e10)
    ids = set()
    result = []
    for row in parts:
        require(isinstance(row, dict), '零件字段无效')
        uid, role = row.get('id'), row.get('role')
        require(isinstance(uid, str) and 0 < len(uid) <= 128 and uid not in ids, '零件标识重复或缺失')
        ids.add(uid)
        require(role in ('top', 'bottom', 'side', 'reference'), '零件角色无效')
        if role == 'reference':
            continue
        corners = vec(row.get('bounds'), 6, '零件包围盒').reshape(2, 3)
        require(np.all(corners[1] > corners[0]), '包围盒尺寸无效')
        for _ in range(int(ang//90)):
            corners[:, :2] = np.column_stack((-corners[:, 1], corners[:, 0]))
        lo, hi = corners.min(0)+offset, corners.max(0)+offset
        a, b, height = hi-lo
        volume = number(row, 'volume_mm3', 1.e-9, 1.e14)
        require(volume <= a*b*height*1.00001, '零件体积超过包围盒，请检查单位')
        t = number(row, 'wall_mm', .01, 500.)
        if role != 'side':
            require(t <= height+1.e-5, '等效壁厚超过零件高度，请核对安装方向')
            z = hi[2]-t if role == 'top' else -lo[2]-t
            require(z >= d['thick']*.5 - 1.e-6, '等效内壁穿入板厚，请检查上下盖、Z 方向或净空')
            require(lo[0] <= 1.e-5 and lo[1] <= 1.e-5 and
                    hi[0] >= 1000*board.width-1.e-5 and hi[1] >= 1000*board.height-1.e-5,
                    '上盖与底壳投影都需覆盖板框，请重新定位或指定参考件')
        nx, ny = (1, 1) if role == 'side' else (math.ceil(a/pitch), math.ceil(b/pitch))
        result.append(Part(uid, str(row.get('name') or uid)[:128], role, lo, hi,
                           number(row, 'k', .001, 1.e4), t*.001,
                           number(row, 'rho', 1., 1.e5), number(row, 'cp', 1., 1.e5),
                           volume*1.e-9, nx, ny))
    for role in ('top', 'bottom'):
        require(sum(p.role == role for p in result) == 1, '必须各指定一个上盖和底壳')
    require(estimated_nodes(result) <= 50000, '超过 50000 个外壳温度节点，请调大外壳网格间距')
    return result


def estimated_nodes(parts):
    return 1 + sum(2*p.count + (2 if p.role != 'side' else 0) for p in parts)


def board_cells(net):
    """Bounds in mm, in solver order (the FVM origin is the bottom left)."""
    if hasattr(net, 'mesh'):
        m = net.mesh
        lo = m.origin*m.pitch*1000.
        return lo, lo + m.size[:, None]*m.pitch*1000., m.area*1.e6
    x, y = np.meshgrid(np.arange(net.nx), np.arange(net.ny))
    sizes = np.array([net.dx, net.dy])*1000.
    lo = np.column_stack((x.ravel(), y.ravel()))*sizes
    return lo, lo+sizes, (net.cover*net.active).ravel()*sizes.prod()


def tim_masks(net, d):
    """Exact rectangles on a regular board. Reject cropped contacts."""
    lo, hi, areas = board_cells(net)
    masks = np.zeros((2, len(lo)))
    from adaptive.boundaries import contacts
    for _, layer, x, y, w, h, _ in contacts(d, net.problem.board):
        a = np.maximum(np.minimum(hi, [x+w/2, y+h/2])-np.maximum(lo, [x-w/2, y-h/2]), 0.).prod(1)
        require(np.all(a <= areas + 1.e-7), '接触区跨越槽或无效板面')
        masks[int(layer != 0)] += np.divide(a, areas, out=np.zeros_like(a), where=areas > 0)
    require(np.max(masks) <= 1+1.e-7, '接触区重叠或超出板框')
    return tuple(np.minimum(m, 1.).reshape(net.ny, net.nx) for m in masks)


def intersect(lo, hi, areas, rect, plate):
    """Exact board cell × pad × equivalent wall tile intersections in mm².

    Split only intersected cells, never allocate a board by shell dense map.
    """
    x, y, w, h = rect
    start = np.maximum(lo, [x-w/2, y-h/2])
    stop = np.minimum(hi, [x+w/2, y+h/2])
    cells = np.flatnonzero(((stop-start) > 1.e-10).all(1))
    require(len(cells) > 0, '导热垫未接触板面')
    require(np.allclose(areas[cells], (hi[cells]-lo[cells]).prod(1), rtol=1.e-7, atol=1.e-9),
            '接触区覆盖板框裁切单元，请调整接触区或细化板网格')
    start, stop = start[cells], stop[cells]
    origin, delta, shape = plate
    first = np.maximum(0, np.floor((start-origin)/delta).astype(int))
    end = np.minimum(shape, np.ceil((stop-origin)/delta).astype(int))
    count = np.maximum(end-first, 0)
    lengths = count.prod(1)
    total = int(lengths.sum())
    require(0 < total <= 2000000, '接触映射为空或过大，请核对坐标或调粗网格')
    row = np.repeat(np.arange(len(cells)), lengths)
    j = np.arange(total) - np.repeat(np.cumsum(lengths)-lengths, lengths)
    ix = first[row, 0]+j%count[row, 0]
    iy = first[row, 1]+j//count[row, 0]
    corner = origin + np.column_stack((ix, iy))*delta
    area = np.maximum(0., np.minimum(stop[row], corner+delta)-np.maximum(start[row], corner)).prod(1)
    require(math.isclose(area.sum(), w*h, rel_tol=1.e-9, abs_tol=1.e-9), '板壳接触投影面积不守恒')
    good = area > 0.
    return cells[row[good]], (iy*shape[0]+ix)[good], area[good]
