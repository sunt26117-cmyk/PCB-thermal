"""Geometry and validation for the desktop equivalent-wall ECU model.

Board and STEP geometry use their own frames in mm. Thermal coefficients use SI.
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
    # Bounds and tiles use the panel frame. Row vectors in board XY map
    # into that frame by right multiplication (None for aligned grids).
    axes: np.ndarray | None = None
    rim_start: int = 0

    @property
    def mass(self):
        return self.density*self.volume

    @property
    def count(self):
        return self.nx*self.ny


def panel_frame(cfg):
    """Factor Rz Ry Rx into an in-plane rotation and a signed axis permutation."""
    def trig(key, default=None):
        degrees = cfg.get(key, default)
        require(type(degrees) in (int, float) and abs(degrees) < math.inf,
                key + ' 必须是有限角度')
        angle = math.radians(degrees % 360)
        return math.cos(angle), math.sin(angle)

    cx, sx = trig('tilt_x_deg', 0)
    cy, sy = trig('tilt_y_deg', 0)
    cz, sz = trig('rotation_deg')
    rot = (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @
           np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @
           np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))
    n = np.argmax(abs(rot[2]))
    normal = np.eye(3)[n]*np.sign(rot[2, n])
    require(np.max(abs(rot[2]-normal)) <= 1.e-9,
            '等效平板热求解要求上盖和底壳与 PCB 平行，请调整装配倾角')
    if np.max(abs(rot-np.rint(rot))) <= 1.e-15:
        return np.rint(rot), None
    # Keep the panels rectangular even at arbitrary yaw. Snap only the
    # accepted near-parallel normal and normalize its in-plane basis.
    u = np.eye(3)[(n+1) % 3]
    c, s = (rot @ u)[:2]
    axes = np.array([[c, -s], [s, c]]) / math.hypot(c, s)
    return np.array([u, np.cross(normal, u), normal]), axes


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
    permutation, axes = panel_frame(cfg)
    # Start both normalized perimeters at the same CAD corner even when
    # an exact quarter turn switches the fast grid back to board axes.
    normal = np.argmax(abs(permutation[2]))
    ux, uy = permutation[:2, (normal+1) % 3]
    corner = np.argmax([ux, uy, -ux, -uy])
    board_xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * [1000*board.width, 1000*board.height]
    if axes is not None:
        offset[:2] = offset[:2] @ axes
        board_xy = board_xy @ axes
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
        shift = vec(row.get('shift_mm', (0, 0, 0)), 3, '零件平移')
        if role == 'reference':
            continue
        corners = vec(row.get('bounds'), 6, '零件包围盒').reshape(2, 3)
        require(np.all(corners[1] > corners[0]), '包围盒尺寸无效')
        corners = corners @ permutation.T
        a, b, height = abs(corners[1]-corners[0])
        translation = permutation @ shift + offset
        lo, hi = corners.min(0)+translation, corners.max(0)+translation
        volume = number(row, 'volume_mm3', 1.e-9, 1.e14)
        require(volume <= a*b*height*1.00001, '零件体积超过包围盒，请检查单位')
        t = number(row, 'wall_mm', .01, 500.)
        if role != 'side':
            require(t <= height+1.e-5, '等效壁厚超过零件高度，请核对安装方向')
            z = hi[2]-t if role == 'top' else -lo[2]-t
            require(z >= d['thick']*.5 - 1.e-6, '等效内壁穿入板厚，请检查上下盖、Z 方向或净空')
            require(np.all(board_xy >= lo[:2]-1.e-5) and np.all(board_xy <= hi[:2]+1.e-5),
                    '上盖与底壳投影都需覆盖板框，请重新定位或指定参考件')
        nx, ny = (1, 1) if role == 'side' else (math.ceil(a/pitch), math.ceil(b/pitch))
        rim_start = (0, nx, nx+ny, 2*nx+ny)[corner]
        result.append(Part(uid, str(row.get('name') or uid)[:128], role, lo, hi,
                           number(row, 'k', .001, 1.e4), t*.001,
                           number(row, 'rho', 1., 1.e5), number(row, 'cp', 1., 1.e5),
                           volume*1.e-9, nx, ny, axes, rim_start))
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


def rotated_areas(start, stop, axes, row, corner, delta):
    """Clip rotated pad-cell polygons against candidate tiles in bounded batches."""
    import shapely

    area = np.empty(len(row))
    for i in range(0, len(row), 16384):
        batch = slice(i, i+16384)
        a, b = start[row[batch]], stop[row[batch]]
        points = np.where([[False, False], [True, False], [True, True], [False, True]],
                          b[:, None, :], a[:, None, :])
        pieces = shapely.polygons(points @ axes)
        p = corner[batch]
        tiles = shapely.box(*p.T, *(p+delta).T)
        area[batch] = shapely.area(shapely.intersection(pieces, tiles))
    return area


class MixedContacts:
    """One-shot sparse integration of PCB element x TIM x wall tile areas."""
    def __init__(self, heat):
        from adaptive.hybrid_mesh import element_geometry
        from adaptive.mixed_backend import _budget
        import shapely
        self.mean = heat.mean
        _budget('step_contact_index', 1024*self.mean.shape[0])
        self.tree = shapely.STRtree(element_geometry(heat.integration_mesh))

    def project(self, rect, plate, axes):
        import shapely
        from scipy import sparse
        from adaptive.mixed_backend import _budget
        x, y, w, h = rect
        low = np.array([[x-w/2, y-h/2]])
        high = low + [w, h]
        # Enumerate just the tiles under this pad, including oblique cases.
        _, ids, reference = intersect(low, high, np.array([w*h]), rect, plate, axes)
        origin, delta, shape = plate
        corner = origin + np.column_stack((ids % shape[0], ids // shape[0])) * delta
        vertices = corner[:, None] + np.array([[0,0],[1,0],[1,1],[0,1]])*delta
        if axes is not None:
            vertices = vertices @ axes.T
        tiles = shapely.intersection(shapely.polygons(vertices), shapely.box(*low[0], *high[0]))
        # Limit candidate pairs before the GEOS tree allocates its result.
        count = 0
        pairs = []
        batch_size = max(1, 2000000 // self.mean.shape[0])
        for first in range(0, len(tiles), batch_size):
            pair = self.tree.query(tiles[first:first+batch_size])
            count += pair.shape[1]
            require(count <= 2000000, '板壳混合网格接触映射过大')
            pair[0] += first
            pairs.append(pair)
        require(count > 0, '导热垫未接触板面')
        _budget('step_contact', 256*count + 32*sum(self.mean.shape))
        rows, elems = np.concatenate(pairs, axis=1)
        del pairs
        area = np.empty(len(rows))
        for start in range(0, len(rows), 32768):
            batch = slice(start, start+32768)
            pieces = shapely.intersection(tiles[rows[batch]], self.tree.geometries[elems[batch]])
            area[batch] = shapely.area(pieces)
        # Same P1/Q1 lumping (including sliver constraints) as the pad
        # diagonal being replaced. Never normalize a missing piece of board.
        overlap = sparse.csr_matrix((area, (rows, elems)), shape=(len(ids), self.mean.shape[0]))
        overlap.eliminate_zeros()
        projected = (overlap @ self.mean).tocoo()
        require(np.all(projected.data >= 0.) and
                np.allclose(np.bincount(projected.row, projected.data, minlength=len(ids)),
                            reference, rtol=1.e-9, atol=1.e-9),
                '导热垫跨越板外或孔槽，板壳投影面积不守恒')
        return projected.col, ids[projected.row], projected.data


def intersect(lo, hi, areas, rect, plate, axes=None):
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
    low, high = start, stop
    if axes is not None:
        # Project the extrema only to enumerate candidates. A rotated
        # bounding box is never used as the contact area.
        pos, neg = np.maximum(axes, 0.), np.minimum(axes, 0.)
        low = start @ pos + stop @ neg
        high = stop @ pos + start @ neg
    first = np.maximum(0, np.floor((low-origin)/delta).astype(int))
    end = np.minimum(shape, np.ceil((high-origin)/delta).astype(int))
    count = np.maximum(end-first, 0)
    lengths = count.prod(1)
    total = int(lengths.sum())
    require(0 < total <= 2000000, '接触映射为空或过大，请核对坐标或调粗网格')
    row = np.repeat(np.arange(len(cells)), lengths)
    j = np.arange(total) - np.repeat(np.cumsum(lengths)-lengths, lengths)
    ix = first[row, 0]+j%count[row, 0]
    iy = first[row, 1]+j//count[row, 0]
    corner = origin + np.column_stack((ix, iy))*delta
    if axes is None:
        area = np.maximum(0., np.minimum(stop[row], corner+delta)-np.maximum(start[row], corner)).prod(1)
    else:
        area = rotated_areas(start, stop, axes, row, corner, delta)
    require(math.isclose(area.sum(), w*h, rel_tol=1.e-9, abs_tol=1.e-9), '板壳接触投影面积不守恒')
    good = area > 0.
    return cells[row[good]], (iy*shape[0]+ix)[good], area[good]
