"""Resolve connected copper in physical board coordinates, independently of thermal cells."""
import base64
import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from pcbthermal import copper, memory
from pcbthermal.geometry import points_in_rings


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, low, high, name):
    val = float(value)
    require(math.isfinite(val) and low <= val <= high, f'{name} 应在 {low} 至 {high} 之间')
    return val


def integer(value, low, high, name):
    val = number(value, low, high, name)
    require(val.is_integer(), name + ' 应为整数')
    return int(val)


def encoded(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode('ascii')


def rectangle(row, layers, width, height):
    k = integer(row['layer'], 1, layers, '铜层') - 1
    x = number(row['x_mm'], 0, width, 'X')
    y = number(row['y_mm'], 0, height, 'Y')
    w = number(row.get('w_mm', 0), 0, width, '宽')
    h = number(row.get('h_mm', 0), 0, height, '高')
    require((w == 0) == (h == 0), '区域宽度与高度需同时指定')
    require(min(x-w/2, y-h/2, width-x-w/2, height-y-h/2) >= -1e-8, '选区超出板框')
    return k, x, y, w, h


def configure_manual(problem, cfg):
    b = problem.board
    width, height = b.width * 1000, b.height * 1000
    for rect in cfg.get('rects', []):
        k, x, y, w, h = rectangle(rect, b.layers, width, height)
        require(w > 0, '手动画铜必须输入宽高')
        problem.add_zone(k+1, rect=(x-w/2, y-h/2, x+w/2, y+h/2))
    for array in cfg.get('via_arrays', []):
        nx = integer(array['nx'], 1, 1000, '过孔列数')
        ny = integer(array['ny'], 1, 1000, '过孔行数')
        require(nx * ny + len(problem.vias) <= 10000, '手动过孔数量过大')
        _, x, y, w, h = rectangle(dict(array, layer=1), b.layers, width, height)
        diameter = number(array['diameter_mm'], .01, 20, '钻孔直径')
        require(min(w/nx, h/ny) > diameter, '孔距应大于孔径')
        problem.add_via_array((x-w/2, y-h/2, x+w/2, y+h/2), nx, ny, diameter)


class Topology:
    """Four-neighbour foil islands connected only by drilled, plated barrel rims."""

    def __init__(self, problem, artwork, cfg):
        board = problem.board
        self.problem = problem
        self.layers = board.layers
        self.width, self.height = board.width * 1000, board.height * 1000
        source = copper.CopperSource.of(problem)
        self.pitch = source.pix * 1000 if source else cfg['pixel_mm']
        self.nx = math.ceil(self.width/self.pitch - 1e-8)
        self.ny = math.ceil(self.height/self.pitch - 1e-8)
        if source:
            self.ny, self.nx = source.raster(0).shape
        pixels = self.layers * self.ny * self.nx
        require(pixels * 18 < memory.limit_bytes() and pixels <= 50000000,
                '电气掩膜超出预算，请增大 pixel_mm 或减小模型')
        self.x = (np.arange(self.nx) + .5) * self.pitch
        self.y = self.height - (self.ny - np.arange(self.ny) - .5) * self.pitch
        foil = np.zeros((self.layers, self.ny, self.nx), bool)
        if source:
            for k in range(self.layers):
                foil[k] = source.raster(k)[::-1] >= 128
        elif cfg.get('rects'):
            for rect in cfg['rects']:
                k, x, y, w, h = rectangle(rect, self.layers, self.width, self.height)
                foil[k, self.span(self.y, y, h), self.span(self.x, x, w)] = True
        else:
            foil.fill(True)
        foil[:, self.y < 0] = False
        foil[:, :, self.x > self.width] = False
        rings = board.rings()
        if rings:
            rings_mm = tuple(np.asarray(ring, dtype=float) * 1000.0 for ring in rings)
            for start in range(0, self.ny, 64):
                ys = self.y[start:start+64]
                xx, yy = np.meshgrid(self.x, ys)
                on_board = points_in_rings(xx, yy, rings_mm)
                foil[:, start:start+len(ys)] &= on_board
        for x, y, diameter in artwork.get('non_plated', ()):
            self.drill(foil, x, y, diameter, require_hit=False)
        self.rims = []
        vias = problem.vias
        if vias:
            coords = np.array([(v.x, v.y) for v in vias])
            for a, b in cKDTree(coords).query_pairs(max(v.diameter for v in vias)):
                require(np.linalg.norm(coords[a]-coords[b]) > (vias[a].diameter+vias[b].diameter)/2,
                        '存在重复或相交的过孔，请检查钻孔和手工孔')
        for v in vias:
            require(v.filled or v.diameter > 2*board.via_plating, '孔壁镀铜厚度超过钻孔半径')
            require(v.diameter * 1000 >= 2*self.pitch-1e-9, '电气像素过粗，钻孔直径至少需要 2 格')
            rim = self.drill(foil, v.x*1000, v.y*1000, v.diameter*1000)
            self.rims.append(rim)

        labels = np.empty(foil.shape, np.int32)
        # Faces only: neither diagonal corner touching nor overlap across FR-4 conducts.
        structure = np.zeros((3, 3, 3), bool)
        structure[1] = ndimage.generate_binary_structure(2, 1)
        count = ndimage.label(foil, structure, output=labels)
        self.labels = labels
        self.parent = np.arange(count+1, dtype=np.int32)
        for rim in self.rims:
            adjacent = np.unique(labels[:, rim[0], rim[1]])
            adjacent = adjacent[adjacent > 0]
            if adjacent.size > 1:
                root = self.root(adjacent[0])
                for island in adjacent[1:]:
                    self.parent[self.root(island)] = root
        for n in range(1, count+1):
            self.parent[n] = self.root(n)

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    @staticmethod
    def span(axis, center, width):
        return slice(*np.searchsorted(axis, [center-width/2, center+width/2]))

    def drill(self, foil, x, y, diameter, *, require_hit=True):
        sx = self.span(self.x, x, diameter+4*self.pitch)
        sy = self.span(self.y, y, diameter+4*self.pitch)
        disk = (self.x[sx][None,:]-x)**2 + (self.y[sy][:,None]-y)**2 <= (diameter/2)**2
        if not disk.any():
            if require_hit:
                raise ValueError('钻孔超出板框或分辨率不足')
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
        foil[:, sy, sx] &= ~disk
        iy, ix = np.nonzero(ndimage.binary_dilation(disk) & ~disk)
        return iy+sy.start, ix+sx.start

    def contact(self, port, point=False):
        if 'via_index' in port:
            i = integer(port['via_index'], 0, len(self.rims)-1, '过孔序号')
            k = integer(port['layer'], 1, self.layers, '过孔接触层') - 1
            iy, ix = self.rims[i]
        else:
            k, x, y, w, h = rectangle(port, self.layers, self.width, self.height)
            if w == 0:
                require(point, '求解需要有面积的接触区，或指定 via_index 和层号')
                ix = np.array([np.abs(self.x-x).argmin()])
                iy = np.array([np.abs(self.y-y).argmin()])
                for i, v in enumerate(self.problem.vias):
                    if math.hypot(x-v.x*1000, y-v.y*1000) <= v.diameter*500:
                        iy, ix = self.rims[i]
                        if not self.labels[k, iy, ix].any():
                            for j in range(self.layers):
                                if self.labels[j, iy, ix].any():
                                    k = j
                                    break
                        break
            else:
                sx, sy = self.span(self.x, x, w), self.span(self.y, y, h)
                iy, ix = np.nonzero(self.labels[k, sy, sx])
                iy, ix = iy+sy.start, ix+sx.start
        live = self.labels[k, iy, ix] > 0
        iy, ix = iy[live], ix[live]
        require(ix.size, '选区未命中有效铜面，请检查层号及坐标')
        nets = np.unique(self.parent[self.labels[k, iy, ix]])
        require(nets.size == 1, '选区跨越多个电气网络，请缩小区域')
        return int(nets[0]), (k, iy, ix)

    def select(self, ports, point=False):
        contacts = [self.contact(port, point) for port in ports]
        require(contacts, '至少需要一个选区')
        net = contacts[0][0]
        require(all(n == net for n, _ in contacts), '入口与出口未导通，请检查断线、反焊盘或缺少过孔')
        mask = self.parent[self.labels] == net
        selected = [i for i, (iy, ix) in enumerate(self.rims) if mask[:, iy, ix].any()]
        return mask, [p for _, p in contacts], selected

    def describe(self, mask, selected):
        return dict(shape=list(mask.shape), pitch_mm=self.pitch, origin_mm=[0., self.height-self.ny*self.pitch],
                    via_indices=selected, pixel_count=int(mask.sum()),
                    mask_bits_le=encoded(np.packbits(mask.ravel(), bitorder='little'), 'u1'))
