"""Bounded, lossless display copy of the independent integration meshes."""
import base64
import hashlib

import numpy as np

from pcbthermal import memory


# Bound the aggregate base64 strings, including per-array padding. Keep room
# for the temperature history and artwork in the desktop's 512 MiB save.
_MAX_ENCODED = 32 * 1024**2
_MAX_PER_LAYER = 1_000_000


def _arrays(model):
    if not 1 <= len(model.meshes) <= 12:
        raise ValueError('P3 网格层数无效')
    for k, mesh in enumerate(model.meshes):
        if mesh.curves is not None:
            raise ValueError('当前 P3 网格显示格式不支持解析曲边')
        controls = model.control_xy[k]
        if (not 0 < len(controls) <= len(mesh.xy)
                or len(controls) != model.offsets[k+1]-model.offsets[k]):
            raise ValueError('P3 控制点与分层自由度不一致')
        if not len(mesh.tri)+len(mesh.quad):
            raise ValueError('P3 网格没有可显示单元')
        if max(len(mesh.xy), len(mesh.tri)+len(mesh.quad)) > _MAX_PER_LAYER:
            raise ValueError('P3 单层网格超过 100 万节点或单元')
        # This order is also the per-layer SHA256 input. Only copper layers
        # have geometry. Extra package and enclosure blocks are excluded.
        yield (('xy', mesh.xy, 2, '<f8'), ('tri', mesh.tri, 3, '<u4'),
               ('quad', mesh.quad, 4, '<u4'), ('control_xy', controls, 2, '<f8'))


def _encode(arrays):
    digest = hashlib.sha256()
    data = {}
    vertices = len(arrays[0][1])
    for key, values, width, dtype in arrays:
        if values.shape != (len(values),width):
            raise ValueError('P3 网格数组形状无效')
        if dtype == '<u4':
            if values.dtype.kind not in 'iu' or (values.size and
                    (values.min() < 0 or values.max() >= vertices)):
                raise ValueError('P3 网格单元索引无效')
        elif values.dtype.kind != 'f' or not np.isfinite(values).all():
            raise ValueError('P3 网格坐标无效')
        buf = np.ascontiguousarray(values, dtype=dtype).reshape(-1)
        digest.update(buf)
        data[key] = base64.b64encode(buf).decode('ascii')
    return dict(data, sha256=digest.hexdigest())


def export_mesh(model):
    """Export all solved layers or an explicit omission, never a decimated mesh."""
    header = dict(version=1, encoding='base64-le', units='mm')
    try:
        arrays = tuple(_arrays(model))
        size = sum(4*((len(values)*width*np.dtype(dtype).itemsize+2)//3)
                   for layer in arrays for _,values,width,dtype in layer)
        if size > _MAX_ENCODED:
            raise ValueError('P3 网格显示数据超过 32 MiB，请增大目标间距')
        # Include transient casts, ASCII strings, wide JSON, UTF-8 and IPC
        # copies. No raw copies are retained on the solver model.
        if not memory.check_desktop_growth('p3_display_mesh', 8*size)[0]:
            raise ValueError('P3 网格显示数据超出当前可用内存预算')
        layers = []
        for k, layer in enumerate(arrays):
            mesh = model.meshes[k]
            layers.append(dict(layer=k+1, vertices=len(mesh.xy), controls=len(model.control_xy[k]),
                               triangles=len(mesh.tri), quads=len(mesh.quad), **_encode(layer)))
        return dict(header, available=True, layers=layers)
    except MemoryError:
        reason = 'P3 网格显示数据内存不足'
    except ValueError as exc:
        reason = str(exc)
    return dict(header, available=False, layers=[], reason=reason)
