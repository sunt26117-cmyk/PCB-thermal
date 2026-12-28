"""One heat source, multiple disjoint solder contacts on its mounting layer.

Prepare a unit-power column once. With a Cauer ladder it is the relative
distribution of the terminal conductance, not a prescribed split of watts.
All public dimensions and area calculations here are in mm and mm².
"""
import re
import numpy as np
from pcbthermal import copper
from port_area import contact


def _positive(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and 0 < value <= np.finfo(float).max and np.isfinite(1.0 / value))


def path_nodes(data):
    """Validate independent branches, count only junction and storage nodes."""
    models = data.get('packagePaths', {})
    if not isinstance(models, dict):
        raise ValueError('多热路封装格式无效')
    if not models:
        return 0
    if models.keys() & (data.get('packages') or {}).keys():
        raise ValueError('同一器件不能同时启用单路 Cauer 和多热路封装')
    groups = data.get('sourcePads') or {}
    if not isinstance(groups, dict) or models.keys() - groups.keys():
        raise ValueError('多热路封装缺少对应的焊盘组')
    count = len(models)
    for name, model in models.items():
        if (not isinstance(model, dict) or model.keys() != {'junction_J_K', 'paths'}
                or not _positive(model['junction_J_K'])):
            raise ValueError(f'{name} 需要唯一的正结热容 junction_J_K 和支路 paths')
        paths = model['paths']
        if not isinstance(paths, dict) or not 1 <= len(paths) <= 32:
            raise ValueError(f'{name} 需定义 1 至 32 条封装热路')
        for label, path in paths.items():
            if (not isinstance(label,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,23}',label)
                    or not isinstance(path,dict) or path.keys() - {'r_K_W', 'stages'}
                    or not _positive(path.get('r_K_W'))):
                raise ValueError(f'{name} 热路名称或末级热阻 r_K_W 无效')
            stages = path.get('stages', [])
            if (not isinstance(stages,list) or len(stages)>11
                    or any(not isinstance(s,(list,tuple)) or len(s)!=2
                           or not all(_positive(v) for v in s) for s in stages)):
                raise ValueError(f'{name} {label} 中间级应为不超过 11 组正热阻与正热容')
            count += len(stages)
    return count


def mark_envelopes(problem, data, *, local=False):
    groups = data.get('sourcePads', {})
    if not isinstance(groups, dict):
        raise ValueError('多焊盘热源格式无效')
    if not local and groups.keys() - {h.name for h in problem.heaters}:
        raise ValueError('焊盘组缺少对应的器件热源，请检查位号')
    path_nodes(data)
    # The box is for selection and mesh refinement, never a copper contact
    # across the spaces between pins. Via rim contact comes from board copper.
    problem.pad_envelopes = frozenset(groups)


def _rectangles(name, pads, width, height):
    if not isinstance(pads, list) or not 1 <= len(pads) <= 256:
        raise ValueError(name+' 需选择 1 至 256 个焊盘')
    manual = any(isinstance(p, dict) and 'weight' in p for p in pads)
    boxes = []
    for i, pad in enumerate(pads, 1):
        try:
            x, y, w, h = [float(pad[k]) for k in ('dx', 'dy', 'w', 'h')]
            value = float(pad['weight']) if manual else 1.
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(name+' 焊盘需提供相对中心、尺寸和统一的权重模式') from exc
        if (not np.isfinite([x, y, w, h, value]).all() or min(w, h) <= 0 or value < 0
                or 2*abs(x)+w > width+1e-7 or 2*abs(y)+h > height+1e-7):
            raise ValueError(f'{name} 焊盘 {i} 超出热源包络或参数无效')
        if value == 0:
            continue
        if any(abs(x-u) < .5*(w+a)-1e-8 and abs(y-v) < .5*(h+b)-1e-8
               for u,v,a,b in boxes):
            raise ValueError(name+' 焊盘存在重叠，请合并或重新选择')
        boxes.append((x,y,w,h))
        yield i, x, y, w, h, value if manual else None


def _open_cores(problem, left, bottom, right, top):
    """Inner unfilled drill only. A filled core is not treated as an open hole."""
    holes = []
    for via in problem.vias:
        if via.filled or via.fill_k > 0:
            continue
        x, y = via.x*1000, via.y*1000
        radius = (via.diameter*.5-problem.board.via_plating)*1000
        if radius > 0 and (max(left-x, x-right, 0.)**2 + max(bottom-y, y-top, 0.)**2 < radius**2):
            import shapely
            holes.append(shapely.Point(x, y).buffer(radius, quad_segs=32))
    return shapely.union_all(holes) if holes else None


def _masked_hole_area(holes, low, high, mask, pitch, height):
    """Integral of imported pixel coverage inside the holes, clipped per contact cell."""
    import shapely
    result = np.zeros(len(low))
    boxes = shapely.box(low[:,0], low[:,1], high[:,0], high[:,1])
    for i in np.flatnonzero(shapely.intersects(boxes, holes)):
        cut = shapely.intersection(boxes[i], holes)
        if not cut.area:
            continue
        l,b,r,t = cut.bounds
        u = max(0, int(l/pitch))
        v = max(0, int((height-t)/pitch))
        block = mask[v:int(np.ceil((height-b)/pitch)),u:int(np.ceil(r/pitch))]
        if block.size and block.min() == block.max():
            result[i] = cut.area*(float(block[0,0])/255.)
            continue
        for start in range(0,block.size,8192):
            idx = np.arange(start,min(start+8192,block.size))
            row,col = np.divmod(idx,block.shape[1])
            x = (col+u)*pitch
            y = height-(row+v)*pitch
            pix = shapely.box(x,y-pitch,x+pitch,y)
            result[i] += float(shapely.area(shapely.intersection(pix,cut)) @ (block[row,col]/255.))
    return result


def apply_pads(net, rows, data, unit, info=None):
    groups = data.get('sourcePads') or {}
    single = bool(rows and data.get('copperOnly') and hasattr(net, 'mesh'))
    if not groups and not single:
        return
    board = net.problem.board
    width, height = board.width*1000, board.height*1000
    adaptive = hasattr(net, 'mesh')
    source = copper.resolve(None, net.problem)
    if adaptive:
        from adaptive.projection import _raster_overlap
        mesh = net.mesh
        lo = mesh.origin*mesh.pitch*1000
        hi = lo + mesh.size[:, None]*mesh.pitch*1000
        stride = len(mesh.size)
    else:
        stride = net.nx*net.ny
        dx, dy = width/net.nx, height/net.ny
    masks, regions = {}, {}
    net.path_contacts = {}
    for j, (name, layer, cx, cy, a, b, *_rest) in enumerate(rows):
        k = int(layer)-1
        implicit = name not in groups
        if implicit and not (single and source is not None and k in source.layers):
            continue
        pads = [dict(dx=0., dy=0., w=a, h=b)] if implicit else groups[name]
        if source is not None and k in source.layers:
            if k not in masks:
                masks[k] = source.raster(k)
        elif k not in regions:
            import shapely
            regions[k] = shapely.union_all([shapely.Polygon(z.polygon*1000)
                                             for z in net.problem.zones if z.layer==k and z.fill>0])
        entries = []
        model = data.get('packagePaths', {}).get(name)
        paths = {key: [] for key in model['paths']} if model else {}
        if not implicit:
            unit[:,j] = 0.
        target = unit[k*stride:(k+1)*stride,j]
        for i, ox, oy, w, h, weight in _rectangles(name, pads, a, b):
            x, y = cx+ox, cy+oy
            left, bottom, right, top = x-w/2, y-h/2, x+w/2, y+h/2
            cores = _open_cores(net.problem, left,bottom,right,top)
            if adaptive:
                ids = np.flatnonzero((hi[:,0]>left)&(lo[:,0]<right)&(hi[:,1]>bottom)&(lo[:,1]<top))
                low = np.maximum(lo[ids], [left,bottom])
                high = np.minimum(hi[ids], [right,top])
                if k in masks:
                    area = np.zeros(len(ids))
                    _raster_overlap(masks[k], low, high, height, source.pix*1000, area)
            elif k in masks:
                mat = contact(masks[k],source.pix*1000,width,height,net.nx,net.ny,x,y,w,h)
                mat *= net.active & (net.fill[k]>0)
                ids = np.flatnonzero(mat)
                area = mat.ravel()[ids]
                if cores is not None:
                    origin = np.column_stack((ids%net.nx*dx,ids//net.nx*dy))
                    low = np.maximum(origin,[left,bottom])
                    high = np.minimum(origin+[dx,dy],[right,top])
            else:
                ix = np.arange(max(0,int(left/dx)),min(net.nx,int(np.ceil(right/dx))))
                iy = np.arange(max(0,int(bottom/dy)),min(net.ny,int(np.ceil(top/dy))))
                ids = (iy[:,None]*net.nx + ix).ravel()
                ids = ids[net.active.ravel()[ids]]
                origin = np.column_stack((ids%net.nx*dx,ids//net.nx*dy))
                low = np.maximum(origin, [left,bottom])
                high = np.minimum(origin+[dx,dy], [right,top])
            if k not in masks:
                tiles = shapely.box(low[:,0],low[:,1],high[:,0],high[:,1])
                region = regions[k] if cores is None else shapely.difference(regions[k], cores)
                area = shapely.area(shapely.intersection(tiles,region))
            elif cores is not None:
                removed = _masked_hole_area(cores,low,high,masks[k],source.pix*1000,height)
                area = np.maximum(0.,area-removed)
            size = float(area.sum())
            if implicit and np.isfinite(size):
                # Match ordinary board heaters. Tiny incidental contact must
                # not absorb all the power. Explicit pad groups stay strict.
                fraction = size/(a*b)
                use_contact = size > 1e-12 and fraction > .01
                if info is not None:
                    port = info['ports'][j]
                    port.update(raw=fraction, fill=fraction, copperOnly=use_contact)
                if not use_contact:
                    if info is not None:
                        msg = f'有效铜面覆盖 {fraction:.3%}（不超过 1%），已按热源矩形面积分配功率'
                        port['warnings'].append(msg)
                        info.setdefault('notes', []).append(name+' '+msg)
                    break
                target[:] = 0.
                target[ids] = area/size
                if info is not None:
                    port['cells'] = int(np.count_nonzero(area))
                break
            if not np.isfinite(size) or size <= 1e-12:
                raise ValueError(f'{name} 焊盘 {i} 未命中有效铜面，请核对层号或坐标')
            factor = size if weight is None else weight
            target[ids] += area*(factor/size)
            entries.append(dict(index=i,x_mm=x,y_mm=y,area_mm2=size,share=factor))
            pad = groups[name][i-1]
            if paths:
                key = pad.get('path')
                if not isinstance(key,str) or key not in paths:
                    raise ValueError(f'{name} 焊盘 {i} 未匹配到有效的封装热路')
                entries[-1]['path'] = key
                hit = area > 0
                paths[key].append((ids[hit]+k*stride, area[hit]/size, entries[-1]))
            elif 'path' in pad:
                raise ValueError(f'{name} 焊盘含热路标识但未定义多热路封装')
        if implicit:
            continue
        total = sum(e['share'] for e in entries)
        if not np.isfinite(total) or total <= 0:
            raise ValueError(name+' 参与注热的焊盘权重之和须大于零')
        target /= total
        if not np.isclose(target.sum(),1.,rtol=0.,atol=1e-12):
            raise ValueError(name+' 多焊盘投影不守恒')
        if paths:
            # Keep coincident leaf addresses across paths. The summed column
            # cannot reconstruct two independent contacts on the same leaf.
            contacts = net.path_contacts[name] = {}
            for key, pieces in paths.items():
                if not pieces:
                    raise ValueError(f'{name} 热路 {key} 缺少参与导热的焊盘')
                subtotal = sum(e['share'] for _,_,e in pieces)
                for _,_,e in pieces:
                    e['share'] /= subtotal
                idx = np.concatenate([i for i,_,_ in pieces])
                weights = np.concatenate([a*e['share'] for _,a,e in pieces])
                if not np.isclose(weights.sum(),1.,rtol=0.,atol=1e-12):
                    raise ValueError(f'{name} 热路 {key} 投影不守恒')
                contacts[key] = (idx, weights)
        else:
            for e in entries:
                e['share'] /= total
        if info is not None:
            port = info['ports'][j]
            port.update(pad_shares=entries, copperOnly=True,
                        pad_mode='paths' if paths else
                        'conductance' if name in (data.get('packages') or {}) else 'power')


class PathFlows:
    """Signed board-end flux sampled only at accepted outer step endpoints."""
    def __init__(self, net, ambient, ports, transform=None):
        self.ambient = ambient
        self.rows = []
        for name, terminals in net.path_terminals.items():
            port = next(p for p in ports if p['name'] == name and p['role'] == 'source')
            port['pad_paths'] = []
            for label, (node, r) in terminals.items():
                idx, weights = net.path_contacts[name][label]
                row = dict(path=label)
                port['pad_paths'].append(row)
                if transform is not None:
                    # Only the requested rows of the focus basis are needed.
                    idx = transform[idx,:]
                    node = transform.getrow(node)
                self.rows.append((row, node, r, idx, weights))

    def sample(self, x, t=None):
        for row, node, r, idx, weights in self.rows:
            if isinstance(node,int):
                pad, end = float(weights @ x[idx]), float(x[node])
            else:
                pad, end = float(weights @ (idx @ x)), float((node @ x)[0])
            watts = (end-pad)/r
            row.update(end_W=watts, end_pad_C=self.ambient+pad, end_node_C=self.ambient+end)
            if 'min_W' not in row or watts < row['min_W']:
                row.update(min_W=watts, min_s=t)
            if 'max_W' not in row or watts > row['max_W']:
                row.update(max_W=watts, max_s=t)
