"""Thermal terminals for disconnected copper patches in one Gerber window cell."""
from types import SimpleNamespace

import numpy as np
from scipy import sparse as sp

from pcbthermal import memory, viawell
from pcbthermal.raster_topology import label_foil

MAX_PATCHES = 16


def patches(mesh):
    """Find *local* components. A trace can leave and re-enter the same cell."""
    rt = mesh.raster_topology
    if rt is None:
        return {}
    ny, nx = mesh.shape
    n = round(mesh.pitch[0]*1000/rt.pitch)
    if (n < 2 or n > 16 or (rt.ny, rt.nx) != (ny*n, nx*n)
            or not np.allclose(mesh.pitch*1000, n*rt.pitch, atol=1e-10, rtol=1e-10)):
        if mesh.residual_multi_island:
            raise ValueError('多铜岛需要每格 2 至 16 个等距且对齐的 Gerber 像素')
        return {}
    x, y = mesh.origin.T
    ids = np.flatnonzero(mesh.size == 1)
    found = {}
    for layer in rt.source_layers:
        # Cutting the label plane at cell boundaries avoids a Python flood
        # fill per cell. Original edge cuts remain in force inside every box.
        bx = rt.blocked_x[layer:layer+1].copy()
        by = rt.blocked_y[layer:layer+1].copy()
        bx[:, :, n-1::n] = by[:, n-1::n, :] = True
        plane, _ = label_foil(rt.foil[layer:layer+1], bx, by)
        labels = plane[0].reshape(ny, n, nx, n).transpose(0, 2, 1, 3)
        hi = labels.max(axis=(2, 3))
        lo = labels.min(axis=(2, 3), where=labels > 0, initial=np.iinfo(labels.dtype).max)
        mixed = hi > lo
        selected = ids[mixed[y[ids], x[ids]]]
        if len(selected) != mixed.sum() and mesh.cover is None:
            raise ValueError('铜岛横跨未保护的合并单元')
        for leaf in selected:
            group = labels[y[leaf], x[leaf]]
            if mesh.cover is not None and mesh.cover[leaf] < 1.:
                raise ValueError('多铜岛触及非整格板边')
            positive = np.unique(group[group > 0])
            if len(positive) > MAX_PATCHES:
                raise ValueError(f'单元内铜岛超过 {MAX_PATCHES} 个，需缩小步长')
            found[layer, leaf] = np.searchsorted(np.r_[0, positive], group).astype(np.uint8)
    if mesh.residual_multi_island > len({i for _, i in found}):
        raise ValueError('多个铜岛未在最细层分离')
    return found


def _terminals(group, bare, metal):
    """Eliminate resin pixels between isothermal Cu patches with insulated sides.

    The harmonic extension maps a terminal field to all pixels. Its transpose
    conservatively partitions cell loads. Off-diagonal entries of the Schur
    complement give the finite *dielectric* links across the gaps.
    """
    n, count = len(group), int(group.max())
    index = np.arange(n*n).reshape(n, n)
    a = np.r_[index[:-1].ravel(), index[:, :-1].ravel()]
    b = np.r_[index[1:].ravel(), index[:, 1:].ravel()]
    labels = group.ravel()
    resin = labels == 0
    # Adjacent different labels imply a blocked Cu-Cu edge. Only the
    # underlying laminate can conduct there. Never give that edge k_Cu.
    g = np.where(resin[a] ^ resin[b], 2*bare*metal/(bare+metal), bare)
    lap = np.zeros((n*n, n*n))
    lap[a, b] = lap[b, a] = -g
    np.fill_diagonal(lap, -lap.sum(axis=1))
    basis = np.eye(count+1)[labels, 1:]
    if resin.any():
        basis[resin] = np.linalg.solve(lap[np.ix_(resin, resin)], -(lap[resin] @ basis))
    if not np.allclose(basis.sum(axis=1), 1.) or basis.min() < -1e-10:
        raise ValueError('铜岛介质插值未保持常温')
    pairs = np.triu_indices(count, 1)
    values = -(basis.T @ lap @ basis)[pairs]
    return basis.reshape(n, n, count), *pairs, np.maximum(0., values)


def _ports(net, parts, avg, unit, probes, data, ports):
    """Resolve a heater or probe contained in just one of a cell's patches."""
    mesh = net.mesh
    rt = mesh.raster_topology
    n = round(mesh.pitch[0]*1000/rt.pitch)
    load = avg.T @ unit
    sample = (probes @ avg).tolil()

    def shares(row, port, copper_only=False, pads=None):
        ids, basis = parts[row]
        layer, leaf = divmod(row, len(mesh.size))
        x0, y0 = n*mesh.origin[leaf]
        x = rt.pitch*(x0+np.arange(n))
        y = rt.pitch*(y0+np.arange(n))
        rectangles = [(1., *port[2:6])] if not pads else [
            (p['share']/p['area_mm2'], p['x_mm'], p['y_mm'], p['w_mm'], p['h_mm']) for p in pads]
        area = np.zeros((n, n))
        for factor, cx, cy, w, h in rectangles:
            dx = np.maximum(0., np.minimum(x+rt.pitch, cx+w/2)-np.maximum(x, cx-w/2))
            dy = np.maximum(0., np.minimum(y+rt.pitch, cy+h/2)-np.maximum(y, cy-h/2))
            area += factor * np.outer(dy, dx)
        if copper_only:
            area *= rt.raw[layer, y0:y0+n, x0:x0+n]
        if not area.sum() > 0.:
            raise ValueError('铜岛接触区没有有效覆盖')
        return ids, (area.ravel() @ basis.reshape(n*n, -1))/area.sum()

    for j, port in enumerate(data['sources']):
        for row in np.flatnonzero(unit[:, j]):
            if row in parts:
                detail = ports[j]
                ids, weights = shares(row, port, detail['copperOnly'], detail.get('pad_shares'))
                load[ids, j] = unit[row, j]*weights
    for j, port in enumerate(data['probes']):
        for row in probes[j].indices:
            if row in parts:
                ids, weights = shares(row, port)
                sample[j, ids] = probes[j, row]*weights
    return load, sample.tocsr()


def _route_vias(net, parts, groups, edges):
    """Match each connected well to the artwork label on the via rim."""
    links = net.links
    cells = len(net.mesh.size)
    vi, vj, vg = links.vias
    if not len(vg):
        return 0
    # Via entries follow the lateral and dielectric arrays, with parallel
    # positive links in footprint order for each reduced barrel-layer pair.
    start = links.foil.size + links.vertical.size
    rt = net.mesh.raster_topology
    masks = viawell.rim_masks(net.problem)
    angle = (np.arange(viawell.RIM_SAMPLES)+.5)*2*np.pi/viawell.RIM_SAMPLES
    offset = 0
    routed = {}
    for key, ((leaves, _, _), gaps, wells, _) in links.via_records.items():
        via = net.problem.vias[key]

        def endpoint(layer, cell):
            row = layer*cells+cell
            if row not in parts:
                return row
            if (key, row) in routed:
                return routed[key, row]
            # Follow the same outward rays that admitted the layer to the
            # well. A footprint can be wider than the physical drill pad.
            theta = angle[masks.rays(layer, via, angle)]
            x = (via.x + via.diameter/2*np.cos(theta))/masks.pix
            y = (via.y + via.diameter/2*np.sin(theta))/masks.pix
            rim = rt.labels[layer, y.astype(int).clip(0, rt.ny-1), x.astype(int).clip(0, rt.nx-1)]
            group = groups[layer, cell]
            n = len(group)
            x0, y0 = n*net.mesh.origin[cell]
            block = rt.labels[layer, y0:y0+n, x0:x0+n]
            candidates = np.unique(group[np.isin(block, rim[rim > 0])])
            if len(candidates) != 1:
                raise ValueError('过孔接触的铜岛无法唯一定位')
            node = parts[row][0][candidates[0]-1]
            routed[key, row] = node
            return node

        for a, b in zip(*np.nonzero(np.triu(viawell.kron_barrel(gaps, wells), 1))):
            section = slice(offset, offset+len(leaves))
            if (not np.array_equal(vi[section], a*cells+leaves)
                    or not np.array_equal(vj[section], b*cells+leaves)):
                raise ValueError('过孔分支顺序与铜岛端点不一致')
            u = np.array([endpoint(a, cell) for cell in leaves])
            v = np.array([endpoint(b, cell) for cell in leaves])
            edges.append((u, v, vg[section]))
            offset += len(leaves)
    if offset != len(vg):
        raise ValueError('过孔与铜岛连接未完全覆盖')
    net.G[start:start+offset] = 0.
    return len(routed)


def split(net, info, groups, unit, probes, data, ports, meta):
    """Replace only ambiguous face endpoints, retaining the lamination stencil."""
    from .window_cut import _strip

    if (net.boundary.variable or net.boundary.enclosed or net.boundary.blocks
            or data.get('packagePaths')):
        raise ValueError('多铜岛分离暂仅支持固定换热、无动态接触的裸板')
    mesh, links = net.mesh, net.links
    count, cells = net.C.size, len(mesh.size)
    rt = mesh.raster_topology
    n = len(next(iter(groups.values())))
    # Each split face can expand to n_i*n_j terminal pairs. Bound the
    # additional sparse triplets and products using 2*n_i*n_j <= n_i²+n_j².
    scratch = 1024*count
    for group in groups.values():
        terminals = int(group.max())
        scratch += 4096 + 8*group.size*terminals + 512*terminals**2
    if not memory.check_desktop_budget('window_islands', memory.process_rss_bytes()+scratch)[0]:
        raise ValueError('多铜岛分离临时内存预算不足')
    boundary = _strip(net, info)
    board = net.problem.board
    kxy, rho_cp = board.layer_laminate()
    mat = board.materials
    parts = {}
    extra = []
    fractions = np.ones(count)
    weights = []
    edges = []
    capacity = []
    for (k, cell), group in groups.items():
        # All patches of a prescribed cell see the same global temperature.
        # No shared *unknown* is introduced on this Dirichlet strip.
        if boundary[cell]:
            continue
        row = k*cells + cell
        if net.boundary.sink[k, cell] > 0.:
            raise ValueError('多铜岛格与局部散热垫接触，需缩小步长')
        bare = kxy[k]*net.window_slab[k, cell]
        metal = bare + (board.materials.k_copper-kxy[k])*board.copper_thickness[k]
        basis, a, b, conductance = _terminals(group, bare, metal)
        first = count + len(extra)
        ids = np.r_[row, first:first+basis.shape[-1]-1]
        parts[row] = (ids, basis)
        extra.extend([row]*(len(ids)-1))
        # Retain the actual copper area on each patch. The residual cell
        # mass includes redistributed laminate and any well adjustment.
        x0, y0 = n*mesh.origin[cell]
        coverage = rt.raw[k, y0:y0+n, x0:x0+n]/255.
        contrast = board.copper_thickness[k]*(mat.rho_copper*mat.cp_copper-rho_cp[k])
        delta = (coverage-coverage.mean()) * (mesh.area[cell]*contrast)
        mass = basis.reshape(n*n, -1).T @ (net.C[k, cell]/(n*n) + delta.ravel()/(n*n))
        if (mass <= 0.).any() or not np.isclose(mass.sum(), net.C[k, cell], rtol=1e-10, atol=1e-15):
            raise ValueError('铜岛分离后热容无效')
        net.C[k, cell] = mass[0]
        capacity.extend(mass[1:])
        fraction = basis.mean(axis=(0, 1))
        fractions[row] = fraction[0]
        weights.extend(fraction[1:])
        edges.append((ids[a], ids[b], conductance))
    meta.update(multi_island_cells=len({i for _, i in groups}), multi_island_layer_cells=len(groups),
                island_nodes=len(extra), island_cut_cells=len(groups)-len(parts))
    if not extra:
        return unit, probes
    # Each original cell average is a convex combination of its terminals.
    # Apply this to dielectric and convection links. Vias use rim contacts.
    parent = np.r_[np.arange(count), extra].astype(np.intp)
    extent = len(parent)
    avg = sp.csr_matrix((np.r_[fractions, weights], (parent, np.arange(extent))),
                        shape=(count, extent))
    i, j, axes = mesh.faces.T
    split_rows = fractions < 1.
    copper_cut = []
    for k in rt.source_layers:
        base = k*cells
        touched = split_rows[base+i] | split_rows[base+j]
        for face in np.flatnonzero(touched):
            a, b, axis = i[face], j[face], axes[face]
            if mesh.size[a] != 1 or mesh.size[b] != 1:
                raise ValueError('铜岛分离触及悬挂面')
            # Forward orientation is always left to right or bottom to top.
            if mesh.origin[a, axis] > mesh.origin[b, axis]:
                a, b = b, a
            x, y = n*mesh.origin[b]
            cols = x + (np.arange(n) if axis else 0)
            rows = y + (0 if axis else np.arange(n))
            low = (rows-axis, cols-(1-axis))
            high = (rows, cols)
            blocked = (rt.blocked_y if axis else rt.blocked_x)[k][low]
            labels = rt.labels[k]
            same = (labels[low] > 0) & (labels[low] == labels[high]) & ~blocked
            # A strip can carry direct copper flux only if both actual face
            # pixels agree. Distribute the upscaled G, never change its sum.
            direct = links.foil_copper[k, face]
            g = net.G[k*len(i)+face]
            if not same.any():
                direct = 0.
            direct = min(g, direct)
            widths = same / max(1, same.sum())

            def end(cell, offset):
                row = base+cell
                if row not in parts:
                    return np.array([row]), np.ones((n, 1))
                nodes, basis = parts[row]
                return nodes, basis[offset] if axis else basis[:, offset]

            u, left = end(a, -1)
            v, right = end(b, 0)
            cu = (left.T * (direct*widths)) @ right
            total = cu + ((g-direct)/n)*(left.T @ right)
            edges.append((np.repeat(u, len(v)), np.tile(v, len(u)), total.ravel()))
            if boundary[a] != boundary[b]:
                side = 2*axis + int(boundary[b])
                sign = -1 if boundary[a] else 1
                copper_cut.append((*edges[-1], cu.ravel(), side, sign))
            # The added terminal links replace this channel in both K and
            # the independent cut audit. Other layers keep their own G.
            net.G[k*len(i)+face] = links.foil_copper[k, face] = 0.

    meta['island_via_contacts'] = _route_vias(net, parts, groups, edges)
    adj = sp.csr_matrix((net.G, (net.start, net.end)), shape=(count, count))
    adj.eliminate_zeros()
    adj = avg.T @ (adj @ avg)
    u, v, g = (np.concatenate(arrays) for arrays in zip(*edges))
    if not np.isfinite(g).all() or (g < 0.).any():
        raise ValueError('铜岛分离后出现无效热导')
    adj = adj + sp.csr_matrix((g, (u, v)), shape=(extent, extent))
    adj = adj + adj.T
    net.C = np.r_[net.C.ravel(), capacity]
    net.g_amb = net.g = avg.T @ net.g_amb.ravel()
    diagonal = np.asarray(adj.sum(axis=1)).ravel() + net.g
    diagonal[:count][net.window_drop.ravel()] += 1.
    net.K = sp.diags(diagonal, format='csr') - adj
    net.islands = SimpleNamespace(avg=avg, extra=parent[count:], cut=copper_cut)
    return _ports(net, parts, avg, unit, probes, data, ports)
