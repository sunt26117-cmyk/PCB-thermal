"""Opt-in contraction of remote copper edges on an already balanced thermal tree.

The DC lattice, its island labels and all via contacts are immutable. Contract
one generation only, before any material, flux or projection table is built.
Distances for the protection pass use board-local millimetres.
"""
import numpy as np

from pcbthermal import memory
from pcbthermal.viawell import rim_sampling
from .load_focus import _blocked, _protect, contract_siblings
from .quadtree import validate_mesh_topology


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _siblings(mesh):
    """Return complete dyadic quartets (SW first) with no smaller neighbours."""
    side = mesh.size
    a, b = mesh.faces[:, :2].T
    veto = np.zeros(len(side), bool)
    veto[a[side[a] > side[b]]] = True
    groups = []
    for step in (1 << level for level in range(mesh.extra_level)):
        ids = np.flatnonzero((side == step) & ~veto)
        if len(ids) < 4:
            continue
        xy = mesh.origin[ids]
        x, y = xy.T // (2*step)
        key = y.astype(np.int64)*mesh.shape[1] + x
        quadrant = (xy[:, 0] % (2*step) + 2*(xy[:, 1] % (2*step))) // step
        order = np.argsort(key*4 + quadrant)
        key = key[order]
        starts = np.r_[0, np.flatnonzero(np.diff(key))+1, len(key)]
        first = starts[:-1][np.diff(starts) == 4]
        groups.append(ids[order[first[:, None]+np.arange(4)]])
    _require(groups, '没有可合并的细网格')
    return np.vstack(groups)


def _remote(rt, mesh, groups, circuit, problem, boxes, seeds, power, data, status):
    fine = float(max(mesh.pitch)*mesh.base_size*1000)
    reach = max(2*fine, rim_sampling(rt.pitch*.001)[0]*1000.)
    points, rectangles = _protect(problem, boxes, seeds, fine, data, via_pad=reach, protect_span=True)
    # The pre-existing per-network unit-current solves supply density. Never
    # normalise a weak rail out of existence by ranking across different nets.
    # A pure pixel halo shrinks with raster resolution. Also guard a physical
    # spread distance around all active copper, especially the high-loss
    # decile. These stencil sizes are heuristics, not a bound on heat flow.
    thickness = problem.board.total_thickness()*1000
    network_pad = max(4*fine, 3*thickness)
    power_pad = max(8*fine, 4*thickness)
    blocked = _blocked(rt, circuit.mask, fine, power, status,
                       network_pad=network_pad, power_pad=power_pad)
    leaders = groups[:, 0]
    low = mesh.origin[leaders]*mesh.pitch*1000
    high = low + 2*mesh.size[leaders, None]*mesh.pitch*1000
    centers, half = .5*(low+high), .5*(high-low)
    # Protect the full footprint, not only its centre. A circumscribed disk
    # is deliberately conservative for vias and powered contacts.
    radius = np.linalg.norm(half, axis=1)
    extent = np.array([rt.width, rt.height])
    keep = ((low > 2*fine) & (high < extent-2*fine)).all(axis=1)
    for cutoff, tree in points:
        keep &= tree.query(centers)[0] > cutoff + radius
    for heater in problem.heaters:
        rectangles.append((heater.polygon.min(axis=0)*1000-power_pad,
                           heater.polygon.max(axis=0)*1000+power_pad))
    for lo, hi in rectangles:
        keep &= ((low > hi) | (high < lo)).any(axis=1)
    # Every native pixel intersected by a candidate must clear the protected
    # rail, high loss, cut and ambiguous masks (also for a fractional origin).
    start = np.floor((low-[0., rt.y_origin])/rt.pitch).astype(np.intp)
    end = np.ceil((high-[0., rt.y_origin])/rt.pitch).astype(np.intp)
    keep &= ((start >= 0) & (end <= [rt.nx, rt.ny])).all(axis=1)
    dx, dy = (end-start).max(axis=0)
    _require(max(dx, dy) <= 6, '基础热格超过铜图分辨率范围')
    for row in range(dy):
        for col in range(dx):
            x, y = (start+[col, row]).T
            ids = np.flatnonzero(keep & (x < end[:, 0]) & (y < end[:, 1]))
            keep[ids] &= ~blocked[y[ids], x[ids]]
    mask = getattr(mesh, 'merge_protected', None)
    if mask is not None:
        col, row = (mesh.origin[leaders]//mesh.base_size).T
        keep &= ~mask[row, col]
    status.update(network_halo_mm=network_pad, power_halo_mm=power_pad, via_halo_mm=reach,
                  networks=len(power), remote_groups=int(keep.sum()))
    return groups[keep], low[keep], high[keep]


def _verify_area(rt, low, high, status):
    """Integrate the old and new rectangles against the same gray artwork."""
    from .projection import _raster_overlap
    mid = (low+high)/2
    a = np.stack([low, np.column_stack((mid[:, 0], low[:, 1])),
                  np.column_stack((low[:, 0], mid[:, 1])), mid], axis=1)
    lo = np.concatenate([low, a.reshape(-1, 2)])*.001
    hi = np.concatenate([high, (a+((high-low)/2)[:, None, :]).reshape(-1, 2)])*.001
    n = len(low)
    out = np.empty(len(lo))
    child_area = np.prod((high-low)*.0005, axis=1)
    fills = np.empty((rt.layers, n, 4))
    worst = 0.
    for layer in rt.source_layers:
        _raster_overlap(rt.raw[layer, ::-1], lo, hi, rt.height*.001, rt.pitch*.001, out)
        children = out[n:].reshape(n, 4)
        fills[layer] = np.clip(children/child_area[:, None], 0., 1.)
        before = children.sum(axis=1)
        absolute = float(np.sum(np.abs(out[:n]-before)))
        total = float(before.sum())
        err = absolute/total if total else absolute
        _require(np.isfinite(err) and err <= 1.e-10, '铜面积守恒检查未通过')
        worst = max(worst, err)
    status['copper_area_error'] = worst
    return fills


def coarsen(problem, mesh, circuit, data, artwork, boxes, seeds, power, status):
    from .merge_topology import screen, vector_screen
    from shapely.errors import GEOSException

    n = len(mesh.size)
    rt = getattr(mesh, 'raster_topology', None)
    status.update(active=False, before_leaves=n, after_leaves=n, merged_groups=0)
    _require(rt is not None and rt is circuit.topology.raster_topology
             and sorted(rt.source_layers) == list(range(problem.board.layers))
             and circuit.mask.shape == rt.foil.shape and power and np.any(circuit.mask),
             '需导入完整且与电网络共用的 Gerber 铜层')
    _require(mesh.extra_level in (1, 2) and mesh.base_size == 1 << mesh.extra_level
             and mesh.root_size == mesh.base_size*4
             and not mesh.residual_multi_island and not mesh.cut_copper
             and mesh.cover is None and mesh.face_aperture is None
             and not getattr(problem.board, 'plated_slots', None),
             '仅支持无残余多铜岛、无槽孔且有局部细化的矩形网格')
    extra = (n*1152 + rt.foil.size*16 + rt.nx*rt.ny*64 + 64*2**20
             + 64*sum(len(f.get('text','')) for f in data['files']))
    _require(memory.check_desktop_budget('net_coarsen', memory.process_rss_bytes()+extra)[0],
             '铜边合并预处理内存不足')
    groups = _siblings(mesh)
    status['balanced_groups'] = len(groups)
    _require(len(groups), '没有满足 2:1 平衡的完整四格组')
    groups, low, high = _remote(rt, mesh, groups, circuit, problem, boxes, seeds, power, data, status)
    _require(len(groups), '候选网格均处于热源、电网或接触保护区')
    ok, mixed = screen(rt, low, high)
    groups, low, high, mixed = groups[ok], low[ok], high[ok], mixed[ok]
    status['raster_groups'] = len(groups)
    _require(len(groups), '铜岛局部连通检查未通过')
    try:
        ok = vector_screen(data, rt, low, high, status, board_box_mm=artwork.get('board_box_mm'))
    except GEOSException as exc:
        raise ValueError('矢量铜岛检查失败') from exc
    groups, low, high, mixed = groups[ok], low[ok], high[ok], mixed[ok]
    _require(len(groups), '未找到通过矢量拓扑复核的候选网格')
    fills = _verify_area(rt, low, high, status)
    result, parents = contract_siblings(mesh, groups)
    result.merge_fills = parents, fills
    for attr in ('raster_topology', 'raster_kernels', 'source_edge_detail', 'source_edge_mask'):
        if hasattr(mesh, attr):
            setattr(result, attr, getattr(mesh, attr))
    # Binary occupancy is for identification only. Native raster overlap
    # gives the capacity and each oriented face gets its own crossing width.
    col, row = np.floor(((low+high)*.5 - [0., rt.y_origin])/rt.pitch).astype(np.intp).T
    result.copper[:, parents] = rt.foil[:, row, col]
    validate_mesh_topology(result, full_rectangle=True)
    _require(not rt.residual_multi_island(result), '合并后存在多个铜岛')
    affected = np.zeros(len(result.size), bool)
    affected[parents] = True
    a, b = result.faces[:, :2].T
    touched = affected[a] | affected[b]
    # Track the variation an unresolved half step could see at each changed
    # face. This is an indicator, not an estimate of the global error bound.
    i, j = a[touched], b[touched]
    side = result.size
    ratio = .5*np.where(affected[i], side[i], side[j]) / (side[i]+side[j])
    result.merge_watch = (i, j, ratio, status)
    status.update(active=True, after_leaves=len(result.size), merged_groups=len(groups),
                  mixed_groups=int(mixed.sum()), max_indicator_K=0., samples=0)
    return result


def observe(net, state):
    """Use accepted thermal states only. Never relax the DC/thermal tolerances."""
    i, j, scale, status = net.mesh.merge_watch
    layers = state[:net.C.size].reshape(-1, len(net.mesh.size))
    indicator = 0.
    chunk = max(1, (1 << 18)//len(layers))
    for start in range(0, len(i), chunk):
        band = slice(start, start+chunk)
        jump = np.abs(layers[:, i[band]]-layers[:, j[band]])*scale[band]
        indicator = float(np.maximum(indicator, jump.max()))
    status['samples'] += 1
    if not np.isfinite(indicator) or indicator >= 1.:
        status['needs_review'] = True
    if np.isfinite(indicator):
        status['max_indicator_K'] = max(indicator, status['max_indicator_K'])
