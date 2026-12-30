"""Match the regular window's selective dielectric ladders on native XY leaves."""
import numpy as np
import scipy.sparse as sp

from pcbthermal import copper, geometry, laminate


def plan(problem, seed):
    """Protect changes of vertical stencil, without building a fine FVM operator."""
    board = problem.board
    ny, nx = seed.shape
    dx, dy = board.width/nx, board.height/ny
    cover = board.cover(nx, ny, dx, dy)
    active = cover > 0
    fill = copper.problem_fill(problem, nx, ny, dx, dy)
    for layer, fraction in copper.drawn_layer_cuts(problem, nx, ny).items():
        fill[layer] = fraction
    edge = None
    if board.h_side or board.rings():
        if board.mesh_rings:
            edge = geometry.rings_edge_lengths(board.mesh_rings, nx, ny, dx, dy, active)
        else:
            edge = laminate.edge_lengths(board, nx, ny, dx, dy, active)
    plans = laminate.plan_gaps(board, fill, dx, active, edge=edge)
    for gap in plans:
        if gap.n > 1:
            for mask, dst in ((gap.flagged, seed), (gap.flagged.T, seed.T)):
                change = mask[:-1] != mask[1:]
                dst[:-1] |= change
                dst[1:] |= change
    return plans, cover, edge


def _rebuild(net, shunts):
    """Retain original edge indices. Direct vertical paths follow the via entries."""
    links = net.links
    n = links.foil.size
    np.add(links.foil, links.substrate, out=net.G[:n].reshape(links.foil.shape))
    net.G[n:n+links.vertical.size] = links.vertical.ravel()
    net.start, net.end, net.G = (
        np.concatenate((original, *extra)) for original, extra in
        zip((net.start, net.end, net.G), zip(*shunts)))
    if np.any(net.G < 0) or not np.isfinite(net.G).all():
        raise ValueError('细窗层间热导无效')
    # Release the old leaf Laplacian before assembling its replacement.
    shape = net.K.shape
    del net.K
    adjacency = sp.csr_matrix((net.G, (net.start, net.end)), shape=shape)
    adjacency.eliminate_zeros()
    adjacency = adjacency + adjacency.T
    diagonal = np.asarray(adjacency.sum(axis=1)).ravel() + net.g.ravel()
    diagonal[net.window_drop.ravel()] += 1.
    net.K = sp.diags(diagonal, format='csr') - adjacency


def adapt(net, info):
    """Collapse surplus dielectric chains where the regular plan uses a single link.

    Split chains and layer indices stay fixed for global boundary transfer.
    Move the unused laminate back to each end, conserving total heat capacity
    and the series resistance, and disconnect the unused interior rows.
    """
    board, mesh, links = net.problem.board, net.mesh, net.links
    layers = board.layers
    cells = len(mesh.size)
    plans = mesh.window_plans
    del mesh.window_plans
    inside = net.active.copy()
    edges = info['cut_edges']
    for side, line in (('left', inside[:, 0]), ('right', inside[:, -1]),
                       ('bottom', inside[0]), ('top', inside[-1])):
        if edges[side]:
            line[:] = False
    net.window_reference = int((layers + (layers == 1))*inside.sum() + sum(
        (p.n-1)*np.count_nonzero(p.flagged & inside) for p in plans))
    net.window_drop = np.zeros_like(net.C, bool)
    net.window_slab = np.broadcast_to(links.slab[:, None], net.C.shape).copy()
    pairs = links.layer_pairs
    starts = np.flatnonzero(pairs[:, 0] < layers)
    if len(starts) != len(plans):
        raise ValueError('细窗介质层次序不一致')
    if layers == 1:
        mat = board.materials
        kxy, rho_cp = [mat.k_fr4_inplane], [mat.rho_fr4*mat.cp_fr4]
    else:
        _, kxy, rho_cp = board.gap_properties()
    x, y = mesh.origin.T
    area = mesh.area
    added = np.zeros_like(net.C)
    shunts = []
    for p, first, stop in zip(plans, starts, np.r_[starts[1:], len(pairs)]):
        n = stop - first
        if p.n > 1 and p.n != n:
            raise ValueError('细窗介质层细分数不一致')
        if n == 1:
            continue
        split = p.flagged[y, x]
        if not np.array_equal(p.flagged[net.active], split[net.owner[net.active]]):
            raise ValueError('细窗合并单元跨越介质细分边界')
        ids = np.flatnonzero(~split).astype(net.start.dtype, copy=False)
        if not len(ids):
            continue
        a, b = pairs[first, 0], pairs[stop-1, 1]
        path = links.vertical[first:stop]
        direct = 1. / (1. / path[:, ids]).sum(axis=0)
        shunts.append((int(a)*cells+ids, int(b)*cells+ids, direct))
        path[:, ids] = 0.
        internal = pairs[first:stop-1, 1]
        net.window_drop[np.ix_(internal, ids)] = True
        side = net.g[np.ix_(internal, ids)].sum(axis=0)/2
        move = (p.d - p.d/n)/2
        for layer in (a, b):
            net.g[layer, ids] += side
            net.window_slab[layer, ids] += move
            net.C[layer, ids] += rho_cp[p.gap]*move*area[ids]
            added[layer, ids] += kxy[p.gap]*move
    if not shunts:
        if _raster_faces(net):
            _rebuild(net, [])
        return
    drop = net.window_drop
    net.window_slab[drop] = net.C[drop] = net.g[drop] = 0.
    links.sheet += added
    links.sheet[drop] = 0.
    i, j, axis = mesh.faces.T
    width = mesh.size[j]*mesh.pitch[1-axis]
    if mesh.face_aperture is not None:
        width *= mesh.face_aperture
    di = mesh.size[i]*mesh.pitch[axis]/2
    dj = mesh.size[j]*mesh.pitch[axis]/2
    for layer, sheet in enumerate(links.sheet):
        off = drop[layer, i] | drop[layer, j]
        links.substrate[layer, off] = 0.
        # Changes of ladder occur inside a homogeneous band. Preserve
        # shared-face copper channels and add only the sheet increment.
        extra = added[layer]
        ids = np.flatnonzero((extra[i] > 0) | (extra[j] > 0))
        if ids.size:
            a, b = i[ids], j[ids]
            full = width[ids] / (di[ids]/sheet[a] + dj[ids]/sheet[b])
            base = width[ids] / (di[ids]/(sheet[a]-extra[a]) + dj[ids]/(sheet[b]-extra[b]))
            links.substrate[layer, ids] += full - base
    del added, plans, width, di, dj
    _raster_faces(net)
    _rebuild(net, shunts)


def _raster_faces(net):
    """Match fine-window pixel flow where two unit leaves touch a copper edge.

    Resolve one artwork layer at a time. The 2:1 stencil and all homogeneous
    faces retain the ordinary adaptive coefficients. No fine FVM is assembled.
    """
    board = net.problem.board
    source = copper.resolve(None, net.problem)
    if source is None or source.mapping == 'fill':
        return False
    mesh, links = net.mesh, net.links
    i, j, axis = mesh.faces.T
    unit = (mesh.size[i] == 1) & (mesh.size[j] == 1)
    kxy, _ = board.layer_laminate()
    slab = board.slab_thicknesses()
    changed = False
    for k in source.layers:
        fill = net.metal_area[k]/mesh.area
        mixed = (fill > 1e-10) & (fill < 1-1e-10)
        changed_face = unit & (mixed[i] | mixed[j] | (mesh.copper[k, i] != mesh.copper[k, j]))
        # The pixel problem has one electrode at the *centre* of each cell.
        # It would insert half a gap resistance between a split Cu patch and
        # the continuous bank it touches. Those faces use the registered
        # Cu width. The terminal solve accounts for the internal gap once.
        if mesh.island_groups:
            split = np.zeros(len(mesh.size), bool)
            split[[cell for layer, cell in mesh.island_groups if layer == k]] = True
            # A lone tip in the neighbouring cell may stop short of that
            # cell's centre. Keep its pixel resistance in that case.
            bank = split | (fill >= 1-1e-10)
            direct = bank[i] & bank[j] & (split[i] | split[j])
            changed_face &= ~(direct & (links.foil_copper[k] > 0))
        ids = np.flatnonzero(changed_face)
        if not ids.size:
            continue
        t = board.copper_thickness[k]
        bare = kxy[k]*slab[k]
        full = bare + (board.materials.k_copper-kxy[k])*t
        reduction = np.maximum(slab[k]-net.window_slab[k], 0.)*kxy[k]
        cover = net.active.astype(float)
        if mesh.cover is not None:
            cover[net.active] = mesh.cover[net.owner[net.active]]
        gx, gy = source.lateral(k, full, bare, reduction[net.owner], cover, net.ny, net.nx,
                                board.width, board.height, rings=board.rings())
        x, y = np.minimum(mesh.origin[i[ids]], mesh.origin[j[ids]]).T
        is_x = axis[ids] == 0
        g = np.empty(len(ids))
        g[is_x] = gx[y[is_x], x[is_x]]
        g[~is_x] = gy[y[~is_x], x[~is_x]]
        if not np.isfinite(g).all() or (g <= 0.).any():
            raise ValueError('细窗像素热导与板框连通关系不一致')
        # Preserve the existing continuity test for the copper-only diagnostic.
        # Total conductance is the upscaled pixel solution, including resin.
        original = links.foil[k, ids] + links.substrate[k, ids]
        # A grayscale upscaling solve does not know blocked topology edges.
        # Keep the certified foil/resin stencil where one of its two cells
        # contains an explicit cut. This also protects single-island cells.
        rt = mesh.raster_topology
        if rt.blocked_x[k].any() or rt.blocked_y[k].any() or rt.cut_pixels[k].any():
            blocked = rt.cut_pixels[k].copy()
            blocked[:, :-1] |= rt.blocked_x[k]
            blocked[:, 1:] |= rt.blocked_x[k]
            blocked[:-1] |= rt.blocked_y[k]
            blocked[1:] |= rt.blocked_y[k]
            rx = copper._average_matrix(rt.nx, 0., rt.pitch, net.nx, mesh.pitch[0]*1000).astype(bool)
            ry = copper._average_matrix(rt.ny, rt.y_origin, rt.pitch, net.ny, mesh.pitch[1]*1000).astype(bool)
            guarded = (rx @ (ry @ blocked).T).T
            guard = guarded[y, x] | guarded[y+(~is_x), x+is_x]
            g[guard] = original[guard]
        ratio = g / original
        links.foil_copper[k, ids] *= ratio
        links.foil[k, ids] *= ratio
        links.substrate[k, ids] *= ratio
        changed = True
    return changed
