"""Signed magnetostatic screening of two *specified* current loops.

Planar currents come from the P1 potential on the actual drilled copper.
The convolution grid is only a quadrature device, never a connectivity model.
All lengths in mm, both currents 1 A. mu0/(4 pi) * mm in nH = 0.1.
"""
import math

import numpy as np
import shapely as s
from scipy import fft

import progress
from . import ground as g


_HEIGHT = 1.0  # distance outside the board surface, mm
_HEIGHTS = (.5, _HEIGHT, 1.5)
_NOMINAL = _HEIGHTS.index(_HEIGHT)
_RADIUS = .2   # effective radius of the hypothetical connecting wires, mm
_RHO = 1.724e-5  # ohm mm, homogeneous copper at 20 C
_KEYS = ("net", "start", "end", "return_start", "return_end")


def _budget(extra):
    required = g.memory.process_rss_bytes()+extra
    ok, _ = g.memory.check_desktop_budget("si_loop", required)
    g._check(ok and required < g.memory.limit_bytes(), "互感网格超出内存预算，请增大网格间距")


def _route(row, ports, reference):
    start, end, return_start, return_end = ports[:4]
    links = [(end, return_start), (return_end, start)]
    if 'bridge' in row:
        pad, other_pad = ports[4:6]
        outgoing = [("outgoing", row["net"], (start, pad)),
                    ("outgoing_after", row["bridge"]["other_net"], (other_pad, end))]
        links.append((pad, other_pad))
    else:
        outgoing = [("outgoing", row["net"], (start, end))]
    reference = row.get('reference', reference)
    if 'reference_link' not in row:
        return outgoing + [("return_path", reference, (return_start, return_end))], links
    # A single star connection fixes the current in both return segments.
    # A terminal on the jumper pad itself has no intervening copper drop.
    a, b = ports[-2:]
    links.append((a, b))
    if return_start['id'] != a['id']:
        outgoing.append(("return_path", row['end_reference'], (return_start, a)))
    if b['id'] != return_end['id']:
        outgoing.append(("return_after", reference, (b, return_end)))
    return outgoing, links


def _selection(board, cfg, reference, label, contact, *, allow_bridge=False, board_route=False):
    row = cfg.get(label)
    g._check(isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k].strip()
                                           for k in _KEYS), "每个回路须指定铜网、去程和回程的起止引脚")
    net = row["net"]
    route_keys = ("reference", "end_reference", "reference_link", "harness")
    g._check(board_route or not any(k in row for k in route_keys),
             "分网回流和线束须在板图瞬态中绑定")
    reference = row.get("reference", reference)
    end_reference = row.get("end_reference", reference)
    g._check(net in board["nets"] and net != reference, "去程铜网须已导通，且与参考网不同")
    layers = len(board["nets"][reference])
    g._check(len(board["nets"][net]) == layers, "铜层顺序不一致")
    selected = {k: row[k] for k in _KEYS}
    selected.update({k: row[k] for k in route_keys if k in row})
    end_net = net
    if "bridge" in row:
        bridge = row["bridge"]
        g._check(allow_bridge and isinstance(bridge, dict) and set(bridge) == {"other_net", "pad", "other_pad"}
                 and all(isinstance(v, str) and v.strip() for v in bridge.values()),
                 "跨网回路须先绑定并核实两端串阻")
        end_net = bridge["other_net"]
        g._check(end_net in board["nets"] and end_net not in (net, reference),
                 "串阻必须跨接两个不同且独立于参考网的铜网")
        selected["bridge"] = dict(bridge)
    ports = [g._locate(row[key], label+" "+key, board, target, contact)
             for key, target in zip(_KEYS[1:], (net, end_net, end_reference, reference))]
    if "bridge" in selected:
        ports.extend(g._locate(bridge[key], label+" "+key, board, target, contact)
                     for key, target in (("pad", net), ("other_pad", end_net)))
    if "reference_link" in selected:
        link = selected["reference_link"]
        ports.extend(g._locate(link[target], label+" 参考跨接焊盘", board, target, contact)
                     for target in (end_reference, reference))
    paths, links = _route(selected, ports, reference)
    for _, _, (a, b) in paths:
        g._check(a["id"] != b["id"], "同一铜网的起止引脚不能相同")
        if a["layer"] == b["layer"] and "region" in a and "region" in b:
            g._check(not a["region"].intersects(b["region"]), "起止引脚的接触区重叠")
    for a, b in links:
        g._check(a["layer"] == b["layer"] and a["layer"] in (0, layers-1),
                 "假设连接的两引脚必须位于同一外层，不能推断跨层引线")
    return selected, ports


def _deposit(grid, xy, moments, h):
    """Bilinear weights conserve both current-length and its first moment."""
    pos = xy/h
    i, j = np.floor(pos).astype(np.int64).T
    u, v = pos[:, 0]-i, pos[:, 1]-j
    g._check(i.min() >= 0 and i.max()+1 < grid.shape[1] and
             j.min() >= 0 and j.max()+1 < grid.shape[2], "铜面越出板图范围")
    for di, wx in enumerate((1-u, u)):
        for dj, wy in enumerate((1-v, v)):
            for k in range(2):
                np.add.at(grid[k], (i+di, j+dj), moments[:, k]*wx*wy)


def _wires(grid, start, end, current, h):
    """Midpoint quadrature of short pad/rim spokes and external links."""
    delta = end-start
    count = np.maximum(1, np.ceil(np.linalg.norm(delta, axis=1)*2/h).astype(int))
    g._check(count.sum() <= 500000, "接触区电流元数量超出预算")
    index = np.repeat(np.arange(len(count)), count)
    frac = (np.arange(len(index))+.5-(count.cumsum()-count)[index])/count[index]
    _deposit(grid, start[index]+delta[index]*frac[:, None],
             (delta*(current/count)[:, None])[index], h)


def _sheet(grid, xy, tri, voltage, anchors, thickness, h):
    """Integrate K = -(t/rho) grad(V) on triangles, with degree-two quadrature.

    Reconstruct the signed current injected into each original vertex before
    equipotential constraints. A short radial spoke from the electrode centre
    to that vertex closes the unresolved contact or via rim. No artificial
    connections to ordinary vertices, islands or other layers are added.
    """
    p = xy[tri]
    opposite = p[:, [1, 2, 0]]-p[:, [2, 0, 1]]
    a, b = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]
    det = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    basis = np.stack((opposite[:, :, 1], -opposite[:, :, 0]), axis=2)/det[:, None, None]
    dv = voltage[tri]-voltage[tri[:, :1]]
    moment = np.einsum("ni,nij->nj", dv, basis)*(-.5*thickness/_RHO*abs(det))[:, None]
    centre = p.mean(axis=1)
    for k in range(3):
        _deposit(grid, .5*(p[:, k]+centre), moment/3, h)
    inj = -np.einsum("nij,nj->ni", basis, moment)
    amps = np.bincount(tri.ravel(), inj.ravel(), minlength=len(xy))
    tied = np.isfinite(anchors[:, 0])
    if tied.any():
        _wires(grid, anchors[tied], xy[tied], amps[tied], h)


def _wall_path(wall, driven, groups, voltage, anchors, z, h, sheets, vertical):
    """Deposit each wall current where it flows, including antipad levels."""
    axial, tangent = wall.currents(voltage)
    # Axial filaments share the total metal section. A coincident filament
    # uses its equal-area circular radius to regularize the line integral.
    radius = np.sqrt(wall.section/math.pi)
    xy = wall.xy
    for k, ids in enumerate(wall.ids):
        if k not in sheets:
            sheets[k] = np.zeros_like(next(iter(sheets.values())))
        _wires(sheets[k], xy, np.roll(xy, -1, axis=0), tangent[k], h)
        if k < len(axial):
            vertical.extend((x, y, z[k], z[k+1], amps, r, False)
                            for (x,y), amps, r in zip(xy, axial[k], radius))
        if k in driven:
            # _sheet already routed the foil component of the electrode
            # injection. Supply the wall component from the same lead.
            injection = tangent[k]-np.roll(tangent[k], 1)
            if k < len(axial):
                injection += axial[k]
            if k:
                injection -= axial[k-1]
            _wires(sheets[k], np.broadcast_to(wall.slot.center, xy.shape), xy, injection, h)
        else:
            # Correct only the mesh snap between the projected wall knot
            # and the coincident foil node. No spokes across an empty slot.
            anchors[groups[ids]] = xy


def _path(board, net, ports, stack, pitch, sheets, vertical):
    t, z, plate = stack
    vias, layers = board["vias"][net], board["via_layers"][net]
    # Ground's mesher caps the nominal work against total RAM. Also enforce
    # the current desktop budget before allocating the triangulation grid.
    parts = [p for layer in board["nets"][net] for p in s.get_parts(layer) if not p.is_empty]
    bound = sum(int(s.get_num_coordinates(p)) +
                (1+math.ceil((p.bounds[2]-p.bounds[0])/pitch)) *
                (1+math.ceil((p.bounds[3]-p.bounds[1])/pitch)) for p in parts)
    _budget(4800*bound)
    mesh, total = g._mesh(board["nets"][net], pitch, ports)
    _budget(4800*total)
    walls = g._walls(board, net, mesh, total, pitch, t, z, plate, _RHO)
    groups, drive, ring, barrels = g._ties(mesh, total, vias, layers, ports, z, plate, _RHO, walls)
    n = int(groups.max())+1
    g._check(1 < n <= g._MAX_DOFS, "电网络节点超出预算，请增大网格间距")
    _budget(9600*n)
    edges = g._edges(mesh, t, _RHO, groups, barrels, walls)
    volts, kcl, error = g._unit(edges, n, drive)
    del edges
    anchors = np.full((n, 2), np.nan)
    for idx, port in zip(drive, ports):
        anchors[idx] = port["x"], port["y"]
    rims = {}
    for (j, k), idx in ring.items():
        anchors[groups[idx]] = vias[j][:2]
        rims[idx] = j, k
    for a, b, conductance in barrels:
        j, ka = rims[a]
        _, kb = rims[b]
        x, y, diameter = vias[j]
        amps = conductance*(volts[groups[a]]-volts[groups[b]])
        vertical.append((x, y, z[ka], z[kb], amps, .5*(diameter-plate), False))
    summaries = []
    if walls:
        expanded = volts[groups]
        for j, wall in enumerate(walls):
            driven = {p['layer'] for p in ports if p.get('slot') == j}
            _wall_path(wall, driven, groups, expanded, anchors, z, pitch/2, sheets, vertical)
            summaries.append(wall.report(expanded))
    for k, (xy, tri, start) in mesh.items():
        ids = groups[start:start+len(xy)]
        _sheet(sheets[k], xy, tri, volts[ids], anchors[ids], t[k], pitch/2)
    return dict(net=net, nodes=n, triangles=sum(len(m[1]) for m in mesh.values()),
                barrels=len(barrels), plated_slots=summaries, kcl_error_A=kcl, power_error_W=error,
                drive_mOhm=1000*float(volts[drive[0]]-volts[drive[1]]))


def _loop(board, reference, selection, stack, pitch, shape, heights, shift):
    row, ports = selection
    sheets = {}
    vertical = []
    info = dict(row)
    paths, connections = _route(row, ports, reference)
    for name, net, ends in paths:
        for k, geom in enumerate(board["nets"][net]):
            if not geom.is_empty and k not in sheets:
                sheets[k] = np.zeros((2, *shape))
        progress.emit_now(message=f"回路单位电流 · {net} · {ends[0]['id']} → {ends[1]['id']} · {pitch:g} mm")
        info[name] = _path(board, net, ends, stack, pitch, sheets, vertical)
    # All copper has been deposited at the original board datum. Shift by
    # whole cells only, keeping the mesh phase fixed for off-board harnesses.
    if any(shift):
        for k, grid in sheets.items():
            sheets[k] = np.roll(grid, shift, axis=(1, 2))
    info["assumed_links"] = _links(sheets, vertical, connections, row.get('harness', {}),
                                   pitch, shape, heights, shift)
    lateral = sum(x.sum(axis=(1, 2)) for x in sheets.values())
    axial = sum((b-a)*amps for _, _, a, b, amps, _, _ in vertical)
    info["closure_error_A_mm"] = float(np.linalg.norm([*lateral, axial]))
    g._check(info["closure_error_A_mm"] < 1e-4, "回路电流元未闭合，拒绝估值")
    return sheets, np.array(vertical), info


def _links(sheets, vertical, connections, harness, pitch, shape, heights, shift):
    ncu = len(heights)-2
    links = []
    waypoints = [harness.get("end", []), harness.get("start", [])[::-1]]
    for index, (a, b) in enumerate(connections):
        k = a["layer"]
        level = ncu if k == 0 else ncu+1
        if level not in sheets:
            sheets[level] = np.zeros((2, *shape))
        pa, pb = [a["x"], a["y"]], [b["x"], b["y"]]
        points = waypoints[index] if index < 2 else []
        xy = np.array([pa, *points, pb]) + np.asarray(shift)*(pitch/2)
        _wires(sheets[level], xy[:-1], xy[1:], np.ones(len(xy)-1), pitch/2)
        vertical.extend([(*pa, heights[k], heights[level], 1., _RADIUS, True),
                         (*pb, heights[level], heights[k], 1., _RADIUS, True)])
        links.append(dict(start=a["id"], end=b["id"], layer=k, span_mm=math.dist(pa, pb)))
        if points:
            links[-1].update(waypoints_mm=points,
                             planar_length_mm=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()))
    return links


def _parallel(a, b):
    """Exact axial double line integral for finite parallel segments.

    For coincident axes use the effective wall or wire radius as the transverse
    separation. Non-coincident well-separated cylinders use their axes.
    """
    g._check(len(a)*len(b) <= 4_000_000, "垂直电流元配对超出预算")
    if not len(a) or not len(b):
        return 0., 0.
    total = external = 0.
    bx, by, b0, b1, bi, br, be = b.T
    block = min(64, max(1, 131072//len(b)))
    _budget(96*min(block,len(a))*len(b))
    for i in range(0, len(a), block):
        ax, ay, a0, a1, ai, ar, ae = a[i:i+block].T[:, :, None]
        r = np.maximum(np.hypot(ax-bx, ay-by), np.maximum(ar, br))

        def primitive(d):
            return d*np.arcsinh(d/r)-np.hypot(d, r)

        m = (primitive(a1-b0)+primitive(a0-b1)-primitive(a1-b1)-primitive(a0-b0))*ai*bi
        total += float(m.sum())
        external += float(m[(ae+be) > 0].sum())
    return total, external


def _kernel(shape, h, separation):
    """Free-space 1/r on a zero-padded grid. Integrate the central square
    exactly, including the integrable in-plane 1/r singularity.
    """
    def axis(n):
        x = np.arange(n)
        return np.minimum(x, n-x)*h

    d = separation
    r = np.sqrt(axis(shape[0])[:, None]**2+axis(shape[1])[None, :]**2+d*d)
    t = .5*h
    # Average over [-h/2,h/2]^2 at z=d of 1/sqrt(x²+y²+d²).
    centre = 4*(h*math.asinh(t/math.hypot(t, d)) -
                d*math.atan2(t*t, d*math.sqrt(2*t*t+d*d)))/h**2
    r[0, 0] = 1/centre
    return fft.rfft2(1/r).real


def _axial_sweep(va, vb, heights):
    """Move only the outer ends of the assumed connections on each loop.

    The contact positions, copper current and barrel lengths stay fixed. Each
    connection goes up and down by the same extra length, preserving closure.
    Evaluate the large barrel-to-barrel block only once per direction.
    """
    g._check(len(va)*len(vb) <= 4_000_000, "垂直电流元配对超出预算")

    def split(v):
        leads = v[:, 6] != 0
        wires = np.repeat(v[leads][None, :, :], len(heights), axis=0)
        # External endpoints are exact copies of the two nominal Z levels.
        ends = wires[:, :, 2:4]
        for k in (-2, -1):
            mask = ends[_NOMINAL] == heights[_NOMINAL, k]
            ends[:, mask] = heights[:, k, None]
        return v[~leads], wires

    a, wa = split(va)
    b, wb = split(vb)
    board = _parallel(a, b)[0]
    external = np.array([[_parallel(x, y)[0] for y in wb] for x in wa])
    external += np.array([_parallel(x, b)[0] for x in wa])[:, None]
    external += np.array([_parallel(a, y)[0] for y in wb])[None, :]
    return board + external, external


def _integral(left, right, heights, h):
    """Rows vary source closure height, columns vary victim closure height.

    Reuse the same planar moments and FFTs. Only vertical separations change.
    Horizontal and vertical current elements are orthogonal so no cross term.
    """
    a, va, _ = left
    b, vb, _ = right
    forward, external = _axial_sweep(va, vb, heights)
    swapped, _ = _axial_sweep(vb, va, heights)
    reverse = swapped.T
    nx, ny = next(iter(a.values())).shape[1:]
    shape = tuple(fft.next_fast_len(2*n-1) for n in (nx, ny))
    _budget(math.prod(shape)*(128+24*(len(a)+len(b))))
    fa = {k: fft.rfft2(v, s=shape) for k, v in a.items()}
    fb = {k: fft.rfft2(v, s=shape) for k, v in b.items()}
    ncu = heights.shape[1]-2
    for i, x in a.items():
        for j, y in b.items():
            dz = abs(heights[:, i, None]-heights[None, :, j])
            if i == j and i >= ncu:
                dz = np.maximum(dz, _RADIUS)
            for gap in np.unique(dz):
                mask = dz == gap
                kernel = _kernel(shape, h, gap)
                field = fft.irfft2(fa[i]*kernel, s=shape)[:, :nx, :ny]
                term = float(np.sum(y*field))
                forward[mask] += term
                if max(i, j) >= ncu:
                    external[mask] += term
                field = fft.irfft2(fb[j]*kernel, s=shape)[:, :nx, :ny]
                reverse[mask] += float(np.sum(x*field))
    return .1*forward, .1*reverse, .1*external


def _grid(board, pitch, layers, loops):
    points = [p for row, _ in loops for path in row.get("harness", {}).values() for p in path]
    lo = np.min([[0., 0.], *points], axis=0)
    hi = np.max([[board["width_mm"], board["height_mm"]], *points], axis=0)
    # Keep one guard cell on the negative edges for fractional pitches.
    shift = tuple(1+math.ceil(-v*2/pitch) if v < 0. else 0 for v in lo)
    shape = tuple(math.ceil(v*2/pitch)+s+2 for v, s in zip(hi, shift))
    count = math.prod(shape)
    g._check(count <= 350000 and count*(layers+2)**2 <= 6_000_000,
             "互感积分规模超出预算，请增大网格间距或精简板图")
    _budget(count*(800+192*(layers+2)))
    return shape, shift


def _evaluate(board, reference, loops, stack, pitch, heights, direct=None):
    shape, shift = _grid(board, pitch, len(stack[0]), loops)
    left, right = [_loop(board, reference, loop, stack, pitch, shape, heights[_NOMINAL], shift)
                   for loop in loops]
    progress.emit_now(message=f"有向回路 Neumann 积分、闭合高度与互易检查 · {pitch:g} mm")

    def checked():
        m, reverse, external = _integral(left, right, heights, pitch/2)
        g._check(np.isfinite([m, reverse, external]).all() and
                 np.all(abs(m-reverse) <= 1e-8*np.maximum(1., abs(m))), "互感积分未通过互易检查")
        return m, abs(m-reverse), external

    actual = checked()
    if direct is not None:
        # Keep identical sheet currents, vertical leads and integration grid.
        # Only the two external planes can change when omitting XY waypoints.
        for (row, ports), (sheets, _, _) in zip(loops, (left, right)):
            if row.get('harness'):
                for level in (len(stack[0]), len(stack[0])+1):
                    sheets.pop(level, None)
                _, connections = _route(row, ports, reference)
                _links(sheets, [], connections, {}, pitch, shape, heights[_NOMINAL], shift)
        direct.append(checked())
    return *actual, left[2], right[2]


def _sensitivity(coarse, fine, external, errors, shared_link=False):
    """Report only mesh-screened scenarios as estimates, never as confidence bounds."""
    rows = []
    for i, hs in enumerate(_HEIGHTS):
        for j, hv in enumerate(_HEIGHTS):
            if shared_link and i != j:
                # A single physical star jumper has one height, even when
                # driven in opposite directions by the two unit loops.
                continue
            c, f = float(coarse[i, j]), float(fine[i, j])
            delta = abs(c-f)
            ok = c*f > 0 and abs(f) > 1e-9 and delta <= .25*abs(f)
            rows.append(dict(source_height_mm=hs, victim_height_mm=hv, coarse_nH=c, fine_nH=f,
                             delta_nH=delta, reciprocity_error_nH=float(errors[i, j]),
                             closure_terms_nH=float(external[i, j]),
                             status="estimated" if ok else "unresolved", mutual_nH=f if ok else None))
    nominal = next(r for r in rows if r['source_height_mm'] == r['victim_height_mm'] == _HEIGHT)
    resolved = [r["mutual_nH"] for r in rows if r["status"] == "estimated"]
    base = nominal["mutual_nH"]
    change = max(abs(v-base) for v in resolved) if base is not None and len(resolved)>1 else None
    return nominal, dict(heights_mm=list(_HEIGHTS), cases=rows, resolved_count=len(resolved),
                         sign_change=bool(resolved and min(resolved) < 0 < max(resolved)),
                         max_shift_nH=change)


def estimate(d, board, cfg, *, allow_bridge=False, board_route=False):
    """Return a JSON-safe screening estimate, or no number and an explanation."""
    notes = list(board.get("warnings", []))
    result = dict(status="unavailable", mutual_nH=None, warnings=notes,
                  method="真实铜面 P1 直流单位电流 + 镀孔轴向电流 + 有向 Neumann 积分",
                  limitations=[
                      "仅作非磁性介质下的准静态筛查。未模拟趋肤、邻近效应、频变回流或辐射。",
                      "铜面按层中心薄片，接触区及孔沿等势并以径向短线收束。共用孔壁按有效半径处理。",
                      "两网各施加独立的 1 A 单位电流。符号按所选去程和回程方向，不代表实际相电流或噪声电压。",
                      "两档差异只反映网格敏感度。总互感接近零时，相对差可能放大，请同时查看绝对差。",
                      "高度试算固定了端点、板面投影和电流分布。三档高度不能覆盖实际线束路径或给出误差界。"])
    try:
        g._check(isinstance(cfg, dict), "回路参数格式无效")
        g._check(cfg.get("assume_closure") is True, "未明确接受板外闭合假设，无法给出完整回路互感")
        reference = cfg.get("reference")
        g._check(isinstance(reference, str) and reference in board["nets"], "请选择已核实导通的参考铜网")
        g._check(hasattr(s, "constrained_delaunay_triangles") and s.geos_version >= (3, 10, 0),
                 "回路求解需要 Shapely 2.1 及 GEOS 3.10 或更高版本")
        pitch = g._number(cfg.get("mesh_mm", .75), .25, 1.5, "细网格间距 mm")
        contact = g._number(cfg.get("contact_mm", .4), .05, 5., "接触直径 mm")
        stack = g._stack(d, len(board["nets"][reference]))
        t, z, _ = stack
        heights = np.array([np.r_[z, -.5*t[0]-h, z[-1]+.5*t[-1]+h] for h in _HEIGHTS])
        loops = [_selection(board, cfg, reference, label, contact, allow_bridge=allow_bridge and label == "victim",
                            board_route=board_route)
                 for label in ("source", "victim")]
        g._check(loops[0][0]["net"] != loops[1][0]["net"], "两回路须选择不同的去程铜网")
        used_nets = [r.get(k, reference) for r, _ in loops for k in ("net", "reference", "end_reference")]
        bridge = loops[1][0].get("bridge")
        if bridge:
            g._check(bridge["other_net"] != loops[0][0]["net"], "串阻接收侧铜网不能与施扰网相同")
            used_nets.append(bridge["other_net"])
            notes.append("串阻两侧各施加有向 1 A，两个焊盘按所选板外闭合高度直连。该段也参与闭合高度试算。")
        if any(board.get("slots", {}).get(net) for net in used_nets):
            result["method"] += "，含槽壁周向及轴向电流"
            result["limitations"].append("槽壁按各层及周长分段，轴向电流元采用等面积半径。"
                                         "槽中心驱动假设引脚在该层接通整个槽沿，请核实实际接触范围。")
        result.update(reference=reference, source=loops[0][0], victim=loops[1][0], unit_current_A=1.,
                      mesh_mm=pitch, contact_mm=contact, assume_closure=True,
                      closure_height_mm=_HEIGHT, wire_radius_mm=_RADIUS)
        notes.append("去程终点接回程起点、回程终点接去程起点。基准按垂直引至板面外 1 mm 后经过指定折点，无折点时直连。有效半径 0.2 mm。")
        if any("reference_link" in r for r, _ in loops):
            notes.append("跨参考网的回程经过指定跨接焊盘，按相同闭合高度直连。")
        if d.get("vias") or d.get("manual_via_count"):
            notes.append("仅使用导入钻孔，未合并手工过孔。")
        _grid(board, pitch, len(t), loops)
        shared = all('reference_link' in r for r, _ in loops)
        direct = [] if any(r.get('harness') for r, _ in loops) else None
        m0, re0, _, _, _ = _evaluate(board, reference, loops, stack, 2*pitch, heights, direct)
        m1, re1, ext, source, victim = _evaluate(board, reference, loops, stack, pitch, heights, direct)
        nominal, study = _sensitivity(m0, m1, ext, np.maximum(re0, re1), shared)
        if shared:
            notes.append('两回路使用同一跨接，闭合高度仅比较三组同步变化。')
        if direct:
            (a, ea, _), (b, eb, ext_b) = direct
            base, control = _sensitivity(a, b, ext_b, np.maximum(ea, eb), shared)
            result['direct_sensitivity'] = dict(control, nominal_status=base['status'])
        coarse, fine = nominal["coarse_nH"], nominal["fine_nH"]
        delta, external = nominal["delta_nH"], nominal["closure_terms_nH"]
        relative = delta/abs(fine) if abs(fine) > 1e-12 else None
        result.update(source=source, victim=victim, closure_terms_nH=external,
                      closure_sensitivity=study,
                      convergence=dict(coarse_nH=coarse, fine_nH=fine, delta_nH=delta,
                                       relative_change=relative, reciprocity_error_nH=nominal["reciprocity_error_nH"],
                                       coarse_mesh_mm=2*pitch, fine_mesh_mm=pitch,
                                       fine_integration_mm=pitch/2))
        if study["sign_change"]:
            notes.append("不同闭合高度的互感出现变号，须核对实际接线及回流方向后再使用基准值。")
        if study["resolved_count"] < len(study["cases"]):
            notes.append("有闭合高度组合未通过两档网格复核，未计入高度偏差。待复核项不能视作零。")
        g._check(nominal["status"] == "estimated",
                 "两档网格符号不稳定、接近零或相对变化超过 25%，请减小网格间距复核")
        if delta > .1*abs(fine):
            notes.append("两档互感差异超过 10%，请细化网格复核。")
        if abs(external) > .5*abs(fine):
            notes.append("含假设连接的积分项绝对值超过总互感的一半，实际外部布线可能改变符号。")
        result.update(status="estimated", mutual_nH=fine)
    except ValueError as exc:
        notes.append(str(exc))
    except (s.errors.GEOSException, RuntimeError, np.linalg.LinAlgError, ArithmeticError):
        notes.append("回路剖分或线性求解失败，请核实引脚、镀孔及网格。")
    except MemoryError:
        notes.append("可用内存不足，已停止互感估值。")
    return result
