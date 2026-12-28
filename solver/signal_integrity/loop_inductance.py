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
_RADIUS = .2   # effective radius of the hypothetical connecting wires, mm
_RHO = 1.724e-5  # ohm mm, homogeneous copper at 20 C
_KEYS = ("net", "start", "end", "return_start", "return_end")


def _budget(extra):
    required = g.memory.process_rss_bytes()+extra
    ok, _ = g.memory.check_desktop_budget("si_loop", required)
    g._check(ok and required < g.memory.limit_bytes(), "互感网格超出内存预算，请增大网格间距")


def _selection(board, cfg, reference, label, contact):
    row = cfg.get(label)
    g._check(isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k].strip()
                                           for k in _KEYS), "每个回路须指定铜网、去程和回程的起止引脚")
    net = row["net"]
    g._check(net in board["nets"] and net != reference, "去程铜网须已导通，且与参考网不同")
    layers = len(board["nets"][reference])
    g._check(len(board["nets"][net]) == layers, "铜层顺序不一致")
    ports = [g._locate(row[key], label+" "+key, board, target, contact)
             for key, target in zip(_KEYS[1:], (net, net, reference, reference))]
    for a, b in (ports[:2], ports[2:]):
        g._check(a["id"] != b["id"], "同一铜网的起止引脚不能相同")
        if a["layer"] == b["layer"] and a["via"] is None and b["via"] is None:
            g._check(not a["region"].intersects(b["region"]), "起止引脚的接触区重叠")
    for a, b in ((ports[1], ports[2]), (ports[3], ports[0])):
        g._check(a["layer"] == b["layer"] and a["layer"] in (0, layers-1),
                 "假设连接的两引脚必须位于同一外层，不能推断跨层引线")
    return {k: row[k] for k in _KEYS}, ports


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
    groups, drive, ring, barrels = g._ties(mesh, total, vias, layers, ports, z, plate, _RHO)
    n = int(groups.max())+1
    g._check(1 < n <= g._MAX_DOFS, "电网络节点超出预算，请增大网格间距")
    _budget(9600*n)
    edges = g._edges(mesh, t, _RHO, groups, barrels)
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
    for k, (xy, tri, start) in mesh.items():
        ids = groups[start:start+len(xy)]
        _sheet(sheets[k], xy, tri, volts[ids], anchors[ids], t[k], pitch/2)
    return dict(net=net, nodes=n, triangles=sum(len(m[1]) for m in mesh.values()),
                barrels=len(barrels), kcl_error_A=kcl, power_error_W=error,
                drive_mOhm=1000*float(volts[drive[0]]-volts[drive[1]]))


def _loop(board, reference, selection, stack, pitch, shape, heights):
    row, ports = selection
    sheets = {}
    vertical = []
    info = dict(row)
    for name, net, ends in (("outgoing", row["net"], ports[:2]),
                            ("return_path", reference, ports[2:])):
        for k, geom in enumerate(board["nets"][net]):
            if not geom.is_empty and k not in sheets:
                sheets[k] = np.zeros((2, *shape))
        progress.emit_now(message=f"回路单位电流 · {net} · {ends[0]['id']} → {ends[1]['id']} · {pitch:g} mm")
        info[name] = _path(board, net, ends, stack, pitch, sheets, vertical)
    ncu = len(stack[0])
    links = []
    for a, b in ((ports[1], ports[2]), (ports[3], ports[0])):
        k = a["layer"]
        level = ncu if k == 0 else ncu+1
        if level not in sheets:
            sheets[level] = np.zeros((2, *shape))
        pa, pb = [a["x"], a["y"]], [b["x"], b["y"]]
        _wires(sheets[level], np.array([pa]), np.array([pb]), np.ones(1), pitch/2)
        vertical.extend([(*pa, heights[k], heights[level], 1., _RADIUS, True),
                         (*pb, heights[level], heights[k], 1., _RADIUS, True)])
        links.append(dict(start=a["id"], end=b["id"], layer=k, span_mm=math.dist(pa, pb)))
    info["assumed_links"] = links
    lateral = sum(x.sum(axis=(1, 2)) for x in sheets.values())
    axial = sum((b-a)*amps for _, _, a, b, amps, _, _ in vertical)
    info["closure_error_A_mm"] = float(np.linalg.norm([*lateral, axial]))
    g._check(info["closure_error_A_mm"] < 1e-4, "回路电流元未闭合，拒绝估值")
    return sheets, np.array(vertical), info


def _parallel(a, b):
    """Exact axial double line integral for finite parallel segments.

    For coincident axes use the effective wall or wire radius as the transverse
    separation. Non-coincident well-separated cylinders use their axes.
    """
    g._check(len(a)*len(b) <= 4_000_000, "垂直电流元配对超出预算")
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


def _integral(left, right, heights, h):
    """Apply the Neumann kernel in both orders and compare the two integrals.
    Horizontal and vertical current elements are orthogonal so no cross term.
    """
    a, va, _ = left
    b, vb, _ = right
    forward, external = _parallel(va, vb)
    reverse, _ = _parallel(vb, va)
    nx, ny = next(iter(a.values())).shape[1:]
    shape = tuple(fft.next_fast_len(2*n-1) for n in (nx, ny))
    _budget(math.prod(shape)*(128+24*(len(a)+len(b))))
    fa = {k: fft.rfft2(v, s=shape) for k, v in a.items()}
    fb = {k: fft.rfft2(v, s=shape) for k, v in b.items()}
    ncu = len(heights)-2
    for i, x in a.items():
        for j, y in b.items():
            dz = abs(heights[i]-heights[j])
            if i == j and i >= ncu:
                dz = _RADIUS
            kernel = _kernel(shape, h, dz)
            field = fft.irfft2(fa[i]*kernel, s=shape)[:, :nx, :ny]
            term = float(np.sum(y*field))
            forward += term
            if max(i, j) >= ncu:
                external += term
            field = fft.irfft2(fb[j]*kernel, s=shape)[:, :nx, :ny]
            reverse += float(np.sum(x*field))
    return .1*forward, .1*reverse, .1*external


def _grid(board, pitch, layers):
    shape = tuple(math.ceil(board[k]*2/pitch)+2 for k in ("width_mm", "height_mm"))
    count = math.prod(shape)
    g._check(count <= 350000 and count*(layers+2)**2 <= 6_000_000,
             "互感积分规模超出预算，请增大网格间距或精简板图")
    _budget(count*(800+192*(layers+2)))
    return shape


def _evaluate(board, reference, loops, stack, pitch, heights):
    shape = _grid(board, pitch, len(stack[0]))
    left, right = [_loop(board, reference, loop, stack, pitch, shape, heights) for loop in loops]
    progress.emit_now(message=f"有向回路 Neumann 积分与互易检查 · {pitch:g} mm")
    m, reverse, external = _integral(left, right, heights, pitch/2)
    g._check(all(map(math.isfinite, (m, reverse, external))) and
             abs(m-reverse) <= 1e-8*max(1., abs(m)), "互感积分未通过互易检查")
    return m, abs(m-reverse), external, left[2], right[2]


def estimate(d, board, cfg):
    """Return a JSON-safe screening estimate, or no number and an explanation."""
    notes = list(board.get("warnings", []))
    result = dict(status="unavailable", mutual_nH=None, warnings=notes,
                  method="真实铜面 P1 直流单位电流 + 镀孔轴向电流 + 有向 Neumann 积分",
                  limitations=[
                      "仅作非磁性介质下的准静态筛查。未模拟趋肤、邻近效应、频变回流或辐射。",
                      "铜面按层中心薄片，接触区及孔沿等势并以径向短线收束。共用孔壁按有效半径处理。",
                      "两网各施加独立的 1 A 单位电流。符号按所选去程和回程方向，不代表实际相电流或噪声电压。",
                      "两档差异只反映数值敏感度，无法验证假设的外部连接与真实装机是否一致。"])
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
        heights = np.r_[z, -.5*t[0]-_HEIGHT, z[-1]+.5*t[-1]+_HEIGHT]
        loops = [_selection(board, cfg, reference, label, contact) for label in ("source", "victim")]
        g._check(loops[0][0]["net"] != loops[1][0]["net"], "两回路须选择不同的去程铜网")
        result.update(reference=reference, source=loops[0][0], victim=loops[1][0], unit_current_A=1.,
                      mesh_mm=pitch, contact_mm=contact, assume_closure=True,
                      closure_height_mm=_HEIGHT, wire_radius_mm=_RADIUS)
        notes.append("假设去程终点接回程起点、回程终点接去程起点。每对端点垂直引至板面外 1 mm 后直连，有效半径 0.2 mm，未核实器件及线束。")
        if d.get("vias") or d.get("manual_via_count"):
            notes.append("仅使用导入钻孔，未合并手工过孔。")
        _grid(board, pitch, len(t))
        coarse, re0, _, _, _ = _evaluate(board, reference, loops, stack, 2*pitch, heights)
        fine, re1, external, source, victim = _evaluate(board, reference, loops, stack, pitch, heights)
        delta = abs(fine-coarse)
        relative = delta/abs(fine) if abs(fine) > 1e-12 else None
        result.update(source=source, victim=victim, closure_terms_nH=external,
                      convergence=dict(coarse_nH=coarse, fine_nH=fine, delta_nH=delta,
                                       relative_change=relative, reciprocity_error_nH=max(re0, re1),
                                       coarse_mesh_mm=2*pitch, fine_mesh_mm=pitch,
                                       fine_integration_mm=pitch/2))
        # Screening cutoffs only, not uncertainty bounds or an accuracy claim.
        g._check(coarse*fine > 0 and abs(fine) > 1e-9 and delta <= .25*abs(fine),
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
