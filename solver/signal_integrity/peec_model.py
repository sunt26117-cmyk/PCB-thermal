"""Optional GroundTruth adapter. Coordinates are local mm, PEEC vectors are SI."""
from hashlib import sha256
from importlib import import_module
from importlib.util import find_spec
import math
from pathlib import Path

import numpy as np
import shapely as s

from . import ground as g, loop_inductance, peec_via
from .ground import _check, _number


REVISION = 'fb4bde8491c0e6fb5c9f9db91bd5616cd4143323'
_DIGEST = 'f3fbe842652e637bfca8c7365ed394e919d0ea51449921a882e6289a707d339a'


def backend():
    # Do not let freezer dependency discovery silently bundle the GPL solver.
    spec = find_spec('groundtruth')
    _check(spec and spec.origin, '未安装可选 GroundTruth fb4bde8，安装方法见 docs/si-peec.md')
    root = Path(spec.origin).parent/'solver'
    files = ('peec.py', 'kernel.py', 'gpu.py', 'sparse.py', 'stats.py', '_mac.py')
    digest = sha256()
    for name in files:
        digest.update((root/name).read_bytes().replace(b'\r\n', b'\n'))
    _check(digest.hexdigest() == _DIGEST, 'GroundTruth 求解器版本与 fb4bde8 不符')
    return import_module('groundtruth.solver.peec')


def _parts(board, settings, options):
    refs = set(settings['references'])
    signals = {r['net'] for r in settings['sources'] + settings['receivers']}
    signals.update(r['loop']['bridge']['other_net'] for r in settings['receivers'] if 'bridge' in r['loop'])
    extra = options.get('branches', [])
    _check(isinstance(extra, list) and len(extra) <= 16, 'PEEC 最多允许 16 条附加跨接')
    parts, seen = [], set()
    link = settings['reference_link']
    rows = [dict(link, inductance_nH=0., capacitance_nF=0.)] if link else []
    for row in rows + extra:
        _check(isinstance(row, dict) and set(row) == {'net', 'pad', 'other_net', 'other_pad',
               'resistance_mOhm', 'inductance_nH', 'capacitance_nF'}, 'PEEC 跨接须明确网名、焊盘及 R、L、C')
        contacts = []
        for prefix in ('', 'other_'):
            net, pad = row[prefix+'net'], row[prefix+'pad']
            _check(isinstance(net, str) and net in board['nets'] and net not in signals and isinstance(pad, str),
                   'PEEC 只可跨接已核实的非信号网焊盘')
            contacts.append((net, g._locate(pad, 'PEEC 跨接', board, net, settings['contact_mm'])))
        (a, u), (b, v) = contacts
        _check(a != b and u['layer'] == v['layer'] and u['layer'] in (0, len(board['layers'])-1),
               'PEEC 跨接须连接不同铜网的同面外层引脚')
        pair = frozenset([u['id'], v['id']])
        _check(pair not in seen, 'PEEC 重复跨接同一焊盘对，请检查已有参考跨接')
        seen.add(pair)
        resistance = _number(row['resistance_mOhm'], 0., 1e6, '跨接电阻 mΩ')*1e-3
        inductance = _number(row['inductance_nH'], 0., 1e6, '跨接 ESL nH')*1e-9
        capacitance = _number(row['capacitance_nF'], 0., 1e8, '跨接电容 nF')*1e-9
        _check(resistance > 0 or capacitance > 0, 'PEEC 电阻跨接须填写大于零的实测或估算电阻，不能以理想短路代替')
        parts.append((contacts, resistance, inductance, capacitance))
    # Reject unconnected groups of added rails, even when their pads exist.
    for _ in parts:
        for ((a, _), (b, _)), *_ in parts:
            if a in refs or b in refs:
                refs.update((a, b))
    _check(all(n in refs for contacts, *_ in parts for n, _ in contacts), '附加跨接未连到任何端口参考网')
    return sorted(refs), sorted(signals), parts


def _impedance(resistance, inductance, capacitance):
    def impedance(f):
        w = 2*math.pi*f
        value = complex(resistance, w*inductance - (1/(w*capacitance) if capacitance else 0.))
        _check(abs(value) > 0, 'PEEC 跨接在当前频率为零阻抗，请核对 ESR 与 ESL')
        return value
    return impedance


class _MeshResolutionError(ValueError):
    """Verified physical geometry could not be represented on this discretization."""


def _resolution_check(ok, message):
    if not ok:
        raise _MeshResolutionError(message)


def _via_node(grid, k, net, x, y, diameter, foil, occupied):
    # Require the selected grid cell to overlap copper on this verified rim.
    # Try a common +Y point first, then search around the circumference.
    radius = diameter/2
    for angle in np.linspace(0., 2*math.pi, 24, endpoint=False):
        dx, dy = math.sin(angle), math.cos(angle)
        px, py = x + dx*(radius+1e-5), y + dy*(radius+1e-5)
        if not s.intersects_xy(foil, px, py):
            continue
        ij = grid.nearest_node(px, py, max_dist=grid.d*.708, net=net)
        if ij is None or (k, *ij) in occupied:
            continue
        cx, cy = grid.xy(*ij)
        if max(abs(px-cx), abs(py-cy)) <= grid.d*.5001:
            return (k, *ij)
    raise _MeshResolutionError(f'{net} L{k+1} 孔沿 ({x:.3f}, {y:.3f}) 无独立接触节点，请细化 PEEC 网格')


def _connectivity(stack, names):
    """Check copper alone. External parts must never conceal a broken route."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # All via barrels precede the external branches. Exclude the latter
    # from component labels even if they form a parallel DC path.
    stop = stack.ns+sum(b.kind == 'via' for b in stack.branches)
    graph = coo_matrix((np.ones(stop), (stack.a_nodes[:stop], stack.b_nodes[:stop])),
                       shape=(stack.n_nodes, stack.n_nodes))
    _, labels = connected_components(graph, directed=False)
    principal, fragments = {}, []
    for i,net in enumerate(names):
        indices = np.concatenate([stack.nid[k][layer.grid.label == i]
                                  for k,layer in enumerate(stack.layers)])
        _resolution_check(len(indices), f'{net} 没有可用 PEEC 铜节点')
        groups, sizes = np.unique(labels[indices], return_counts=True)
        principal[net] = groups[np.argmax(sizes)]
        if len(groups) > 1:
            fragments.append(dict(net=net, islands=len(groups)-1, nodes=int(len(indices)-max(sizes))))
    _resolution_check(len(set(principal.values())) == len(names), 'PEEC 网格存在非指定的跨网连接')

    def require(node):
        k,x,y = node
        net = names[stack.layers[k].grid.label[x,y]]
        _resolution_check(labels[stack.node_id(node)] == principal[net],
               f'{net} 的端口、跨接或过孔与主铜区在 PEEC 网格断开，请细化网格')
    return require, fragments


def _build_once(p, d, board, settings, options, count, pitch, sub):
    refs, signals, parts = _parts(board, settings, options)
    names = refs + signals
    _check(not any(board['slots'].get(n) for n in names), '所选网有金属化槽，PEEC 不以圆孔代替槽壁')
    box = (0., 0., board['width_mm'], board['height_mm'])
    size = max(3, math.ceil(box[2]/pitch)+1)*max(3, math.ceil(box[3]/pitch)+1)*len(board['layers'])
    _check(size <= 160000 and size*count <= 1200000, 'PEEC 网格或多频云图超出预算，请增大 PEEC 网格或减少施扰源')
    _check(sum(len(board['vias'][n]) for n in names) <= 2500, 'PEEC 选中镀孔超过 2500 个')
    # The fine raster is temporary, but a denser topology sampling must also
    # fit the conservative memory guard; never raise node/frame limits.
    loop_inductance._budget(96*1024**2 + 8500*size + 32*size*(sub*sub-25))
    thickness, z, plating = g._stack(d, len(board['layers']))
    sigma = 1/(1.724e-8*(1+.00393*(settings['temperature_C']-20.)))
    layers, masks, strip_masks = [], [], []
    for k, name in enumerate(board['layers']):
        surfaces = {n:board['nets'][n][k] for n in names}
        grid = p.build_grid(surfaces, box, pitch, sub=sub)
        mask = (grid.label >= 0) & (grid.label < len(refs))
        masks.append(mask)
        strip_masks.append((mask[:-1] & mask[1:], mask[:, :-1] & mask[:, 1:]))
        layers.append(p.PlaneLayer(name, -z[k]*.001, grid, thickness[k]*.001))
    _check(sum(int(l.grid.node.sum()) for l in layers) <= 85000, 'PEEC 铜节点超过 85000，请增大网格')
    branches, capacitors, via_nodes, occupied = [], [], {}, set()
    via_records = []
    for n in names:
        for j, ((x, y, dia), indices) in enumerate(zip(board['vias'][n], board['via_layers'][n])):
            if not indices:
                continue
            primary = {}
            for k in indices:
                node = _via_node(layers[k].grid, k, n, x, y, dia, board['nets'][n][k], occupied)
                via_nodes[n, j, k] = primary[k] = node
                occupied.add(node)
            via_records.append((n, j, x, y, dia, indices, primary, board['nets'][n]))

    terminals = {}
    def contact(net, pin):
        k = pin['layer']
        if pin.get('via') is not None:
            node = via_nodes[net, pin['via'], k]
        else:
            grid = layers[k].grid
            ij = grid.nearest_node(pin['x'], pin['y'], max_dist=pitch*.708, net=net)
            _resolution_check(ij is not None and max(abs(a-b) for a,b in zip(grid.xy(*ij), (pin['x'], pin['y'])))
                   <= pitch*.5001, f"{pin['id']} 未落在本网络的 PEEC 网格，请细化")
            node = (k, *ij)
            _resolution_check(node not in occupied, f"{pin['id']} 与相邻过孔落入同一 PEEC 节点，请细化")
        _resolution_check(terminals.setdefault(node, pin['id']) == pin['id'], '不同焊盘落入同一 PEEC 网格，请细化')
        return node

    # Reserve every actual selected pin before assigning extra rim cells.
    # The pre-existing one-cell contact guards remain in force.
    for row in settings['sources'] + settings['receivers']:
        a,b,c,d_pin = row['contacts'][:4]
        bridge = row['loop'].get('bridge')
        contact(row['net'],a)
        contact(bridge['other_net'] if bridge else row['net'],b)
        contact(row['end_reference'],c)
        contact(row['reference'],d_pin)
        if bridge:
            u,v=row['contacts'][4:6]
            contact(row['net'],u)
            contact(bridge['other_net'],v)
    parts_dc = []
    for ((a,u), (b,v)), r, l, c in parts:
        kind = 'capacitor' if c else 'resistor'
        branch = p.Branch(contact(a, u), contact(b, v), _impedance(r,l,c),
                          name=f"{a}/{u['id']} → {b}/{v['id']}", kind=kind)
        (capacitors if c else parts_dc).append(branch)
    segments, via_info = peec_via.plan(layers,via_records,occupied|set(terminals))
    # Keep existing conservative grid budget; additionally account for all
    # extra branch variables, incidence and per-frequency scratch.
    _check(via_info['branches'] <= 16000, 'PEEC via contact branch budget exceeded')
    loop_inductance._budget(96*1024**2+8500*size+32*size*(sub*sub-25)+8192*via_info['branches'])
    previous = p.via_plating()
    try:
        p.set_via_plating(plating*1000)
        for n,j,x,y,dia,k,m,entries in segments:
            impedance = p.via_impedance((z[m]-z[k])*.001,dia*.001,sigma)
            tag = f'{n} #{j+1} L{k+1}→L{m+1} ({x:.3f},{y:.3f})'
            for a,b,weight in entries:
                branch=p.Branch(a,b,lambda f,impedance=impedance,weight=weight:impedance(f)/weight,
                                name=tag,kind='via',radius=dia*.0005,weight=weight)
                branch.cad_axis_mm=(x,y,k,m)
                branches.append(branch)
    finally:
        p.set_via_plating(previous*1e6)
    branches.extend(parts_dc)
    dc = p.PlaneStack(layers, branches, sigma=sigma)
    ac = dc.with_branches(capacitors)
    _check(ac.nbr == len(branches)+len(capacitors), 'PEEC 存在未接入的支路')
    require, fragments = _connectivity(dc, names)
    for node in (*via_nodes.values(), *terminals):
        require(node)

    def verified_contact(net, pin):
        node = contact(net, pin)
        require(node)
        return node
    # Validate selected endpoints before a frequency solve. This also catches
    # resolution failures from a lazily mapped reference contact.
    for row in settings['sources'] + settings['receivers']:
        _route_nodes(dc, verified_contact, row)
    info = dict(mesh_mm=pitch, geometry_subsamples=sub, box_mm=list(box), nx=dc.nx, ny=dc.ny, nodes=dc.n_nodes,
                reference_nets=refs, signal_nets=signals, unit_current_A=1., mesh_fragments=fragments,
                via_contacts=via_info)
    return dc, ac, verified_contact, masks, strip_masks, info


def build(p, d, board, settings, options, count):
    """Bounded geometry-resolution retry, retaining the same signed PEEC formulation.

    Denser sampling resolves narrow conductor borders without increasing the
    number of unknowns; then try one smaller pitch if budget permits. This is
    not a nonconforming mesh or a relaxed contact/connection test.
    """
    requested = _number(options.get('mesh_mm'), .05, 1.5, 'PEEC 网格 mm')
    # Mixed-mode conversion has a separately calibrated fixed-grid contract.
    # Do not change its mesh automatically; this retry is for the existing
    # single-source frequency visualization / transient workflow.
    if options.get('mode') == 'pair':
        return _build_once(p, d, board, settings, options, count, requested, 5)
    finer = max(.05, round(requested*.75, 6))
    candidates = [(requested, 5), (requested, 7)]
    if finer < requested:
        candidates.extend([(finer, 5), (finer, 7)])
    retries = []
    for pitch, sub in candidates:
        try:
            result = _build_once(p, d, board, settings, options, count, pitch, sub)
        except _MeshResolutionError as exc:
            retries.append(dict(mesh_mm=pitch, geometry_subsamples=sub, reason=str(exc)))
        except ValueError as exc:
            if retries:
                raise ValueError(f'{retries[-1]["reason"]}；后续细化检查：{exc}') from exc
            raise
        else:
            result[-1].update(requested_mesh_mm=requested, mesh_retries=retries)
            return result
    raise _MeshResolutionError(retries[-1]['reason'])


def _route_nodes(stack, contact, row):
    """Check physical endpoint mappings before allocating any frequency solve."""
    a, b, c, d = row['contacts'][:4]
    bridge = row['loop'].get('bridge')
    end_net = bridge['other_net'] if bridge else row['net']
    start, end = contact(row['net'], a), contact(end_net, b)
    r_end, r_start = contact(row['end_reference'], c), contact(row['reference'], d)
    harness = row['loop'].get('harness', {})
    links = [(end, r_end, harness.get('end', [])), (r_start, start, harness.get('start', [])[::-1])]
    pairs = [(r_end, r_start)]
    if bridge:
        u, v = row['contacts'][4:6]
        left, right = contact(row['net'], u), contact(end_net, v)
        pairs.extend([(start, left), (right, end)])
        links.append((left, right, []))
    else:
        pairs.append((start, end))
    injections = []
    for u,v in pairs:
        _resolution_check(stack.cond_label[stack.node_id(u)] == stack.cond_label[stack.node_id(v)],
               f"{row['net']} 的去程或回程在 PEEC 网格断开，请细化网格")
        injections.extend([(u, 1.), (v, -1.)])
    return injections, links


def excitation(p, stack, contact, row, height, cad_anchor=False):
    """Only the explicitly accepted external closure uses filaments."""
    injections, links = _route_nodes(stack, contact, row)
    trace = []
    from . import peec_closure
    cad = peec_closure.anchors(stack,contact,row,links) if cad_anchor else None
    for u,v,waypoints in links:
        layer = stack.layers[u[0]]
        top = layer.z + (1 if u[0] == 0 else -1)*(height*.001 + layer.thickness/2)
        x, y = stack.pos(u), stack.pos(v)
        points = (peec_closure.points(stack,u,v,top,cad) if cad is not None else
                  [x, np.r_[x[:2],top], *(np.array([a*.001,b*.001,top]) for a,b in waypoints),
                   np.r_[y[:2],top], y])
        trace.extend(p.TraceSegment(m, n, 2*loop_inductance._RADIUS*.001)
                     for m,n in zip(points, points[1:]) if np.linalg.norm(n-m) > 1e-12)
    drive = p.RouteExcitation(stack, trace, injections=injections,
                              branch_psi=peec_via.coupling(p,stack,trace))
    drive.closure_geometry = ("cad_anchor_approx" if cad is not None else "legacy_snapped")
    return drive


def _segment_pair(a, b):
    """Partial mutual inductance in H, with the closure's effective radius.

    Integrate along the shorter segment. A fixed rule on a long harness
    can miss a nearby short connection entirely when the ports are swapped.
    The undirected endpoint keys break ties independently of drive direction.
    """
    from scipy.integrate import quad

    def key(line):
        return np.linalg.norm(line.b-line.a), sorted((tuple(line.a), tuple(line.b)))

    if key(a) < key(b):
        a, b = b, a
    length, span = np.linalg.norm(a.b-a.a), np.linalg.norm(b.b-b.a)
    u, v = (a.b-a.a)/length, (b.b-b.a)/span
    cosine = float(u @ v)
    if abs(cosine) < 1.e-15:
        return 0.
    offset = b.a-a.a
    start = float(offset @ u)
    normal, slope = offset-start*u, v-cosine*u
    radius = loop_inductance._RADIUS*.001
    rr, rs, ss = float(normal@normal), float(normal@slope), float(slope@slope)
    # Include points of closest approach and projected endpoints, plus the
    # two possible changes of the finite-radius regularization.
    points = [-start/cosine, (length-start)/cosine]
    if ss > 1.e-24:
        center = -rs/ss
        width = math.sqrt(max(0., (radius*radius-rr)/ss+center*center))
        points += [center, center-width, center+width]

    def potential(t):
        s = start + t*cosine
        rho = math.sqrt(max(radius*radius, rr+t*(2*rs+t*ss)))
        return math.asinh((length-s)/rho) + math.asinh(s/rho)

    result = quad(potential, 0., span, points=[t for t in points if 0. < t < span],
                  epsabs=1.e-12, epsrel=1.e-8, limit=96, full_output=True)
    _check(len(result) == 3 and math.isfinite(result[0]), '板外回路互感积分未收敛')
    return 1.e-7*cosine*result[0]


def closure_mutual(drive, probe):
    return math.fsum(_segment_pair(a, b) for a in drive.trace for b in probe.trace)


def transfer(probe, solution, currents, mutual):
    # The passive receiver reads minus the drop in its directed loop.
    # Jv.T V includes the distributed reference drop and the induced emf
    # on the open signal. Add the test closure's two flux terms just once.
    potential = sum(i*solution.at(node) for node,i in probe.extra)
    flux = np.dot(probe.psi, currents) + mutual
    return complex(-1000*(potential + 2j*math.pi*solution.f*flux))
