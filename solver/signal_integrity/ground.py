"""DC four-terminal transfer on copper sheets, round PTHs and plated slots.

All geometry is board-local in mm. Layer and ring indices are zero based. Only the
two drive contacts are electrodes. A sense contact samples the already solved
potential and cannot draw current or add mesh constraints.
"""
import math

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
import shapely as s

import progress
from pcbthermal import fvm, memory
from .geometry_artwork import QUADRANTS


_GRID = 1e-5  # mm. Snap intersections to avoid floating-point sliver faces.
_MAX_VERTICES = 460000
_MAX_DOFS = 225000


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _number(v, lo, hi, label):
    _check(type(v) in (int, float) and lo <= v <= hi, f"{label}应在 {lo} 至 {hi} 之间")
    return float(v)


def _stack(d, count):
    cu = d.get("cu")
    _check(isinstance(cu, list) and len(cu) == count and 1 <= count <= 32,
           "请核对各铜层的厚度和顺序")
    t = np.array([_number(c, 1, 500, "铜厚 μm")*.001 for c in cu])
    h = _number(d.get("thick"), .1, 10, "板厚 mm")
    plate = _number(d.get("plate"), 1, 150, "镀孔壁厚 μm") * .001
    gaps = d.get("gaps")
    if count > 1 and not gaps:
        gaps = [float((h-t.sum())/(count-1))]*(count-1)
    if count == 1 and not gaps:
        gaps = []
    _check(isinstance(gaps, list) and len(gaps) == count-1 and h > t.sum(), "铜层与介质叠层不匹配")
    gaps = np.array([_number(g, .001, 10, "层间介质厚度 mm") for g in gaps])
    _check(count == 1 or abs(gaps.sum()+t.sum()-h) < .0005, "铜厚与介质厚度之和须等于板厚")
    return t, np.r_[0., np.cumsum(gaps+.5*(t[1:]+t[:-1]))], plate


def _locate(value, name, board, net, diameter):
    if isinstance(value, str):
        pins = [p for p in board["pins"].get(net, []) if p["id"] == value]
        _check(len(pins) == 1, f"{name}须唯一命中所选铜网的引脚")
        value = pins[0]
    _check(isinstance(value, dict), f"请选择{name}")
    k = value.get("layer")
    _check(type(k) is int and 0 <= k < len(board["nets"][net]), f"{name}层号无效")
    x = _number(value.get("x"), 0, board["width_mm"], f"{name} X mm")
    y = _number(value.get("y"), 0, board["height_mm"], f"{name} Y mm")
    loc = dict(id=str(value.get("id", name)), layer=k, x=x, y=y)
    for j, (a,b,dia) in enumerate(board["vias"].get(net, [])):
        if math.hypot(x-a,y-b) <= min(.001, dia/4):
            _check(k in board["via_layers"][net][j], f"{name}指定层未连接该孔")
            return dict(loc, via=j, diameter=dia, x=a, y=b)
    for j, slot in enumerate(board.get("slots", {}).get(net, ())):
        dia = slot.liner.diameter*1000
        if math.dist((x, y), slot.center) <= min(.001, dia/4):
            _check(k in slot.contacts, f"{name}指定层未连接该槽孔")
            _check(abs(slot.contacts[k].length-slot.rim.length) < 1e-8,
                   f"{name}槽孔未整圈接铜，请改用铜面上的实际接触位置")
            return dict(loc, via=None, slot=j, diameter=dia, x=slot.center[0], y=slot.center[1])
    foil = board["nets"][net][k]
    center = s.Point(x,y)
    _check(foil.covers(center), f"{name}没有落在所选网铜面或镀孔中心")
    if "w_mm" in value or "h_mm" in value:
        w = _number(value.get("w_mm"), .01, 25, "接触宽度 mm")
        h = _number(value.get("h_mm"), .01, 25, "接触高度 mm")
        pad = s.box(x-w/2,y-h/2,x+w/2,y+h/2)
    else:
        pad = center.buffer(diameter/2, quad_segs=16)
    pieces = [p for p in s.get_parts(foil.intersection(pad)) if p.area > 1e-10]
    _check(len(pieces) == 1 and pieces[0].covers(center), f"{name}接触区跨越多个铜段，请缩小接触直径")
    _check(pieces[0].area >= .1*pad.area, f"{name}接触区只有少量铜，请缩小直径或移动位置")
    return dict(loc, via=None, area_mm2=pieces[0].area, region=pieces[0])



def _improve_diagonals(xy, tri, electrodes):
    """Release internal grid constraints producing obtuse, stiff elements.

    The grid controls resolution, not material interfaces. An edge crossing a
    narrow neck at a reentrant corner may prevent an otherwise valid Delaunay
    diagonal. Flip only shared interior edges, never a contact or copper edge.
    """
    locked = np.zeros(len(xy),dtype=bool)
    for e in electrodes:
        if "region" in e:
            locked |= s.intersects_xy(e["region"].buffer(2*_GRID),xy[:,0],xy[:,1])
    # Non-overlapping flips in each pass. Constrain work for pathological CAD.
    for _ in range(8):
        # Edges are ordered opposite their respective apexes within each face.
        apex = tri.ravel()
        u = tri[:,[1,2,0]].ravel()
        v = tri[:,[2,0,1]].ravel()
        key = np.minimum(u,v)*len(xy) + np.maximum(u,v)
        order = np.argsort(key)
        pairs = np.flatnonzero(key[order[1:]] == key[order[:-1]])
        left, right = order[pairs],order[pairs+1]
        a,b,c,d = u[left],v[left],apex[left],apex[right]
        def cross(p,q):
            return p[:,0]*q[:,1]-p[:,1]*q[:,0]
        def cot(i,j,k):
            p,q = xy[i]-xy[k],xy[j]-xy[k]
            return np.einsum("ij,ij->i",p,q) / np.maximum(abs(cross(p,q)),1e-30)
        bad = (cot(a,b,c)+cot(a,b,d) < -1.e-7) & ~(locked[a] & locked[b])
        # Only strictly convex pairs can exchange their interior diagonals.
        cd = xy[d]-xy[c]
        bad &= cross(cd,xy[a]-xy[c])*cross(cd,xy[b]-xy[c]) < 0.
        if not bad.any():
            break
        first,second = left[bad]//3,right[bad]//3
        choice = np.full(len(tri), len(first))
        rank = np.arange(len(first))
        np.minimum.at(choice,first,rank)
        np.minimum.at(choice,second,rank)
        chosen = (choice[first] == rank) & (choice[second] == rank)
        a,b,c,d = [x[bad][chosen] for x in (a,b,c,d)]
        tri[first[chosen]] = np.column_stack((c,d,a))
        tri[second[chosen]] = np.column_stack((c,d,b))
    return tri


def _triangulate(island, pitch, electrodes):
    # Polygonize a noded grid and the true copper boundaries together. Adjacent
    # cells share their complete edges. No raster centre may bridge a slot.
    x0,y0,x1,y1 = island.bounds
    snapped = s.set_precision(island,_GRID)
    _check(not snapped.is_empty and snapped.geom_type == "Polygon" and
           len(snapped.interiors) == len(island.interiors),
           "铜面或微小间隙低于几何精度，请核对铜图")
    lines = [island.boundary]
    for e in electrodes:
        if "region" in e and island.covers(s.Point(e["x"],e["y"])):
            lines.append(e["region"].boundary)
            # A small collar resolves the spreading resistance at the terminal.
            lines.append(e["region"].buffer(min(.25,pitch/3), quad_segs=3).boundary)
    xs = np.arange(math.ceil(x0/pitch), math.ceil(x1/pitch))*pitch
    ys = np.arange(math.ceil(y0/pitch), math.ceil(y1/pitch))*pitch
    if len(xs):
        lines.append(s.multilinestrings(s.linestrings(
            np.stack((np.c_[xs, np.full_like(xs,y0)],np.c_[xs,np.full_like(xs,y1)]),axis=1))))
    if len(ys):
        lines.append(s.multilinestrings(s.linestrings(
            np.stack((np.c_[np.full_like(ys,x0),ys],np.c_[np.full_like(ys,x1),ys]),axis=1))))
    arrangement = s.union_all(lines, grid_size=_GRID)
    faces = s.get_parts(s.polygonize([arrangement]))
    s.prepare(island)
    faces = faces[s.contains(island, s.point_on_surface(faces))]
    triangles = s.get_parts(s.constrained_delaunay_triangles(faces))
    points = s.get_coordinates(triangles).reshape(-1,4,2)[:,:3,:]
    _check(len(points) > 0 and abs(s.area(triangles).sum()-island.area) <
           max(1.e-9, island.length*2*_GRID), "铜面三角剖分面积不守恒，请调整网格或检查微小间隙")
    vertices, indices = np.unique(points.reshape(-1,2), axis=0, return_inverse=True)
    return vertices, _improve_diagonals(vertices, indices.reshape(-1,3), electrodes)


def _mesh(foil, pitch, ports):
    bound = 0
    for geom in foil:
        if geom.is_empty:
            continue
        for part in s.get_parts(geom):
            x0,y0,x1,y1 = part.bounds
            bound += (1+math.ceil((x1-x0)/pitch))*(1+math.ceil((y1-y0)/pitch))
        bound += int(s.get_num_coordinates(geom))
    _check(bound <= _MAX_VERTICES and bound * 4800 < memory.limit_bytes(),
           "所选铜网超出网格预算，请增大网格间距或精简板图")
    total = 0
    mesh = {}
    for k, geom in enumerate(foil):
        if geom.is_empty:
            continue
        vertices, triangles = [], []
        local = 0
        for part in s.get_parts(geom):
            xy, tri = _triangulate(part, pitch, [p for p in ports[:2] if p["layer"] == k])
            local += len(xy)
            _check(total+local <= _MAX_VERTICES, "网格节点过多，请增大网格间距")
            vertices.append(xy)
            triangles.append(tri+local-len(xy))
        mesh[k] = (np.vstack(vertices), np.vstack(triangles), total)
        total += local
    return mesh, total


def _walls(board, net, mesh, total, pitch, t, z, plate, rho):
    from .slot_walls import build
    return build(board.get("slots", {}).get(net, ()), mesh, total, pitch, _GRID,
                 min(_MAX_VERTICES, int(memory.limit_bytes()//4800)), t, z, plate, rho,
                 board.get("_slot_thickness_mm"))


def _ties(mesh, total, vias, layers, ports, z, plate, rho, walls=()):
    groups = np.arange(total+sum(w.ids.size for w in walls))
    assigned = np.zeros(total,dtype=bool)
    ring = {}
    barrels = []
    for k,(xy,_,start) in mesh.items():
        tree = cKDTree(xy)
        for j,(x,y,d) in enumerate(vias):
            if k not in layers[j]:
                continue
            radius = d/2
            ids = np.asarray(tree.query_ball_point([x,y], radius+2*_GRID), dtype=int)
            rim = s.Point(x,y).buffer(radius, quad_segs=QUADRANTS).exterior
            ids = ids[s.distance(s.points(xy[ids]), rim) <= 2*_GRID]+start
            _check(len(ids) >= 2, "镀孔接触边界不完整，无法计算该铜网")
            _check(not assigned[ids].any(), "镀孔接触互相重叠")
            assigned[ids] = True
            groups[ids] = ids[0]
            ring[j,k] = int(ids[0])
    for j,(_,_,d) in enumerate(vias):
        _check(d > 2*plate, "孔壁镀铜厚度应小于钻孔半径")
        connected = sorted(layers[j])
        for a,b in zip(connected,connected[1:]):
            area = math.pi*plate*(d-plate)
            barrels.append((ring[j,a], ring[j,b], area/(rho*(z[b]-z[a]))))
    for wall in walls:
        for k, (nodes, columns) in wall.contacts.items():
            _check(not assigned[nodes].any(), "金属化槽壁与其他镀孔接触重叠")
            assigned[nodes] = True
            groups[nodes] = wall.ids[k,columns]
    drive = []
    for port in ports[:2]:
        k = port["layer"]
        if "slot" in port:
            ids = walls[port["slot"]].ids[k]
            groups[ids] = ids[0]
            drive.append(int(ids[0]))
            continue
        if port["via"] is not None:
            drive.append(ring[port["via"],k])
            continue
        xy,_,start = mesh[k]
        ids = np.flatnonzero(s.intersects_xy(port["region"].buffer(2*_GRID),xy[:,0],xy[:,1]))+start
        _check(len(ids) >= 3, "驱动接触区无法解析，请调整接触直径或网格")
        _check(not assigned[ids].any(),
               "电流接触区覆盖了其他电极或镀孔，请移动或缩小接触直径")
        assigned[ids] = True
        groups[ids] = ids[0]
        drive.append(int(ids[0]))
    # A foil vertex can map through a wall node to its drive terminal.
    _, groups = np.unique(groups[groups] if walls else groups, return_inverse=True)
    drive = groups[drive]
    _check(drive[0] != drive[1], "入口与出口不能重合")
    return groups, drive, ring, barrels


def _edges(mesh, t, rho, groups, barrels, walls=()):
    # Galerkin sheet stiffness. Opposite-angle cotangents can have either sign.
    # Clipping a negative cotangent would alter the physical Dirichlet energy.
    rows = []
    for k,(xy,tri,start) in mesh.items():
        xyz = xy[tri]
        p, q = xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0]
        twice_area = abs(p[:,0]*q[:,1]-p[:,1]*q[:,0])
        _check(np.all(twice_area > 1e-15), "退化三角形，请调整网格或检查铜图")
        for i in range(3):
            j,l = (i+1)%3,(i+2)%3
            prod = np.einsum("ij,ij->i", xyz[:,j]-xyz[:,i], xyz[:,l]-xyz[:,i])
            rows.append((tri[:,j]+start,tri[:,l]+start, .5*t[k]/rho*prod/twice_area))
    if barrels:
        a,b,g = zip(*barrels)
        rows.append((np.asarray(a),np.asarray(b),np.asarray(g)))
    for wall in walls:
        rows.extend(wall.edges())
    a,b,g = (np.concatenate(col) for col in zip(*rows))
    a,b = groups[a],groups[b]
    keep = a != b
    return a[keep],b[keep],g[keep]


def _unit(edges, n, drive):
    a,b,g = edges
    matrix = sp.coo_matrix((np.r_[g,g,-g,-g], (np.r_[a,b,a,b],np.r_[a,b,b,a])),shape=(n,n)).tocsr()
    matrix.eliminate_zeros()
    _check(sp.csgraph.connected_components(matrix,directed=False,return_labels=False) == 1,
           "电流端口或观察点未导通，不能把不同铜岛的地电位差视作零")
    rhs = np.zeros(n)
    rhs[drive] = [1.,-1.]
    free = np.arange(n) != drive[1]
    volts = np.zeros(n)
    lu = fvm.lu_factor(matrix[free][:,free])
    try:
        residual = rhs.copy()
        for _ in range(3):
            volts[free] += lu.solve(residual[free])
            dv = volts[a]-volts[b]
            amps = g*dv
            residual = rhs-np.bincount(a,amps,minlength=n)+np.bincount(b,amps,minlength=n)
            kcl = float(np.max(np.abs(residual)))
            if kcl < 1e-9:
                break
    finally:
        fvm._close_factor(lu)
    power = float(amps @ dv)
    error = abs(power-volts[drive[0]])
    _check(kcl <= 1e-7 and np.isfinite(volts).all(), "节点电流未守恒，请调整网格或检查铜图")
    _check(power > 0 and error <= max(1e-12,power*1e-7), "端口功率与铜损不一致，请核查网格")
    return volts,kcl,float(error)


def _probe(port, mesh, voltage, ring, walls=()):
    k = port["layer"]
    if "slot" in port:
        wall = walls[port["slot"]]
        return float(np.average(voltage[wall.ids[k]], weights=wall.section))
    if port["via"] is not None:
        return float(voltage[ring[port["via"],k]])
    # Integrate the P1 interpolant exactly on each clipped triangle. Its
    # centroid value equals its average. This adds neither nodes nor currents.
    xy,tri,start = mesh[k]
    roi = port["region"]
    x0,y0,x1,y1 = roi.bounds
    points = xy[tri]
    keep = ((points[:,:,0].max(axis=1)>=x0) & (points[:,:,0].min(axis=1)<=x1)
            & (points[:,:,1].max(axis=1)>=y0) & (points[:,:,1].min(axis=1)<=y1))
    clips = s.intersection(s.polygons(points[keep]), roi)
    area = s.area(clips)
    _check(abs(area.sum()-roi.area) < max(1e-9,roi.length*3*_GRID), "观察区铜面不完整，请调整测点")
    ok = area > 0
    _check(ok.any(), "观察区未命中铜面")
    p = points[keep][ok]
    v = voltage[tri[keep][ok]+start]
    centre = s.get_coordinates(s.centroid(clips[ok]))
    basis = np.swapaxes(p[:,1:]-p[:,:1],1,2)
    weights = np.linalg.solve(basis,(centre-p[:,0])[:,:,None])[:,:,0]
    values = v[:,0]+np.einsum("ij,ij->i",weights,v[:,1:]-v[:,:1])
    return float(np.average(values,weights=area[ok]))


def solve_ground(d, board, cfg):
    """Return signed unit-current transfer and its scaling to the selected step."""
    _check(hasattr(s, "constrained_delaunay_triangles") and s.geos_version >= (3,10,0),
           "共地求解需要 Shapely 2.1 及 GEOS 3.10 或更高版本")
    net = cfg.get("net")
    _check(isinstance(net,str) and net in board["nets"],
           "请选择已核实导通的单一铜网，不能跨断网、器件或异名冲突求解")
    try:
        return _solve(d, board, cfg, net)
    except s.errors.GEOSException as exc:
        raise ValueError("铜区三角剖分失败，请检查接触边界或调整网格间距") from exc
    except (np.linalg.LinAlgError, RuntimeError) as exc:
        raise ValueError("电网络求解失败，请检查连通性、网格和接触位置") from exc


def _solve(d, board, cfg, net):
    foil = board["nets"][net]
    t,z,plate = _stack(d,len(foil))
    current = _number(cfg.get("current_A",5.),-1e6,1e6,"回流变化 A")
    temp = _number(cfg.get("temperature_C",20.),-50,200,"铜温 ℃")
    pitch = _number(cfg.get("mesh_mm",1.),.25,3,"网格间距 mm")
    contact = _number(cfg.get("contact_mm",.4),.05,5,"接触直径 mm")
    rho = 1.724e-5*(1+.00393*(temp-20.))  # ohm mm
    names = (("source","电流入口"),("sink","电流出口"),("positive","源地探针"),("negative","接收地探针"))
    ports = [_locate(cfg.get(key),name,board,net,contact) for key,name in names]
    a,b = ports[:2]
    if a["layer"] == b["layer"] and "region" in a and "region" in b:
        _check(not a["region"].intersects(b["region"]), "入口与出口的接触区重叠")
    vias = board["vias"][net]
    layers = board["via_layers"][net]
    progress.emit_now(message="按实际铜区与电流接触边界剖分网格")
    mesh,total = _mesh(foil,pitch,ports)
    walls = _walls(board, net, mesh, total, pitch, t, z, plate, rho)
    groups,drive,ring,barrels = _ties(mesh,total,vias,layers,ports,z,plate,rho,walls)
    dofs = int(groups.max())+1
    _check(1 < dofs <= _MAX_DOFS and dofs*9600 < memory.limit_bytes(),
           "电网络节点超出预算，请增大网格间距")
    progress.emit_now(message=f"求解 {dofs} 个电位与镀孔电流")
    edges = _edges(mesh,t,rho,groups,barrels,walls)
    voltage,kcl,error = _unit(edges,dofs,drive)
    progress.emit_now(message="检查守恒并读取高阻探针")
    expanded = voltage[groups]
    vp,vn = (_probe(port,mesh,expanded,ring,walls) for port in ports[2:])
    values = [float(voltage[i]) for i in drive]+[vp,vn]
    _check(all(math.isfinite(v) for v in values), "观察区电位无效，请核对输入")
    transfer = (vp-vn)*1000
    contacts = [dict({k:v for k,v in port.items() if k != "region"},unit_mV=value*1000)
                for port,value in zip(ports,values)]
    notes = list(board.get("warnings",[]))
    notes.extend(["固定铜温下的直流电阻分量。仅在回流分布不变时按电流变化量缩放，未计入器件、线束或边沿电感。",
                  "铜面用线性三角形。驱动接触区等势，观察区按铜面面积平均且不加载，镀通孔按指定层孔沿等势和圆筒孔壁处理。",
                  "请核实项目铜厚、孔镀厚度、接触范围与实际回流端。减小网格间距复算以检查收敛。"])
    if d.get("vias") or d.get("manual_via_count"):
        notes.append("只使用导入钻孔，未合并项目手动添加的过孔。")
    if walls:
        notes.append("槽壁计入沿周长及跨层电阻。整圈接铜时，槽中心驱动按该层整圈等势，"
                     "槽中心观察按周长平均。槽壁电流和损耗对应 1 A 单位激励。")
    return dict(action="ground",net=net,current_A=current,temperature_C=temp,mesh_mm=pitch,
                contact_mm=contact,transfer_mOhm=transfer,offset_mV=transfer*current,
                drive_mOhm=values[0]*1000,nodes=dofs,triangles=sum(len(m[1]) for m in mesh.values()),
                via_count=len(vias),plated_slots=[wall.report(expanded) for wall in walls],
                kcl_error_A=kcl,power_error_W=error,contacts=contacts,
                copper_um=list(d["cu"]),plating_um=d["plate"],layer_centres_mm=(z+t[0]*.5).tolist(),
                resistivity_ohm_m=rho*.001,unit_current_A=1.,warnings=notes)
