"""Directed DC transfer matrix. Probe pairs are rows and unit drives are columns.

Only the selected column's source and sink are equipotential electrodes. Other
drives add no mesh constraints. This preserves the single-drive contact model
in ground.py. It is a superposition of independent injected-current responses,
not a simultaneous multi-electrode circuit or an AC impedance extraction.
"""
import math

import numpy as np
import shapely as s

import progress
from . import ground as g


def _check_impedance(row):
    # Refuse combining this path with another model at the request boundary.
    g._check(row.get('includes_return_impedance', False) is False and
             not any(k in row for k in ('z_matrix', 'z_matrix_ohm', 'z_f', 'Z_f', 'Z(f)')),
             '已含公共回流的 Z(f) 不可与直流共地电阻重复叠加')


def _pairs(cfg, key, count, label):
    rows = cfg.get(key)
    g._check(isinstance(rows, list) and 1 <= len(rows) <= count,
             f'请指定 1 至 {count} 组{label}')
    seen = set()
    for item in rows:
        g._check(isinstance(item, dict), f'{label}记录格式无效')
        _check_impedance(item)
        name = item.get('id')
        g._check(isinstance(name, str) and 1 <= len(name) <= 96 and name.strip() == name
                 and name.isprintable() and name not in seen, f'{label}编号应为唯一的非空字符串')
        seen.add(name)
    return rows


def _public(contact):
    return {key:value for key,value in contact.items() if key != 'region'}


def _column(board, net, ports, probes, pitch, t, z, plate, rho):
    """One unit solution, independent of the number, order or size of probes."""
    source, sink = ports
    if source['layer'] == sink['layer'] and 'region' in source and 'region' in sink:
        g._check(not source['region'].intersects(sink['region']), '入口与出口的接触区重叠')
    mesh, total = g._mesh(board['nets'][net], pitch, ports)
    walls = g._walls(board, net, mesh, total, pitch, t, z, plate, rho)
    groups, drive, ring, barrels = g._ties(mesh, total, board['vias'][net],
                                          board['via_layers'][net], ports, z, plate, rho, walls)
    n = int(groups.max())+1
    g._check(1 < n <= g._MAX_DOFS and n*9600 < g.memory.limit_bytes(),
             '电网络节点超出预算，请增大网格间距')
    volts, kcl, error = g._unit(g._edges(mesh, t, rho, groups, barrels, walls), n, drive)
    expanded = volts[groups]
    column = []
    for pos, neg in probes:
        vp = g._probe(pos, mesh, expanded, ring, walls)
        vn = g._probe(neg, mesh, expanded, ring, walls)
        value = 1000.*(vp-vn)
        g._check(math.isfinite(value), '高阻探针电位无效')
        column.append(value)
    metrics = dict(nodes=n, triangles=sum(len(m[1]) for m in mesh.values()),
                   plated_slots=[wall.report(expanded) for wall in walls],
                   kcl_error_A=kcl, power_error_W=error,
                   drive_mOhm=1000.*float(volts[drive[0]]-volts[drive[1]]))
    return column, metrics


def solve_returns(d, board, cfg, *, allow_unprobed=False):
    """Compute signed transfer in mΩ. Signed simultaneous currents are optional."""
    g._check(hasattr(s,'constrained_delaunay_triangles') and s.geos_version >= (3,10,0),
             '共地求解需要 Shapely 2.1 及 GEOS 3.10 或更高版本')
    g._check(isinstance(cfg, dict), '回流参数格式无效')
    _check_impedance(cfg)
    g._check('current_A' not in cfg, '请逐列指定实际回流变化量，不能把总电流分配给每条支路')
    net = cfg.get('net')
    g._check(isinstance(net,str) and net in board['nets'], '请选择已核实导通的单一铜网')
    drives = _pairs(cfg,'drives',16,'回流激励')
    # An isolated return can contribute drive loss without being sensed by
    # any receiver. Do not invent a probe on that net for board transients.
    probes = [] if allow_unprobed and cfg.get('probes') == [] else _pairs(cfg,'probes',64,'高阻探针')
    pitch = g._number(cfg.get('mesh_mm',1.),.25,3.,'网格间距 mm')
    diameter = g._number(cfg.get('contact_mm',.4),.05,5.,'接触直径 mm')
    temp = g._number(cfg.get('temperature_C',20.),-50.,200.,'铜温 ℃')
    t, z, plate = g._stack(d,len(board['nets'][net]))
    rho = 1.724e-5*(1.+.00393*(temp-20.))  # Ω mm, identical to solve_ground
    currents = [None if row.get('current_A') is None else
                g._number(row['current_A'],-1e6,1e6,'回流变化 A') for row in drives]
    def locate(row, key):
        return g._locate(row.get(key),row['id']+' '+key,board,net,diameter)

    details, columns = [], []
    try:
        electrodes = [(locate(row,'source'),locate(row,'sink')) for row in drives]
        sense = [(locate(row,'positive'),locate(row,'negative')) for row in probes]
        for i, ports in enumerate(electrodes):
            progress.emit_now(message=f'计算单位回流 {i+1}/{len(drives)}，读取 {len(probes)} 组探针')
            column, metrics = _column(board,net,ports,sense,pitch,t,z,plate,rho)
            columns.append(column)
            details.append(dict(id=drives[i]['id'], source=_public(ports[0]),
                                sink=_public(ports[1]), current_A=currents[i], **metrics))
    except s.errors.GEOSException as exc:
        raise ValueError('回流铜区剖分失败，请检查接触边界或调整网格间距') from exc
    except (np.linalg.LinAlgError, RuntimeError) as exc:
        raise ValueError('电网络求解失败，请检查连通性、网格和接触位置') from exc

    matrix = [list(row) for row in zip(*columns)]
    warnings = list(board.get('warnings',()))
    warnings.extend([
        '每列向入口注入 1 A，从出口流出。每行读正探针减负探针的电位差，正负号随端口方向改变。',
        '每列仅该对驱动接触区等势。探针不加载，按铜面面积平均或按指定层镀孔孔沿取样。',
        '采用固定铜温和独立注入分布。仅同一时刻实际发生的铜网回流变化量可以叠加。备选路径请分别评估。',
        '不含器件、线束和高频效应。若已有 Z(f) 包含该公共回流，不能再次叠加这一项。',
        '请核实接触范围、铜厚与孔壁厚度，并缩小网格检查收敛。'])
    offset = None
    if all(x is not None for x in currents):
        offset = [math.fsum(x*y for x,y in zip(row,currents)) for row in matrix]
        g._check(all(math.isfinite(x) for x in offset), '回流电压非有限值')
    else:
        warnings.append('部分回流变化量未指定，仅提供单位电流响应。没有将相电流或去路电流自动代入。')
    if len(t)>1 and not d.get('gaps'):
        warnings.append('未提供逐层介质厚度，按剩余板厚等分。')
    if d.get('vias') or d.get('manual_via_count'):
        warnings.append('只使用导入钻孔，未合并项目手动添加的过孔。')
    if board.get('slots', {}).get(net):
        warnings.append('槽壁沿周长及跨层导电，整圈接铜的槽中心驱动按该层整圈等势，槽中心观察按周长平均。')
    return dict(action='returns', net=net, model='dc_shared_return', unit_current_A=1.,
                drive_ids=[x['id'] for x in drives], probe_ids=[x['id'] for x in probes],
                drives=details, probes=[dict(id=row['id'],positive=_public(a),negative=_public(b))
                                        for row,(a,b) in zip(probes,sense)],
                transfer_mOhm=matrix, offset_mV=offset, temperature_C=temp, contact_mm=diameter,
                mesh_mm=pitch, via_count=len(board['vias'][net]), copper_um=list(d['cu']),
                plating_um=d['plate'], layer_centres_mm=(z+t[0]*.5).tolist(),
                resistivity_ohm_m=rho*.001, warnings=warnings)
