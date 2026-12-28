"""Replay electrical stages from a local developer capture, without thermal solves.

Call save_electrical before map_to_heat, after the adaptive hotspot unit-current
solve, or after a standalone DC report. Only uniform cold copper is supported.
The DC replay does not import the artwork, trace waveforms or model hot barrels.
The board replay uses input.json and stops at the production circuit boundary.
"""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np


_FIELDS = ('u', 'v', 'groups', 'owners', 'terminals', 'injection', 'free', 'r0')
_FORMAT = 'electrical-v1'


def _check(ok, text):
    if not ok:
        raise AssertionError(text)


def _digest(*arrays):
    h = sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        _check(not a.dtype.hasobject, '不支持对象数组')
        h.update(f'{a.dtype.str}:{a.shape}:'.encode())
        h.update(a.view(np.uint8))
    return h.hexdigest()


def _checkpoint_hash(meta, arrays):
    record = json.dumps(meta, sort_keys=True, allow_nan=False).encode()
    return _digest(np.frombuffer(record, dtype=np.uint8), *arrays)


def _board(t):
    b = t.problem.board
    vias = [(v.x, v.y, v.diameter, v.filled) for v in t.problem.vias]
    return dict(shape=list(t.labels.shape), pitch_mm=float(t.pitch), via_count=len(vias),
                copper_sha256=_digest(t.labels, t.parent, t.x, t.y, t.blocked_x, t.blocked_y, t._conflict_mask),
                stack_sha256=_digest([b.width, b.height, b.via_plating], b.copper_thickness,
                                     b.gap_thicknesses(), vias, *(a for pair in t.rims for a in pair)))


def _members(circuit, current):
    if hasattr(circuit, 'members'):
        return zip(circuit.names, circuit.members, circuit._currents(current), strict=True)
    return [('主网络', circuit, current)]


def _network(name, c, amps):
    return dict(name=name, current_A=float(amps), alpha=float(c.alpha), reference_C=float(c.reference),
                tier=c.net_tier, warnings=list(c.topology_warnings), via_indices=list(map(int, c.selected)),
                ports=[str(p.get('name', i)) for i, p in enumerate(c.cfg['ports'])],
                layout_sha256=_digest(c.mask, c.pixel_node, c.side, c.area, c.a, c.b))


def save_electrical(root: Path, circuit, ambient: float, current: float):
    """Snapshot only existing arrays. Never solve, change a cache or store a factor."""
    root = Path(root)
    meta = dict(format=_FORMAT, ambient_C=float(ambient), current_A=float(current),
                board=_board(circuit.topology), networks=[])
    data = {}
    for i, (name, c, amps) in enumerate(_members(circuit, current)):
        if c._last_voltage is None or c._last_resistance is None:
            raise ValueError(f'{name} 尚无冷态电解，须在热点计算后、热映射前采集')
        if not np.array_equal(c._last_resistance, c.r0 * (1 + c.alpha * (ambient - c.reference))):
            raise ValueError(f'{name} 的电阻缓存不是指定均匀铜温下的冷态结果')
        meta['networks'].append(_network(name, c, amps))
        for key in _FIELDS:
            data[f'{i}_{key}'] = getattr(c, key)
        data[f'{i}_unit_V'] = c._last_voltage
        data[f'{i}_ohm'] = c._last_resistance
    meta['checkpoint_sha256'] = _checkpoint_hash(meta, data.values())
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / 'electrical.npz', **data)
    (root / 'electrical.json').write_text(json.dumps(meta, ensure_ascii=False, allow_nan=False, indent=2),
                                          encoding='utf-8')


def _read(root):
    meta = json.loads((root / 'electrical.json').read_text(encoding='utf-8'))
    _check(meta['format'] == _FORMAT and 1 <= len(meta['networks']) <= 8, '电网络存档版本或网络数无效')
    with np.load(root / 'electrical.npz', allow_pickle=False) as archive:
        rows = [{k: archive[f'{i}_{k}'] for k in (*_FIELDS, 'unit_V', 'ohm')}
                for i in range(len(meta['networks']))]
    expected = meta.pop('checkpoint_sha256')
    _check(_checkpoint_hash(meta, (a for row in rows for a in row.values())) == expected, '电网络存档指纹不一致')
    return meta, rows


def replay_board(root: Path):
    """Rebuild artwork, connectivity and ports. Never dispatch a thermal task."""
    import engine
    from electrical.multinet import build_circuit
    from electrical.topology import Topology, number

    root = Path(root)
    meta, rows = _read(root)
    project = json.loads((root / 'input.json').read_text(encoding='utf-8-sig'))
    cfg = dict(project['electrical'])
    _check(cfg.get('enabled') and cfg.get('action', 'coupled') in ('dc', 'coupled', 'ampacity'),
           '需要正式电气输入')
    _check(float(cfg['current_A']) == meta['current_A'], '额定入口电流与存档不一致')
    # Match electrical.coupling's /run grid selection. Calling only the three
    # stage entry points keeps the frozen worker free of process-wide patches.
    d = dict(project, electrical=cfg, sources=project.get('sources') or [],
             probes=project.get('probes') or [], focus=0)
    if cfg.get('action') != 'dc' and cfg.get('thermal_mode') == 'full_fine':
        d['cell'] = min(float(d['cell']), number(cfg.get('fine_cell_mm', .5), .1, 10, '细热网格'))
    cfg['pixel_mm'] = number(cfg.get('pixel_mm', min(.05, d['cell']/10)), .005, .2, '铜图像素')
    if d.get('files'):
        d['rasterMM'] = min(cfg['pixel_mm'], d['cell']/10, d.get('rasterMM') or .2)
    artwork = {}
    t0 = perf_counter()
    problem, _ = engine.board(d, artwork=artwork)
    topo = Topology(problem, artwork, cfg)
    start = perf_counter()
    circuit = build_circuit(topo, dict(cfg, _sources=d['sources']) if d['sources'] else cfg)
    if hasattr(circuit, 'configure_pulse'):
        circuit.configure_pulse(d)
    end = perf_counter()
    _check(_board(topo) == meta['board'], '铜图、层叠、切边、冲突或过孔拓扑变更')
    for row, ref, member in zip(rows, meta['networks'], _members(circuit, meta['current_A']), strict=True):
        name, c, amps = member
        _check(_network(name, c, amps) == ref, f'{name} 选网、端口、几何或告警变更')
        for key in _FIELDS:
            _check(np.array_equal(getattr(c, key), row[key]), f'{name} 电网络数组 {key} 变更')
    return dict(board_topology_s=start-t0, circuit_s=end-start, elapsed_s=end-t0,
                networks=len(rows), nodes=sum(len(r['injection']) for r in rows),
                branches=sum(len(r['u']) for r in rows), **meta['board'])


def _cold(ref, row, ambient):
    from electrical.dc import Circuit

    # Restore the numeric boundary of Circuit.solve, deliberately dropping
    # the old LU, unit-voltage cache and every electrothermal feedback object.
    c = Circuit.__new__(Circuit)
    for key in _FIELDS:
        setattr(c, key, row[key])
    c.size, c.dofs = len(c.groups), len(c.injection)
    c.a, c.b = c.groups[c.u], c.groups[c.v]
    c.wall = c._factor = c._last_resistance = c._last_voltage = None
    c.alpha, c.reference = ref['alpha'], ref['reference_C']
    current = ref['current_A']
    t0 = perf_counter()
    sol = c.solve(current, ambient)
    elapsed = perf_counter() - t0
    _check(c._factor is not None, '回放未重新分解冷态矩阵')
    _check(np.array_equal(c._last_resistance, row['ohm']), '温度修正后的支路电阻变更')
    unit = row['unit_V']
    amps = (unit[c.a] - unit[c.b]) * current / row['ohm']
    watts = float((amps * amps) @ row['ohm'])
    tol_i = max(1e-10, abs(current)*1e-7)
    tol_w = max(1e-12, watts*1e-7)
    _check(np.allclose(c._last_voltage, unit, rtol=1e-8, atol=1e-12), '单位电流节点电压变更')
    _check(np.allclose(sol['voltage'], unit*current, rtol=1e-8, atol=1e-12), '节点电压变更')
    _check(np.allclose(sol['amps'], amps, rtol=1e-8, atol=tol_i), '支路电流变更')
    # Check signed currents on collapsed degrees of freedom independently of
    # Circuit's physical-node accumulation, including the grounded return.
    flux = np.bincount(c.a, sol['amps'], minlength=c.dofs) - np.bincount(c.b, sol['amps'], minlength=c.dofs)
    kcl = float(np.max(abs(flux-current*c.injection)))
    imbalance = np.bincount(c.u, amps, minlength=c.size) - np.bincount(c.v, amps, minlength=c.size)
    owned = c.owners >= 0
    terminal_i = np.bincount(c.owners[owned], imbalance[owned])
    _check(np.allclose(sol['port_i'], terminal_i, rtol=0., atol=tol_i), '端口电流变更')
    _check(np.allclose(sol['port_v'], unit[c.terminals]*current, rtol=1e-8, atol=1e-12), '端口电压变更')
    errors = np.abs(np.array([sol['power_W'], sol['port_i'] @ sol['port_v'],
                              sol['heat'].sum(), sol['loss'].sum()]) - watts)
    _check(kcl <= tol_i and sol['kcl_error_A'] <= tol_i, '电流守恒复核未通过')
    _check(np.all(errors <= tol_w) and sol['power_error_W'] <= tol_w, '功率守恒复核未通过')
    drops = 1000 * (sol['port_v'][0] - sol['port_v'])
    return dict(name=ref['name'], current_A=current, nodes=c.dofs, branches=len(c.u), elapsed_s=elapsed,
                copper_W=float(sol['power_W']), max_drop_mV=float(np.max(abs(drops))),
                port_names=ref['ports'], port_currents_A=sol['port_i'].tolist(), port_drop_mV=drops.tolist(),
                kcl_error_A=kcl, power_error_W=float(sol['power_error_W']),
                max_power_difference_W=float(errors.max()), max_branch_difference_A=float(np.max(abs(sol['amps']-amps))),
                max_voltage_difference_V=float(np.max(abs(sol['voltage']-unit*current))))


def replay_electrical(root: Path):
    """Reassemble and solve cold DC from numeric checkpoints, without input.json."""
    meta, rows = _read(Path(root))
    nets = [_cold(ref, row, meta['ambient_C']) for ref, row in zip(meta['networks'], rows, strict=True)]
    return dict(ambient_C=meta['ambient_C'], networks=nets, elapsed_s=sum(n['elapsed_s'] for n in nets),
                copper_W=sum(n['copper_W'] for n in nets), max_drop_mV=max(n['max_drop_mV'] for n in nets),
                kcl_error_A=max(n['kcl_error_A'] for n in nets), power_error_W=max(n['power_error_W'] for n in nets))
