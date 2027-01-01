"""One verified artwork, directed loop pairs and transient receiver responses.

A port's ref_start is adjacent to start. The returning current consequently
runs ref_end -> ref_start. The passive receiver senses ref_start - ref_end.
"""
from copy import deepcopy
import hashlib
import json
import math

import progress
from . import board_caps, board_routes, ground, loop_inductance, return_matrix, waveform


_TERMS = ('cm_pF', 'mutual_nH', 'transfer_mOhm')
_PORT = ('start', 'end', 'ref_start', 'ref_end')
_MAX_MEMO = 1024**2


def _net(board, name, label):
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'请指定{label}网名')
    if name in board.get('split', {}):
        raise ValueError(f'{label} {name} 同名铜网分离，须先核实连通性')
    for conflict in board.get('conflicts', ()):
        if name in conflict:
            raise ValueError(f'{label} {name} 与其他网共铜，请核对 ' + '、'.join(conflict))
    if name not in board['nets']:
        raise ValueError(f'{label} {name} 未核实导通，请检查飞针数据、X2 焊盘和镀孔')


def _port(board, row, label, reference, contact, link, bridge=None):
    name = row['name']
    _net(board, name, label)
    port = row.get('port')
    if not isinstance(port, dict) or set(port) != set(_PORT) or any(
            not isinstance(port[k], str) or not port[k].strip() for k in _PORT):
        raise ValueError(f'{label} {name} 请逐一指定去程起止引脚和两端的参考引脚')
    start_ref, end_ref = board_routes.references(row, reference)
    loop = dict(net=name, start=port['start'], end=port['end'], reference=start_ref, end_reference=end_ref,
                return_start=port['ref_end'], return_end=port['ref_start'])
    if start_ref != end_ref:
        loop['reference_link'] = {link['net']: link['pad'], link['other_net']: link['other_pad']}
    if 'harness' in row:
        loop['harness'] = board_routes.harness(row['harness'])
    if bridge:
        loop['bridge'] = bridge
    try:
        # Also check actual contact areas and the outer layer of each link,
        # before starting any numerical work or consulting the extraction memo.
        _, contacts = loop_inductance._selection(board, {label: loop}, reference, label, contact,
                                                 allow_bridge=bool(bridge), board_route=True)
    except ValueError as exc:
        path = ' → '.join((loop['start'], loop['end'], loop['return_start'], loop['return_end']))
        raise ValueError(f'{label} {name}（{path}）{exc}') from exc
    return dict(net=name, port=dict(port), loop=loop, reference=start_ref, end_reference=end_ref,
                contacts=[return_matrix._public(p) for p in contacts])


def _circuit(board, row, reference, occupied, mounted):
    """Separate geometric connections from editable receiver load values."""
    from .board_contacts import validate_shunt

    def register(part):
        ref = part['ref'].casefold()
        if ref in mounted:
            raise ValueError(f"{part['ref']} 位号重复，同一器件不能装配多次")
        mounted.add(ref)

    name = row['name']
    series, primary, extra = row.get('series'), row.get('component'), row.get('extra_component')
    if extra is not None and (series is None or primary is None):
        raise ValueError('第二颗并联电容须同时绑定串阻和第一颗并联电容')
    bridge = None
    load = dict(input_pF=waveform._number(row, 'input_pF', 1e-5, 1e7))
    if series is not None:
        from .board_contacts import validate_series
        other = series.get('other_net') if isinstance(series, dict) else None
        _net(board, other, '串阻另一侧')
        if other in occupied:
            raise ValueError(f'串阻另一侧 {other} 不能与参考网、施扰网或任一受扰路径重复')
        occupied.add(other)
        resistance = validate_series(board, name, reference, series)
        load['filter_ohm'] = ground._number(resistance, 0., 1e7, '串联电阻 Ω')
        register(series)
        bridge = {k: series[k] for k in ('pad', 'other_pad', 'other_net')}
    for second, part in enumerate((primary, extra)):
        if part is None:
            continue
        side = part.get('side', None if second else 'input') if isinstance(part, dict) else None
        if side not in ('source', 'input'):
            raise ValueError('并联电容须选择串阻源侧或接收侧')
        if second and side == load['filter_cap_side']:
            raise ValueError('两颗并联电容须分别绑定在串阻两侧')
        net = bridge['other_net'] if bridge and side == 'input' else name
        value = validate_shunt(board, net, reference, part)
        register(part)
        if second:
            load['filter_extra_pF'] = ground._number(value, 0., 1e7, '第二颗并联电容 pF')
        elif bridge:
            # Cin remains the physical input load. Cf enters exactly once,
            # on the declared side of the two-node waveform model.
            load.update(filter_pF=ground._number(value, 0., 1e7, '并联电容 pF'), filter_cap_side=side)
        else:
            load['input_pF'] = ground._number(load['input_pF']+value, 1e-5, 1e7, '并联后的输入电容 pF')
    return bridge, load


def _validate(d, board, cfg):
    if cfg.get('confirmed') is not True:
        raise ValueError('请先确认叠层、板外闭合、端口方向、回流电流及接收工况')
    engine = cfg.get('engine', 'analytic')
    if engine not in ('analytic', 'ngspice'):
        raise ValueError('未知的板图瞬态求解器')
    if engine == 'analytic' and cfg.get('periodic') is not True:
        raise ValueError('板上瞬态要求 PWM 周期稳态')
    if type(cfg.get('known_terms_only', False)) is not bool:
        raise ValueError('仅计算已知项的确认值无效')
    sources = waveform._named(cfg, 'sources')
    receivers = waveform._named(cfg, 'receivers')
    for item in [cfg, *sources, *receivers]:
        return_matrix._check_impedance(item)
        if any(k in item for k in (*_TERMS, 'couplings', 'coupling_before_pct', 'matrix', 'bridge',
                                    'cm_source_pF', 'cm_input_pF')):
            raise ValueError('板上提取不接受手填耦合参数，请移除旧矩阵')
        if any(item.get(k, 0) != 0 for k in ('filter_ohm', 'filter_pF', 'filter_extra_pF', 'filter_enabled')):
            raise ValueError('板上瞬态仅支持绑定焊盘的器件，不能叠加手填滤波参数')
    if any(s.get(k) is not None for s in [cfg, *sources] for k in ('component', 'extra_component', 'series')):
        raise ValueError('仅可在受扰路径绑定串联电阻和并联电容')
    if 'harness' in cfg or 'end_reference' in cfg or any('reference_link' in r for r in sources+receivers):
        raise ValueError('线束和出口参考须按路径指定，参考跨接须全板统一指定')
    reference = cfg.get('reference')
    _net(board, reference, '默认参考')
    pairs = [board_routes.references(r, reference) for r in sources+receivers]
    for pair in pairs:
        for net in pair:
            _net(board, net, '端口参考')
    link = board_routes.validate_link(cfg, pairs)
    refs = sorted({net for pair in pairs for net in pair})
    names = [r['name'] for r in sources+receivers] + sorted(set(refs) | {reference})
    occupied = set(names)
    if len(occupied) != len(names):
        raise ValueError('施扰、受扰、参考网须互不重复，每网仅支持一条路径')
    if not 1 <= len(board['layers']) <= 6:
        raise ValueError('全板互容筛查支持 1 至 6 个铜层')
    ground._stack(d, len(board['layers']))
    height = cfg.get('closure_mm')
    if type(height) not in (float, int) or height not in loop_inductance._HEIGHTS:
        raise ValueError('板外闭合高度请选择 0.5、1 或 1.5 mm')
    contact = ground._number(cfg.get('contact_mm'), .05, 5., '接触直径 mm')
    settings = dict(reference=reference, references=refs, reference_link=link,
                    contact_mm=contact, closure_mm=float(height),
                    er=ground._number(cfg.get('er'), 1., 15., '相对介电常数 Dk'),
                    pitch_mm=ground._number(cfg.get('pitch_mm', .16), .1, .5, '电场网格 mm'),
                    mesh_mm=ground._number(cfg.get('mesh_mm'), .25, 1.5, '回路细网格 mm'),
                    temperature_C=ground._number(cfg.get('temperature_C'), -50., 200., '铜温 ℃'),
                    sources=[_port(board, s, '施扰源', reference, contact, link) for s in sources],
                    receivers=[])

    # The two engines share only the board extraction. Reject unsupported
    # loads before any expensive field solve, including on a cache hit.
    if any('ladder' in s for s in sources) or any('stimulus' in r for r in receivers):
        raise ValueError('激励只可用于施扰网，外接电路只可用于受扰端')
    if engine == 'ngspice':
        from . import spice, spice_runtime
        if cfg.get('periodic') is not False:
            raise ValueError('ngspice 需要指定有限仿真时长')
        spice.validate(cfg)
        stop = cfg['duration_ns']
        spice_runtime.executable()
    else:
        if (any('stimulus' in s for s in sources) or any('ladder' in r for r in receivers)
                or 'duration_ns' in cfg or 'step_ns' in cfg):
            raise ValueError('自定义激励、外接电路与指定时长需使用 ngspice')
        _, _, breaks, _, _ = waveform._schedule(cfg, sources, receivers, True, True)
        stop = float(breaks[-1])
    loads, mounted = [], set()
    for row in receivers:
        waveform._number(row, 'receiver_ohm', 1e-4, 1e9)
        waveform._number(row, 'limit_mV', 1e-9, 1e9)
        waveform._number(row, 'sample_ns', 0., stop)
        _, end_ref = board_routes.references(row, reference)
        bridge, load = _circuit(board, row, end_ref, occupied, mounted)
        settings['receivers'].append(_port(board, row, '受扰端', reference, contact, link, bridge))
        loads.append(load)
    # Reject a too-large off-board route before launching the field solve.
    for s in settings['sources']:
        for r in settings['receivers']:
            if s['loop'].get('harness') or r['loop'].get('harness'):
                loops = [(p['loop'], p['contacts']) for p in (s, r)]
                loop_inductance._grid(board, settings['mesh_mm'], len(board['layers']), loops)
    return settings, loads


def _mutual(d, board, settings, source, receiver):
    h = settings['closure_mm']
    report = loop_inductance.estimate(d, board, dict(
        source=source['loop'], victim=receiver['loop'], reference=settings['reference'],
        mesh_mm=settings['mesh_mm'], contact_mm=settings['contact_mm'], assume_closure=True),
        allow_bridge='bridge' in receiver['loop'], board_route=True)
    # The legacy estimate reports the 1 mm case. Select both heights from
    # the actual sweep, keeping both loops at one height on a shared jumper.
    study = report.get('closure_sensitivity')
    if not study:
        # Invalid paths, budgets and failed unit-current solves cannot be
        # made valid by checking "known terms only".
        raise ValueError(f"{source['net']} → {receiver['net']} 互感提取失败，{report['warnings'][-1]}")
    selected = next(case for case in study['cases']
                    if case['source_height_mm'] == case['victim_height_mm'] == h)
    reason = None
    if report['status'] != 'estimated':
        reason = '1 mm 基准未收敛，' + report['warnings'][-1]
    elif selected['status'] != 'estimated':
        reason = f'{h:g} mm 闭合高度的互感未通过两档网格复核，请细化网格'
    return selected, reason, report


def _split(source_cm, input_cm):
    total = source_cm + input_cm
    return dict(cm_pF=total, coupling_before_pct=100.*(source_cm/total) if total else 0.)


def _extract(d, board, settings, partial):
    sources, receivers = settings['sources'], settings['receivers']
    ref = settings['reference']
    omitted = []

    def missing(a, b, term, reason, **location):
        if not partial:
            raise ValueError(f'{a} → {b} 的 {term} 未解析，{reason}。'
                             '请核对网格和端口，或明确选择仅计算已知项。')
        omitted.append(dict(source=a, receiver=b, term=term, reason=reason, **location))

    endpoints, extra = [], []
    for r in receivers:
        bridge = r['loop'].get('bridge')
        net = bridge['other_net'] if bridge else r['net']
        target = extra if bridge else endpoints
        target.append(dict(net=net, pin=r['port']['end'], reference_pin=r['port']['ref_end'],
                           reference_net=r['end_reference']))
    caps = board_caps.extract(d, board, dict(
        aggressors=[s['net'] for s in sources], victims=[r['net'] for r in receivers],
        endpoints=endpoints, reference=ref, er=settings['er'], pitch_mm=settings['pitch_mm']),
        extra_victims=extra, references=settings['references'])
    cells = {(c['aggressor'], c['victim']): c for c in caps['cells']}

    def capacitance(a, b, net, side):
        cell = cells.get((a, net))
        if cell is None:
            raise ValueError(f'{a} → {net} 未纳入全板互容矩阵，请检查网络和求解规模')
        if cell['status'] == 'estimated':
            return ground._number(cell['cm_pF'], 0., 1e6, f'{a} → {net} 互容 pF')
        reason = '、'.join(cell['warnings']) or '全板电场未收敛'
        if side:
            label = '源侧' if side == 'source' else '接收侧'
            missing(a, b, 'cm_pF', f'串阻{label} {net}，{reason}', net=net, side=side)
        else:
            missing(a, b, 'cm_pF', reason)
        return None

    capacitances = {}
    for r in receivers:
        b, bridge = r['net'], r['loop'].get('bridge')
        for s in sources:
            a = s['net']
            ca = capacitance(a, b, b, 'source' if bridge else None)
            if bridge:
                other = bridge['other_net']
                cb = capacitance(a, b, other, 'input')
                pair = dict(receiver_other_net=other, cm_source_pF=ca, cm_input_pF=cb,
                            cm_pF=None, coupling_before_pct=None)
                if ca is not None and cb is not None:
                    pair.update(_split(ca, cb))
                capacitances[a, b] = pair
            else:
                capacitances[a, b] = dict(cm_pF=ca)

    returns = board_routes.solve(d, board, settings)
    # Keep full solver diagnostics with their own evidence. In particular
    # the return solver describes a unit response, never a missing PWM input.
    warnings = list(board['warnings'])
    if len(board['layers']) > 1 and not d.get('gaps'):
        warnings.append('未提供逐层介质厚度，按剩余板厚等分。')
    if d.get('vias') or d.get('manual_via_count'):
        warnings.append('只使用导入钻孔，未合并手动添加的过孔。')
    warnings.append('全板静电场将未激励铜钳到交流地。回流按固定铜温的直流分布计算，'
                    '未建模高频回流、趋肤及邻近效应。网格差不能作为误差上界。')
    if len(settings['references']) > 1:
        warnings.append('参考网分别求解。无共用铜段和共用跨接的网对直流转移电阻为零。'
                        '静电场假定各参考均为交流地，不适用于参考共模电位未知的浮地系统。')
    if settings['reference_link']:
        warnings.append('跨网回程仅允许一个指定的星形连接，按给定直流电阻和直连几何计算。'
                        '未计并联回流、频变器件阻抗和参考之间的寄生电容。')
    matrix, critical = [], []
    for i, r in enumerate(receivers):
        row = []
        for j, s in enumerate(sources):
            a, b = s['net'], r['net']
            progress.emit_now(message=f'提取有向互感 {a} → {b}（{i*len(sources)+j+1}/{len(sources)*len(receivers)}）')
            case, reason, loop = _mutual(d, board, settings, s, r)
            if reason:
                missing(a, b, 'mutual_nH', reason)
            m = None if reason else case['mutual_nH']
            if loop['closure_sensitivity']['sign_change']:
                critical.append(f'{a} → {b} 的互感随板外闭合高度变号，请核对接线和回流方向。')
            if m is not None and abs(case['closure_terms_nH']) > .5*abs(m):
                critical.append('有网对的板外连接积分项超过总互感绝对值的一半，实际布线可能改变符号。')
            routed = {}
            if 'direct_sensitivity' in loop:
                h = settings['closure_mm']
                control = loop['direct_sensitivity']
                # The direct comparison has its own mesh check at each height.
                selected = next(c for c in control['cases']
                                if c['source_height_mm'] == c['victim_height_mm'] == h)
                direct = selected['mutual_nH'] if selected['status'] == 'estimated' else None
                comparable = direct is not None and m is not None
                changed = comparable and direct*m < 0
                routed['harness_sensitivity'] = dict(
                    direct_mutual_nH=direct, delta_nH=m-direct if comparable else None, sign_change=changed)
                if changed:
                    critical.append(f'{a} → {b} 的互感相对直连变号，请核对板外线束。')
                if direct is None:
                    warnings.append(f'{a} → {b} 的直连对照未通过两档网格复核，无法评估线束差异。')
            row.append(dict(source=a, receiver=b, source_port=s['port'], receiver_port=r['port'],
                            source_reference=s['reference'], source_end_reference=s['end_reference'],
                            receiver_reference=r['reference'], receiver_end_reference=r['end_reference'],
                            closure_mm=settings['closure_mm'], closure_case=case, mutual_nH=m,
                            transfer_mOhm=returns['transfer_mOhm'][i][j],
                            drive_mOhm=returns['drives'][j]['drive_mOhm'], loop=loop,
                            **routed, **capacitances[a,b]))
        if not any(cell.get(k) is not None for cell in row for k in (*_TERMS, 'cm_source_pF', 'cm_input_pF')):
            raise ValueError(f"{r['net']} 缺少全部耦合项，不能计算波形")
        matrix.append(row)
    return dict(matrix=matrix, capacitance=caps, returns=returns,
                warnings=list(dict.fromkeys(warnings+critical)), critical_warnings=list(dict.fromkeys(critical)),
                omitted=omitted)


def _board_id(d):
    # Fingerprint the complete board input, including copper order, raw
    # artwork, profile, drill files, plating, stackup and the flying-probe map.
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    for chunk in encoder.iterencode({k:v for k,v in d.items() if k != 'signal_integrity'}):
        digest.update(chunk.encode('utf-8'))
    return digest.hexdigest()


def solve(d, board, cfg, memo=None):
    settings, loads = _validate(d, board, cfg)
    partial = cfg.get('known_terms_only', False)
    # The caller discards this memo on ANY change to the exact board request.
    # Only immutable bytes of the last successful extraction are retained.
    reused = bool(memo and memo['settings'] == settings)
    data = json.loads(memo['data']) if reused else _extract(d, board, settings, partial)
    omitted = data['omitted']
    if omitted and not partial:
        first = omitted[0]
        raise ValueError(f"{first['source']} → {first['receiver']} 的 {first['term']} 未解析，"
                         f"{first['reason']}。请先补齐或明确选择仅计算已知项。")

    use_spice = cfg.get('engine') == 'ngspice'
    progress.emit_now(message='ngspice 正在求解接收端瞬态电路' if use_spice else '按已核实的端口方向和激励计算接收端周期波形')
    exclusions = {(v['source'], v['receiver'], v['term'], v.get('side')) for v in omitted}

    def coupling(cell, key, side=None):
        # Only explicitly omitted terms may contribute no excitation or
        # loading. Preserve nulls throughout the exported evidence.
        if (cell['source'], cell['receiver'], key, side) in exclusions:
            return 0.
        value = cell.get(f'cm_{side}_pF' if side else key)
        if value is None or not math.isfinite(value):
            raise ValueError(f"{cell['source']} → {cell['receiver']} 的 {key} 提取结果无效")
        return value

    receivers = []
    for receiver, row in zip(cfg['receivers'], data['matrix']):
        links = []
        for cell in row:
            if receiver.get('series') is not None:
                link = _split(coupling(cell, 'cm_pF', 'source'), coupling(cell, 'cm_pF', 'input'))
            else:
                link = dict(cm_pF=coupling(cell, 'cm_pF'))
            link.update(mutual_nH=coupling(cell, 'mutual_nH'), transfer_mOhm=coupling(cell, 'transfer_mOhm'))
            links.append(link)
        receivers.append(dict(name=receiver['name'], receiver_ohm=receiver['receiver_ohm'],
                              input_pF=receiver['input_pF'], sample_ns=receiver['sample_ns'],
                              limit_mV=receiver['limit_mV'], couplings=links))
    loaded = [dict(r, **load) for r, load in zip(receivers, loads)]
    has_series = any('filter_ohm' in load for load in loads)
    if use_spice:
        from . import spice
        result, baseline = spice.solve(cfg, loaded, receivers)
        if omitted:
            # A standalone deck would lose the warning about missing terms.
            result.pop('deck', None)
    else:
        conditions = dict(frequency_kHz=cfg['frequency_kHz'], periodic=True, sources=cfg['sources'])
        result = waveform.solve_waveform(dict(conditions, receivers=loaded), board=True)
        baseline = None
        if has_series or any(r.get('component') is not None for r in cfg['receivers']):
            # Keep both geometric couplings. Omitting filter_ohm shorts the series link.
            baseline = waveform.solve_waveform(dict(conditions, receivers=receivers), board=True)

    warnings = list(data['warnings'])
    if omitted:
        warnings.insert(0, '仅计算已知项，缺项不代表零耦合。波形和超限时间不能用于达标判断。')
    warnings.append(f"按两回路各 {settings['closure_mm']:g} mm 的板外高度闭合，无折点时按直连。"
                    "回流按去程终点参考脚流向起点参考脚，"
                    "探针取受扰起点参考减终点参考。共阻项和互感项采用同一施扰电流。")
    if has_series:
        warnings.append('串阻两侧各用一个集中节点，分别计入互容。整条回路的互感电动势'
                        '统一施加在戴维南源端，未分段分配。对照组保持相同铜图与端口，串阻短接且不装并联电容。')
    warnings.append('仅接入已绑定的器件。其余焊盘保留铜面寄生，未自动接入其他器件、跨网支路或线束。')
    if any(p['loop'].get('harness') for p in settings['sources'] + settings['receivers']):
        warnings.append('线束按板图坐标的折线投影，仅改变互感积分，未计线束电容、电阻、传输延时或屏蔽。'
                        '直连对照保持相同端口和闭合高度。')
    input_caps = [load['input_pF'] + (load['filter_pF'] if load.get('filter_cap_side') == 'input'
                                      else load.get('filter_extra_pF', 0.))
                  for load in loads]
    evidence = dict(board_sha256=_board_id(d), layers=list(board['layers']),
                    origin_mm=list(board['origin_mm']), copper_um=list(d['cu']),
                    thick_mm=d['thick'], plating_um=d['plate'], gaps_mm=list(d.get('gaps') or []),
                    settings=settings, conditions=deepcopy(cfg), loaded_input_pF=input_caps,
                    receiver_loads=loads,
                    capacitance=data['capacitance'], returns=data['returns'])
    if memo is not None and not reused:
        encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
        memo.clear()
        if len(encoded) <= _MAX_MEMO:
            memo.update(settings=deepcopy(settings), data=encoded)
    output = dict(action='board_transient', reference=settings['reference'], waveform=result,
                  baseline=baseline, matrix=data['matrix'], warnings=warnings,
                  critical_warnings=data['critical_warnings'],
                  known_terms_only=bool(omitted), omitted=omitted, provenance=evidence, extraction_reused=reused)
    if 'peec' in cfg:
        from . import peec
        peec.apply(d, board, cfg, settings, loaded, receivers, output)
    return output
