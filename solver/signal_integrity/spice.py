"""Finite-window board simulations with a generated, numeric-only ngspice deck.

The extracted capacitances terminate at the physical electrodes. The optional
ladder extends the last electrode to the chip input. The receiver resistance
is the Thevenin source impedance, not an extra termination.
"""
from pathlib import Path
import tempfile

import numpy as np

from . import waveform
from .stimulus import MAX_POINTS, generate, pwm_points
from .spice_result import read_raw, summarize


_FIELDS = {
    'R': {'ohm': (1e-4, 1e9)},
    'L': {'nH': (.001, 1e9), 'dcr_ohm': (0., 1e6)},
    'C': {'pF': (1e-5, 1e9), 'esr_ohm': (0., 1e6), 'esl_nH': (0., 1e6)},
    'FB': {'ohm': (1e-4, 1e9), 'nH': (.001, 1e9), 'dcr_ohm': (0., 1e6)},
    'TVS': {'bv_V': (.1, 1e5), 'rs_ohm': (1e-4, 1e6), 'pF': (0., 1e9)},
}


def _ladder(receiver):
    parts = receiver.get('ladder', [])
    if not isinstance(parts, list) or len(parts) > 12:
        raise ValueError('每条接收路径的外接梯形网络最多 12 个元件')
    for part in parts:
        kind = part.get('kind') if isinstance(part, dict) else None
        if not isinstance(kind, str) or kind not in _FIELDS:
            raise ValueError('仅支持 R、L、C、FB 和 TVS 元件')
        if set(part) != {'kind', 'connection', *_FIELDS[kind]}:
            raise ValueError(f'{kind} 参数不完整或含未知字段，不接受自定义模型')
        if part['connection'] not in ('series', 'shunt'):
            raise ValueError('元件须选择串联或并联')
        if kind == 'TVS' and part['connection'] != 'shunt':
            raise ValueError('单向 TVS 仅支持并联到参考地')
        for field, bounds in _FIELDS[kind].items():
            waveform._number(part, field, *bounds)
    return parts


def _inputs(cfg, duration, step):
    for source in cfg['sources']:
        if 'stimulus' in source:
            waves = generate(source, duration, step)
            yield waves['voltage'], waves['current'], None
        else:
            frequency = waveform._number(source if 'frequency_kHz' in source else cfg,
                                         'frequency_kHz', .001, 1e5)
            voltage, current = waveform._excitation(source, 1e6/frequency, True, True)
            yield pwm_points(voltage, duration), pwm_points(current, duration), frequency


def _prepare(cfg):
    sources = waveform._named(cfg, 'sources')
    receivers = waveform._named(cfg, 'receivers')
    if any(key in item for item in [cfg, *sources, *receivers]
           for key in ('netlist', 'deck', 'command', 'commands', 'script', 'include', 'model', 'executable')):
        raise ValueError('不接受外部网表、脚本、模型或程序路径')
    duration = waveform._number(cfg, 'duration_ns', .01, 1e9)
    step = waveform._number(cfg, 'step_ns', .001, duration)
    if duration/step > 500000:
        raise ValueError('ngspice 预计超过 50 万步，请缩短时长或增大最大步长')
    for receiver in receivers:
        waveform._number(receiver, 'sample_ns', 0., duration)
        _ladder(receiver)
    return duration, step, list(_inputs(cfg, duration, step))


def validate(cfg):
    """Reject unsupported requests before starting an expensive field solve."""
    _prepare(cfg)


def _pwl(lines, node, wave, duration):
    t, y = (np.asarray(a, dtype=float) for a in wave)
    if (t.ndim != 1 or y.shape != t.shape or not 2 <= len(t) <= MAX_POINTS or
            t[0] != 0 or t[-1] != duration or not np.all(np.diff(t) > 0) or
            not np.all(np.isfinite(y))):
        raise ValueError('激励时间轴或幅值不合法')
    lines.append(f'V{node} {node} 0 DC {y[0]:.17g} PWL(')
    for start in range(0, len(t), 8):
        lines.append('+ ' + ' '.join(f'{x*1e-9:.17g} {v:.17g}'
                                     for x, v in zip(t[start:start+8], y[start:start+8])))
    lines[-1] += ')'


def _part(lines, tag, part, node):
    kind = part['kind']
    end = 'n'+tag if part['connection'] == 'series' else '0'
    next_node = node if end == '0' else end
    if kind == 'R':
        lines.append(f"R{tag} {node} {end} {part['ohm']:.17g}")
    elif kind == 'TVS':
        # Negative excursions forward-bias the diode. Positive excursions
        # see reverse avalanche. Fixed shunt C is independent of bias.
        lines.append(f'D{tag} 0 {node} tv{tag}')
        lines.append(f".model tv{tag} D(BV={part['bv_V']:.17g} IBV=1m RS={part['rs_ohm']:.17g})")
        if part['pF']:
            lines.append(f"C{tag} {node} 0 {part['pF']*1e-12:.17g}")
    else:
        resistance = part['esr_ohm' if kind == 'C' else 'dcr_ohm']
        if resistance:
            lines.append(f'R{tag} {node} r{tag} {resistance:.17g}')
            node = 'r'+tag
        if kind == 'C':
            if part['esl_nH']:
                lines.append(f"L{tag} {node} l{tag} {part['esl_nH']*1e-9:.17g}")
                node = 'l'+tag
            lines.append(f"C{tag} {node} {end} {part['pF']*1e-12:.17g}")
            if end != '0':
                # Give each AC-coupled stage a DC reference even when
                # terminated solely by a capacitive input.
                lines.append(f'Rbias{tag} {end} 0 1e12')
        else:
            lines.append(f"L{tag} {node} {end} {part['nH']*1e-9:.17g}")
            if kind == 'FB':
                lines.append(f"Rloss{tag} {node} {end} {part['ohm']:.17g}")
    return next_node


def _channel(lines, i, row, original, ladder, compare):
    number = waveform._number
    resistance = number(row, 'receiver_ohm', 1e-4, 1e9)
    cin = number(original, 'input_pF', 1e-5, 1e7)
    series = number(row, 'filter_ohm', 0., 1e7) if 'filter_ohm' in row else 0.
    # With no physical series part, board_transient folds the physical
    # capacitor into input_pF. Keep that load on the board before the ladder.
    shunt = (number(row, 'filter_pF', 0., 1e7) if 'filter_pF' in row
             else number(row, 'input_pF', 1e-5, 1e7)-cin)
    before = f'a{i}'
    after = f'b{i}' if series else before
    raw = f'base{i}'
    emf = '0'
    for j, pair in enumerate(row['couplings']):
        tag = f'{i}_{j}'
        cm = number(pair, 'cm_pF', 0., 1e6)
        ratio = number(pair, 'coupling_before_pct', 0., 100.)*.01 if 'coupling_before_pct' in pair else 1.
        rt = number(pair, 'transfer_mOhm', -1e6, 1e6)*1e-3
        m = number(pair, 'mutual_nH', -1e6, 1e6)
        lines.append(f'Ert{tag} r{tag} {emf} i{j} 0 {rt:.17g}')
        lines.append(f'Em{tag} e{tag} r{tag} d{j} 0 {m:.17g}')
        emf = 'e'+tag
        for side, tap, pf in [('a', before, cm*ratio), ('b', after, cm*(1-ratio)),
                              ('raw', raw, cm if compare else 0.)]:
            if pf:
                lines.append(f'C{side}{tag} v{j} {tap} {pf*1e-12:.17g}')
    lines.append(f'Rsource{i} {emf} {before} {resistance:.17g}')
    if series:
        lines.append(f'Rboard{i} {before} {after} {series:.17g}')
    if shunt:
        tap = before if row.get('filter_cap_side') == 'source' else after
        lines.append(f'Cboard{i} {tap} 0 {shunt*1e-12:.17g}')
    if 'filter_extra_pF' in row:
        extra = number(row, 'filter_extra_pF', 0., 1e7)
        tap = after if row['filter_cap_side'] == 'source' else before
        lines.append(f'Cextra{i} {tap} 0 {extra*1e-12:.17g}')
    tap = after
    for k, part in enumerate(ladder):
        tap = _part(lines, f'x{i}_{k}', part, tap)
    lines.append(f'Cin{i} {tap} 0 {cin*1e-12:.17g}')
    nodes = [tap]
    if compare:
        lines.extend([f'Rraw{i} {emf} {raw} {resistance:.17g}',
                      f'Crawinput{i} {raw} 0 {cin*1e-12:.17g}'])
        nodes.append(raw)
    return nodes


def _deck(cfg, loaded, receivers, duration, step, inputs):
    # All names are internal indices. No input strings, paths, templates,
    # model bodies or directives are interpolated into the generated program.
    lines = ['PCB SI finite transient',
             '.options method=gear maxord=2 reltol=1e-6 vntol=1e-12 abstol=1e-15']
    for j, (voltage, current, _) in enumerate(inputs):
        _pwl(lines, f'v{j}', voltage, duration)
        _pwl(lines, f'i{j}', current, duration)
        # Imposed current through a 1 nH sensor encodes dI/dt in A/ns.
        lines.extend([f'Gsense{j} 0 d{j} i{j} 0 1', f'Lsense{j} d{j} 0 1n'])
    rows = cfg['receivers']
    compare = any(r.get('ladder') or r.get('component') or r.get('series') for r in rows)
    nodes = []
    for i, (row, original, receiver) in enumerate(zip(loaded, receivers, rows, strict=True)):
        if len(row['couplings']) != len(inputs):
            raise ValueError('施扰源数量与提取结果不一致')
        saved = _channel(lines, i, row, original, _ladder(receiver), compare)
        lines.append(f'* RX {i+1}: output={saved[0]}' + (f' baseline={saved[1]}' if compare else ''))
        nodes.extend(saved)
    lines.append('.save ' + ' '.join(f'v({node})' for node in nodes))
    lines.extend([f'.tran {step*1e-9:.17g} {duration*1e-9:.17g} 0 {step*1e-9:.17g}', '.end', ''])
    return '\n'.join(lines), nodes, compare


def solve(cfg, loaded, receivers):
    """Run every channel and corresponding baseline in one ngspice process."""
    from .spice_runtime import run_spice
    duration, step, inputs = _prepare(cfg)
    deck, nodes, compare = _deck(cfg, loaded, receivers, duration, step, inputs)
    with tempfile.TemporaryDirectory(prefix='pcb-si-') as directory:
        work = Path(directory)
        (work/'circuit.cir').write_text(deck, encoding='ascii')
        (work/'spinit').write_text('set num_threads=1\nset filetype=binary\n', encoding='ascii')
        status = run_spice(['-n', '-b', '-r', 'trace.raw', 'circuit.cir'], work, 60)
        if status:
            raise ValueError(f'ngspice 求解失败（退出码 {status}），请核对电路拓扑、元件数值与仿真步长')
        traces = read_raw(work/'trace.raw', nodes, duration)
    sources = [dict(name=s['name'], frequency_kHz=f, period_ns=1e6/f if f else None,
                    cycles=duration*f/1e6 if f else None) for s, (_, _, f) in zip(cfg['sources'], inputs)]
    result, baseline = summarize(traces, sources, receivers, duration, step, compare)
    parts = [part for row in cfg['receivers'] for part in row.get('ladder', [])]
    if any(p['kind'] == 'TVS' for p in parts):
        result['warnings'].append('单向 TVS 按零信号偏置下的二极管和固定结电容估算，击穿电流参数 1 mA。'
                                  '实际偏置会改变钳位，不能据此判断浪涌耐量。')
    if any(p['kind'] == 'C' and p['connection'] == 'series' for p in parts):
        result['warnings'].append('每个串联电容下游接 1 TΩ 到参考地，用于确定隔直后的初始工作点。')
    if len(deck) <= 2*1024**2:
        result['deck'] = deck
    return result, baseline
