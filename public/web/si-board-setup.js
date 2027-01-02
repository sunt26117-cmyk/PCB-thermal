// Saved drafts contain only editable inputs. Never reuse extracted data or consent.
import { references, checkRouteDraft, readRoute, checkLinkDraft, readReferenceLink } from './si-board-routing.js';
import { readLadder } from './si-ladder.js';
import { validateStimulus, readStimulus } from './si-board-stimulus.js';
import { WAVE_FIELDS } from './signal-integrity-core.js';
import { checkPeecDraft, readPeec } from './si-peec-settings.js';

export const SOURCE = ['swing_V', 'current_A', 'rise_ns', 'fall_ns', 'current_rise_ns',
  'current_fall_ns', 'duty_pct', 'delay_ns', 'phase_deg'];
export const RECEIVER = ['receiver_ohm', 'input_pF', 'limit_mV', 'sample_ns'];
export const CAPACITORS = ['component', 'extra_component'];
export const PCBA_CLOSURE_MM = 1;
export const SETTINGS = ['frequency_kHz', 'er', 'pitch_mm', 'mesh_mm', 'temperature_C', 'contact_mm', 'closure_mm'];
export const FIELDS = new Map([...WAVE_FIELDS,
  ['duration_ns', '仿真时长', 'ns', 50000, .01, 1e9],
  ['step_ns', '最大步长', 'ns', 2, .001, 1e9],
  ['resistance_mOhm', '跨接电阻', 'mΩ', '', 0, 1e6],
  ['phase_deg', '相位延后', '°', 0, -360, 360],
  ['er', '介电常数 Dk', '', '', 1, 15],
  ['pitch_mm', '电场细网格', 'mm', 0.16, 0.10, 0.5],
  ['mesh_mm', '回路网格', 'mm', 1, 0.25, 1.5],
  ['contact_mm', '接触直径', 'mm', 0.35, 0.05, 5],
  ['temperature_C', '铜温', '°C', 20, -50, 200],
  ['closure_mm', '端部闭合高度', 'mm', PCBA_CLOSURE_MM],
  ['value_ohm', '串联电阻', 'Ω', '', 1e-6, 1e7],
  ['value_pF', '并联电容', 'pF', '', 1e-5, 1e7],
].map(row => [row[0], row]));
const defaults = keys => Object.fromEntries(keys.map(k => [k, FIELDS.get(k)[3]]));
export const blankPort = () => ({ start: '', end: '', ref_start: '', ref_end: '' });
export const newPath = source => ({ name: '', port: blankPort(), ...defaults(source ? SOURCE : RECEIVER) });
export function newSetup() {
  return { reference: '', ...defaults(SETTINGS), engine: 'auto', ...defaults(['duration_ns', 'step_ns']), sources: [newPath(true)], receivers: [newPath(false)] };
}

export function legacyClosurePaths(setup) {
  return [...setup.sources, ...setup.receivers].filter(row =>
    ['start', 'end'].some(side => row.harness?.[side]?.length));
}

export function usesLegacyClosure(setup) {
  return legacyClosurePaths(setup).length > 0 || Number(setup.closure_mm) !== PCBA_CLOSURE_MM;
}

export function needsSpice(s) {
  return s.sources.some(r => r.stimulus) || s.receivers.some(r => r.ladder?.length);
}

export function reversePath(row, fallback) {
  if (row.end_reference) {
    const refs = references(row, fallback);
    row.reference = refs.end;
    row.end_reference = refs.start;
    if (row.reference === fallback) delete row.reference;
    if (refs.start === refs.end) delete row.end_reference;
  }
  if (row.harness) {
    const { start, end } = row.harness;
    row.harness = { ...(end ? { start: end } : {}), ...(start ? { end: start } : {}) };
  }
  const { start, end, ref_start, ref_end } = row.port;
  row.port = { start: end, end: start, ref_start: ref_end, ref_end: ref_start };
  if (row.series) {
    const r = row.series;
    [row.name, r.other_net] = [r.other_net, row.name];
    [r.pad, r.other_pad] = [r.other_pad, r.pad];
    for (const key of CAPACITORS) {
      const c = row[key];
      if (c) c.side = c.side === 'source' ? 'input' : 'source';
    }
  }
}

function twoPadParts(board, name, kind) {
  if (!name || !board) return [];
  const parts = new Map();
  for (const n of board.nets) for (const pin of n.pins) {
    const ref = pin.id.slice(0, pin.id.lastIndexOf('_'));
    if (ref.match(/^[A-Za-z]+/)?.[0].toUpperCase() !== kind) continue;
    if (!parts.has(ref)) parts.set(ref, []);
    parts.get(ref).push({ net: n.name, pin });
  }
  const result = [];
  for (const [ref, pins] of parts) {
    if (pins.length !== 2) continue;
    const a = pins.find(p => p.net === name)?.pin;
    const b = pins.find(p => p.net !== name);
    if (a && b && (a.layer === b.pin.layer || a.diameter || b.pin.diameter))
      result.push({ ref, pad: a.id, other_pad: b.pin.id, other_net: b.net });
  }
  return result;
}

export function shunts(board, name, reference) {
  return twoPadParts(board, name, 'C').filter(p => p.other_net === reference).map(p => ({
    kind: 'C', ref: p.ref, pad: p.pad, ground_pad: p.other_pad, value_pF: '',
  }));
}

export function resistors(board, name, reference) {
  return twoPadParts(board, name, 'R').filter(p => p.other_net !== reference)
    .map(p => ({ kind: 'R', ...p, value_ohm: '' }));
}

export function receiverShunts(board, row, reference) {
  const first = shunts(board, row.name, reference);
  if (!row.series) return first;
  return [...first.map(c => ({ ...c, side: 'source' })),
    ...shunts(board, row.series.other_net, reference).map(c => ({ ...c, side: 'input' }))];
}

export function terminalNet(row, key, reference) {
  if (key === 'ref_start') return references(row, reference).start;
  if (key === 'ref_end' || key === 'ground_pad' || key === 'extra_ground_pad') return references(row, reference).end;
  if (row.series && (key === 'end' || key === 'other_pad' ||
      (key === 'pad' && row.component?.side !== 'source') ||
      (key === 'extra_pad' && row.extra_component?.side === 'input'))) return row.series.other_net;
  return row.name;
}

const assert = (ok, message) => { if (!ok) throw Error(message); };
const record = v => v && typeof v === 'object' && !Array.isArray(v);
const text = v => typeof v === 'string' && v.length <= 1024;
const editable = (obj, keys) => keys.every(k => text(obj[k]) || Number.isFinite(obj[k]));
export function validateSetup(s) {
  if (s == null) return;
  const paths = (rows, keys) => Array.isArray(rows) && rows.length >= 1 && rows.length <= 6 &&
    rows.every(row => record(row) && text(row.name) && record(row.port) &&
      Object.keys(blankPort()).every(k => text(row.port[k])) && editable(row, keys) &&
      (row.frequency_kHz === undefined || (keys === SOURCE && editable(row, ['frequency_kHz']))) &&
      (row.series == null || (keys === RECEIVER && record(row.series) && row.series.kind === 'R' &&
        [row.series.ref, row.series.pad, row.series.other_pad, row.series.other_net].every(text) &&
        (row.series.virtual === undefined || typeof row.series.virtual === 'boolean') &&
        editable(row.series, ['value_ohm']))) &&
      CAPACITORS.every(key => {
        const c = row[key];
        return c == null || (keys === RECEIVER && record(c) && c.kind === 'C' &&
          [c.ref, c.pad, c.ground_pad].every(text) &&
          (c.virtual === undefined || typeof c.virtual === 'boolean') &&
          (c.side === undefined || (row.series && ['input', 'source'].includes(c.side))) &&
          editable(c, ['value_pF']));
      }));
  assert(record(s) && text(s.reference) && editable(s, SETTINGS) &&
    paths(s.sources, SOURCE) && paths(s.receivers, RECEIVER), '板图瞬态的网络、端口或器件配置不完整');
  for (const row of [...s.sources, ...s.receivers]) checkRouteDraft(row);
  checkLinkDraft(s.reference_link);
  checkPeecDraft(s.peec);
  assert(s.engine === undefined || ['auto', 'ngspice'].includes(s.engine), '不支持的板图求解器');
  for (const key of ['duration_ns', 'step_ns']) {
    assert(s[key] === undefined || editable(s, [key]), '瞬态时间设置无效');
  }
  for (const row of s.sources) {
    if (row.stimulus !== undefined) validateStimulus(row.stimulus);
    assert(row.ladder === undefined, '外接电路仅适用于受扰端');
  }
  for (const row of s.receivers) {
    if (row.extra_component) {
      assert(row.series && row.component && row.extra_component.side &&
        row.extra_component.side !== (row.component.side ?? 'input'), '第二颗电容须与第一颗分别并联在串阻两侧');
    }
    if (row.ladder !== undefined) readLadder(row.ladder, true);
    assert(row.stimulus === undefined, '请在施扰端设置激励');
  }
}

// Resolve by verified net and pad IDs after reopening an archive. Lost terminals
// are cleared individually. A changed ground cannot retain its previous shunts.
export function bindSetup(saved, board) {
  const s = newSetup();
  let lost = false;
  if (!saved) return { setup: s, lost };
  validateSetup(saved);
  const nets = new Map(board.nets.map(n => [n.name, new Set(n.pins.map(p => p.id))]));
  const keep = (v, ok) => {
    if (v && !ok) lost = true;
    return ok ? v : '';
  };
  const copy = (row, keys) => Object.fromEntries(keys.map(k => [k, row[k]]));
  Object.assign(s, copy(saved, SETTINGS));
  for (const key of ['engine', 'duration_ns', 'step_ns']) if (saved[key] !== undefined) s[key] = saved[key];
  s.reference = keep(saved.reference, nets.has(saved.reference));
  if (saved.reference_link) {
    const link = saved.reference_link;
    s.reference_link = { resistance_mOhm: link.resistance_mOhm };
    for (const [key, pad] of [['net', 'pad'], ['other_net', 'other_pad']]) {
      s.reference_link[key] = keep(link[key], nets.has(link[key]));
      s.reference_link[pad] = keep(link[pad], nets.get(link[key])?.has(link[pad]));
    }
  }
  const restore = (row, keys) => {
    const name = keep(row.name, nets.has(row.name));
    const out = { name, port: blankPort(), ...copy(row, keys) };
    if (keys === SOURCE && row.frequency_kHz !== undefined) out.frequency_kHz = row.frequency_kHz;
    for (const key of ['reference', 'end_reference'])
      if (row[key]) out[key] = keep(row[key], nets.has(row[key]));
    if (row.harness) out.harness = structuredClone(row.harness);
    const ref = references(out, s.reference);
    if (row.stimulus) out.stimulus = structuredClone(row.stimulus);
    if (row.ladder?.length) out.ladder = readLadder(row.ladder, true);
    const r = row.series;
    if (r) {
      if (name && (!r.pad || nets.get(name).has(r.pad)) && (!r.other_net || nets.has(r.other_net)) &&
          (!r.other_pad || nets.get(r.other_net)?.has(r.other_pad)) &&
          (r.virtual || resistors(board, name, ref.end).some(item => item.ref === r.ref &&
            item.pad === r.pad && item.other_net === r.other_net && item.other_pad === r.other_pad))) {
        out.series = { ...copy(r, ['kind', 'ref', 'pad', 'other_pad', 'other_net', 'value_ohm']), virtual: !!r.virtual };
      } else lost = true;
    }
    for (const key of Object.keys(out.port)) {
      const net = terminalNet(out, key, s.reference);
      const originalNet = terminalNet(row, key, saved.reference);
      out.port[key] = keep(row.port[key], net === originalNet && nets.get(net)?.has(row.port[key]));
    }
    for (const key of CAPACITORS) {
      const c = row[key];
      if (!c) continue;
      const where = terminalNet(row, key === 'component' ? 'pad' : 'extra_pad', s.reference);
      if (name && (!r || out.series) && (key === 'component' || out.component) &&
          ref.end && ref.end === references(row, saved.reference).end && (!c.pad || nets.get(where)?.has(c.pad)) &&
          (!c.ground_pad || nets.get(ref.end)?.has(c.ground_pad)) &&
          (c.virtual || shunts(board, where, ref.end).some(item =>
            item.ref === c.ref && item.pad === c.pad && item.ground_pad === c.ground_pad))) {
        out[key] = { ...copy(c, ['kind', 'ref', 'pad', 'ground_pad', 'value_pF']), virtual: !!c.virtual };
        if (r) out[key].side = c.side ?? 'input';
      } else lost = true;
    }
    return out;
  };
  s.sources = saved.sources.map(r => restore(r, SOURCE));
  s.receivers = saved.receivers.map(r => restore(r, RECEIVER));
  if (saved.peec) {
    s.peec = structuredClone(saved.peec);
    for (const row of s.peec.branches) {
      for (const [net, pad] of [['net', 'pad'], ['other_net', 'other_pad']]) {
        row[net] = keep(row[net], nets.has(row[net]));
        row[pad] = keep(row[pad], nets.get(row[net])?.has(row[pad]));
      }
    }
  }
  return { setup: s, lost };
}

export function transientConfig(s, board, confirmed, partial) {
  assert(board?.nets?.length, '请先读取含可信网络的 PCB');
  const bound = bindSetup(s, board);
  assert(!bound.lost, '所选网络或焊盘已失效，请重新选择');
  const rowSet = bound.setup;
  const number = (key, raw) => {
    const [, label, , , min, max] = FIELDS.get(key);
    const v = Number(raw);
    assert(String(raw).trim() && Number.isFinite(v) && !(v < min || v > max), '请检查' + label);
    return v;
  };
  const read = (obj, keys) => Object.fromEntries(keys.map(k => [k, number(k, obj[k])]));
  const { reference } = rowSet;
  assert(reference, '请选择实际回流参考网');
  const refs = [...rowSet.sources, ...rowSet.receivers].map(r => references(r, reference));
  const link = readReferenceLink(rowSet, refs);
  const nets = new Set([reference, ...refs.flatMap(r => [r.start, r.end])]);
  const mounted = new Set();
  const register = part => {
    const ref = part.ref.toLowerCase();
    assert(ref && !mounted.has(ref), part.ref + ' · 请核实位号，同一器件不能重复装配');
    mounted.add(ref);
  };
  const path = (row, keys) => {
    const { name, port } = row;
    assert(name && !nets.has(name), '请为各施扰、受扰回路和参考网选择不同的网络');
    nets.add(name);
    assert(Object.values(port).every(Boolean), name + ' · 请选齐入口、出口及两端对应的参考脚');
    assert(port.start !== port.end && port.ref_start !== port.ref_end, name + ' · 入口与出口不能是同一脚');
    const route = readRoute(row);
    if (row.stimulus) return { name, port, ...route, stimulus: readStimulus(row.stimulus) };
    const data = { name, port, ...route, ...read(row, keys) };
    // The periodic solver and ngspice both inherit the common PWM frequency
    // only when the per-source key is absent.
    if (keys === SOURCE && String(row.frequency_kHz ?? '').trim())
      data.frequency_kHz = number('frequency_kHz', row.frequency_kHz);
    if (row.ladder?.length) data.ladder = readLadder(row.ladder);
    if (row.series) {
      const r = row.series;
      assert(r.other_net && !nets.has(r.other_net), name + ' · 串阻两端须为独立铜网，不能与其他回路重用');
      assert(r.pad && r.other_pad && r.pad !== port.start && r.other_pad !== port.end,
        name + ' · 请指定串阻两端焊盘，并在两侧另选入口与测量点');
      nets.add(r.other_net);
      register(r);
      data.series = { ...r, value_ohm: number('value_ohm', r.value_ohm) };
    }
    for (const key of CAPACITORS) {
      const c = row[key];
      if (!c) continue;
      assert(c.pad && c.ground_pad, name + ' · 请指定电容两端焊盘 ' + c.ref);
      register(c);
      data[key] = { ...c, value_pF: number('value_pF', c.value_pF) };
    }
    return data;
  };
  const keys = rowSet.sources.every(row => row.stimulus) ? SETTINGS.slice(1) : SETTINGS;
  const config = { action: 'board_transient', periodic: true, reference, ...read(rowSet, keys),
    sources: rowSet.sources.map(r => path(r, SOURCE)), receivers: rowSet.receivers.map(r => path(r, RECEIVER)) };
  if (link) config.reference_link = link;
  const peec = readPeec(rowSet, board);
  if (peec) config.peec = peec;
  if (rowSet.engine === 'ngspice' || needsSpice(rowSet)) {
    Object.assign(config, { engine: 'ngspice', periodic: false }, read(rowSet, ['duration_ns', 'step_ns']));
    assert(config.step_ns <= config.duration_ns && config.duration_ns / config.step_ns <= 500000,
      '最大步长不得超过仿真时长，预计步数上限为 50 万');
    assert(config.receivers.every(r => r.sample_ns <= config.duration_ns), '采样时刻超出仿真时长');
  }
  assert([.5, PCBA_CLOSURE_MM, 1.5].includes(config.closure_mm), '端部闭合高度须为 0.5、1 或 1.5 mm');
  assert(confirmed === true, '请先确认叠层、端口方向、闭合假设和实际工况');
  if (peec?.mode === 'distributed') peec.confirmed = true;
  if (peec?.pair) peec.pair.confirmed = true;
  return { ...config, confirmed: true, known_terms_only: partial === true };
}

// The inspection only publishes nets with unambiguous copper connectivity.
export function missingNetMessage(board, name) {
  const conflict = (board?.conflicts || []).find(names => names.includes(name));
  if (conflict) return name + ' 与 ' + conflict.filter(n => n !== name).join('、') + ' 共铜。请核实原始网表和铜层。';
  if (Object.hasOwn(board?.split ?? {}, name))
    return name + ' 分布在 ' + board.split[name] + ' 个分离铜岛。请核实镀孔、层序和网表。';
  return '找不到可信网络 ' + name + '。请核对网名，或从同版 PCB 导出带网名、位号和脚号的 X2 焊盘或 FlyingProbeTesting.json 后重新导入。';
}
