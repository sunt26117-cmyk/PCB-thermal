// The board remains a separate snapshot. No estimator fields go into the
// numerical request. Unknown terms are explicit until partial-run consent.
const finite = Number.isFinite;
const text = v => typeof v === 'string' && !!v.trim() && v === v.trim();
const known = v => v !== '' && v != null;
const requireValue = (condition, message) => { if (!condition) throw Error(message); };
const cols = ['cm_pF', 'mutual_nH', 'transfer_mOhm'];
const match = (rows, name) => {
  const found = rows.filter(row => row.name.trim() === name);
  return found.length === 1 ? found[0] : null;
};

function operating(defaults, previous, keys, name) {
  const item = match(previous, name);
  return { ...defaults, name, preset: !item,
    ...Object.fromEntries(item ? keys.map(key => [key, item[key]]) : []) };
}

function side(board, source, net) {
  const cell = board.cells.find(c => c.aggressor === source && c.victim === net);
  return { net, cm_pF: cell?.status === 'estimated' ? cell.cm_pF : null,
    origin: cell?.status === 'estimated' ? 'pcb_estimate' : 'missing' };
}

export function boardScenario(data, previous, sourceDefaults, receiverDefaults, sourceKeys, receiverKeys) {
  const board = structuredClone(data);
  const names = [...(board?.aggressors ?? []), ...(board?.victims ?? [])];
  requireValue([board?.aggressors, board?.victims].every(list => Array.isArray(list) &&
    list.length >= 1 && list.length <= 6 && list.every(text)) &&
    new Set(names).size === names.length && text(board.reference) && !names.includes(board.reference) &&
    Array.isArray(board.cells) && Array.isArray(board.chains), 'PCB 选网结果无效，请重新提取。');
  const seen = new Set();
  for (const cell of board.cells) {
    const key = JSON.stringify([cell?.aggressor, cell?.victim]);
    requireValue(board.aggressors.includes(cell?.aggressor) && text(cell?.victim) && !seen.has(key) &&
      ((cell.status === 'estimated' && finite(cell.cm_pF) && cell.cm_pF >= 0) ||
       (cell.status === 'unresolved' && cell.cm_pF == null)), 'PCB 互容矩阵重复、状态与数值不符或包含无效值。');
    seen.add(key);
  }
  const sources = board.aggressors.map(name => operating(sourceDefaults, previous.sources, sourceKeys, name));
  const receivers = board.victims.map(name => {
    requireValue(board.chains.filter(c => c.net === name).length <= 1, 'PCB 受扰网焊盘链重复。');
    const base = operating(receiverDefaults, previous.receivers, receiverKeys, name);
    const chain = board.chains.find(c => c.net === name);
    const pins = [...new Set((chain?.endpoints ?? []).map(row => row.pin).filter(Boolean))];
    const endpoint = pins.length === 1 && chain?.pins?.some(pin => pin.id === pins[0]) ? pins[0] : '';
    return { ...base, receiver_pin: endpoint, filter_enabled: false, filter_ohm: '', filter_pF: '',
      resistor: '', capacitor: '', extra_capacitor: '', filter_extra_pF: '', couplings: sources.map(source => {
        const here = side(board, source.name, name);
        return { cm_pF: here.cm_pF, mutual_nH: null, transfer_mOhm: null,
          origins: { cm_pF: here.origin, mutual_nH: 'missing', transfer_mOhm: 'missing' } };
      }) };
  });
  return { board, sources, receivers };
}

// The server validates two-pin component declarations. A net name alone
// never establishes the function of a resistor or the polarity of a port.
export function componentChoices(board, receiver) {
  const chain = board.chains.find(row => row.net === receiver.name);
  const edge = (item, kind) => item?.kind === kind && [item.ref, item.from_pin, item.to_pin, item.to_net].every(text) &&
    item.from_pin !== item.to_pin && item.from_pin.startsWith(item.ref + '_') && item.to_pin.startsWith(item.ref + '_');
  const links = chain?.links ?? [];
  const resistors = links.filter(r => edge(r, 'R') && r.to_net !== receiver.name &&
    r.to_net !== board.reference && !board.aggressors.includes(r.to_net));
  const r = resistors.find(item => item.ref === receiver.resistor);
  const pins = [];
  for (const [net, list] of [[receiver.name, chain?.pins], [r?.to_net, r?.pins]]) {
    for (const pin of list ?? []) {
      if (text(pin.id) && pin.id !== r?.from_pin && pin.id !== r?.to_pin)
        pins.push({ ...pin, net });
    }
  }
  const capacitors = [];
  for (const [net, rows] of [[receiver.name, links], [r?.to_net, r?.neighbors]]) {
    for (const c of rows ?? []) {
      if (edge(c, 'C') && c.to_net === board.reference) capacitors.push({ ...c, net });
    }
  }
  const c = capacitors.find(item => item.ref === receiver.capacitor);
  const opposite = c ? capacitors.filter(item => item.net !== c.net && item.ref !== c.ref) : [];
  const extra = opposite.find(item => item.ref === receiver.extra_capacitor);
  const pin = pins.find(item => item.id === receiver.receiver_pin);
  const b = pin?.net;
  const a = r && b ? (b === receiver.name ? r.to_net : receiver.name) : null;
  return { resistors, capacitors, opposite, pins, r, c, extra, pin, a, b, truncated: !!(chain?.truncated || r?.truncated) };
}

export function bindResistor(board, receiver, ref) {
  receiver.resistor = ref;
  receiver.capacitor = '';
  receiver.extra_capacitor = '';
  receiver.filter_ohm = '';
  receiver.filter_pF = '';
  receiver.filter_extra_pF = '';
  const { r, pin } = componentChoices(board, receiver);
  if (!pin) receiver.receiver_pin = '';
  receiver.couplings.forEach((pair, j) => {
    pair.other = r ? side(board, board.aggressors[j], r.to_net) : null;
  });
}

export function rcBinding(board, receiver) {
  const { r, c, extra, pin, a, b } = componentChoices(board, receiver);
  const fail = msg => requireValue(false, receiver.name + ' · ' + msg);
  if (!r) fail('请核实并选择实际串阻。');
  if (!pin) fail('请选择串阻其中一侧的接收脚。');
  if (!c || !board.reference || c.to_net !== board.reference) fail('缺少接到当前参考网的电容，请核查或关闭 RC 对比。');
  if (pin.id === c.from_pin || pin.id === extra?.from_pin) fail('接收脚不能是所选电容的焊盘。');
  if (![receiver.filter_ohm, receiver.filter_pF].every(v => known(v) && finite(Number(v)) && Number(v) > 0))
    fail('请填写实际串阻与电容值，均须大于 0。');
  if ((receiver.extra_capacitor || Number(receiver.filter_extra_pF)) && !extra)
    fail('π 型滤波的第二只电容必须连接串阻另一侧和同一参考网。');
  if (extra && !(finite(Number(receiver.filter_extra_pF)) && Number(receiver.filter_extra_pF) > 0))
    fail('请填写串阻另一侧的实际电容值，须大于 0。');
  const capacitor = part => ({ ref: part.ref, net: part.net, pad: part.from_pin,
    ground: part.to_net, ground_pad: part.to_pin });
  const upstream = a === receiver.name;
  return {
    A: { net: a, pad: upstream ? r.from_pin : r.to_pin },
    B: { net: b, pad: upstream ? r.to_pin : r.from_pin },
    receiver: pin, resistor: r.ref, capacitor: capacitor(c),
    ...(extra ? { extra_capacitor: capacitor(extra) } : {}),
    filter_cap_side: c.net === b ? 'input' : 'source',
  };
}

export function capacitanceSplit(a, b, partial = false) {
  for (const value of [a, b]) {
    if (known(value)) requireValue(finite(Number(value)) && Number(value) >= 0, '互容须为非负有限数值。');
  }
  const missing = !known(a) || !known(b);
  if (missing && !partial) return null;
  const first = known(a) ? Number(a) : 0;
  const total = first + (known(b) ? Number(b) : 0);
  requireValue(finite(total), '互容合计超出范围。');
  return { cm_pF: total, coupling_before_pct: total ? 100 * (first / total) : 0, partial: missing };
}

export function missingTerms(sources, receivers) {
  const missing = [];
  receivers.forEach(receiver => receiver.couplings.forEach((pair, j) => {
    const add = (term, net) => missing.push({ source: sources[j].name, receiver: receiver.name, term, net });
    for (const key of cols) if (!known(pair[key])) add(key, receiver.name);
    if (receiver.filter_enabled && pair.other && !known(pair.other.cm_pF)) add('cm_pF', pair.other.net);
  }));
  return missing;
}

export function boardRun(state, confirmed, partial) {
  const { board, sources, receivers } = state;
  requireValue(confirmed, '请先核对并确认激励、回流和接收工况。');
  const missing = missingTerms(sources, receivers);
  requireValue(!missing.length || partial, '存在未取得的耦合项。请补齐或明确确认仅计算已知项。');
  const provenance = {
    method: board.method, reference: board.reference, er: board.er, warnings: board.warnings,
    cells: board.cells, confirmed_conditions: true, known_terms_only: !!missing.length, omitted: missing,
    sources: sources.map(source => ({ net: source.name, initial_conditions: source.preset ? 'preset' : 'matched' })),
    receivers: [],
  };
  const ready = receivers.map(receiver => {
    const binding = receiver.filter_enabled ? rcBinding(board, receiver) : null;
    const pin = componentChoices(board, receiver).pin;
    requireValue(receiver.couplings.some(p => cols.some(key => known(p[key])) || (binding && known(p.other?.cm_pF))),
      receiver.name + ' · 没有任何已知耦合项，无法给出接收端结果。请补充参数或重新选网。');
    const record = { net: receiver.name, initial_conditions: receiver.preset ? 'preset' : 'matched',
      receiver_pin: pin ?? null, rc: binding, pairs: [] };
    provenance.receivers.push(record);
    const couplings = receiver.couplings.map((p, j) => {
      const raw = Object.fromEntries(cols.map(key => [key, known(p[key]) ? Number(p[key]) : null]));
      const pair = Object.fromEntries(cols.map(key => [key, raw[key] ?? 0]));
      const trace = { source: sources[j].name, raw, origins: p.origins, loop: p.loop, returns: p.returns };
      if (binding) {
        const other = p.other;
        requireValue(other && other.net !== receiver.name && [binding.A.net, binding.B.net].includes(other.net),
          '串阻另一侧与互容来源不符，请重新选择串阻。');
        const here = { net: receiver.name, cm_pF: raw.cm_pF, origin: p.origins.cm_pF };
        const there = { ...other, cm_pF: known(other.cm_pF) ? Number(other.cm_pF) : null };
        const [A, B] = binding.A.net === here.net ? [here, there] : [there, here];
        const split = capacitanceSplit(A.cm_pF, B.cm_pF, partial);
        pair.cm_pF = split.cm_pF;
        pair.coupling_before_pct = split.coupling_before_pct;
        trace.sides = { A, B, ...split };
      }
      record.pairs.push(trace);
      return pair;
    });
    return { ...receiver, couplings, filter_cap_side: binding?.filter_cap_side };
  });
  return { receivers: ready, provenance: structuredClone(provenance) };
}

export function loopTarget(state, data) {
  requireValue(state?.board, '请先将 PCB 选网互容结果带入多路面板。');
  const { board, sources, receivers } = state;
  const j = sources.findIndex(s => s.name === data?.source?.net);
  const receiver = receivers.find(r => r.name === data?.victim?.net);
  requireValue(receiver && j >= 0 && text(board.reference) && data.reference === board.reference,
    '有向回路的施扰、受扰或参考网与当前多路选网不符。');
  requireValue(data.status === 'estimated' && finite(data.mutual_nH) &&
    [data.source, data.victim].every(p => [p.start, p.end, p.return_start, p.return_end].every(text) &&
      p.start !== p.end && p.return_start !== p.return_end), '有向互感无有效估计或回路方向不完整。');
  return receiver.couplings[j];
}

export function assignLoop(state, data) {
  const pair = loopTarget(state, data);
  pair.mutual_nH = data.mutual_nH;
  pair.origins.mutual_nH = 'directed_loop';
  const { source, victim, reference, method, status, mutual_nH, warnings, convergence, limitations,
    mesh_mm, contact_mm, assume_closure, closure_height_mm, wire_radius_mm, closure_terms_nH, closure_sensitivity } = data;
  pair.loop = structuredClone({ source, victim, reference, method, status, mutual_nH, warnings, convergence, limitations,
    mesh_mm, contact_mm, assume_closure, closure_height_mm, wire_radius_mm, closure_terms_nH, closure_sensitivity });
}

export function checkReturns(state, data) {
  requireValue(state?.board, '请先将 PCB 选网互容结果带入多路面板。');
  const ports = (rows, ids, a, b) => Array.isArray(rows) && Array.isArray(ids) &&
    ids.length && rows.length === ids.length && new Set(ids).size === ids.length &&
    rows.every((p, i) => text(ids[i]) && ids[i] === p?.id && text(p[a]?.id) && text(p[b]?.id) && p[a].id !== p[b].id);
  requireValue(data?.action === 'returns' && data.model === 'dc_shared_return' &&
    data.unit_current_A === 1 && text(data.net) && data.net === state.board.reference &&
    !data.includes_return_impedance && !['z_matrix','z_matrix_ohm','z_f','Z_f','Z(f)'].some(k => k in data) &&
    ports(data.drives, data.drive_ids, 'source', 'sink') &&
    ports(data.probes, data.probe_ids, 'positive', 'negative') &&
    Array.isArray(data.transfer_mOhm) && data.transfer_mOhm.length === data.probes.length &&
    data.transfer_mOhm.every(row => Array.isArray(row) && row.length === data.drives.length && row.every(finite)),
  '共地参考网、端口方向或带符号矩阵不符，已有回流阻抗也不能重复叠加。');
}

export function assignReturns(state, data, drives, probes, confirmed) {
  checkReturns(state, data);
  requireValue(confirmed, '请核对回流激励、探针方向与电流对应关系。');
  const { sources, receivers } = state;
  requireValue([[drives, sources, data.drive_ids], [probes, receivers, data.probe_ids]]
    .every(([ids, rows, options]) => Array.isArray(ids) && ids.length === rows.length &&
      ids.some(Boolean) && ids.every(id => id === '' || options.includes(id))),
  '请至少映射一列驱动和一行探针。');
  receivers.forEach((receiver, i) => receiver.couplings.forEach((pair, j) => {
    if (!probes[i] || !drives[j]) return;
    const col = data.drive_ids.indexOf(drives[j]), row = data.probe_ids.indexOf(probes[i]);
    pair.transfer_mOhm = data.transfer_mOhm[row][col];
    pair.origins.transfer_mOhm = 'dc_shared_return';
    const { net, temperature_C, contact_mm, mesh_mm, method, warnings } = data;
    pair.returns = structuredClone({ net, temperature_C, contact_mm, mesh_mm, method,
      drive: data.drives[col], probe: data.probes[row], transfer_mOhm: pair.transfer_mOhm,
      current_basis: 'confirmed_pwm_source_current', warnings });
  }));
}
