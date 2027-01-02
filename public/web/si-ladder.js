// Ordered, virtual components between the selected board outlet and Cin.
// Numeric fields only. Never accept user-provided SPICE statements.
import { node, button } from './signal-integrity-screen.js';
import { reading, frequencyLabels } from './si-display.js';
import { fitEditor } from './si-impedance-fit.js';

const types = {
  R: ['电阻', 'series', 'ohm'],
  L: ['电感', 'series', 'nH', 'dcr_ohm'],
  C: ['电容', 'shunt', 'pF', 'esr_ohm', 'esl_nH'],
  FB: ['磁珠', 'series', 'nH', 'ohm', 'dcr_ohm'],
  TVS: ['单向 TVS', 'shunt', 'bv_V', 'rs_ohm', 'pF'],
};
const params = {
  ohm: ['电阻', 'Ω', 100, 1e-4, 1e9],
  nH: ['电感', 'nH', 100, .001, 1e9],
  dcr_ohm: ['直流电阻', 'Ω', .05, 0, 1e6],
  pF: ['电容', 'pF', 1000, 1e-5, 1e9],
  esr_ohm: ['ESR', 'Ω', .01, 0, 1e6],
  esl_nH: ['ESL', 'nH', 1, 0, 1e6],
  bv_V: ['击穿电压', 'V', 5.6, .1, 1e5],
  rs_ohm: ['串联电阻', 'Ω', .5, 1e-4, 1e6],
};
function spec(kind, key) {
  if (kind === 'FB' && key === 'ohm') return ['并联损耗电阻', 'Ω', 600, 1e-4, 1e9];
  if (kind === 'TVS' && key === 'pF') return ['结电容', 'pF', 30, 0, 1e9];
  return params[key];
}
export function newElement(kind) {
  const [, connection, ...keys] = types[kind];
  return { kind, connection, ...Object.fromEntries(keys.map(key => [key, spec(kind, key)[2]])) };
}

// Draft only. Never reconstruct electrical values from a saved record.
function checkedFit(part, fit) {
  if (!fit || !['L', 'FB', 'C'].includes(part.kind) || fit.kind !== part.kind) return;
  const { kind, first_Hz, last_Hz, points, rms_pct, max_pct, rmsLimit, maxLimit, params } = fit;
  if (![first_Hz, last_Hz, rms_pct, max_pct, rmsLimit, maxLimit].every(Number.isFinite) ||
      first_Hz < .001 || last_Hz > 1e12 || last_Hz / first_Hz < 1.2 ||
      !Number.isInteger(points) || points < 6 || points > 5000 ||
      rmsLimit < .001 || rmsLimit > maxLimit || maxLimit > 100 ||
      rms_pct < 0 || rms_pct > rmsLimit || max_pct > maxLimit || max_pct < rms_pct ||
      max_pct > rms_pct * Math.sqrt(points) * (1 + 1e-12)) return;
  const keys = types[kind].slice(2);
  if (!params || Object.keys(params).length !== keys.length) return;
  for (const key of keys) {
    const [, , , min, max] = spec(kind, key);
    const value = params[key];
    if (!Number.isFinite(value) || value < min || value > max ||
        !String(part[key]).trim() || Number(part[key]) !== value) return;
  }
  return { kind, first_Hz, last_Hz, points, rms_pct, max_pct, rmsLimit, maxLimit,
    params: Object.fromEntries(keys.map(key => [key, params[key]])) };
}

function fitNote(fit) {
  const dcr = fit.kind === 'C' ? '' : ' · 固定 DCR ' + reading(fit.params.dcr_ohm) + ' Ω';
  const pct = n => reading(n) + '%';
  const range = frequencyLabels([fit.first_Hz, fit.last_Hz]).join(' 至 ');
  const note = node('p', '拟合记录 · ' + range + ' · ' + fit.points +
    ' 点 · 复阻抗相对 RMS ' + pct(fit.rms_pct) + ' · 最大 ' + pct(fit.max_pct) + dcr +
    '。频带之外为未经验证的外推。PWM 基频不能代表边沿频谱。', 'si-help si-fit-note');
  note.title = fit.first_Hz + ' Hz 至 ' + fit.last_Hz + ' Hz';
  return note;
}

export function readLadder(items, draft = false) {
  if (!Array.isArray(items) || items.length > 12) throw Error('接收端外接电路最多允许 12 个元件');
  return items.map((item, index) => {
    const { kind, connection } = item ?? {};
    if (typeof kind !== 'string' || !Object.hasOwn(types, kind) ||
        !['series', 'shunt'].includes(connection) || (kind === 'TVS' && connection !== 'shunt'))
      throw Error('外接电路的元件或连接方式无效');
    const part = { kind, connection };
    for (const key of types[kind].slice(2)) {
      const [name, unit, , min, max] = spec(kind, key);
      const raw = item[key];
      if (!Number.isFinite(raw) && !(typeof raw === 'string' && raw.length < 64))
        throw Error('外接电路缺少有效参数');
      if (!draft && (!String(raw).trim() || !(Number(raw) >= min && Number(raw) <= max)))
        throw Error('外接元件 ' + (index + 1) + ' · ' + name + ' 应为 ' + min + ' 至 ' + max + ' ' + unit);
      part[key] = draft ? raw : Number(raw);
    }
    const record = draft && checkedFit(part, item.fit);
    if (record) part.fit = record;
    return part;
  });
}

export function describeElement(part) {
  const [name, , ...keys] = types[part.kind];
  const values = keys.map(k => {
    const [title, unit] = spec(part.kind, k);
    const value = Number.isFinite(part[k]) ? reading(part[k], 5) : part[k];
    return title + ' ' + value + ' ' + unit;
  });
  return (part.connection === 'series' ? '串联' : '并联') + name + ' · ' + values.join(' / ');
}

export function ladderEditor(row, change, fitRequest) {
  const box = node('details', null, 'si-ladder');
  const parts = row.ladder ?? [];
  const update = () => { row.ladder = parts; change(); };
  box.append(node('summary', '接收端等效电路' + (parts.length ? ' · ' + parts.length + ' 件' : ' · 可选')));
  const end = row.port.end || '出口焊盘';
  box.append(node('p', '从 ' + end + ' 连接接收端的等效元件，支路接出口参考脚。测点与输入电容位于末端。', 'si-help'));
  if (parts.length) {
    const flow = node('div', null, 'si-ladder-flow');
    flow.append(node('span', end));
    for (const [i, part] of parts.entries()) {
      const chip = node('span', (part.connection === 'series' ? '→ ' : '↓ ') + part.kind + (i + 1));
      chip.title = describeElement(part);
      flow.append(chip);
    }
    flow.append(node('span', '→ 测点'));
    box.append(flow);
  }
  parts.forEach((part, index) => {
    const { kind } = part;
    const group = node('div', null, 'si-ladder-item');
    const header = node('div', null, 'si-control-group');
    const mode = node('select');
    mode.setAttribute('aria-label', '元件 ' + (index + 1) + ' 连接方式');
    mode.append(new Option('串联', 'series'), new Option('并到参考脚', 'shunt'));
    mode.value = part.connection;
    mode.disabled = kind === 'TVS';
    mode.onchange = () => { part.connection = mode.value; update(); };
    header.append(node('strong', kind + (index + 1)), mode);
    for (const dir of [-1, 1]) {
      const to = index + dir;
      const move = button(dir < 0 ? '↑' : '↓', () => {
        [parts[index], parts[to]] = [parts[to], parts[index]];
        update();
      });
      move.disabled = !parts[to];
      move.title = dir < 0 ? '前移' : '后移';
      header.append(move);
    }
    header.append(button('移除', () => { parts.splice(index, 1); update(); }));
    const fields = node('div', null, 'si-fields');
    const note = part.fit && fitNote(part.fit);
    const fit = fitRequest && ['L', 'C', 'FB'].includes(kind) && fitEditor(part, fitRequest, (params, stats) => {
      const [checked] = readLadder([{ ...params, kind, connection: part.connection }]);
      const record = checkedFit(checked, { ...stats, kind, params });
      if (!record) throw Error('拟合记录无效，请重新拟合');
      Object.assign(part, checked, { fit: record });
      update();
    });
    for (const key of types[kind].slice(2)) {
      const [name, unit, , min, max] = spec(kind, key);
      const item = node('label', null, 'si-field');
      const input = node('input');
      input.type = 'number';
      input.step = 'any';
      input.value = part[key];
      input.min = min;
      input.max = max;
      input.required = true;
      input.dataset.ladderField = key;
      input.oninput = () => {
        part[key] = input.value;
        delete part.fit;
        note?.remove();
        fit?.invalidate?.(key);
        box.querySelector('.si-ladder-flow').children[index + 1].title = describeElement(part);
        change(false);
      };
      item.append(node('span', name + ' (' + unit + ')'), input);
      fields.append(item);
    }
    group.append(header, fields);
    if (note) group.append(note);
    if (fit) group.append(fit);
    if (kind === 'FB') group.append(node('p', '磁珠按直流电阻串联并联 RL 支路估算，参数需按阻抗曲线拟合。', 'si-help'));
    if (kind === 'TVS') group.append(node('p', '阴极接信号，阳极接参考。仅估算钳位，不能判断器件浪涌耐量。', 'si-help'));
    box.append(group);
  });
  const add = node('div', null, 'si-control-group');
  for (const [kind, [label]] of Object.entries(types)) {
    const btn = button('＋' + label, () => { parts.push(newElement(kind)); update(); });
    btn.dataset.addPart = kind;
    btn.disabled = parts.length >= 12;
    add.append(btn);
  }
  box.append(add, node('p', '元件初值仅供试算。并联电阻可作端接。对照组移除等效电路，短接板上串阻、移除附加电容。', 'si-help'));
  return box;
}
