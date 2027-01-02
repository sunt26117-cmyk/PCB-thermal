import { node, button } from './signal-integrity-screen.js';

const modes = ['preview', 'replace', 'pair', 'distributed'];
const limits = [
  ['resistance_mOhm', '电阻 / ESR (mΩ)', 0, 1e6],
  ['inductance_nH', 'ESL (nH)', 0, 1e6],
  ['capacitance_nF', '去耦电容 (nF)', 0, 1e8],
];
const MAX_BRANCHES = 16;
const names = ['net', 'pad', 'other_net', 'other_pad'];
const numeric = (value, min, max) => String(value ?? '').trim() && Number.isFinite(+value) && value >= min && value <= max;

export function checkPeecDraft(value) {
  if (value === undefined) return;
  const string = x => typeof x === 'string' && x.length <= 1024;
  const input = x => string(x) || Number.isFinite(x);
  if (value == null || !modes.includes(value.mode) || !input(value.mesh_mm) ||
      !Array.isArray(value.branches) || value.branches.length > MAX_BRANCHES || value.branches.some(branch => !branch ||
        !names.every(key => string(branch[key])) || !limits.every(([key]) => input(branch[key])))) {
    throw Error('多频 PEEC 设置无效。');
  }
  if (value.mode === 'distributed' && (typeof value.mhz !== 'string' || value.mhz.length > 160))
    throw Error('分布电容频率设置无效。');
  if (value.distributed !== undefined && (value.mode !== 'pair' || typeof value.distributed !== 'boolean'))
    throw Error('双回路分布电容设置无效。');
  if (value.mode === 'pair') {
    const pair = value.pair;
    if (!pair || !string(pair.p) || !string(pair.n) || typeof pair.mhz !== 'string' || pair.mhz.length > 160 ||
        resistanceKeys.some(([k]) => typeof pair[k] !== 'string' || pair[k].length > 32))
      throw Error('双回路设置无效。');
  }
}

function allowedNets(setup, board) {
  const signals = new Set([...setup.sources, ...setup.receivers].flatMap(row => [row.name, row.series?.other_net]));
  return board?.nets?.filter(net => !signals.has(net.name) && net.pins.length) ?? [];
}

const resistanceKeys = [
  ['rs_p', 'P 源串阻'], ['rs_n', 'N 源串阻'], ['rl_p', 'P 对参考负载'],
  ['rl_n', 'N 对参考负载'], ['rd', 'P–N 跨线负载'],
];

const decimal = /^(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;
function frequencies(mhz, distributed) {
  const values = mhz.trim().split(/[,，]/).map(s => s.trim());
  const hz = values.map(s => Number(s)*1e6);
  if (hz.length > 8 || values.some((s, i) => !decimal.test(s) || !Number.isFinite(hz[i]) ||
      hz[i] > 5e8 || (i && hz[i] <= hz[i-1]))) throw Error('请输入 1 至 8 个递增频率，范围 0 至 500 MHz。');
  // An underflowing nonzero mantissa must never silently become a DC request.
  const isDC = raw => !/[1-9]/.test(raw.split(/e/i)[0]);
  if (distributed && (!hz.some(f => f > 0) || hz.some((f, i) => f < 1e3 && !isDC(values[i]))))
    throw Error('分布电容需至少一个交流频点，范围 0.001 至 500 MHz，可另含 0 Hz。');
  return hz;
}

function checkDistributed(setup) {
  if (setup.sources.length !== 1 || setup.receivers.length !== 1)
    throw Error('分布电容仅支持一条施扰和一条受扰路径。');
  const [src] = setup.sources, [rx] = setup.receivers;
  const ref = src.reference || setup.reference;
  if (!ref || [src, rx].some(r => (r.reference || setup.reference) !== ref || (r.end_reference || ref) !== ref))
    throw Error('分布电容需要同一参考网。');
  if (setup.reference_link || setup.peec.branches.length || src.harness || rx.harness ||
      rx.series || rx.component || rx.extra_component || rx.ladder?.length)
    throw Error('分布电容仅支持直接闭合的裸路径，请移除跨接、线束、已绑定器件与外接电路。');
  if (!numeric(setup.er, 1, 15)) throw Error('请核对共用的介电常数 Dk（1 至 15）。');
}

function readPair(setup, pair) {
  const [src] = setup.sources, [rx] = setup.receivers;
  if (setup.sources.length !== 1 || setup.receivers.length !== 1 || !pair?.p || !pair.n ||
      pair.p === pair.n || ![pair.p, pair.n].every(n => n === src.name || n === rx.name))
    throw Error('请选择一条施扰和一条受扰路径并指定 P/N。');
  const ref = src.reference || setup.reference;
  if (!ref || [src, rx].some(r => (r.reference || setup.reference) !== ref || (r.end_reference || ref) !== ref) ||
      ['ref_start', 'ref_end'].some(k => !src.port[k] || src.port[k] !== rx.port[k]))
    throw Error('P/N 必须共用同一参考网及同向的入口、出口参考脚。');
  if (src.harness || rx.harness || rx.series || rx.component || rx.extra_component || rx.ladder?.length)
    throw Error('双回路只支持直接闭合的裸路径，请移除线束、已绑定器件与外接电路。');
  const hz = frequencies(pair.mhz, setup.peec.distributed);
  const result = { p: pair.p, n: pair.n, hz };
  for (const [key, label] of resistanceKeys) {
    const raw = pair[key].trim();
    const source = key.startsWith('rs');
    if (!source && raw === '开路') result[key] = 'open';
    else {
      if (!decimal.test(raw) || !numeric(raw, source ? 0 : .0001, source ? 1e6 : 1e9))
        throw Error(label + (source ? '请输入 0 至 1e6 Ω。' : '请输入 0.0001 至 1e9 Ω 或“开路”。'));
      result[key] = Number(raw);
    }
  }
  return result;
}

function pairFields(panel, setup, pair, update) {
  const rows = [...setup.sources, ...setup.receivers];
  const names = rows.map(r => r.name);
  panel.append(node('p', '仅一条施扰与一条受扰裸路径。两线同向，共用入口和出口参考脚。下列端接独立于原瞬态，结果为双闭合回路 V/V。' + (setup.peec.distributed ? '含相邻层平行板电容，' : '未计分布电容，') + '未计传播，不能作为四端口 S 参数或完整 CAN 传输线。', 'si-help'));
  const options = [['', '请选择 P / N']];
  if (names.length === 2 && names.every(Boolean) && names[0] !== names[1])
    names.forEach((n, i) => options.push([String(i), 'P ' + n + ' / N ' + names[1-i]]));
  const idx = names.indexOf(pair.p);
  const order = select(options, idx >= 0 && names[1-idx] === pair.n ? String(idx) : '', value => {
    pair.p = value === '' ? '' : names[Number(value)];
    pair.n = value === '' ? '' : names[1-Number(value)];
    update();
  });
  order.id = 'si-pair-order';
  panel.append(field('双回路极性', order));
  for (const row of rows) {
    const p = row.port;
    panel.append(node('p', row.name + ' · ' + p.start + ' → ' + p.end + ' · 回程 ' +
      (row.reference || setup.reference) + ' ' + p.ref_end + ' → ' + p.ref_start, 'si-help'));
  }
  const fields = node('div', null, 'si-fields');
  for (const [key, label] of [['mhz', '频率 MHz · 逗号分隔'], ...resistanceKeys]) {
    const input = node('input');
    input.dataset.pairField = key;
    input.maxLength = key === 'mhz' ? 160 : 32;
    input.placeholder = key === 'mhz' ? '例如 0,115,175' : key.startsWith('rs') ? 'Ω，允许 0' : 'Ω 或 开路';
    input.value = pair[key];
    input.oninput = () => { pair[key] = input.value; update(); };
    fields.append(field(label, input));
  }
  panel.append(fields);
}

export function readPeec(setup, board) {
  const peec = setup.peec;
  if (!peec) return;
  checkPeecDraft(peec);
  if (!numeric(peec.mesh_mm, .05, 1.5)) throw Error('PEEC 网格须为 0.05 至 1.5 mm。');
  if (peec.mode === 'distributed' || peec.distributed) checkDistributed(setup);
  const nets = new Map(allowedNets(setup, board).map(net => [net.name, new Map(net.pins.map(p => [p.id, p]))]));
  const used = new Set();
  const key = (net, pad, otherNet, otherPad) => JSON.stringify([[net, pad], [otherNet, otherPad]].sort());
  if (setup.reference_link) {
    const link = setup.reference_link;
    used.add(key(link.net, link.pad, link.other_net, link.other_pad));
  }
  const branches = peec.branches.map((branch, index) => {
    const { net, pad, other_net: otherNet, other_pad: otherPad } = branch;
    const endpoints = key(net, pad, otherNet, otherPad);
    const a = nets.get(net)?.get(pad), b = nets.get(otherNet)?.get(otherPad);
    if (net === otherNet || !a || !b) {
      throw Error('PEEC 跨接 ' + (index + 1) + ' 须指定两个不同的参考铜网和对应焊盘。');
    }
    if (a.layer !== b.layer || (a.layer !== 0 && a.layer !== board.layers.length - 1)) {
      throw Error('PEEC 跨接 ' + (index + 1) + ' 须使用同一外层的焊盘。');
    }
    if (used.has(endpoints)) throw Error('PEEC 跨接 ' + (index + 1) + ' 与现有跨接焊盘重复。');
    used.add(endpoints);
    const values = limits.map(([name, label, min, max]) => {
      if (!numeric(branch[name], min, max)) throw Error('请检查 PEEC 跨接 ' + (index + 1) + ' 的' + label + '。');
      return [name, Number(branch[name])];
    });
    const impedance = Object.fromEntries(values);
    if (!impedance.capacitance_nF && !impedance.resistance_mOhm) {
      throw Error('PEEC 跨接 ' + (index + 1) + ' 的直流电阻须大于 0 mΩ。');
    }
    return { net, pad, other_net: otherNet, other_pad: otherPad, ...impedance };
  });
  const result = { mode: peec.mode, mesh_mm: Number(peec.mesh_mm), branches };
  if (peec.mode === 'distributed') result.hz = frequencies(peec.mhz, true);
  if (peec.distributed) result.distributed = true;
  if (peec.mode === 'pair') result.pair = readPair(setup, peec.pair);
  return result;
}

const field = (label, control) => {
  const host = node('label', null, 'si-field');
  host.append(node('span', label), control);
  return host;
};
const select = (choices, value, change) => {
  const control = node('select');
  control.replaceChildren(...choices.map(([id, label]) => new Option(label, id)));
  control.value = value;
  control.onchange = () => change(control.value);
  return control;
};

function number(value, min, max, change) {
  const input = node('input');
  input.type = 'number';
  input.min = min;
  input.max = max;
  input.step = 'any';
  input.required = true;
  input.value = value;
  input.oninput = () => change(input.value);
  return input;
}

export function peecEditor(setup, board, { change, update, needsSpice, open }) {
  const panel = node('details', null, 'si-chain si-peec-settings');
  panel.open = open;
  const peec = setup.peec;
  panel.append(node('summary', '多频 PEEC 回流 · ' + (peec ? '已启用' : '关闭')));
  const mode = select([['', '关闭'], ['preview', '预览回流与转移阻抗'], ['replace', '用转移阻抗计算瞬态'],
    ['distributed', '分布电容与回流 · 仅预览'], ['pair', '双回路 Z 与加载共差模 · 仅预览']], peec?.mode ?? '', value => {
    if (!value) delete setup.peec;
    else {
      setup.peec = { mesh_mm: .6, branches: [], ...peec, mode: value };
      if (value === 'pair') setup.peec.pair = { p: '', n: '', mhz: '', rs_p: '', rs_n: '', rl_p: '', rl_n: '', rd: '' };
      else delete setup.peec.pair;
      delete setup.peec.distributed;
      if (value === 'distributed') setup.peec.mhz = '0,20,140';
      else delete setup.peec.mhz;
    }
    change();
  });
  mode.id = 'si-peec-mode';
  mode.options[2].disabled = needsSpice;
  panel.append(field('回流模型', mode));
  if (!peec) return panel;
  const mesh = number(peec.mesh_mm, .05, 1.5, value => { peec.mesh_mm = value; update(); });
  mesh.id = 'si-peec-mesh';
  panel.append(field('PEEC 网格 (mm)', mesh));
  const distributed = peec.mode === 'distributed' || peec.distributed;
  if (peec.mode === 'pair') {
    const toggle = node('input');
    toggle.type = 'checkbox';
    toggle.id = 'si-pair-distributed';
    toggle.checked = !!peec.distributed;
    toggle.onchange = () => {
      if (toggle.checked) peec.distributed = true;
      else delete peec.distributed;
      change();
    };
    const label = node('label', null, 'si-check');
    label.append(toggle, document.createTextNode('计入相邻层分布电容 · 实验性'));
    panel.append(label);
    pairFields(panel, setup, peec.pair, update);
  } else if (distributed) {
    const input = node('input');
    input.id = 'si-distributed-mhz';
    input.maxLength = 160;
    input.value = peec.mhz;
    input.oninput = () => { peec.mhz = input.value; update(); };
    panel.append(node('p', '一条施扰与一条受扰裸路径，共用参考网。施扰回路按 1 A 激励，受扰回路开路。频点独立于瞬态激励，不接入接收 RC 或集中互容 Cm，不修改波形。', 'si-help'),
      field('频率 MHz · 逗号分隔', input));
  } else panel.append(node('p', needsSpice ?
    (peec.mode === 'replace' ? '当前替换请求将被拒绝，请改选预览。' : '') +
    'ngspice 仅预览。按 0 至仿真结束的 V/I 折点选频，请统一触发时间，确保 TXT 覆盖全窗。' +
    '按 |I|、|ωI|、|V|、|ωV| 自动选点，保留原瞬态。' :
    '由 PWM 电流谐波求解各层回流。替换模式用复转移阻抗取代原 M/R 波形项，互容仍单独计算。', 'si-help'));
  if (distributed) {
    panel.append(node('p', '实验性平行板估算 · 使用上方介电常数 Dk 和叠层间距。仅计所选网络相邻层铜面正交重叠，忽略边缘场与介质损耗。最多 8 点，按升序输入 0.001 至 500 MHz，可另含直流。', 'si-help'));
    if (!peec.branches.length) return panel;
  }
  const nets = allowedNets(setup, board);
  const choices = [['', '选择参考铜网'], ...nets.map(n => [n.name, n.name])];
  for (const [index, branch] of peec.branches.entries()) {
    const block = node('div', null, 'si-fields si-peec-branch');
    const heading = node('p', '参考网跨接 ' + (index + 1), 'si-help');
    panel.append(heading, block);
    for (const [netKey, padKey, side] of [['net', 'pad', '一端'], ['other_net', 'other_pad', '另一端']]) {
      block.append(field(side + '参考网', select(choices, branch[netKey], value => {
        branch[netKey] = value;
        branch[padKey] = '';
        change();
      })));
      const pads = nets.find(n => n.name === branch[netKey])?.pins ?? [];
      block.append(field(side + '焊盘', select([['', '选择焊盘'], ...pads.map(p => [p.id, p.id + ' · L' + (p.layer + 1)])],
        branch[padKey], value => { branch[padKey] = value; update(); })));
    }
    for (const [key, title, min, max] of limits) {
      block.append(field(title, number(branch[key], min, max, value => { branch[key] = value; update(); })));
    }
    block.append(button('移除跨接 ' + (index + 1), () => { peec.branches.splice(index, 1); change(); }));
  }
  if (distributed) return panel;
  const add = button('＋ 附加参考网跨接', () => {
    peec.branches.push({ net: '', pad: '', other_net: '', other_pad: '',
      resistance_mOhm: '', inductance_nH: 0, capacitance_nF: 0 });
    change();
  });
  add.disabled = peec.branches.length >= MAX_BRANCHES || nets.length < 2;
  panel.append(add, node('p', '已设置的单点跨接自动计入。电容为 0 时按电阻和串联电感计算。', 'si-help'));
  return panel;
}
