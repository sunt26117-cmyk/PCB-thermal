import { node, button } from './signal-integrity-screen.js';

const modes = ['preview', 'replace'];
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
}

function allowedNets(setup, board) {
  const signals = new Set([...setup.sources, ...setup.receivers].flatMap(row => [row.name, row.series?.other_net]));
  return board?.nets?.filter(net => !signals.has(net.name) && net.pins.length) ?? [];
}

export function readPeec(setup, board) {
  const peec = setup.peec;
  if (!peec) return;
  checkPeecDraft(peec);
  if (!numeric(peec.mesh_mm, .05, 1.5)) throw Error('PEEC 网格须为 0.05 至 1.5 mm。');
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
  return { mode: peec.mode, mesh_mm: Number(peec.mesh_mm), branches };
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
  const mode = select([['', '关闭'], ['preview', '预览回流与转移阻抗'], ['replace', '用转移阻抗计算瞬态']], peec?.mode ?? '', value => {
    if (!value) delete setup.peec;
    else setup.peec = { mesh_mm: .6, branches: [], ...peec, mode: value };
    change();
  });
  mode.id = 'si-peec-mode';
  mode.options[2].disabled = needsSpice;
  panel.append(field('回流模型', mode));
  if (!peec) return panel;
  const mesh = number(peec.mesh_mm, .05, 1.5, value => { peec.mesh_mm = value; update(); });
  mesh.id = 'si-peec-mesh';
  panel.append(field('PEEC 网格 (mm)', mesh), node('p', needsSpice ?
    (peec.mode === 'replace' ? '当前替换请求将被拒绝，请改选预览。' : '') +
    'ngspice 仅预览。按 0 至仿真结束的 V/I 折点选频，请统一触发时间，确保 TXT 覆盖全窗。' +
    '按 |I|、|ωI|、|V|、|ωV| 自动选点，保留原瞬态。' :
    '由 PWM 电流谐波求解各层回流。替换模式用复转移阻抗取代原 M/R 波形项，互容仍单独计算。', 'si-help'));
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
  const add = button('＋ 附加参考网跨接', () => {
    peec.branches.push({ net: '', pad: '', other_net: '', other_pad: '',
      resistance_mOhm: '', inductance_nH: 0, capacitance_nF: 0 });
    change();
  });
  add.disabled = peec.branches.length >= MAX_BRANCHES || nets.length < 2;
  panel.append(add, node('p', '已设置的单点跨接自动计入。电容为 0 时按电阻和串联电感计算。', 'si-help'));
  return panel;
}
