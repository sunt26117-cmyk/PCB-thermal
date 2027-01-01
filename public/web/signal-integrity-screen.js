import { formatValue } from './signal-integrity-core.js';
import { createSignalDownloads } from './si-export.js';
import { dielectricAdvice, dielectricLabel, nearDistanceAdvice } from './si-board-advice.js';

const mm = n => Number.isFinite(n) ? formatValue(n, 4) + ' mm' : '未核实';
const unique = rows => [...new Set(rows)];

function node(tag, label, cls) {
  const el = document.createElement(tag);
  if (label != null) el.textContent = label;
  if (cls) el.className = cls;
  return el;
}

function button(label, click, cls = 'si-button') {
  const el = node('button', label, cls);
  el.type = 'button';
  el.onclick = click;
  return el;
}

function choices(el, entries, empty, selected = '') {
  el.replaceChildren(new Option(empty, ''), ...entries.map(item =>
    new Option(item.label, item.value, false, item.value === selected)));
}

function pinSelect(net, selected, label, onSelect) {
  const el = node('select');
  el.setAttribute('aria-label', label);
  choices(el, (net?.pins ?? []).map(p => ({ value: p.id, label: p.id + ' · L' + (p.layer+1) })),
    net?.pins?.length ? '待选' : '无可用引脚', selected);
  el.disabled = !net?.pins?.length;
  el.onchange = () => onSelect(el.value);
  return el;
}

export function screenRequest(sources, contacts, reference, distance) {
  const victims = unique(contacts.map(c => c.net));
  const endpoints = contacts.filter(c => c.pin || c.reference_pin).map(c =>
    ({ net: c.net, pin: c.pin || null, reference_pin: c.reference_pin || null }));
  if (!sources.length || !victims.length || sources.length > 6 || contacts.length > 6 ||
      unique(sources).length !== sources.length || sources.some(n => victims.includes(n)) ||
      sources.includes(reference) || victims.includes(reference) ||
      !Number.isFinite(distance) || distance <= 0 || distance > 50 ||
      unique(contacts.map(c => JSON.stringify([c.net, c.pin || '']))).length !== contacts.length ||
      endpoints.some(c => !reference && c.reference_pin)) return null;
  return { action: 'screen', aggressors: [...sources], victims, reference, distance_mm: distance, endpoints };
}

// Look up pairs by identity. Never assign results by array order.
export function screenRows(cfg, result) {
  const index = new Map();
  const key = (a, b) => JSON.stringify([a, b]);
  const sameAxis = (actual, expected) => Array.isArray(actual) && actual.length === expected.length &&
    expected.every((net, i) => actual[i] === net);
  const sameChains = (chains, names, endpoints) => Array.isArray(chains) && chains.length === names.length &&
    names.every(net => {
      const ports = chains.find(chain => chain?.net === net)?.endpoints;
      const rows = endpoints.filter(row => row.net === net);
      return Array.isArray(ports) && ports.length === rows.length && rows.every((row, i) =>
        ports[i]?.net === net && ports[i].pin === row.pin && ports[i].reference_pin === row.reference_pin);
    });
  if (result?.action !== 'screen' || result.scope !== 'geometry_only' ||
      (result.reference ?? '') !== cfg.reference || result.distance_mm !== cfg.distance_mm ||
      !sameAxis(result.aggressors, cfg.aggressors) || !sameAxis(result.victims, cfg.victims) ||
      !sameChains(result.chains, cfg.victims, cfg.endpoints) || !sameChains(result.source_chains, cfg.aggressors, []) ||
      !Array.isArray(result.cells) || result.cells.length !== cfg.aggressors.length * cfg.victims.length) return null;
  for (const cell of result.cells) {
    if (cell?.status !== 'review') return null;
    index.set(key(cell.aggressor, cell.victim), cell);
  }
  const rows = cfg.victims.map(b => cfg.aggressors.map(a => index.get(key(a, b))));
  return rows.some(row => row.some(cell => !cell)) ? null : rows;
}

export function cellEvidence(cell) {
  const foil = cell.closest_foil;
  const evidence = [];
  if (foil) evidence.push('最近铜面 L' + (foil.a_layer+1) + ' / L' + (foil.b_layer+1) + ' · ' + mm(foil.gap_mm));
  if (cell.via_count_a != null) evidence.push('施扰 / 受扰网圆孔数 ' + cell.via_count_a + ' / ' + cell.via_count_b);
  if (cell.slot_count_a || cell.slot_count_b) {
    evidence.push('施扰 / 受扰网金属化槽数 ' + (cell.slot_count_a ?? 0) + ' / ' + (cell.slot_count_b ?? 0));
  }
  for (const side of cell.sides ?? []) {
    evidence.push(side.ref + ' 另一侧 ' + side.net + ' · 同层最近 ' + mm(side.closest?.gap_mm) + '（连接候选）');
  }
  return unique([...evidence, ...(cell.blockers ?? []), ...(cell.missing ?? [])]);
}

function renderChains(container, chains, locate) {
  for (const chain of chains ?? []) {
    const box = node('details', null, 'si-chain');
    const links = chain.links ?? [];
    box.append(node('summary', chain.net + ' · ' + (chain.pins?.length ?? 0) + ' 个引脚 · ' +
      links.length + ' 个元件连接候选'));
    const pins = node('div', null, 'si-action');
    for (const pin of chain.pins ?? []) {
      pins.append(button(pin.id + ' · L' + (pin.layer+1), () => locate(pin, chain.net)));
    }
    box.append(pins);
    for (const link of links) {
      const target = node('p', link.from_pin + ' → ' + link.to_pin + ' · ' + link.to_net);
      const routes = (link.neighbors ?? []).map(n => n.ref + ' → ' + n.to_net);
      if (routes.length) target.append(node('small', '相连器件候选 · ' + unique(routes).join('、')));
      box.append(target);
      if (link.pins?.length && ['R', 'L', 'FB'].includes(link.kind)) {
        const others = node('div', null, 'si-action');
        for (const pin of link.pins) {
          others.append(button(pin.id + ' · L' + (pin.layer+1), () => locate(pin, link.to_net)));
        }
        box.append(others);
      }
    }
    container.append(box);
  }
}

function renderGrid(container, cfg, result, openPair, locate) {
  const rows = screenRows(cfg, result);
  if (!rows) throw Error('网对或参考设置与返回的矩阵不符，请重新筛查。');
  const head = node('div', null, 'si-panel-head');
  head.append(node('h3', cfg.aggressors.length + ' 个源 × ' + cfg.victims.length + ' 个接收网'),
    createSignalDownloads(cfg, result));
  const scroll = node('div', null, 'si-grid-scroll');
  const table = node('table', null, 'si-screen-table');
  const header = table.createTHead().insertRow();
  for (const label of ['接收网 ↓', ...cfg.aggressors]) header.append(node('th', label));
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    const net = row[0].victim;
    const title = node('th', net);
    title.scope = 'row';
    const pins = cfg.endpoints.filter(ep => ep.net === net);
    title.append(node('small', pins.map(ep => (ep.pin || '?') + ' / ' + (ep.reference_pin || '?')).join('、') || '焊盘待选'));
    tr.append(title);
    for (const c of row) {
      const text = c.closest ? mm(c.closest.gap_mm) : c.missing?.length ? '未核实' : '无同层铜';
      const link = button(text, () => openPair(cfg, c), 'si-grid-cell');
      link.dataset.a = c.aggressor;
      link.dataset.b = net;
      link.setAttribute('aria-label', c.aggressor + ' → ' + net + ' · ' + text + ' · 查看板图证据');
      const count = c.candidate_count;
      if (count > 0) link.classList.add('si-has-segments');
      const segments = count == null ? '平行段未核实' : count ? '平行 ' + count + ' 段' : '范围内无平行段';
      link.append(node('small', segments));
      if (c.closest_foil && c.closest_foil.a_layer !== c.closest_foil.b_layer) {
        link.append(node('small', '跨层 ' + mm(c.closest_foil.gap_mm)));
      }
      link.title = cellEvidence(c).join('\n');
      tr.insertCell().append(link);
    }
  }
  scroll.append(table);
  container.replaceChildren(head, node('p', '主值为同层净间距。点击任一格，回板图查看证据与缺项。', 'si-help'),
    scroll, node('p', '全部网对均需复核。几何间距不能判定接收端安全，回流与支路电流需另行核实。', 'si-review'));
  container.append(node('h3', '接收脚与相邻器件'),
    node('p', '从位号和焊盘连接追踪候选。请结合原理图确认滤波、上拉、方向与接收负载。', 'si-help'));
  renderChains(container, result.chains, locate);
  if (result.source_chains?.length) {
    container.append(node('h3', '施扰网与相邻器件'));
    renderChains(container, result.source_chains, locate);
  }
  if (result.warnings?.length) {
    const notes = node('details', null, 'si-chain');
    notes.append(node('summary', '筛查说明 · ' + result.warnings.length));
    for (const warning of result.warnings) notes.append(node('p', warning));
    container.append(notes);
  }
}

// Match by actual height and directed pins, never by arrival order.
export function closureRows(cfg, data) {
  const study = data?.closure_sensitivity;
  const axis = study?.heights_mm;
  if (!Array.isArray(axis) || axis.length !== 3 || new Set(axis).size !== 3 ||
      !axis.every(h => Number.isFinite(h) && h > 0) || !axis.includes(data.closure_height_mm) ||
      !Array.isArray(study.cases) || study.cases.length !== axis.length ** 2 ||
      data.action !== 'loop' || data.assume_closure !== true || data.closure_height_mm !== 1 ||
      ['reference', 'mesh_mm', 'contact_mm'].some(k => cfg[k] !== data[k]) ||
      ['source', 'victim'].some(key => ['net','start','end','return_start','return_end']
        .some(pin => cfg[key][pin] !== data[key]?.[pin]))) return null;
  const rows = axis.map(hs => axis.map(hv => study.cases.find(c =>
    c?.source_height_mm === hs && c.victim_height_mm === hv)));
  const center = axis.indexOf(data.closure_height_mm);
  if (rows.some(row => row.some(c => !Number.isFinite(c?.delta_nH) ||
      !(c.status === 'estimated' ? Number.isFinite(c.mutual_nH) && c.fine_nH === c.mutual_nH :
        c.status === 'unresolved' && c.mutual_nH === null))) ||
      rows[center][center].mutual_nH !== data.mutual_nH) return null;
  return rows;
}

function renderClosure(result, cfg, data) {
  const rows = closureRows(cfg, data);
  if (!rows) throw Error('闭合高度、网格参数或回路方向与返回结果不符，请重新计算。');
  const { heights_mm: heights, resolved_count: count, sign_change: flip, max_shift_nH: shift } = data.closure_sensitivity;
  const grid = data.convergence;
  const value = x => Number.isFinite(x) ? x.toPrecision(5) : '—';
  const scroll = node('div', null, 'si-grid-scroll');
  const table = node('table', null, 'si-screen-table');
  const head = table.createTHead().insertRow();
  for (const label of ['施扰 ↓ / 受扰 →', ...heights.map(mm)]) head.append(node('th', label));
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    tr.append(node('th', mm(row[0].source_height_mm)));
    for (const cell of row) {
      const nominal = cell.source_height_mm === 1 && cell.victim_height_mm === 1;
      const td = tr.insertCell();
      td.append(node(nominal ? 'strong' : 'span', cell.status === 'estimated' ? value(cell.mutual_nH) : '待复核'),
        node('small', (nominal ? '基准 · ' : '') + '网格差 ' + value(cell.delta_nH)));
    }
  }
  scroll.append(table);
  result.append(node('p', '基准粗网 ' + value(grid.coarse_nH) + ' nH，细网 ' + value(grid.fine_nH) +
    ' nH。细网的端部等效闭合积分为 ' + value(data.closure_terms_nH) + ' nH。', 'si-help'),
    node('h4', '端部等效闭合高度对照 · 互感及两档网格绝对差（nH）'), scroll,
    node('p', count + ' / ' + heights.length ** 2 + ' 个组合通过网格核对。' +
      (Number.isFinite(shift) ? '与两回路均为 1 mm 的基准相比，最大绝对变化为 ' + value(shift) + ' nH。' : '') +
      (flip ? '通过核对的组合中互感有正有负，请复核 PCBA 端点和回流假设。' : ''), flip ? 'si-review' : 'si-help'));
}

function renderCapacitance(output, cfg, data, board, run, transfer, changed, savedLoop) {
  if (data.action !== 'board_caps' || data.reference !== cfg.reference || data.er !== cfg.er ||
      !['aggressors','victims'].every(key => JSON.stringify(cfg[key]) === JSON.stringify(data[key]))) {
    throw Error('当前网对或介质与计算结果不一致，请重新提取。');
  }
  const head = node('div', null, 'si-panel-head');
  head.append(node('h3', '全板静电互容 · fF'), createSignalDownloads(cfg, data));
  const scroll = node('div', null, 'si-grid-scroll');
  const table = node('table', null, 'si-screen-table');
  const header = table.createTHead().insertRow();
  for (const label of ['受扰网 ↓', ...cfg.aggressors]) header.append(node('th', label));
  const body = table.createTBody();
  const victims = [...new Set(data.cells.map(row => row.victim))];
  let count = 0;
  for (const net of victims) {
    const tr = body.insertRow();
    const title = node('th', net);
    if (!cfg.victims.includes(net)) title.append(node('small', '串阻另一侧候选'));
    tr.append(title);
    for (const source of cfg.aggressors) {
      const cell = data.cells.find(row => row.aggressor === source && row.victim === net);
      const ok = cell?.status === 'estimated' && Number.isFinite(cell.cm_pF);
      const td = node('td', ok ? (cell.cm_pF*1000).toPrecision(4) : '待复核');
      if (ok && cfg.victims.includes(net)) count++;
      td.append(node('small', ok ? '网格差 ' + (100*cell.relative_change).toFixed(1) + '%' :
        cell?.warnings?.join('、') || '缺少估值'));
      tr.append(td);
    }
  }
  scroll.append(table);
  const load = button('将这些网络带到回路端口', () => transfer(cfg), 'si-button si-primary');
  load.id = 'si-caps-apply';
  output.replaceChildren(head, node('p', '已估算 ' + count + '/' + cfg.aggressors.length*cfg.victims.length +
    ' 个主网对 · Dk ' + cfg.er + ' · 参考 ' + cfg.reference, 'si-help'), scroll,
    node('p', data.warnings.join(' '), 'si-help'), load,
    node('p','带入网络后核对端口。瞬态按实际回路重新提取参数。','si-help'));
  const loop = node('details', null, 'si-chain');
  loop.id = 'si-loop';
  loop.append(node('summary', '闭合回路互感 · 选择真实电流方向'),
    node('p','按电流方向选择去程和回程两端。去程终点接回程起点。两个回程均沿 ' + cfg.reference +
      '。网名相同不能确定回路。','si-help'));
  const result = node('div');
  const invalidate = () => { result.replaceChildren(); changed('screen'); };
  const fields = node('div', null, 'si-fields');
  const network = name => board.nets.find(n => n.name === name);
  const rows = {};
  for (const [key,label,names] of [['source','施扰',cfg.aggressors],['victim','受扰',cfg.victims]]) {
    const box = node('div');
    const net = node('select');
    net.setAttribute('aria-label',label + '回路');
    const saved = savedLoop?.reference === cfg.reference ? savedLoop[key] : null;
    choices(net, names.map(name => ({label:name,value:name})), '选择网络', saved?.net ?? names[0]);
    const portBox = node('div');
    const row = rows[key] = {};
    function drawPins() {
      portBox.replaceChildren();
      for (const [port, desc] of [['start','去程起点'],['end','去程终点'],['return_start','回程起点'],['return_end','回程终点']]) {
        const field = node('label',null,'si-field');
        const select = pinSelect(network(port.startsWith('return') ? cfg.reference : net.value), '', label+desc, invalidate);
        row[port] = select;
        field.append(node('span',desc), select);
        portBox.append(field);
      }
    }
    row.net = net;
    net.onchange = () => { invalidate(); drawPins(); };
    drawPins();
    if (saved && net.value === saved.net) {
      for (const key of ['start', 'end', 'return_start', 'return_end']) row[key].value = saved[key] || '';
    }
    box.append(node('h4',label + '回路'),net,portBox);
    fields.append(box);
  }
  function setting(title, value, min, max) {
    const field = node('label', null, 'si-field');
    const input = node('input');
    Object.assign(input, { type: 'number', value, min, max, step: 'any', required: true, oninput: invalidate });
    field.append(node('span', title + '（mm）'), input);
    fields.append(field);
    return input;
  }
  const mesh = setting('细网格间距', 1, .25, 1.5);
  const contact = setting('接触直径', .35, .05, 5);
  if (savedLoop?.reference === cfg.reference) {
    mesh.value = savedLoop.mesh_mm;
    contact.value = savedLoop.contact_mm;
  }
  const consent = node('label',null,'si-check');
  const allow = node('input');
  allow.type = 'checkbox';
  allow.onchange = invalidate;
  consent.append(allow,document.createTextNode('接受 PCBA 端点按 1 mm 等效高度、0.2 mm 半径直连闭合的试算假设'));
  const calculate = button('计算有向互感', () => {
    if (!mesh.reportValidity() || !contact.reportValidity()) return;
    const config = { action:'loop', reference:cfg.reference, assume_closure:allow.checked,
      mesh_mm:mesh.valueAsNumber, contact_mm:contact.valueAsNumber };
    for (const [key, row] of Object.entries(rows)) {
      config[key] = Object.fromEntries(Object.entries(row).map(([k,el]) => [k,el.value]));
    }
    if (!allow.checked || [config.source,config.victim].some(p => Object.values(p).some(v => !v))) {
      result.replaceChildren(node('p', '需选齐八个端点并核实闭合假设。', 'si-review'));
      return;
    }
    result.replaceChildren();
    run('screen', config, res => {
      const ok = res.status === 'estimated' && Number.isFinite(res.mutual_nH);
      result.replaceChildren(node('h4', ok ? '基准 M = ' + res.mutual_nH.toPrecision(5) + ' nH' : '互感待复核'));
      if (res.closure_sensitivity) renderClosure(result, config, res);
      result.append(node('p', [...res.warnings, ...(res.limitations ?? [])].join(' '),'si-help'),
        createSignalDownloads(config, res));
      if (ok) result.append(button('将两个回路及端口带入当前板', () => transfer(config)));
    });
  });
  loop.append(fields, node('p','粗网格间距为细网格的两倍。两回路分别按 0.5、1、1.5 mm 高度对照，仅带入 1 mm 基准。','si-help'),
    consent,calculate,result);
  output.append(loop);
  return () => ({
    reference: cfg.reference, mesh_mm: mesh.value, contact_mm: contact.value,
    ...Object.fromEntries(Object.entries(rows).map(([key, row]) => [
      key, Object.fromEntries(Object.entries(row).map(([name, input]) => [name, input.value])),
    ])),
  });
}

export function initScreen({ pane, run, changed, openPair, locate, pick, onCount, transfer, getProject }) {
  pane.innerHTML =
    '<section class="si-panel si-screen-editor">' +
      '<div class="si-panel-head"><h3>网对与接收脚</h3><button type="button" class="si-button" id="si-screen-clear">清空</button></div>' +
      '<button type="button" class="si-button" id="si-screen-suggest">载入候选</button>' +
      '<details class="si-chain" id="si-suggestion-reasons"><summary>候选依据</summary><div></div></details>' +
      '<div class="si-fields"><label class="si-field"><span>参考网</span><select id="si-screen-reference"></select></label>' +
        '<label class="si-field"><span>近邻距离 <small>mm</small></span><input type="number" id="si-screen-distance" min=".00001" max="50" step="any" value="1.5" required>' +
        '<small id="si-screen-distance-advice" class="si-help"></small></label></div>' +
      '<button type="button" class="si-button" id="si-screen-distance-auto">恢复推荐距离</button>' +
      '<h4>接收端 · 最多 6 个</h4><div class="si-select-row">' +
        '<select id="si-screen-victim" aria-label="添加接收网"></select><button id="si-screen-pick-victim" class="si-button" type="button">板上点选</button></div>' +
      '<div id="si-screen-contacts"></div><h4>施扰源 · 最多 6 个</h4>' +
      '<div class="si-select-row"><select id="si-screen-source" aria-label="添加施扰网"></select>' +
        '<button type="button" class="si-button" id="si-screen-pick-source">板上点选</button></div>' +
      '<div id="si-screen-sources" class="si-action"></div>' +
      '<p class="si-help">同一网可多次添加不同接收脚。缺少焊盘或参考网时保留几何筛查。</p>' +
      '<button type="button" class="si-button si-primary" id="si-screen-run">筛查网对</button>' +
      '<h4>全板互容与回路互感</h4>' +
      '<div class="si-fields"><label class="si-field"><span>相对介电常数 Dk</span><input id="si-screen-er" type="number" min="1" max="15" step="any" placeholder="材料值" required>' +
      '<small id="si-screen-er-advice" class="si-help"></small></label>' +
      '<label class="si-field"><span>最小网格 mm</span><input id="si-screen-pitch" type="number" min=".1" max=".5" step="any" value=".16" required></label></div>' +
      '<p class="si-help">需指定参考网。其余未激励铜网按交流地处理。核对两档网格后可将网络带到回路端口。</p>' +
      '<button type="button" class="si-button" id="si-screen-caps">提取全板互容</button>' +
      '<div id="si-screen-status" role="status" class="si-notice"></div></section>' +
    '<section id="si-screen-output" class="si-panel si-screen-results"></section>';
  const el = key => pane.querySelector('#si-screen-' + key);
  const reference = el('reference'), distance = el('distance');
  const output = el('output');
  const reasons = pane.querySelector('#si-suggestion-reasons');
  let board, sources = [], contacts = [], busy = false, distanceAuto = true;
  let readLoop = null;
  const victimNames = () => unique(contacts.map(c => c.net));
  const net = name => board?.nets.find(n => n.name === name);
  const request = () => screenRequest(sources, contacts, reference.value, distance.valueAsNumber);
  function recommendDistance() {
    const sourcesByLayer = sources.flatMap(name => net(name)?.layers ?? []);
    const layers = unique(victimNames().flatMap(name => net(name)?.layers ?? [])).filter(layer => sourcesByLayer.includes(layer));
    const advice = nearDistanceAdvice(getProject?.(), board, layers);
    if (distanceAuto) distance.value = advice.value;
    el('distance-auto').disabled = distanceAuto || !board;
    el('distance-advice').textContent = '推荐 ' + mm(advice.value) + ' · ' + advice.basis;
  }
  function sync() {
    el('run').disabled = busy || !request() || !distance.validity.valid;
    el('caps').disabled = el('run').disabled || !reference.value;
    for (const control of output.querySelectorAll('button')) control.disabled = busy;
    const total = sources.length*victimNames().length;
    el('run').textContent = total ? '筛查 ' + total + ' 个网对' : '筛查网对';
    onCount(sources.length, victimNames().length);
  }
  function clearResult() {
    readLoop = null;
    changed('screen');
    output.replaceChildren(node('h3', '网对筛查'), node('p',
      '选择接收脚和施扰源，或先载入候选再核对。矩阵按接收网分行、施扰源分列。', 'si-help'));
    if (contacts.length && !request() && victimNames().length !== contacts.length) {
      output.append(node('p', '同一接收网的记录需要选择不同的接收焊盘。', 'si-review'));
    }
    sync();
  }
  function draw() {
    const selected = victimNames();
    const names = (board?.nets ?? []).map(n => ({ value: n.name, label: n.name }));
    const free = names.filter(n => !sources.includes(n.value) && !selected.includes(n.value));
    choices(reference, free, '未指定', reference.value);
    choices(el('source'), free.filter(n => n.value !== reference.value), '＋ 添加施扰网');
    choices(el('victim'), names.filter(n => n.value !== reference.value && !sources.includes(n.value)), '＋ 添加接收网或焊盘');
    el('source').disabled = sources.length >= 6;
    el('victim').disabled = contacts.length >= 6;
    const receivers = el('contacts');
    receivers.replaceChildren();
    if (contacts.length) {
      const titles = node('div', null, 'si-endpoint si-endpoint-title');
      for (const title of ['接收网', '接收脚', '参考脚']) titles.append(node('span', title));
      receivers.append(titles);
    }
    contacts.forEach((c, i) => {
      const row = node('div', null, 'si-endpoint');
      const remove = button('×', () => { contacts.splice(i, 1); draw(); });
      remove.setAttribute('aria-label', '移除接收端 ' + c.net);
      const positive = pinSelect(net(c.net), c.pin, c.net + ' 接收脚', value => { c.pin = value; clearResult(); });
      const negative = pinSelect(net(reference.value), c.reference_pin, c.net + ' 参考脚',
        value => { c.reference_pin = value; clearResult(); });
      row.append(node('span', c.net), positive, negative, remove);
      receivers.append(row);
    });
    el('sources').replaceChildren(...sources.map((name, i) => {
      const remove = button(name + ' ×', () => { sources.splice(i, 1); draw(); });
      remove.setAttribute('aria-label', '移除施扰源 ' + name);
      return remove;
    }));
    recommendDistance();
    clearResult();
  }
  function add(role, name, pin) {
    if (!net(name) || reference.value === name) return '请从当前板选择独立于参考网的网络。';
    if (role === 'source') {
      if (victimNames().includes(name) || sources.includes(name)) return '此网已在筛查清单中。';
      if (sources.length >= 6) return '最多选六个施扰源。';
      sources.push(name);
    } else {
      if (sources.includes(name)) return '该网已是施扰源。';
      const open = contacts.find(c => c.net === name && !c.pin);
      if (pin && contacts.some(c => c.net === name && c.pin === pin)) return '此引脚已选中。';
      if (open && pin) open.pin = pin;
      else if (contacts.length >= 6) return '最多选六个接收端。';
      else contacts.push({ net: name, pin: pin || '', reference_pin: '' });
    }
    draw();
    return '';
  }
  el('source').onchange = () => add('source', el('source').value);
  el('victim').onchange = () => add('victim', el('victim').value);
  el('pick-source').onclick = () => pick('source');
  el('pick-victim').onclick = () => pick('victim');
  reference.onchange = () => {
    for (const c of contacts) c.reference_pin = '';
    draw();
  };
  distance.oninput = () => { distanceAuto = false; recommendDistance(); clearResult(); };
  el('distance-auto').onclick = () => { distanceAuto = true; recommendDistance(); clearResult(); };
  function clear() {
    sources = [];
    contacts = [];
    distanceAuto = true;
    reference.value = '';
    draw();
  }
  el('clear').onclick = clear;
  function reset(data) {
    board = data;
    for (const key of ['er', 'pitch']) el(key).value = el(key).defaultValue;
    const advice = dielectricAdvice(getProject?.());
    el('er').value = advice?.value ?? '';
    el('er-advice').textContent = dielectricLabel(advice);
    reasons.open = false;
    clear();
    const suggestions = data?.suggestions ?? {};
    const list = key => (suggestions[key] ?? []).filter(item => net(item.net));
    const a = list('aggressors').slice(0, 6), b = list('victims').slice(0, 6), ref = list('reference');
    const valid = Boolean(a.length && b.length);
    el('suggest').disabled = !valid;
    el('suggest').textContent = valid ? '载入候选 · ' + a.length + ' × ' + b.length : '无完整候选，请手动选择';
    reasons.hidden = !a.length && !b.length && !ref.length;
    const describe = (items, label) => items.map(item => node('p', label + ' ' + item.net + ' · ' + item.reason));
    reasons.querySelector('div').replaceChildren(...describe(a, '施扰'), ...describe(b, '接收'), ...describe(ref, '参考'));
    el('suggest').onclick = () => {
      sources = a.map(i => i.net);
      contacts = b.map(i => ({ net: i.net, pin: '', reference_pin: '' }));
      reference.value = '';
      draw();
      reference.value = ref[0]?.net ?? '';
      draw();
      el('status').textContent = '候选仅供核对。请确认参考网、信号方向及真实接收脚。';
    };
  }
  el('er').oninput = el('pitch').oninput = clearResult;
  el('caps').onclick = () => {
    const cfg = request();
    if (!cfg?.reference || busy || !el('er').reportValidity() || !el('pitch').reportValidity()) return;
    Object.assign(cfg, {action:'board_caps', er:el('er').valueAsNumber, pitch_mm:el('pitch').valueAsNumber});
    output.replaceChildren();
    run('screen', cfg, data => {
      readLoop = renderCapacitance(output, cfg, data, board, run, transfer, changed, readLoop?.());
    });
  };
  el('run').onclick = () => {
    const cfg = request();
    if (!cfg || busy || !distance.reportValidity()) return;
    output.replaceChildren();
    run('screen', cfg, data => renderGrid(output, cfg, data, openPair, locate));
  };
  function restoreDraft(saved) {
    if (!saved) return;
    let lost = false;
    const exists = name => {
      if (net(name)) return true;
      lost = true;
      return false;
    };
    const pin = (name, id) => {
      if (!id) return '';
      if (net(name)?.pins?.some(p => p.id === id)) return id;
      lost = true;
      return '';
    };
    if (!Array.isArray(saved.sources) || !Array.isArray(saved.contacts) ||
        saved.sources.length > 6 || saved.contacts.length > 6) throw Error('筛查网对数量无效');
    sources = saved.sources.filter(exists);
    reference.value = saved.reference && exists(saved.reference) ? saved.reference : '';
    contacts = saved.contacts.filter(c => exists(c.net)).map(c => ({
      net: c.net, pin: pin(c.net, c.pin), reference_pin: pin(reference.value, c.reference_pin),
    }));
    distanceAuto = typeof saved.distanceAuto === 'boolean' ? saved.distanceAuto : saved.distance == null;
    if (!distanceAuto) distance.value = saved.distance ?? distance.defaultValue;
    for (const key of ['er', 'pitch']) if (saved[key] !== undefined) el(key).value = saved[key];
    draw();
    if (!lost && saved.loop) readLoop = () => saved.loop;
    return lost;
  }
  return { reset, add, busy(value) { busy = value; sync(); }, restoreDraft,
    getDraft: () => structuredClone({ sources, contacts, reference: reference.value, distance: distance.value, distanceAuto,
      er: el('er').value, pitch: el('pitch').value, loop: readLoop?.() ?? null }) };
}

export { node, button, choices, pinSelect };
