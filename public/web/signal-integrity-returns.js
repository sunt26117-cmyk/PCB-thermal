import { formatValue } from './signal-integrity-core.js';
import { createSignalDownloads } from './si-export.js';
import { formValues, restoreForm } from './si-project.js';
import { node, button, choices, pinSelect } from './signal-integrity-screen.js';

export function returnRequest(net, drives, probes, settings) {
  if (!net || !drives.length || !probes.length ||
      drives.some(d => !d.source || !d.sink || d.source === d.sink ||
        (d.current_A !== '' && !Number.isFinite(d.current_A))) ||
      probes.some(p => !p.positive || !p.negative || p.positive === p.negative)) return null;
  return { action: 'returns', net, ...settings,
    drives: drives.map(({ source, sink, current_A }, i) => ({
      id: 'D' + (i+1), source, sink, ...(current_A === '' ? {} : { current_A }),
    })),
    probes: probes.map(({ positive, negative }, i) => ({ id: 'P' + (i+1), positive, negative })),
  };
}

export function matchingReturns(cfg, data) {
  const ports = (ids, actual, rows, keys) => Array.isArray(ids) && ids.length === rows.length &&
    Array.isArray(actual) && actual.length === rows.length && rows.every((r, i) =>
      ids[i] === r.id && actual[i]?.id === r.id && keys.every(key => actual[i][key]?.id === r[key]));
  const vector = (values, length) => Array.isArray(values) && values.length === length && values.every(Number.isFinite);
  if (data?.action !== 'returns' || data.model !== 'dc_shared_return' || data.unit_current_A !== 1 ||
      data.net !== cfg.net || data.temperature_C !== cfg.temperature_C || data.mesh_mm !== cfg.mesh_mm ||
      data.contact_mm !== cfg.contact_mm ||
      !ports(data.drive_ids, data.drives, cfg.drives, ['source', 'sink']) ||
      !ports(data.probe_ids, data.probes, cfg.probes, ['positive', 'negative']) ||
      !cfg.drives.every((d, i) => data.drives[i].current_A === (d.current_A ?? null)) ||
      !Array.isArray(data.transfer_mOhm) || data.transfer_mOhm.length !== cfg.probes.length ||
      !data.transfer_mOhm.every(row => vector(row, cfg.drives.length))) return false;
  return cfg.drives.every(d => Number.isFinite(d.current_A))
    ? vector(data.offset_mV, cfg.probes.length) : data.offset_mV === null;
}

function renderResults(output, cfg, data) {
  if (!matchingReturns(cfg, data)) throw Error('返回的共地矩阵与当前端口或参数不符，请重新计算。');
  const matrix = data.transfer_mOhm;
  const complete = cfg.drives.every(d => Number.isFinite(d.current_A));
  const head = node('div', null, 'si-panel-head');
  head.append(node('h3', cfg.net + ' · 直流转移电阻（mΩ）'), createSignalDownloads(cfg, data));
  const scroll = node('div', null, 'si-grid-scroll');
  const table = node('table', null, 'si-screen-table');
  const header = table.createTHead().insertRow();
  header.append(node('th', '探针 + / −'));
  for (const d of cfg.drives) {
    const th = node('th', d.source + ' → ' + d.sink);
    th.append(node('small', Number.isFinite(d.current_A) ? d.current_A + ' A' : '电流未填'));
    header.append(th);
  }
  if (complete) header.append(node('th', '同刻合计 mV'));
  const body = table.createTBody();
  cfg.probes.forEach((p, i) => {
    const tr = body.insertRow();
    tr.append(node('th', p.positive + ' / ' + p.negative));
    for (const value of matrix[i]) tr.insertCell().textContent = formatValue(value, 7);
    if (complete) tr.insertCell().append(node('strong', formatValue(data.offset_mV[i], 6)));
  });
  scroll.append(table);
  const notes = node('ul', null, 'si-warnings');
  for (const text of data.warnings ?? []) notes.append(node('li', text));
  output.replaceChildren(head, scroll, node('p', complete ? '合计按指定的同时回流变化量带符号相加。' :
    '存在未填写电流，仅报告每对端口的单位响应。', 'si-review'), notes);
}

export function initReturns({ pane, run, changed, transfer }) {
  pane.innerHTML =
    '<form id="si-returns-form" class="si-panel si-screen-editor">' +
      '<div class="si-panel-head"><h3>共地回流与探针</h3></div>' +
      '<label class="si-field"><span>共地铜网</span><select id="si-returns-net"></select></label>' +
      '<div class="si-panel-head"><h4>回流入口 → 出口</h4><button id="si-returns-add-drive" type="button" class="si-button">＋ 回流</button></div>' +
      '<div id="si-returns-drives"></div>' +
      '<p class="si-help">每列独立注入 1 A。仅在同一时刻发生的回流变化量才可填写并合计。备选路径请分开算。</p>' +
      '<div class="si-panel-head"><h4>高阻探针 + / −</h4><button id="si-returns-add-probe" type="button" class="si-button">＋ 探针</button></div>' +
      '<div id="si-returns-probes"></div><h4>铜网参数</h4><div class="si-fields">' +
      '<label class="si-field"><span>铜温 °C</span><input name="temperature_C" type="number" step="any" min="-50" max="200" value="20" required></label>' +
      '<label class="si-field"><span>网格 mm</span><input name="mesh_mm" type="number" step="any" min=".25" max="3" value="1" required></label>' +
      '<label class="si-field"><span>接触直径 mm</span><input name="contact_mm" type="number" step="any" min=".05" max="5" value=".4" required></label></div>' +
      '<div class="si-action"><button class="si-button si-primary" id="si-returns-run">计算共地矩阵</button></div>' +
      '<div id="si-returns-status" role="status" class="si-notice"></div></form>' +
    '<section id="si-returns-output" class="si-panel si-screen-results"></section>';
  const el = key => pane.querySelector('#si-returns-' + key);
  const form = el('form'), output = el('output'), net = el('net');
  let board, drives, probes, busy = false;
  const newDrive = () => ({ source: '', sink: '', current_A: '' });
  const newProbe = () => ({ positive: '', negative: '' });
  const config = () => returnRequest(net.value, drives, probes,
    Object.fromEntries(['temperature_C', 'mesh_mm', 'contact_mm'].map(k => [k, form.elements[k].valueAsNumber])));
  function sync() {
    el('run').disabled = busy || !config();
  }
  function clear() {
    changed('returns');
    output.replaceChildren(node('h3', '共地矩阵'), node('p',
      '选择同一铜网上的入口、出口和探针。缺少电流时仍可获得带符号电阻。', 'si-help'),
      node('p', '本项只评估直流共阻。若回流阻抗模型已包含这段铜网，请勿重复叠加。', 'si-review'));
    sync();
  }
  function drawRows(rows, drive) {
    const root = el(drive ? 'drives' : 'probes');
    root.replaceChildren();
    const selected = board?.nets.find(n => n.name === net.value);
    rows.forEach((row, index) => {
      const group = node('div', null, drive ? 'si-return-row si-with-current' : 'si-return-row');
      const label = (drive ? 'D' : 'P') + (index+1);
      group.append(node('span', label));
      for (const key of drive ? ['source', 'sink'] : ['positive', 'negative']) {
        const meaning = { source: '入口', sink: '出口', positive: '正探针', negative: '负探针' }[key];
        const control = pinSelect(selected, row[key], label + ' ' + meaning,
          value => { row[key] = value; clear(); });
        control.dataset.portKey = key;
        group.append(control);
      }
      if (drive) {
        const input = node('input');
        input.type = 'number';
        input.step = 'any';
        input.placeholder = 'ΔI · A';
        input.value = row.current_A;
        input.setAttribute('aria-label', label + ' 回流变化量 A');
        input.oninput = () => {
          row.current_A = input.value === '' && !input.validity.badInput ? '' : input.valueAsNumber;
          clear();
        };
        group.append(input);
      }
      const remove = button('×', () => { rows.splice(index, 1); draw(); });
      remove.setAttribute('aria-label', '移除 ' + label);
      remove.disabled = rows.length === 1;
      group.append(remove);
      root.append(group);
    });
  }
  function draw() {
    drawRows(drives, true);
    drawRows(probes, false);
    el('add-drive').disabled = !net.value || drives.length >= 16;
    el('add-probe').disabled = !net.value || probes.length >= 64;
    clear();
  }
  function resetPorts() {
    drives = [newDrive()];
    probes = [newProbe()];
    draw();
  }
  net.onchange = resetPorts;
  el('add-drive').onclick = () => { drives.push(newDrive()); draw(); };
  el('add-probe').onclick = () => { probes.push(newProbe()); draw(); };
  for (const input of form.querySelectorAll('input[name]')) input.oninput = clear;
  form.onsubmit = event => {
    event.preventDefault();
    const cfg = config();
    if (!cfg || busy) return;
    output.replaceChildren();
    run('returns', cfg, data => {
      renderResults(output, cfg, data);
      if (matchingReturns(cfg, data) && transfer) {
        output.append(button('映射到多路瞬态', () => transfer(data)));
      }
    });
  };
  function reset(data) {
    board = data;
    form.reset();
    choices(net, (board?.nets ?? []).filter(n => n.pins?.length >= 2).map(n => ({ value: n.name, label: n.name })),
      '请选择实际回流网');
    resetPorts();
  }
  function restoreDraft(saved) {
    if (!saved) return;
    restoreForm(form, saved.values);
    net.value = saved.net || '';
    const pins = board?.nets.find(n => n.name === net.value)?.pins ?? [];
    let lost = !!saved.net && !net.value;
    function rows(entries, build, max) {
      if (!Array.isArray(entries) || !entries.length || entries.length > max) throw Error('共地矩阵端口数量无效');
      return entries.map(row => {
        const out = build();
        for (const key of Object.keys(out)) {
          if (key === 'current_A') out.current_A = Number.isFinite(row[key]) ? row[key] : '';
          else if (row[key]) {
            if (pins.some(p => p.id === row[key])) out[key] = row[key];
            else lost = true;
          }
        }
        return out;
      });
    }
    drives = rows(saved.drives, newDrive, 16);
    probes = rows(saved.probes, newProbe, 64);
    draw();
    return lost;
  }
  return { reset, busy(value) { busy = value; sync(); }, restoreDraft,
    getDraft: () => structuredClone({ net: net.value, values: formValues(form), drives, probes }) };
}
