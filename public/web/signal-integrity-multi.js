import { CHART_SERIES, FILTER_FIELDS, WAVE_FIELDS, finite, formatValue, nearestSample, zoomRange } from './signal-integrity-core.js';
import { graphFraction, paintWave } from './signal-integrity-canvas.js';
import { confirmAction } from './modal.js';
import { createSignalDownloads } from './si-export.js';
import { assignLoop, assignReturns, bindResistor, boardRun, boardScenario, capacitanceSplit,
  checkReturns, componentChoices, loopTarget, missingTerms } from './si-board-links.js';

const MAX_COUNT = 6;
const SOURCE_KEYS = ['swing_V', 'current_A', 'duty_pct', 'phase_deg', 'rise_ns', 'fall_ns',
  'current_rise_ns', 'current_fall_ns', 'delay_ns'];
const RECEIVER_KEYS = ['receiver_ohm', 'input_pF', 'limit_mV', 'sample_ns'];
const PAIR_KEYS = ['cm_pF', 'mutual_nH', 'transfer_mOhm'];
const FIELDS = new Map([...WAVE_FIELDS, ...FILTER_FIELDS,
  ['phase_deg', '相位延后', '°', 0, -360, 360],
].map(field => [field[0], field]));

const fmt = (value, unit, digits = 4) => finite(value) ? formatValue(value, digits) + ' ' + unit : '—';
const defaults = keys => Object.fromEntries(keys.map(key => [key, FIELDS.get(key)[3]]));
const makeSource = index => ({ name: '施扰' + index, frequency_kHz: '', ...defaults(SOURCE_KEYS) });
const makeReceiver = (index, couplings) => ({
  name: '受扰' + index, ...defaults(RECEIVER_KEYS), ...defaults(['filter_ohm', 'filter_pF', 'filter_extra_pF']),
  filter_enabled: false, filter_cap_side: 'input', couplings,
});

const makePair = initial => ({
  ...Object.fromEntries(PAIR_KEYS.map(key => [key, initial ? FIELDS.get(key)[3] : 0])),
  coupling_before_pct: 100,
});

// Board-linked couplings need the small selected component chains for the
// resistor/capacitor editors. Exclude field meshes, traces and consent flags.
export function multiDraft(snapshot) {
  const { sources, receivers, frequency, board, mapping, original } = snapshot;
  const valid = list => Array.isArray(list) && list.length > 0 && list.length <= MAX_COUNT &&
    list.every(row => typeof row?.name === 'string');
  if (!valid(sources) || !valid(receivers) ||
      !receivers.every(row => Array.isArray(row.couplings) && row.couplings.length === sources.length &&
        row.couplings.every(pair => pair && typeof pair === 'object' && (!board || pair.origins)))) {
    throw Error('多路信号的施扰源、接收端或耦合参数不完整');
  }
  const draft = { frequency, sources, receivers, board: null };
  if (board) {
    const { reference, aggressors, victims, cells, chains, er, method, warnings } = board;
    draft.board = { reference, aggressors, victims, cells, chains, er, method, warnings };
    boardScenario(draft.board, { sources: [], receivers: [] }, {}, {}, [], []);
    if (!original || original.board || sources.length !== aggressors.length || receivers.length !== victims.length ||
        sources.some((row, i) => row.name !== aggressors[i]) ||
        receivers.some((row, i) => row.name !== victims[i])) throw Error('多路参数与 PCB 网名不匹配');
    draft.original = multiDraft(original);
    if (mapping) {
      checkReturns(draft, mapping.data);
      if (mapping.drives?.length !== sources.length || mapping.probes?.length !== receivers.length)
        throw Error('共地矩阵与端口数不匹配');
      draft.mapping = mapping;
    }
  }
  return structuredClone(draft);
}

function sourceFrequency(source) {
  const value = source.frequency_kHz;
  return value == null || value === '' ? undefined : Number(value);
}

export function multiConfig(frequency, sources, receivers) {
  return {
    action: 'waveform', frequency_kHz: Number(frequency), periodic: true,
    sources: sources.map(source => {
      const override = sourceFrequency(source);
      return {
        name: source.name.trim(),
        ...(override === undefined ? {} : { frequency_kHz: override }),
        ...Object.fromEntries(SOURCE_KEYS.map(key => [key, Number(source[key])])),
      };
    }),
    receivers: receivers.map(receiver => ({
      name: receiver.name.trim(),
      ...Object.fromEntries(RECEIVER_KEYS.map(key => [key, Number(receiver[key])])),
      ...(receiver.filter_enabled ? {
        filter_ohm: Number(receiver.filter_ohm), filter_pF: Number(receiver.filter_pF),
        filter_cap_side: receiver.filter_cap_side,
        ...(Number(receiver.filter_extra_pF) ? { filter_extra_pF: Number(receiver.filter_extra_pF) } : {}),
      } : {}),
      couplings: receiver.couplings.map(pair => ({
        ...Object.fromEntries(PAIR_KEYS.map(key => [key, Number(pair[key])])),
        ...(receiver.filter_enabled ? { coupling_before_pct: Number(pair.coupling_before_pct) } : {}),
      })),
    })),
  };
}

// The returned period is the common repeat interval, which can be much longer
// than an individual PWM cycle. Zoom at an absolute time in that interval.
export function multiWindow(sources, row, mode) {
  if (mode === 'cycle') return [0, row.period_ns];
  const longest = Math.max(...sources.map(source => Math.max(
    source.rise_ns, source.fall_ns, source.current_rise_ns, source.current_fall_ns,
  )));
  const span = Math.min(row.period_ns, longest * 7);
  const center = mode === 'sample' ? row.sample_ns : row.peak_ns;
  const start = Math.max(0, Math.min(row.period_ns - span, center - span * 0.35));
  return [start, start + span];
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, callback) {
  const control = element('button', text, 'si-button');
  control.type = 'button';
  control.onclick = callback;
  return control;
}

function field(key, object, optional = false, title = '') {
  const [, label, unit, , min, max] = FIELDS.get(key);
  const wrapper = element('label', '', 'si-field');
  const span = element('span', (title || label) + ' ');
  span.append(element('small', unit));
  const input = document.createElement('input');
  input.type = 'number';
  input.step = 'any';
  input.required = !optional;
  input.dataset.field = key;
  input.value = object[key] ?? '';
  if (min !== undefined) input.min = String(min);
  if (max !== undefined) input.max = String(max);
  input.oninput = () => { object[key] = input.value; };
  wrapper.append(span, input);
  return wrapper;
}

function nameField(object, label, after, locked = false) {
  const wrapper = element('label', '', 'si-field');
  const input = document.createElement('input');
  input.value = object.name;
  input.readOnly = locked;
  input.maxLength = 120;
  input.required = true;
  input.setAttribute('list', 'si-multi-net-list');
  input.oninput = () => { object.name = input.value; };
  input.onchange = after;
  wrapper.append(element('span', label), input);
  return wrapper;
}

function choice(title, key, options, current, change, empty = '请选择') {
  const label = element('label', '', 'si-field');
  const select = document.createElement('select');
  select.dataset.binding = key;
  select.append(new Option(options.length ? empty : '没有符合条件的焊盘', ''),
    ...options.map(([value, name]) => new Option(name, value)));
  select.value = current || '';
  select.disabled = !options.length;
  select.onchange = () => change(select.value);
  label.append(element('span', title), select);
  return label;
}

function check(title, key) {
  const label = element('label', '', 'si-check');
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.dataset.confirm = key;
  label.append(input, document.createTextNode(title));
  return label;
}

function table(target, headings, rows) {
  const grid = element('table', '', 'si-results-table');
  const header = grid.createTHead().insertRow();
  for (const title of headings) {
    const th = element('th', title);
    th.scope = 'col';
    header.append(th);
  }
  const body = grid.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    for (const item of row) {
      const cell = line.insertCell();
      if (typeof item === 'string') cell.textContent = item;
      else cell.append(item);
    }
  }
  target.append(grid);
}

function warnings(target, messages) {
  if (!messages?.length) return;
  const block = element('ul', '', 'si-warnings');
  for (const message of messages) block.append(element('li', message));
  target.append(block);
}

export function initSignalMulti({ pane, run, onEdit }) {
  pane.innerHTML =
    '<form class="si-panel si-multi-form" novalidate><div class="si-panel-head"><h3>多路 PWM 配置</h3></div>' +
    '<p data-manual class="si-help">最多 6 路施扰与 6 个受扰端。初值仅作演示。选择网名不会自动提取寄生参数，新增支路的耦合量默认为零。</p>' +
    '<div data-board-info></div><div data-return-map></div>' +
    '<div class="si-fields" data-settings></div><datalist id="si-multi-net-list"></datalist>' +
    '<p class="si-help">各源频率留空时跟随默认值。相位和电流延迟按各自周期计算。异频时，采样和越限统计覆盖一个联合周期。</p>' +
    '<div class="si-panel-head"><h4>施扰源</h4><button type="button" class="si-button" data-add-source>添加施扰源</button></div>' +
    '<div data-sources></div>' +
    '<div class="si-panel-head"><h4>受扰端</h4><button type="button" class="si-button" data-add-receiver>添加受扰端</button></div>' +
    '<div data-receivers></div>' +
    '<div data-confirmations hidden><div data-missing class="si-notice" data-tone="warn"></div></div>' +
    '<div class="si-action"><button id="si-multi-run" class="si-button si-primary">计算多路瞬态</button></div>' +
    '<div id="si-multi-status" class="si-notice" role="status"></div></form>' +
    '<section class="si-panel si-multi-results" aria-label="多路瞬态结果">' +
    '<div class="si-panel-head"><h3>各受扰端结果</h3></div><div data-summary></div>' +
    '<div data-wave-tools class="si-control-group" hidden></div>' +
    '<div class="si-wave-stage"><canvas aria-label="当前受扰端的完整波形"></canvas>' +
    '<div class="si-overlay" data-empty>完成计算后，可从总览选择受扰端查看波形。</div></div>' +
    '<div class="si-series" data-legend></div><div class="si-wave-cursor" data-cursor></div><div data-detail></div></section>';

  const query = selector => pane.querySelector(selector);
  const form = query('form');
  const sources = [makeSource(1)];
  const receivers = [makeReceiver(1, [makePair(true)])];
  const settings = { frequency_kHz: 20 };
  const conditions = check('已核对频率、各源电压与电流波形、接收负载和阈值，确认按当前工况试算。', 'conditions');
  const partial = check('仅计算已知项。未取得的耦合项本次按 0 忽略，不能据此判定达标。', 'partial');
  query('[data-confirmations]').append(conditions, partial);
  let board = null, original = null, mapping = null, revision = 0;
  const current = () => ({ board, sources, receivers });
  const confirmInput = label => label.querySelector('input');
  const canvas = query('canvas');
  const tools = query('[data-wave-tools]');
  const legend = query('[data-legend]');
  let nextSource = 1;
  let nextReceiver = 1;
  let result = null;
  let cfg = null;
  let selected = 0;
  let mode = 'cycle';
  let cursor = null;
  let range = null;
  const active = new Set(CHART_SERIES.map(([key]) => key));
  const expanded = new WeakMap([[sources[0], true], [receivers[0], true]]);

  const clockMode = element('span', '', 'si-help');
  clockMode.style.alignSelf = 'end';
  query('[data-settings]').append(field('frequency_kHz', settings, false, '默认 PWM 频率'), clockMode);

  function accordion(object, fallback, remove, children) {
    const details = element('details', '', 'si-multi-item');
    details.open = expanded.get(object) ?? false;
    details.addEventListener('toggle', () => expanded.set(object, details.open));
    const heading = element('summary');
    const title = element('span', object.name.trim() || fallback);
    heading.append(title);
    details.append(heading);
    const removeControl = button('移除' + fallback, remove);
    removeControl.classList.add('si-multi-remove');
    details.append(...children(() => { title.textContent = object.name.trim() || fallback; }), removeControl);
    return details;
  }

  function clear() {
    revision++;
    result = null;
    cfg = null;
    selected = 0;
    cursor = null;
    range = null;
    query('[data-summary]').replaceChildren();
    query('[data-detail]').replaceChildren();
    query('[data-cursor]').replaceChildren();
    legend.replaceChildren();
    tools.hidden = true;
    query('[data-empty]').hidden = false;
    paint();
  }

  function edit(event) {
    if (event?.target?.dataset?.field === 'frequency_kHz') updatePairLabels();
    clear();
    onEdit();
    if (board && !event?.target?.dataset?.confirm) {
      confirmInput(conditions).checked = false;
      confirmInput(partial).checked = false;
      refreshMissing();
    }
  }

  function initialLabel(row) {
    return element('p', row.preset ? '工况采用试算预设，请核对实际值。' : '沿用同名通道的工况，请重新确认。', 'si-help');
  }

  function refreshMissing() {
    if (!board) return;
    const missing = missingTerms(sources, receivers);
    partial.hidden = !missing.length;
    const counts = PAIR_KEYS.map((key, index) => ['互容', '互感', '共地'][index] + ' ' +
      missing.filter(item => item.term === key).length + ' 项');
    query('[data-missing]').textContent = missing.length
      ? '未取得 ' + counts.join('、') + '。可展开受扰端补填，留空须确认仅计算已知项。' : '';
  }

  function drawBoardInfo() {
    const info = query('[data-board-info]');
    info.replaceChildren();
    if (!board) return;
    info.append(element('h4', 'PCB 选网 · 参考网 ' + board.reference),
      element('p', '各通道的试算预设、边沿与端口方向均须核对。场解仅用于风险筛查，未解析量留空。', 'si-help'),
      button('撤回板图参数，恢复原手动配置', invalidateBoard));
    warnings(info, board.warnings);
  }

  function message(error) {
    const status = query('#si-multi-status');
    status.textContent = error.message;
    status.dataset.tone = 'error';
  }

  function drawMapping() {
    const panel = query('[data-return-map]');
    panel.replaceChildren();
    if (!mapping || !board) return;
    const { data, drives, probes } = mapping;
    const fields = element('div', '', 'si-fields');
    const driveOptions = data.drives.map(p => [p.id, p.id + ' · ' + p.source.id + ' → ' + p.sink.id]);
    const probeOptions = data.probes.map(p => [p.id, p.id + ' · +' + p.positive.id + ' −' + p.negative.id]);
    sources.forEach((source, index) => fields.append(choice(source.name + ' · 回流',
      'drive', driveOptions, drives[index], value => { drives[index] = value; }, '不替换')));
    receivers.forEach((receiver, index) => fields.append(choice(receiver.name + ' · 探针',
      'probe', probeOptions, probes[index], value => { probes[index] = value; }, '不替换')));
    const consent = check('确认方向、驱动各自对应 PWM 回流电流，未重复计入公共阻抗。', 'mapping');
    fields.oninput = () => { confirmInput(consent).checked = false; };
    panel.append(element('h4', '共地矩阵 · 请映射驱动和探针'),
      element('p', '用单位电流转移电阻替换选中项，使用各施扰源电流波形。未选择的项保留。', 'si-help'),
      fields, consent, button('确认替换映射项', () => {
        try {
          assignReturns(current(), data, drives, probes, confirmInput(consent).checked);
          mapping = null;
          edit();
          drawEditors();
        } catch (error) { message(error); }
      }), button('取消映射', () => { mapping = null; edit(); drawMapping(); }));
  }

  function bindingEditor(receiver) {
    const info = componentChoices(board, receiver);
    const inputs = element('div', '', 'si-fields');
    const select = (key, value) => {
      if (key === 'resistor') bindResistor(board, receiver, value);
      else {
        receiver[key] = value;
        if (key === 'capacitor') {
          receiver.filter_pF = '';
          receiver.extra_capacitor = '';
        }
        if (key === 'capacitor' || key === 'extra_capacitor') receiver.filter_extra_pF = '';
      }
      edit();
      drawEditors();
    };
    const partName = edge => edge.ref + ' · ' + edge.from_pin + ' → ' + edge.to_pin + ' (' + edge.to_net + ')';
    if (receiver.filter_enabled) {
      inputs.append(choice('实际串阻', 'resistor', info.resistors.map(r => [r.ref, partName(r)]),
        receiver.resistor, value => select('resistor', value)));
    }
    const pins = info.pins.filter(p => receiver.filter_enabled || p.net === receiver.name);
    inputs.append(choice('接收脚' + (receiver.filter_enabled ? ' · B 侧' : '（可选）'), 'receiver_pin',
      pins.map(p => [p.id, p.id + ' · ' + p.net]), receiver.receiver_pin, value => select('receiver_pin', value)));
    if (!receiver.filter_enabled) return [inputs];
    const capName = c => c.ref + ' · ' + c.net + ' → ' + c.to_net;
    inputs.append(choice('对参考网的电容 Cf', 'capacitor', info.capacitors.map(c => [c.ref, capName(c)]),
      receiver.capacitor, value => select('capacitor', value)),
      field('filter_ohm', receiver), field('filter_pF', receiver));
    if (info.opposite.length) {
      inputs.append(choice('另一侧对地电容 · π 型', 'extra_capacitor', info.opposite.map(c => [c.ref, capName(c)]),
        receiver.extra_capacitor, value => select('extra_capacitor', value), '不加，保留 RC'));
      if (info.extra) inputs.append(field('filter_extra_pF', receiver));
    }
    const path = info.a && info.b ? 'A · ' + info.a + ' → ' + info.r.ref + ' → B · ' + info.b +
      [info.c, info.extra].filter(Boolean).map(c => '，' + c.ref + ' 接 ' + (c.net === info.b ? 'B' : 'A') + ' 侧').join('')
      : '选择真实串阻、接收脚及回地电容。';
    const notes = [inputs, element('p', path + ' 请核对串阻用途并填写实际阻容值，勿把上拉当串阻。', 'si-help')];
    if (info.truncated) notes.push(element('p', '候选焊盘过多，列表已截断。', 'si-notice'));
    return notes;
  }

  function pairEditor(receiver, pair, group) {
    const labels = { pcb_estimate: '板图估值', directed_loop: '有向回路', dc_shared_return: '共地矩阵',
      missing: '未取得', manual: '手填' };
    const origins = element('p', '', 'si-help');
    const refresh = () => {
      const traces = Object.values(pair.origins).map(o => labels[o] || o);
      if (receiver.filter_enabled && pair.other) traces.push(labels[pair.other.origin]);
      origins.textContent = traces.join(' / ');
      if (pair.loop) {
        const path = row => row.start + '→' + row.end + '，回程 ' + row.return_start + '→' + row.return_end;
        origins.textContent += '。互感方向 ' + path(pair.loop.source) + ' 与 ' + path(pair.loop.victim);
        const study = pair.loop.closure_sensitivity;
        if (study) {
          origins.textContent += '。按 ' + pair.loop.closure_height_mm + ' mm 闭合';
          if (finite(study.max_shift_nH)) origins.textContent += '，高度试算最大偏差 ' + fmt(study.max_shift_nH, 'nH', 6);
          if (study.sign_change) origins.textContent += '，其他闭合高度下互感可变号';
          if (study.resolved_count < study.cases.length) origins.textContent += '，部分高度待复核';
        }
      }
      if (pair.returns) origins.textContent += '。回流 ' + pair.returns.drive.id + '，探针 ' + pair.returns.probe.id;
      if (receiver.filter_enabled && pair.other) {
        const { a } = componentChoices(board, receiver);
        const [A, B] = a === receiver.name ? [pair.cm_pF, pair.other.cm_pF] : [pair.other.cm_pF, pair.cm_pF];
        if (a && [A,B].every(v => v == null || (Number.isFinite(+v) && +v >= 0))) {
          const split = capacitanceSplit(A, B);
          origins.textContent += split ? '。串阻前互容占比 ' + fmt(split.coupling_before_pct, '%') : '。两侧互容未齐。';
        }
      }
    };
    function editable(key, object, net) {
      const control = field(key, object, true);
      if (net) control.querySelector('span').append(document.createTextNode(' · ' + net));
      const input = control.querySelector('input');
      input.placeholder = '未取得';
      input.addEventListener('input', () => {
        const origin = input.value === '' ? 'missing' : 'manual';
        if (object === pair) {
          pair.origins[key] = origin;
          if (key === 'mutual_nH') delete pair.loop;
          if (key === 'transfer_mOhm') delete pair.returns;
        } else object.origin = origin;
        refresh();
      });
      group.append(control);
    }
    for (const key of PAIR_KEYS) editable(key, pair, key === 'cm_pF' ? receiver.name : '');
    if (receiver.filter_enabled && pair.other) editable('cm_pF', pair.other, pair.other.net);
    refresh();
    origins.style.gridColumn = '1 / -1';
    group.append(origins);
  }

  function drawEditors() {
    query('[data-manual]').hidden = !!board;
    query('[data-confirmations]').hidden = !board;
    drawBoardInfo();
    drawMapping();
    const sourceList = query('[data-sources]');
    sourceList.replaceChildren();
    for (let index = 0; index < sources.length; index++) {
      const source = sources[index];
      const section = accordion(source, '施扰源', () => {
        if (sources.length <= 1) return;
        sources.splice(index, 1);
        for (const receiver of receivers) receiver.couplings.splice(index, 1);
        edit();
        drawEditors();
      }, update => {
        const fields = element('div', '', 'si-fields');
        fields.append(nameField(source, '施扰网名／标签', () => { update(); updatePairLabels(); }, !!board),
          field('frequency_kHz', source, true, '单独频率'),
          ...SOURCE_KEYS.map(key => field(key, source)));
        return board ? [initialLabel(source), fields] : [fields];
      });
      section.querySelector('.si-multi-remove').disabled = !!board || sources.length <= 1;
      sourceList.append(section);
    }
    const receiverList = query('[data-receivers]');
    receiverList.replaceChildren();
    for (let index = 0; index < receivers.length; index++) {
      const receiver = receivers[index];
      const section = accordion(receiver, '受扰端', () => {
        if (receivers.length <= 1) return;
        receivers.splice(index, 1);
        edit();
        drawEditors();
      }, update => receiverEditor(receiver, update));
      section.querySelector('.si-multi-remove').disabled = !!board || receivers.length <= 1;
      receiverList.append(section);
    }
    query('[data-add-source]').disabled = !!board || sources.length >= MAX_COUNT;
    query('[data-add-receiver]').disabled = !!board || receivers.length >= MAX_COUNT;
    updatePairLabels();
    refreshMissing();
  }

  function updatePairLabels() {
    const frequencies = sources.map(source => sourceFrequency(source) ?? Number(settings.frequency_kHz));
    const mixed = new Set(frequencies).size > 1;
    clockMode.textContent = frequencies.some(v => !finite(v) || v <= 0) ? '请检查频率'
      : mixed ? '异频 · 联合周期稳态'
      : (sources.length === 1 ? '单路 · ' : '同频 · ') + fmt(frequencies[0], 'kHz', 8);
    query('[data-sources]').querySelectorAll('details').forEach((section, index) => {
      section.querySelector('[data-field="frequency_kHz"]').placeholder = '默认 ' + settings.frequency_kHz;
      section.querySelector('summary span').textContent = (sources[index].name.trim() || '施扰源') +
        ' · ' + fmt(frequencies[index], 'kHz', 8);
    });
    for (const heading of pane.querySelectorAll('[data-source-index]')) {
      const index = Number(heading.dataset.sourceIndex);
      heading.textContent = (sources[index].name.trim() || '施扰源') +
        (mixed ? ' · ' + fmt(frequencies[index], 'kHz', 8) : '') + ' → 该接收端';
    }
  }

  function receiverEditor(receiver, update) {
    const fields = element('div', '', 'si-fields');
    fields.append(nameField(receiver, '受扰网名／标签', update, !!board), ...RECEIVER_KEYS.map(key => field(key, receiver)));

    const filter = document.createElement('input');
    filter.type = 'checkbox';
    filter.checked = receiver.filter_enabled;
    filter.oninput = () => { receiver.filter_enabled = filter.checked; };
    filter.onchange = () => {
      if (board && !receiver.filter_enabled) {
        bindResistor(board, receiver, '');
      }
      edit();
      drawEditors();
    };
    const switchLabel = element('label', '', 'si-check');
    switchLabel.append(filter, document.createTextNode('接收端 RC / π 型滤波对比'));
    const layout = [fields, switchLabel];
    if (board) {
      layout.unshift(initialLabel(receiver));
      layout.push(...bindingEditor(receiver));
    } else if (receiver.filter_enabled) {
      const circuit = element('div', '', 'si-fields');
      const position = element('label', '', 'si-field');
      const select = document.createElement('select');
      select.append(new Option('B · 接收侧', 'input'), new Option('A · 源侧', 'source'));
      select.value = receiver.filter_cap_side;
      select.oninput = () => { receiver.filter_cap_side = select.value; };
      position.append(element('span', 'Cf 位置'), select);
      circuit.append(field('filter_ohm', receiver), position, field('filter_pF', receiver), field('filter_extra_pF', receiver));
      layout.push(circuit, element('p', '信号源 → 源内阻 → A → Rf → B（接收端）。Cin 固定在 B。另一侧电容填 0 可试算单侧 RC，两侧都接电容可试算 C-R-C π 型。互容占比 100% 表示全部在 A，0% 表示全部在 B。', 'si-help'));
    }
    const pairs = element('div', '', 'si-multi-pairs');
    for (let index = 0; index < sources.length; index++) {
      const pair = receiver.couplings[index];
      const fieldset = document.createElement('fieldset');
      const heading = document.createElement('legend');
      heading.dataset.sourceIndex = String(index);
      const keys = receiver.filter_enabled ? [...PAIR_KEYS, 'coupling_before_pct'] : PAIR_KEYS;
      const group = element('div', '', 'si-fields');
      if (board) pairEditor(receiver, pair, group);
      else group.append(...keys.map(key => field(key, pair)));
      fieldset.append(heading, group);
      pairs.append(fieldset);
    }
    layout.push(pairs);
    return layout;
  }

  const sourceColors = ['#64b3ff', '#f6c976', '#c99fff', '#84d887', '#ff979a', '#9db6c7'];

  function graphData() {
    const row = result?.receivers[selected];
    if (!row) return { row: null, extra: [] };
    const chart = { ...row };
    const extra = (row.contributions ?? []).map((entry, index) => {
      const key = 'source_' + index;
      chart[key] = entry.signal_mV;
      const label = result.mixed_frequency ? entry.name + ' · ' + fmt(entry.frequency_kHz, 'kHz', 8) : entry.name;
      return [key, label, sourceColors[index]];
    });
    return { row: chart, extra };
  }

  function paint() {
    if (pane.hidden) return;
    const { row, extra } = graphData();
    const receiver = cfg?.receivers[selected];
    paintWave(canvas, row, range, active, { limit: receiver?.limit_mV, sample: row?.sample_ns }, cursor, extra);
    const values = query('[data-cursor]');
    if (row && finite(cursor)) {
      const index = nearestSample(row.time_ns, cursor);
      values.textContent = [fmt(row.time_ns[index], 'ns'), '合计 ' + fmt(row.total_mV[index], 'mV'),
        ...extra.filter(([key]) => active.has(key)).map(([key, label]) => label + ' ' + fmt(row[key][index], 'mV')),
      ].join(' · ');
    } else {
      values.textContent = row ? '滚轮缩放，移入图中可读取合计及勾选的各路贡献。' : '';
    }
  }

  function buildLegend() {
    const { row, extra } = graphData();
    if (!row) return;
    const rows = [...CHART_SERIES, ...extra].filter(([key]) => row[key]?.length);
    legend.replaceChildren();
    for (const [key, name, color] of rows) {
      const control = document.createElement('input');
      control.type = 'checkbox';
      control.checked = active.has(key);
      control.onchange = () => {
        if (control.checked) active.add(key);
        else active.delete(key);
        paint();
      };
      const label = element('label');
      const dot = element('i', '', 'si-dot');
      dot.style.setProperty('--dot', color);
      label.append(control, dot, document.createTextNode(name));
      legend.append(label);
    }
  }

  function showReceiver(index) {
    selected = index;
    const row = result.receivers[index];
    const output = query('[data-detail]');
    output.replaceChildren(element('h4', row.name));
    for (const [rowIndex, control] of [...query('[data-summary]').querySelectorAll('table button')].entries()) {
      control.setAttribute('aria-pressed', String(rowIndex === index));
    }
    table(output, ['主时间常数', '绝对峰值时刻', '首次超过阈值', '采样点'], [[
      fmt(row.tau_ns, 'ns'), fmt(row.peak_ns, 'ns'), fmt(row.first_exceeded_ns, 'ns'), fmt(row.sample_ns, 'ns'),
    ]]);
    if (row.contributions?.length) {
      table(output, ['施扰源', '频率', '周期数', '贡献绝对峰值', '峰值时刻', '采样贡献'], row.contributions.map((source, i) => [
        (i + 1) + ' · ' + source.name, fmt(source.frequency_kHz, 'kHz', 8), String(source.cycles),
        fmt(source.peak_abs_mV, 'mV'), fmt(source.peak_ns, 'ns'), fmt(source.sample_mV, 'mV'),
      ]));
      output.append(element('p', 'CSV 中各源编号与表格一致。合计波形按同一时刻的带符号贡献求和。', 'si-help'));
    }
    if (row.baseline_mV?.length) {
      table(output, ['滤波对照', '未滤波', '已滤波'], [
        ['绝对峰值', fmt(row.baseline_peak_abs_mV, 'mV'), fmt(row.peak_abs_mV, 'mV')],
        ['采样电压', fmt(row.baseline_sample_mV, 'mV'), fmt(row.sample_mV, 'mV')],
        ['超阈值累计', fmt(row.baseline_over_limit_ns, 'ns'), fmt(row.over_limit_ns, 'ns')],
        ['首次越限', fmt(row.baseline_first_exceeded_ns, 'ns'), fmt(row.first_exceeded_ns, 'ns')],
        ['理想阶跃稳定到 1%', fmt(row.baseline_settling_1pct_ns, 'ns'), fmt(row.settling_1pct_ns, 'ns')],
      ]);
      output.append(element('p', '绝对峰值降幅 ' + fmt(row.peak_reduction_pct, '%'), 'si-help'));
    }
    warnings(output, row.warnings);
    output.append(createSignalDownloads(cfg, { action: 'waveform', mixed_frequency: result.mixed_frequency, ...row }));
    buildLegend();
    setWindow(mode);
  }

  function show(data, config) {
    if (!data.multi || !Array.isArray(data.receivers) || !data.receivers.length) {
      throw new Error('求解器未返回多受扰端结果。');
    }
    result = data;
    cfg = config;
    const summary = query('[data-summary]');
    const interval = data.mixed_frequency ? '联合周期' : 'PWM 周期';
    summary.replaceChildren(element('p', interval + ' ' + fmt(data.period_ns, 'ns') +
      ' · 峰值、越限累计取完整周期，采样时刻从 t = 0 起算。', 'si-help'));
    tools.querySelector('[data-interval="cycle"]').textContent = data.mixed_frequency ? '完整联合周期' : '全周期';
    table(summary, ['受扰端', '绝对峰值', '采样电压', '越限累计'], data.receivers.map((row, index) => [
      button(row.name, () => showReceiver(index)), fmt(row.peak_abs_mV, 'mV'),
      fmt(row.sample_mV, 'mV'), fmt(row.over_limit_ns, 'ns'),
    ]));
    if (config.board_evidence?.known_terms_only) warnings(summary, ['仅计算已知项。忽略的耦合分量未计入峰值，不能据此判定达标。']);
    warnings(summary, data.warnings);
    summary.append(createSignalDownloads(config, data));
    tools.hidden = false;
    query('[data-empty]').hidden = true;
    showReceiver(0);
  }

  function setWindow(value) {
    mode = value;
    range = multiWindow(cfg.sources, result.receivers[selected], mode);
    cursor = null;
    for (const control of tools.querySelectorAll('[data-interval]')) {
      control.setAttribute('aria-pressed', String(control.dataset.interval === mode));
    }
    paint();
  }

  for (const [value, text] of [['cycle', '全周期'], ['peak', '峰值局部'], ['sample', '采样局部']]) {
    const control = button(text, () => setWindow(value));
    control.dataset.interval = value;
    tools.append(control);
  }
  canvas.addEventListener('wheel', event => {
    if (!range) return;
    event.preventDefault();
    const anchor = range[0] + graphFraction(canvas, event.clientX) * (range[1] - range[0]);
    range = zoomRange(range, event.deltaY < 0 ? 1.4 : 1 / 1.4, anchor, result.period_ns);
    for (const control of tools.querySelectorAll('[data-interval]')) control.setAttribute('aria-pressed', 'false');
    paint();
  }, { passive: false });
  query('[data-add-source]').onclick = () => {
    if (sources.length >= MAX_COUNT) return;
    const source = makeSource(++nextSource);
    sources.push(source);
    expanded.set(source, true);
    for (const receiver of receivers) receiver.couplings.push(makePair(false));
    edit();
    drawEditors();
    query('[data-sources]').lastElementChild.querySelector('input').focus();
  };
  query('[data-add-receiver]').onclick = () => {
    if (receivers.length >= MAX_COUNT) return;
    const receiver = makeReceiver(++nextReceiver, sources.map(() => makePair(false)));
    receivers.push(receiver);
    expanded.set(receiver, true);
    edit();
    drawEditors();
    query('[data-receivers]').lastElementChild.querySelector('input').focus();
  };

  form.oninput = edit;
  form.onsubmit = event => {
    event.preventDefault();
    const invalid = form.querySelector('input:invalid, select:invalid');
    if (invalid && typeof invalid.reportValidity === 'function') {
      const accordion = invalid.closest('details');
      if (accordion) accordion.open = true;
      invalid.reportValidity();
      return;
    }
    let evidence, config;
    try {
      if (mapping) throw Error('请先确认或取消共地映射。');
      const checked = board ? boardRun(current(), confirmInput(conditions).checked, confirmInput(partial).checked) : null;
      evidence = checked?.provenance;
      config = multiConfig(settings.frequency_kHz, sources, checked?.receivers ?? receivers);
    } catch (error) { message(error); return; }
    const status = query('#si-multi-status');
    for (const rows of [config.sources, config.receivers]) {
      const names = new Set(rows.map(item => item.name));
      if (names.has('') || names.size !== rows.length) {
        status.textContent = '每组施扰源和受扰端都需要互不重复的非空名称。';
        status.dataset.tone = 'error';
        return;
      }
    }
    const token = ++revision;
    run(config, data => {
      if (token === revision) show(data, evidence ? { ...config, board_evidence: evidence } : config);
    });
  };
  canvas.onpointermove = event => {
    if (!range) return;
    cursor = range[0] + (range[1] - range[0]) * graphFraction(canvas, event.clientX);
    paint();
  };
  canvas.onpointerleave = () => { cursor = null; paint(); };
  function load(snapshot) {
    sources.splice(0, sources.length, ...snapshot.sources);
    receivers.splice(0, receivers.length, ...snapshot.receivers);
    expanded.set(sources[0], true);
    expanded.set(receivers[0], true);
    board = snapshot.board;
    mapping = null;
    edit();
    drawEditors();
  }

  function invalidateBoard() {
    if (!original) return;
    settings.frequency_kHz = original.frequency;
    query('[data-settings] input').value = original.frequency;
    const manual = original;
    original = null;
    load(manual);
  }

  async function applyBoard(data) {
    const next = boardScenario(data, current(), makeSource(1), makeReceiver(1, []),
      [...SOURCE_KEYS, 'frequency_kHz'], RECEIVER_KEYS);
    if (board && !(await confirmAction('更新板图参数', '将替换现有支路、回路、共地及 RC 选择。', '更新参数', false))) return false;
    if (!original) original = structuredClone({ ...current(), frequency: settings.frequency_kHz });
    load(next);
    return true;
  }

  async function applyLoop(data) {
    const pair = loopTarget(current(), data);
    if (pair.mutual_nH != null && pair.mutual_nH !== '' &&
        !(await confirmAction('更新回路', '替换该网对的互感与回路方向吗？', '替换参数', false))) return false;
    assignLoop(current(), data);
    edit();
    drawEditors();
    return true;
  }

  function applyReturns(data) {
    checkReturns(current(), data);
    mapping = { data: structuredClone(data), drives: sources.map(() => ''), probes: receivers.map(() => '') };
    edit();
    drawMapping();
    return true;
  }

  function restoreDraft(saved) {
    const next = saved ? multiDraft(saved) : {
      sources: [makeSource(1)], receivers: [makeReceiver(1, [makePair(true)])], frequency: 20, board: null,
    };
    settings.frequency_kHz = next.frequency;
    query('[data-settings] input').value = next.frequency;
    original = next.original ?? null;
    nextSource = next.sources.length;
    nextReceiver = next.receivers.length;
    mode = 'cycle';
    confirmInput(conditions).checked = confirmInput(partial).checked = false;
    load(next);
    if (next.mapping) {
      mapping = next.mapping;
      drawMapping();
    }
  }

  new ResizeObserver(paint).observe(canvas);
  drawEditors();
  return {
    paint,
    clear,
    getDraft: () => multiDraft({ ...current(), frequency: settings.frequency_kHz, original, mapping }),
    restoreDraft,
    applyBoard, applyLoop, applyReturns, invalidateBoard,
    refreshNets(nets) {
      if (!nets.length) invalidateBoard();
      query('datalist').replaceChildren(...nets.map(net => new Option(net.name, net.name)));
    },
  };
}
