// One board, one set of directed ports, one solve for both 1×1 and multi-source transients.
import { node, button } from './signal-integrity-screen.js';
import { stimulusEditor } from './si-board-stimulus.js';
import { ladderEditor } from './si-ladder.js';
import { needsSpice, newSetup, newPath, bindSetup, missingNetMessage, reversePath, blankPort, receiverShunts, resistors, terminalNet,
  transientConfig, legacyClosurePaths, usesLegacyClosure, PCBA_CLOSURE_MM, SOURCE, RECEIVER, CAPACITORS, SETTINGS, FIELDS } from './si-board-setup.js';
import { references, referenceOptions, referenceHint, readReferenceLink } from './si-board-routing.js';
import { routePanel, linkPanel } from './si-board-routing-editor.js';
import { createBoardResults } from './si-board-results.js';
import { dielectricAdvice, dielectricLabel } from './si-board-advice.js';
import { shortlist, candidateList, portAdvice } from './si-board-candidates.js';
import { peecEditor, readPeec } from './si-peec-settings.js';
import { createGridCheck } from './si-grid-check.js';
import { createPeecResults } from './si-peec-results.js';

const roles = ['sources', 'receivers'];
const label = { sources: '施扰', receivers: '受扰' };
const pins = { start: '入口', end: '出口', ref_start: '入口参考脚', ref_end: '出口参考脚' };
function clearCapacitors(row) {
  for (const key of CAPACITORS) delete row[key];
}
const block = (cls, ...items) => {
  const box = node('div', null, cls);
  box.append(...items);
  return box;
};
const page = (tab, el) => {
  el.dataset.trPage = tab;
  return el;
};
const field = (title, input) => {
  const item = node('label', null, 'si-field');
  item.append(node('span', title), input);
  return item;
};
function select(items, current, change) {
  const el = node('select');
  el.replaceChildren(...items.map(([value, text]) => new Option(text, value)));
  el.value = current;
  el.onchange = () => change(el.value);
  return el;
}
function check(text) {
  const el = node('input');
  el.type = 'checkbox';
  const item = node('label', null, 'si-check');
  item.append(el, document.createTextNode(text));
  return { el, item };
}

export function createBoardTransient({ fitRequest, pane, map, getProject, run, edit, redraw, locate, navigate, switchLayer, getLayer }) {
  const form = node('form', null, 'si-board-options si-tr-setup');
  form.noValidate = true;
  const fields = node('fieldset', null, 'si-tr-fields');
  const status = node('div', '', 'si-notice');
  status.id = 'si-transient-status';
  status.setAttribute('role', 'status');
  const pcbaConfirmation = '已核实叠层、工况、回流方向及端部等效闭合假设';
  const confirm = check(pcbaConfirmation);
  const partial = check('仅计算已知项，保留缺项提示');
  const start = node('button', '运行分析', 'si-button si-primary');
  start.type = 'submit';
  start.id = 'si-transient-run';
  const next = button('继续到工况与滤波 →', () => navigate('conditions'), 'si-button si-primary');
  next.id = 'si-transient-next';
  const show = button('查看结果', () => navigate('results'));
  const missing = node('details', null, 'si-tr-missing');
  const actions = block('si-panel si-tr-submit', missing,
    page('conditions', block('si-tr-consent', partial.item, confirm.item)), status,
    page('board', block('si-action', next)),
    page('conditions', block('si-action', button('← 选网与回流', () => navigate('board')), start, show)));
  const editor = block('si-tr-scroll', fields);
  form.append(editor, actions);

  const grid = createGridCheck(run, prepare);
  const output = block('si-tr-output');
  const peecPanel = node('section', null, 'si-panel si-peec-results');
  const peecResults = createPeecResults({ host: peecPanel, redraw, switchLayer, getLayer });
  const back = button('← 返回工况与滤波', () => navigate('conditions'));
  const toBoard = button('选网与回流', () => navigate('board'));
  const resNav = block('si-tr-results-nav', back, toBoard);
  const emptyCta = block('si-panel si-tr-empty',
    node('h4', '尚无瞬态耦合结果'),
    node('p', '完成选网与激励配置后，点击「运行分析」查看耦合矩阵与受扰端波形。', 'si-help'),
    button('前往「工况与滤波」运行分析 →', () => navigate('conditions'), 'si-button si-primary'));
  const stamp = node('p', null, 'si-notice');
  stamp.id = 'si-tr-snapshot';
  stamp.hidden = true;
  let snapshot = null;
  function describeSnapshot(error = '') {
    if (!snapshot) return;
    stamp.hidden = false;
    stamp.dataset.tone = snapshot.stale || error ? 'warn' : '';
    stamp.textContent = (snapshot.stale ? '已过期 · 仅供回看，不能判断当前设计。' : '') +
      snapshot.label + (error ? ' · 最近请求 ' + error : '');
    show.textContent = snapshot.stale ? '查看上次结果（已过期）' : '查看结果';
  }
  const resultsView = block('si-tr-view', resNav, stamp, emptyCta, peecPanel, output);
  resultsView.hidden = true;
  function setResultAvailable(available) {
    show.hidden = resNav.hidden = output.hidden = !available;
    emptyCta.hidden = available;
  }
  setResultAvailable(false);
  pane.append(form, resultsView);
  const hint = node('span', '', 'si-tr-target');
  const candidates = block('si-control-group si-tr-hits');
  map.querySelector('.si-map-tools').append(hint);
  map.querySelector('.si-map-foot').after(candidates);
  hint.hidden = candidates.hidden = true;
  const resultHandlers = {
    onSelect: selectResult,
    onLocate(i, j) {
      if (snapshot?.stale) return;
      selectResult(i, j);
      focusPair();
    },
  };
  let results = createBoardResults(output, resultHandlers);
  let setup = newSetup(), board = null, active = null, busy = false;
  const scroll = { board: 0, conditions: 0 };
  let revision = 0, visit = 0;
  let target = 'sources.name', selected = { sources: 0, receivers: 0 };
  let filterTarget = '';
  let advanced = false;
  const current = role => setup[role][selected[role]];
  const net = name => board?.nets.find(n => n.name === name);
  const pin = (name, id) => net(name)?.pins.find(p => p.id === id);
  // Keep unfinished searches in the editor, separate from verified net IDs in
  // the project and in solver requests.
  const searches = new WeakMap();
  let preview = null;
  const visibility = new Map();
  const visibleReference = () => preview?.role === 'reference' ? preview.name : setup.reference;
  const visibleRow = role => preview?.role === role ? { name: preview.name, port: blankPort() } : current(role);
  const getSelection = () => ({ aggressor: visibleRow('sources').name,
    victim: visibleRow('receivers').name, ground: visibleReference() });
  const selectedNets = () => ({ ...getSelection(), after: visibleRow('receivers').series?.other_net,
    ground_link: setup.reference_link?.net, ground_link_other: setup.reference_link?.other_net,
    ...Object.fromEntries(roles.flatMap(role => Object.entries(references(visibleRow(role), visibleReference()))
      .map(([side, name]) => ['ground_' + role + '_' + side, name]))) });

  function selectResult(i, j = selected.sources) {
    if (snapshot?.stale) return;
    if (selected.receivers === i && selected.sources === j) return;
    selected.receivers = i;
    selected.sources = j;
    peecResults.selectSource(j);
    target = 'sources.name';
    render();
  }
  function display() {
    resultsView.hidden = active !== 'results';
    form.hidden = active !== 'board' && active !== 'conditions';
    if (!form.hidden) {
      form.dataset.tab = active;
      for (const el of form.querySelectorAll('[data-tr-page]')) el.hidden = el.dataset.trPage !== active;
    }
    updateTarget();
  }
  function activate(tab) {
    if (active === tab) return;
    if (!form.hidden && form.clientHeight) scroll[active] = editor.scrollTop;
    active = tab;
    visit++;
    filterTarget = '';
    candidates.replaceChildren();
    display();
    if (!form.hidden) editor.scrollTop = scroll[active];
    if (!resultsView.hidden) results.paint();
  }
  function message(text, tone = '') {
    status.textContent = text;
    status.dataset.tone = tone;
  }
  function invalidate() {
    grid.expire();
    revision++;
    if (snapshot && !snapshot.stale) {
      snapshot.stale = true;
      results.expire();
      peecResults.expire();
      describeSnapshot();
    }
    confirm.el.checked = false;
    filterTarget = '';
    candidates.replaceChildren();
    updateTarget();
    updateMissing();
    message('');
    edit();
  }
  function focusPair() {
    const locs = roles.flatMap(role => {
      const row = current(role);
      const pair = [pin(row.name, row.port.start), pin(terminalNet(row, 'end', setup.reference), row.port.end)].filter(Boolean);
      return pair.length ? pair : net(row.name)?.pins || [];
    });
    if (locs.length) locate(locs);
  }
  function change() { invalidate(); render(); }
  function syncRefs(row, before) {
    const after = references(row, setup.reference);
    if (before.start !== after.start) row.port.ref_start = '';
    if (before.end !== after.end) {
      row.port.ref_end = '';
      clearCapacitors(row);
    }
  }
  function setReference(name, pairOnly = false) {
    searches.delete(setup);
    const previous = setup.reference;
    if (name === previous) return;
    visibility.delete(name);
    setup.reference = name;
    for (const role of roles) for (const row of setup[role]) {
      // Importing one screening pair must not rebind another loop's ground pads.
      if (pairOnly && row !== current(role)) {
        if (previous && !row.reference) row.reference = previous;
        continue;
      }
      if (name && row.series?.other_net === name) {
        clearCapacitors(row);
        delete row.series;
        row.port.end = '';
      }
      syncRefs(row, references(row, previous));
    }
  }
  function setSignal(role, name) {
    const row = current(role);
    searches.delete(row);
    if (row.name === name) return;
    delete row.series;
    delete row.harness;
    row.name = name;
    row.port = blankPort();
    clearCapacitors(row);
  }
  function netsChanged() {
    invalidate();
    target = !current('sources').name ? 'sources.name' : !current('receivers').name ?
      'receivers.name' : !setup.reference ? 'reference' : 'sources.start';
    render();
  }
  function changeNet(role, name) {
    if (name && !net(name)) return message(missingNetMessage(board, name), 'warn');
    if (name === (role === 'reference' ? setup.reference : current(role).name)) {
      if (searches.delete(role === 'reference' ? setup : current(role))) {
        message('');
        render();
      }
      return;
    }
    if (role === 'reference') setReference(name);
    else setSignal(role, name);
    netsChanged();
  }
  function selectPair({ aggressor, victim, ground }) {
    if (!board || busy) return false;
    const unknown = [aggressor, victim, ground].find(name => name && !net(name));
    if (unknown) {
      message(missingNetMessage(board, unknown), 'warn');
      return false;
    }
    if (roles.some(role => {
      const row = current(role), name = role === 'sources' ? aggressor : victim;
      return name && name !== row.name && (row.name || row.ladder?.length || row.series ||
        row.component || row.harness || Object.values(row.port).some(Boolean));
    }) || (ground && setup.reference && ground !== setup.reference)) {
      message('保留已选端口和滤波器。请先选择空白回路并核实公共参考。', 'warn');
      return false;
    }
    if (aggressor) setSignal('sources', aggressor);
    if (victim) setSignal('receivers', victim);
    if (ground) setReference(ground, true);
    netsChanged();
    return true;
  }

  function choosePad(role, key, id) {
    const row = current(role);
    const capKey = key.startsWith('extra_') ? 'extra_component' : 'component';
    const pad = key.replace(/^extra_/, '');
    const isCap = pad === 'pad' || pad === 'ground_pad';
    const isR = key === 'r_pad' || key === 'other_pad';
    const expected = terminalNet(row, key, setup.reference);
    if (id && !pin(expected, id)) return message('请点选 ' + (expected || '已选网络') + ' 上的焊盘。', 'warn');
    if (id && key.startsWith('ref_') && id === row.port[key === 'ref_start' ? 'ref_end' : 'ref_start']) {
      render();
      return message('两端不能共用同一参考脚，请核实另一端的实际回流焊盘。', 'warn');
    }
    if (isR) row.series[key === 'r_pad' ? 'pad' : 'other_pad'] = id;
    else if (isCap) row[capKey][pad] = id;
    else row.port[key] = id;
    invalidate();
    if (id && !isCap) {
      const next = isR ? (!row.series.pad ? 'r_pad' : !row.series.other_net ? 'other_net' :
        !row.series.other_pad ? 'other_pad' : 'end') :
        Object.keys(pins).find(k => !row.port[k]);
      target = next ? role + '.' + next : role === 'sources' ? 'receivers.start' : 'receivers.name';
    }
    render();
  }
  function pickTarget() {
    if (active === 'board') return target;
    if (active === 'conditions') return filterTarget;
    return '';
  }
  function accept(hit) {
    const [role, key] = pickTarget().split('.');
    if (role === 'reference' || key === 'name') return changeNet(role, hit.net);
    if (key === 'series') {
      const row = current('receivers');
      const part = seriesCandidates(row).find(r => [r.pad, r.other_pad].includes(hit.pin));
      if (!part) return message('请选择连接受扰网与另一独立信号网的两端电阻焊盘。', 'warn');
      return setSeries(row, part);
    }
    if (key === 'other_net') return setOtherNet(current('receivers'), hit.net);
    if (CAPACITORS.includes(key)) {
      const row = current('receivers');
      const found = availableCaps(row, key).find(c => [c.pad, c.ground_pad].includes(hit.pin));
      if (!found) return message(key === 'extra_component'
        ? '请选择接在串阻另一侧、连接出口参考网且尚未使用的电容。'
        : '请点选连接受扰网和参考网的两端电容焊盘。也可选择虚拟电容。', 'warn');
      return setCap(row, key, found);
    }
    if (!hit.pin) return message('已命中 ' + hit.net + ' 铜面，请点选该网的焊盘中心。', 'warn');
    choosePad(role, key, hit.pin);
  }
  function pick(layer, x, y, tolerance) {
    const armed = pickTarget();
    if (busy || !board?.nets.length || !armed) return;
    const pageVisit = visit, draftRevision = revision;
    const stillArmed = () => pageVisit === visit && draftRevision === revision && armed === pickTarget();
    candidates.replaceChildren();
    run({ action: 'board_pick', layer, point_mm: [x, y], tolerance_mm: Math.min(0.8, tolerance) }, hit => {
      if (!stillArmed()) return;
      if (hit.net) accept(hit);
      else {
        message(hit.warnings?.join(' ') || '请选择网络或焊盘。', 'warn');
        for (const option of hit.candidates ?? []) {
          candidates.append(button(option.net + (option.pin ? ' · ' + option.pin : ''), () => {
            candidates.replaceChildren();
            if (stillArmed()) accept(option);
          }));
        }
      }
    });
  }

  function arm(key, title) {
    const el = button('点选', () => {
      if (el.closest('[data-tr-page]')?.dataset.trPage !== active) return;
      if (active === 'conditions') filterTarget = filterTarget === key ? '' : key;
      else target = key;
      candidates.replaceChildren();
      updateTarget();
    }, 'si-button si-tr-pick');
    el.dataset.target = key;
    el.setAttribute('aria-label', '在板图点选' + title);
    el.title = '在板图点选' + title;
    return el;
  }
  function updateTarget() {
    const armed = pickTarget();
    hint.hidden = candidates.hidden = !armed || !board?.nets.length;
    hint.textContent = '';
    for (const b of fields.querySelectorAll('[data-target]')) {
      const on = b.dataset.target === armed;
      b.setAttribute('aria-pressed', String(on));
      if (on) hint.textContent = b.title;
    }
  }
  function netField(role) {
    const ref = role === 'reference';
    const title = ref ? '默认参考网' : label[role] + '网 ' + (selected[role] + 1);
    const input = node('input');
    input.type = 'search';
    input.autocomplete = 'off';
    input.setAttribute('list', 'si-tr-nets');
    input.dataset.netRole = role;
    const owner = ref ? setup : current(role);
    const previous = ref ? setup.reference : current(role).name;
    input.value = searches.get(owner) ?? previous;
    if (searches.has(owner)) input.setCustomValidity(missingNetMessage(board, input.value));
    input.placeholder = '输入网名，或点击板图';
    // A complete name may still be a prefix of the intended net. Preview it
    // without rebuilding the editor or discarding the original port bindings.
    const previewNet = event => {
      if (event.isComposing) return;
      input.setCustomValidity('');
      const name = input.value;
      const matched = name !== previous && net(name);
      if (!matched && !preview) return;
      preview = matched ? { role, name } : null;
      redraw();
    };
    input.oninput = previewNet;
    input.oncompositionend = previewNet;
    const commit = () => {
      preview = null;
      if (input.value && !net(input.value)) {
        const warning = missingNetMessage(board, input.value);
        searches.set(owner, input.value);
        input.setCustomValidity(warning);
        message(warning, 'warn');
        updateMissing();
        redraw();
      } else changeNet(role, input.value);
    };
    input.onchange = commit;
    input.onkeydown = event => {
      if (!event.isComposing && event.key === 'Enter') { event.preventDefault(); commit(); }
    };
    const focus = button('定位', () => {
      const n = net(previous);
      if (n?.pins.length) locate(n.pins);
    });
    const selectedNet = net(previous);
    focus.disabled = !selectedNet?.pins.length;
    const box = block('si-tr-net', field(title, input), arm(ref ? role : role + '.name', title), focus);
    if (selectedNet && selectedNet.pins.length < 2)
      box.append(node('p', previous + ' 仅有 ' + selectedNet.pins.length + ' 个已核实焊盘。缺少端点时，请补充 X2 引脚属性或同版飞针资料并重新导入。', 'si-help si-tr-pin-note'));
    return box;
  }
  function number(obj, key) {
    const [, title, unit, , min, max] = FIELDS.get(key);
    const override = key === 'frequency_kHz' && obj !== setup;
    const el = node('input');
    el.type = 'number';
    el.step = 'any';
    el.required = !override;
    if (override) el.placeholder = '留空沿用公共频率';
    if (min != null) el.min = min;
    if (max != null) el.max = max;
    el.value = obj[key] ?? '';
    el.oninput = () => {
      obj[key] = el.value;
      invalidate();
      if (key === 'value_ohm' || key === 'value_pF') redraw();
    };
    const extraCap = key === 'value_pF' && obj === current('receivers').extra_component;
    el.dataset.setting = override ? 'source_frequency_kHz' : extraCap ? 'extra_value_pF' : key;
    const caption = override ? '本路频率' : key === 'frequency_kHz' ? '公共 PWM 频率' :
      key === 'current_A' ? '开关沿电流变化量' : title;
    return field((extraCap ? '第二颗电容' : caption) + (unit ? ' (' + unit + ')' : ''), el);
  }
  function recommend(source) {
    const box = block('si-tr-advice');
    const list = node('div');
    const find = button('按铜距推荐受扰网', () => {
      const names = shortlist(board, setup, source.name);
      if (!names.length) {
        list.textContent = '没有可供筛查的其他双焊盘网络，请核对元数据或手选。';
        return;
      }
      const version = revision, target = current('receivers');
      run({ action: 'board_candidates', aggressor: source.name, victims: names }, report => {
        if (!box.isConnected || revision !== version || report.aggressor !== source.name ||
            report.scope !== 'geometry_only') return false;
        list.replaceChildren(candidateList(report, target, name => {
          if (version !== revision || !box.isConnected || target !== current('receivers') ||
              target.name || !names.includes(name) || searches.has(target)) return;
          changeNet('receivers', name);
          fields.querySelector('.si-tr-receivers')?.scrollIntoView({ block: 'nearest' });
        }));
      });
    });
    find.id = 'si-recommend-victim';
    find.disabled = !source.name || !!searches.get(source);
    box.append(find, list);
    return box;
  }
  function referencePanel() {
    const panel = block('si-panel', netField('reference'));
    const options = referenceOptions(board, setup);
    const assigned = new Set(Object.entries(selectedNets()).filter(([key]) => key.startsWith('ground')).map(([, name]) => name));
    for (const name of visibility.keys()) if (!options.some(n => n.name === name)) visibility.delete(name);
    if (options.length) panel.append(node('p', '参考网候选与已选网 · 点击层号查看该层铜面。同一连通网跨层只选一次。', 'si-help'));
    for (const n of options) {
      const visible = check('高亮');
      visible.el.setAttribute('aria-label', '高亮参考铜 ' + n.name);
      visible.el.checked = visibility.get(n.name) ?? assigned.has(n.name);
      visible.el.onchange = () => { visibility.set(n.name, visible.el.checked); redraw(); };
      const use = button(n.name === setup.reference ? '已默认' : '设为默认', () => changeNet('reference', n.name));
      const conflict = n.name !== setup.reference && roles.some(role => setup[role].some(row =>
        row.series || row.component || row.ladder?.length || row.port.ref_start || row.port.ref_end));
      use.disabled = conflict || (n.name === setup.reference && !searches.has(setup));
      if (conflict) use.title = '保留已绑定的参考脚与滤波器。如需更换，请在参考网输入框手动修改。';
      const name = node('strong', n.name);
      name.title = n.name + ' · ' + n.pins.length + ' 个焊盘 · ' + (n.via_count ?? 0) + ' 个过孔';
      const layers = block('si-control-group');
      for (const k of n.layers) {
        const layer = button('L' + (k + 1), () => {
          visible.el.checked = true;
          visibility.set(n.name, true);
          switchLayer(k);
        });
        layer.title = '查看 ' + n.name + ' · ' + board.layers[k];
        layers.append(layer);
      }
      const planes = n.layers.map(k => [k, n.layer_area_mm2?.[k]]).filter(([, area]) => area > 0)
        .sort((a, b) => b[1]-a[1]);
      const vias = n.vias?.filter(v => v.layers?.length > 1).length;
      const reason = board.suggestions?.reference?.find(r => r.net === n.name)?.reason || '已选参考';
      panel.append(block('si-tr-reference', name, layers, visible.item, use),
        node('p', reason + (planes.length ? ' · 最大铜面 L' + (planes[0][0]+1) + ' ' +
          planes[0][1].toFixed(1) + ' mm²' : ' · 铜面面积未知') + ' · 已核实跨层孔 ' + (vias ?? '未知') +
          (n.pins.length < 2 ? ' · 缺参考脚' : ' · 仍须核对平面连续性'), 'si-help'));
    }
    panel.append(node('p', '各回路可用不同参考网。高亮仅显示铜网，箭头示意端点方向，不代表逐频回流电流分布。', 'si-help'),
      linkPanel(board, setup, change, number));
    return panel;
  }
  function padField(role, key, title, name, value) {
    const choices = (net(name)?.pins ?? []).map(p => [p.id, p.id + ' · L' + (p.layer + 1)]);
    const el = select([['', '选择焊盘'], ...choices], value, v => choosePad(role, key, v));
    el.dataset.pad = role + '.' + key;
    const pickButton = arm(role + '.' + key, label[role] + title);
    el.disabled = pickButton.disabled = !name;
    const box = block('si-tr-pad', field(title, el), pickButton);
    if (!key.startsWith('ref_') || !name) return box;
    const row = current(role);
    const side = key.slice(4);
    const signal = pin(terminalNet(row, side, setup.reference), row.port[side]);
    const hint = referenceHint(signal, net(name));
    const point = pin(name, value) ?? hint?.pin;
    pickButton.title += ' · ' + name;
    if (point) {
      const armPick = pickButton.onclick;
      pickButton.onclick = () => { armPick(); locate(signal ? [point, signal] : [point]); };
    }
    if (!value && hint) {
      const { pin, samePart, distance } = hint;
      if (pin.id === row.port[side === 'start' ? 'ref_end' : 'ref_start']) {
        box.append(node('span', pin.id + ' 已用于另一端，请另选', 'si-tr-pin-note'));
      } else {
        const suggest = button((samePart ? '同器件 ' : '邻近 ') + pin.id + ' · ' + distance.toFixed(2) + ' mm',
          () => choosePad(role, key, pin.id), 'si-button si-tr-pin-hint');
        suggest.title = '确认选用 ' + name + ' · ' + pin.id + ' · L' + (pin.layer + 1) + '。距离为板面投影。';
        box.append(suggest);
      }
    }
    return box;
  }
  function setSeries(row, series) {
    if (series) row.series = series;
    else delete row.series;
    row.port.end = '';
    clearCapacitors(row);
    target = series?.virtual ? 'receivers.r_pad' : 'receivers.end';
    invalidate();
    render();
  }

  function setOtherNet(row, name) {
    if (name && (!net(name) || Object.values(references(row, setup.reference)).includes(name) || name === setup.reference || name === row.name)) {
      message('电阻另一侧须选择独立信号网，连续铜面会短接串阻。', 'warn');
      return;
    }
    row.series.other_net = name;
    row.series.other_pad = '';
    row.port.end = '';
    clearCapacitors(row);
    target = name ? 'receivers.other_pad' : 'receivers.other_net';
    invalidate();
    render();
  }

  function seriesCandidates(row) {
    const refs = new Set([setup.reference, ...Object.values(references(row, setup.reference))]);
    return resistors(board, row.name, references(row, setup.reference).end).filter(r => !refs.has(r.other_net));
  }

  function partLocation(a, b) {
    const pad = point => point ? point.id + ' · L' + (point.layer + 1) : '待指定焊盘';
    return pad(a) + ' ↔ ' + pad(b);
  }

  function locatePart(part, ...points) {
    return button('板上定位 ' + part.ref, () => locate(points.filter(Boolean)));
  }

  function seriesPanel(row) {
    const list = seriesCandidates(row);
    const r = row.series;
    const menu = select([['', '不跨接串阻'], ...list.map(item => [item.ref, item.ref + ' → ' + item.other_net + ' · ' +
      partLocation(pin(row.name, item.pad), pin(item.other_net, item.other_pad))]),
      ['@virtual', '虚拟串阻 · 跨两个独立铜网']], r?.virtual ? '@virtual' : r?.ref ?? '', v => {
      if (v !== '@virtual') return setSeries(row, list.find(item => item.ref === v));
      let i = 1;
      while (setup.receivers.some(rx => rx.series?.ref === 'VR' + i)) i++;
      setSeries(row, { kind: 'R', ref: 'VR' + i, pad: '', other_pad: '', other_net: '', value_ohm: '', virtual: true });
    });
    menu.dataset.component = 'series';
    const group = block('si-tr-component', block('si-tr-pad', field('受扰路径串联电阻', menu),
      arm('receivers.series', '板上串阻')));
    if (!r) return group;
    if (r.virtual) {
      const options = board.nets.filter(n => ![row.name, setup.reference, ...Object.values(references(row, setup.reference))].includes(n.name));
      const other = select([['', '选择独立信号网'], ...options.map(n => [n.name, n.name])],
        r.other_net, name => setOtherNet(row, name));
      other.dataset.otherNet = '';
      group.append(block('si-tr-pad', field('串阻后端网络', other), arm('receivers.other_net', '后端网')),
        block('si-fields', padField('receivers', 'r_pad', r.ref + ' 前端脚', row.name, r.pad),
          padField('receivers', 'other_pad', '后端脚', r.other_net, r.other_pad)));
    } else {
      const a = pin(row.name, r.pad), b = pin(r.other_net, r.other_pad);
      group.append(locatePart(r, a, b));
    }
    group.append(node('p', '入口在 ' + row.name + '，测量点在 ' +
      (r.other_net || '后端网') + '。在「工况与滤波」填写阻值。', 'si-help'));
    return group;
  }

  function availableCaps(row, key) {
    const list = receiverShunts(board, row, references(row, setup.reference).end);
    const used = new Set(setup.receivers.flatMap(rx => CAPACITORS
      .filter(slot => rx !== row || slot !== key)
      .map(slot => rx[slot]?.ref.toLowerCase())));
    return list.filter(c => !used.has(c.ref.toLowerCase()) &&
      (key === 'component' || c.side !== (row.component.side ?? 'input')));
  }
  function setCap(row, key, part) {
    if (part) row[key] = part;
    else delete row[key];
    if (key === 'component' && (!part || row.extra_component?.side === part.side)) delete row.extra_component;
    change();
  }
  function componentPanel(row, key = 'component') {
    const extra = key === 'extra_component';
    const list = availableCaps(row, key);
    const c = row[key];
    const side = extra && row.component.side !== 'source' ? 'source' : 'input';
    const ref = references(row, setup.reference).end;
    const signal = part => part.side === 'input' ? row.series.other_net : row.name;
    const menu = select([['', '不装电容'], ...list.map(item => [item.ref, item.ref + ' · ' +
      (item.side === 'source' ? '串阻前' : item.side === 'input' ? '串阻后' : '接收端') + ' · ' +
      partLocation(pin(signal(item), item.pad), pin(ref, item.ground_pad))]),
      ['@virtual', '虚拟电容 · 指定两焊盘']], c?.virtual ? '@virtual' : c?.ref ?? '', v => {
      if (v !== '@virtual') return setCap(row, key, list.find(item => item.ref === v));
      let i = 1;
      while (setup.receivers.some(rx => CAPACITORS.some(slot => rx[slot]?.ref.toUpperCase() === 'VC' + i))) i++;
      setCap(row, key, { kind: 'C', ref: 'VC' + i, pad: '', ground_pad: '', virtual: true, value_pF: '',
        ...(row.series ? { side } : {}) });
    });
    menu.dataset.component = extra ? 'extra_shunt' : 'shunt';
    const title = extra ? 'π 型滤波 · 第二颗电容（串阻' + (side === 'source' ? '前' : '后') + '）' : '受扰端并联电容';
    const group = block('si-tr-component', block('si-tr-pad', field(title, menu),
      arm('receivers.' + key, extra ? '第二颗板上电容' : '板上电容')));
    if (c?.virtual && row.series && !extra) {
      group.append(field('并联位置', select([['source', '串阻前 · ' + row.name],
        ['input', '串阻后 · ' + row.series.other_net]], c.side, side => {
        c.side = side;
        c.pad = '';
        setCap(row, key, c);
      })));
    }
    const pad = extra ? 'extra_pad' : 'pad';
    if (c?.virtual) group.append(block('si-fields',
      padField('receivers', pad, c.ref + ' 信号脚', terminalNet(row, pad, setup.reference), c.pad),
      padField('receivers', extra ? 'extra_ground_pad' : 'ground_pad', '参考脚', references(row, setup.reference).end, c.ground_pad)));
    if (c && !c.virtual) {
      const a = pin(terminalNet(row, pad, setup.reference), c.pad), b = pin(ref, c.ground_pad);
      const receiver = pin(terminalNet(row, 'end', setup.reference), row.port.end);
      if (a && receiver) group.append(node('p', '距测量点 ' + Math.hypot(a.x - receiver.x, a.y - receiver.y).toFixed(2) +
        ' mm（板面投影）', 'si-help'));
      group.append(locatePart(c, a, b));
    }
    if (c) group.append(number(c, 'value_pF'),
      node('p', (row.series ? (c.side === 'source' ? '串阻前' : '串阻后') : '接收端') +
        '并联，Cin 请扣除这颗电容。计算同时给出未装基线。', 'si-help'));
    return group;
  }

  function pathPanel(role) {
    const source = role === 'sources', rows = setup[role], row = current(role);
    const title = label[role] + '回路';
    const tabs = block('si-control-group');
    const add = button('＋ ' + label[role], () => {
      const next = newPath(source);
      rows.push(next);
      selected[role] = rows.length - 1;
      target = role + '.name';
      invalidate();
      render();
    });
    add.disabled = rows.length >= 6;
    const reverse = button('反向', () => {
      const refs = references(row, setup.reference);
      if (row.component && refs.start !== refs.end)
        return message('反向将改变电容的出口参考网。请先移除并联电容，反向后重新选择。', 'warn');
      reversePath(row, setup.reference);
      searches.delete(row);
      change();
    });
    reverse.disabled = !!row.series && !row.series.other_net;
    reverse.title = '同时交换入口、出口和两端的参考脚';
    const remove = button('删除', () => {
      rows.splice(selected[role], 1);
      selected[role] = Math.min(selected[role], rows.length - 1);
      target = role + '.name';
      invalidate();
      render();
    });
    remove.disabled = rows.length === 1;
    const head = block('si-panel-head', node('h3', title + ' · ' + (selected[role] + 1) + ' / ' + rows.length),
      page('board', block('si-control-group', reverse, add, remove)),
      page('conditions', node('strong', row.name || '待选网', 'si-tr-path-name')));
    if (rows.length > 1) rows.forEach((r, i) => {
      const tab = button(r.name || label[role] + (i + 1), () => {
        selected[role] = i;
        target = role + '.name';
        filterTarget = '';
        candidates.replaceChildren();
        render();
      });
      tab.dataset.pathIndex = i;
      tab.setAttribute('aria-pressed', String(row === r));
      tabs.append(tab);
    });
    const paths = block('si-fields');
    for (const [key, name] of Object.entries(pins)) {
      const title = !source && key === 'end' ? '出口 · 测量点' : name;
      paths.append(padField(role, key, title, terminalNet(row, key, setup.reference), row.port[key]));
    }
    const conditions = node('details', null, 'si-tr-conditions');
    const summary = node('summary');
    const update = () => {
      summary.textContent = row.stimulus ? '自定义激励 · 电压与电流'
        : source ? 'PWM 激励 · ' + row.swing_V + ' V / ' + row.current_A + ' A · ' + row.phase_deg + '°'
        : '接收工况 · ' + row.receiver_ohm + ' Ω / ' + row.input_pF + ' pF';
    };
    update();
    conditions.oninput = update;
    conditions.append(summary);
    if (source) conditions.append(stimulusEditor(row, invalidate, render));
    if (!row.stimulus) {
      const keys = source ? ['frequency_kHz', ...SOURCE] : RECEIVER;
      conditions.append(block('si-fields', ...keys.map(k => number(row, k))));
      if (source) conditions.append(node('p', '本路频率留空时沿用公共 PWM 频率。请按实际开关沿填写电流变化量，不能直接沿用电热直流值。', 'si-help'));
    }
    const routing = routePanel(board, row, setup.reference, (key, name) => {
      const before = references(row, setup.reference);
      if (name) row[key] = name;
      else delete row[key];
      syncRefs(row, before);
      change();
    });
    const ports = page('board', block('si-tr-ports', netField(role), routing, paths,
      node('p', '入口参考脚接信号起点的地，出口参考脚接信号终点的地。回流从出口参考脚到入口参考脚。点选可定位，候选需核实。', 'si-help')));
    if (source) ports.append(recommend(row));
    if (row.name && !Object.values(row.port).every(Boolean)) {
      ports.append(portAdvice(board, row, setup.reference, proposed => {
        if (current(role) !== row || Object.entries(row.port).some(([k, v]) => v && proposed[k] !== v)) return;
        row.port = { ...proposed };
        change();
      }));
    }
    const inputs = page('conditions', block('si-tr-inputs', conditions));
    if (!source) {
      const r = row.series;
      if (row.name && setup.reference) {
        const series = seriesPanel(row);
        ports.insertBefore(series, paths);
        const editSeries = button(r ? '更改串阻焊盘' : '设置板上串阻', () => {
          navigate('board');
          series.querySelector('select').focus();
        });
        inputs.append(block('si-control-group', editSeries,
          node('span', r ? r.ref + ' · ' + (r.pad || '前端脚') + ' → ' + (r.other_pad || '后端脚') : '未跨接串阻')));
        if (r && !r.virtual) inputs.append(locatePart(r, pin(row.name, r.pad), pin(r.other_net, r.other_pad)));
        if (r) inputs.append(number(r, 'value_ohm'),
          node('p', '测量点在 ' + (r.other_net || '后端网') + '。基线短接串阻，去掉附加电容及接收端等效电路。', 'si-help'));
        if (!r || r.other_net) inputs.append(componentPanel(row));
        if (r?.other_net && row.component) inputs.append(componentPanel(row, 'extra_component'));
      } else inputs.append(node('p', '请先选择受扰网和参考网，再绑定板上电阻与电容。', 'si-help'));
      inputs.append(ladderEditor(row, (rebuild = true) => {
        invalidate();
        if (rebuild) render();
      }, fitRequest));
    }
    return block('si-panel si-tr-' + role, head, tabs, ports, inputs);
  }
  function simulation() {
    const forced = needsSpice(setup);
    const engine = select([['auto', forced ? '自动 · ngspice' : '自动 · PWM 快速解析'],
      ['ngspice', 'ngspice · 指定时长']], setup.engine, value => {
      setup.engine = value;
      invalidate();
      render();
    });
    engine.dataset.siEngine = '';
    const box = block('si-tr-clock', field('瞬态求解器', engine));
    if (forced || setup.engine === 'ngspice') {
      box.append(block('si-fields', number(setup, 'duration_ns'), number(setup, 'step_ns')),
        node('p', '按初始直流工作点启动，统计整个时窗。自定义激励或接收端等效电路自动使用 ngspice。', 'si-help'));
    }
    return box;
  }

  function legacyClosurePanel(tab) {
    const paths = legacyClosurePaths(setup);
    const names = paths.map(row => row.name).filter(Boolean);
    const pathsLabel = names.length === paths.length ? names.join('、') : paths.length + ' 条回路';
    const notice = node('p', '此旧工程保留自定义端部设定。按原设定运行将使用保存的闭合高度 ' +
      (setup.closure_mm || '待核实') + ' mm' + (paths.length ? '，并采用 ' + pathsLabel + ' 的已保存折线。' : '。'), 'si-notice');
    notice.dataset.tone = 'warn';
    notice.setAttribute('role', 'status');
    const reset = button('改用 PCBA 默认闭合', () => {
      for (const row of [...setup.sources, ...setup.receivers]) delete row.harness;
      setup.closure_mm = PCBA_CLOSURE_MM;
      change();
      message('已改用 1 mm 等效高度直连闭合。请重新确认工况。');
    });
    return page(tab, block('si-panel si-tr-legacy-closure', notice, reset));
  }

  function render() {
    preview = null;
    const linkOpen = fields.querySelector('.si-tr-link')?.open;
    const routeOpen = [...fields.querySelectorAll('.si-tr-route')].map(el => el.open);
    const ladderOpen = fields.querySelector('.si-ladder')?.open ?? false;
    const peecOpen = fields.querySelector('.si-peec-settings')?.open ?? Boolean(setup.peec);
    const open = [...fields.querySelectorAll('.si-tr-conditions')].map(d => d.open);
    const nets = node('datalist');
    nets.id = 'si-tr-nets';
    for (const n of board?.nets ?? []) nets.append(new Option(n.pins.length + ' 个焊盘', n.name));
    const settings = node('details', null, 'si-tr-physics');
    settings.open = advanced;
    settings.ontoggle = () => { if (fields.contains(settings)) advanced = settings.open; };
    const project = getProject?.();
    const unit = a => Array.isArray(a) && a.length ? a.join(' / ') : '待核实';
    const dielectric = board?.layers?.length === 1 ? '' : ' · 介质 ' + unit(project?.gaps) + ' mm';
    settings.append(node('summary', '叠层、网格与端部等效闭合'),
      node('p', '铜厚 ' + unit(project?.cu) + ' µm' + dielectric + ' · 板厚 ' +
        (project?.thick ?? '待核实') + ' mm · 孔铜 ' + (project?.viaWall ?? '待核实') + ' µm', 'si-help'),
      block('si-fields', ...SETTINGS.slice(2).filter(key => key !== 'closure_mm').map(key => number(setup, key))));
    const common = block('si-fields si-tr-common');
    if (!setup.sources.every(row => row.stimulus)) common.append(number(setup, 'frequency_kHz'));
    const er = number(setup, 'er');
    const advice = dielectricAdvice(project);
    er.append(node('small', dielectricLabel(advice), 'si-help'));
    common.append(er);
    const legacy = usesLegacyClosure(setup);
    const closureInfo = legacy ? '本次使用旧工程保存的端部闭合设定。' :
      '在当前 PCBA 的回路模型中，每端信号脚与参考脚按 ' + PCBA_CLOSURE_MM + ' mm 等效高度直连闭合。';
    confirm.item.lastChild.textContent = legacy ? '已核实叠层、工况、回流方向，并确认沿用旧工程的端部闭合设定' : pcbaConfirmation;
    if (setup.peec?.mode === 'pair') confirm.item.lastChild.textContent += '，并确认 P/N、共用参考脚、闭合方向和独立频域端接';
    if (setup.peec?.mode === 'distributed' || setup.peec?.distributed)
      confirm.item.lastChild.textContent += '，并确认介电常数 Dk、频点及相邻层平行板近似仅用于独立频域预览';
    const peec = peecEditor(setup, board, { change, update: invalidate, open: peecOpen,
      needsSpice: needsSpice(setup) || setup.engine === 'ngspice' });
    grid.update(setup.peec?.mode);
    fields.replaceChildren(nets,
      ...(legacy ? [legacyClosurePanel('board'), legacyClosurePanel('conditions')] : []),
      page('board', referencePanel()),
      page('conditions', block('si-panel', common, node('p', closureInfo, 'si-help'), settings)),
      ...roles.map(pathPanel), page('conditions', block('si-panel', simulation(), peec, grid.host)));
    fields.querySelector('.si-tr-link').open = !!linkOpen;
    fields.querySelectorAll('.si-tr-route').forEach((d, i) => { d.open = routeOpen[i] ?? false; });
    fields.querySelector('.si-ladder').open = ladderOpen;
    fields.querySelectorAll('.si-tr-conditions').forEach((d, i) => { d.open = open[i] ?? true; });
    if (![...fields.querySelectorAll('[data-target]')].some(b => b.dataset.target === target)) target = 'sources.name';
    display();
    updateMissing();
    setBusy(busy);
    if (active) redraw();
  }
  function setBusy(value) {
    busy = value;
    fields.disabled = start.disabled = confirm.el.disabled = partial.el.disabled =
      value || !board?.nets?.length;
    show.disabled = value;
  }
  function updateMissing() {
    const issues = [];
    const empty = value => !String(value ?? '').trim();
    if (!board?.nets.length) {
      missing.hidden = true;
      return;
    }
    const paths = [...setup.sources, ...setup.receivers];
    const refs = paths.map(row => references(row, setup.reference));
    const used = new Set([setup.reference, ...refs.flatMap(ref => [ref.start, ref.end])]);
    if (searches.has(setup)) issues.push('默认参考网尚未匹配');
    else if (!setup.reference) issues.push('选择默认参考网');
    const layers = board.layers?.length;
    const stack = getProject?.();
    if (layers > 6) issues.push('板上瞬态支持 1 至 6 个铜层');
    if (!stack?.thick || !stack?.viaWall) issues.push('核实板厚和孔铜厚度');
    if (layers && stack?.cu?.length !== layers) issues.push('核实各层铜厚与层序');
    if (layers > 1 && stack?.gaps?.length !== layers - 1) issues.push('核实层间介质厚度');
    for (const role of roles) setup[role].forEach((row, i) => {
      const { name, port, series } = row;
      const title = label[role] + (i + 1) + (name ? ' ' + name : '');
      const items = [];
      if (searches.has(row)) items.push('网名尚未匹配');
      else if (!name) items.push('网络');
      else {
        if (used.has(name)) items.push('网络重复');
        used.add(name);
        for (const [key, caption] of Object.entries(pins)) if (!port[key]) items.push(caption);
        if ((port.start && port.start === port.end) || (port.ref_start && port.ref_start === port.ref_end))
          items.push('入口与出口不能是同一脚');
      }
      if (series) {
        if (!series.other_net || !series.pad || !series.other_pad) items.push('串阻两端焊盘');
        if (series.other_net && used.has(series.other_net)) items.push('串阻后端网重复');
        used.add(series.other_net);
        if (empty(series.value_ohm)) items.push('串阻阻值');
      }
      for (const key of CAPACITORS) {
        const c = row[key];
        if (!c) continue;
        if (!c.pad || !c.ground_pad) items.push(c.ref + ' 两端焊盘');
        if (empty(c.value_pF)) items.push(c.ref + ' 电容值');
      }
      if (!row.stimulus) for (const key of role === 'sources' ? SOURCE : RECEIVER)
        if (empty(row[key])) items.push(FIELDS.get(key)[1]);
      if (items.length) issues.push(title + ' · ' + items.join('、'));
    });
    if (setup.reference) {
      try { readReferenceLink(setup, refs); } catch (error) { issues.push(error.message); }
    }
    try { readPeec(setup, board); } catch (error) { issues.push(error.message); }
    for (const key of SETTINGS) {
      if (key === 'frequency_kHz' && setup.sources.every(row => row.stimulus)) continue;
      if (empty(setup[key])) issues.push('填写' + FIELDS.get(key)[1]);
    }
    missing.hidden = !issues.length;
    missing.replaceChildren(node('summary', '待核实 · ' + issues.length + ' 项'),
      block('si-help', ...issues.map(text => node('div', text))));
  }
  function commitSearch() {
    // Ctrl+S invokes the save button while the search field is still focused.
    const focused = fields.querySelector('[data-net-role]:focus');
    if (focused) focused.dispatchEvent(new Event('change'));
    for (const role of roles) {
      const pending = setup[role].findIndex(row => searches.has(row));
      if (pending < 0 || pending === selected[role]) continue;
      selected[role] = pending;
      render();
    }
    const unmatched = fields.querySelector('[data-net-role]:invalid');
    if (!unmatched) return true;
    navigate('board');
    message(unmatched.validationMessage, 'warn');
    unmatched.reportValidity();
    return false;
  }
  partial.el.onchange = invalidate;
  function prepare() {
    if (busy || active !== 'conditions' || !commitSearch()) return;
    // Reveal the right tab and any collapsed editor before asking the browser
    // to focus an invalid control. All unselected paths are checked below.
    const invalid = fields.querySelector('input:invalid, select:invalid, textarea:invalid');
    if (invalid) {
      if (invalid.closest('[data-tr-page="board"]')) navigate('board');
      for (let el = invalid; el && el !== form; el = el.parentElement) {
        if (el.tagName === 'DETAILS') el.open = true;
      }
      invalid.reportValidity();
      return;
    }
    return transientConfig(setup, board, confirm.el.checked, partial.el.checked);
  }
  form.onsubmit = event => {
    event.preventDefault();
    try {
      const config = prepare();
      if (!config) return;
      const pageVisit = visit, draftRevision = revision;
      const project = getProject?.();
      const captured = structuredClone({ ...config, stack: { copper_um: project?.cu, gaps_mm: project?.gaps,
        board_mm: project?.thick, via_um: project?.viaWall } });
      run(config, data => {
        if (draftRevision !== revision) return false;
        // Stage the new view before releasing the only previous result.
        const staging = node('div');
        const next = createBoardResults(staging, resultHandlers);
        next.show(data, captured, selected.receivers);
        peecResults.present(data.peec, config.peec);
        peecResults.selectSource(selected.sources);
        output.replaceChildren(...staging.childNodes);
        results = next;
        const list = rows => rows.map(r => r.name).join('、');
        snapshot = { stale: false, label: new Date().toLocaleString() + ' · 版本 ' + revision +
          ' · ' + list(captured.sources) + ' → ' + list(captured.receivers) + ' · ' +
          (captured.engine || '解析 PWM') + (data.known_terms_only ? ' · 仅已知项' : '') };
        stamp.title = '求解时叠层 · 铜厚 μm ' + (captured.stack.copper_um ?? '未知') +
          ' · 层间距 mm ' + (captured.stack.gaps_mm ?? '未知') + ' · 板厚 mm ' + (captured.stack.board_mm ?? '未知');
        describeSnapshot();
        setResultAvailable(true);
        if (pageVisit === visit) navigate('results');
        else if (active === 'results') results.paint();
      });
    } catch (e) { message(e.message, 'error'); }
  };

  function reset(data, saved, keepResult = false) {
    if (!keepResult || !data || data !== board) grid.reset();
    else if (!snapshot) grid.expire();
    const retain = keepResult && data && data === board && snapshot;
    revision++;
    visibility.clear();
    filterTarget = '';
    board = data;
    selected = { sources: 0, receivers: 0 };
    const bound = bindSetup(saved, board);
    setup = bound.setup;
    if (data && setup.er === '') setup.er = dielectricAdvice(getProject?.())?.value ?? '';
    advanced = false;
    target = 'sources.name';
    if (retain) invalidate();
    else {
      snapshot = null;
      stamp.hidden = true;
      stamp.title = stamp.textContent = '';
      setResultAvailable(false);
      results.clear();
      peecResults.present(null);
    }
    confirm.el.checked = partial.el.checked = false;
    candidates.replaceChildren();
    message(data ? '' : '请先导入 PCB，再读取当前板的网络和焊盘。');
    scroll.board = scroll.conditions = editor.scrollTop = resultsView.scrollTop = 0;
    render();
    if (data && !data.nets.length)
      message('当前板没有可定位的可信铜网。请用同版带网名、位号和脚号的 Gerber X2，或将 FlyingProbeTesting.json 与铜层、板框和镀孔文件放在同一 ZIP 中重新导入。', 'warn');
    return bound.lost;
  }

  // The arrows are endpoint directions, never a trace guessed from a straight line.
  function drawing() {
    if (snapshot?.stale && active === 'results') return { selection: {}, contacts: [], links: [], returnGrid: null };
    const contacts = [], links = [];
    const reference = visibleReference();
    for (const role of roles) {
      const row = visibleRow(role), p = row.port;
      const color = role === 'sources' ? 'aggressor' : 'victim';
      const add = (a, b, type, name = '') => {
        if (a && b) links.push({ a, b, type, role: color, name });
      };
      for (const [key, text] of Object.entries(pins)) {
        const point = pin(terminalNet(row, key, reference), p[key]);
        if (point) contacts.push({ role: color, label: label[role] + text, point });
      }
      if (row.series) {
        const r = row.series;
        const a = pin(row.name, r.pad), b = pin(r.other_net, r.other_pad);
        add(pin(row.name, p.start), a, 'signal');
        add(a, b, 'resistor', r.ref + (r.value_ohm ? ' ' + r.value_ohm + ' Ω' : ''));
        add(b, pin(r.other_net, p.end), 'signal');
      } else add(pin(row.name, p.start), pin(row.name, p.end), 'signal');
      const refs = references(row, reference);
      const entry = pin(refs.start, p.ref_start), exit = pin(refs.end, p.ref_end);
      const link = setup.reference_link;
      if (refs.start === refs.end) add(exit, entry, 'return');
      else if (link && [link.net, link.other_net].includes(refs.start) && [link.net, link.other_net].includes(refs.end)) {
        const a = pin(link.net, link.pad), b = pin(link.other_net, link.other_pad);
        add(exit, refs.end === link.net ? a : b, 'return');
        add(refs.end === link.net ? b : a, entry, 'return');
      }
      for (const side of ['start', 'end']) {
        const points = row.harness?.[side] || [];
        const signal = pin(terminalNet(row, side, reference), p[side]);
        if (!points.length || !signal || points.some(pair => pair.some(v => String(v).trim() === '' || !Number.isFinite(+v)))) continue;
        const route = [signal, ...points.map(([x, y]) => ({ x: +x, y: +y, layer: signal.layer })), side === 'start' ? entry : exit];
        for (let i = 1; i < route.length; i++) add(route[i - 1], route[i], 'harness');
      }
      for (const key of CAPACITORS) {
        const c = row[key];
        if (!c) continue;
        const pad = key === 'component' ? 'pad' : 'extra_pad';
        add(pin(terminalNet(row, pad, reference), c.pad), pin(refs.end, c.ground_pad), 'capacitor',
          c.ref + (c.value_pF ? ' ' + c.value_pF + ' pF' : ''));
      }
    }
    if (setup.reference_link) {
      const l = setup.reference_link;
      const a = pin(l.net, l.pad), b = pin(l.other_net, l.other_pad);
      if (a && b && l.net !== l.other_net) links.push({ a, b, type: 'return', role: 'ground', name: '参考网跨接' });
    }
    const selection = selectedNets();
    for (const [key, name] of Object.entries(selection))
      if (key.startsWith('ground') && visibility.get(name) === false) delete selection[key];
    let index = 0;
    for (const [name, show] of visibility)
      if (show && !Object.values(selection).includes(name)) selection['candidate_' + index++] = name;
    return { selection, contacts, links, closest: null, overlay: null,
      returnGrid: active === 'results' ? peecResults.drawing() : null };
  }
  return {
    activate, selectPair, getSelection, commitSearch, pick, reset, setBusy, drawing, failed: describeSnapshot, gridFailed: grid.failed,
    layerChanged: peecResults.layerChanged, getDraft: () => structuredClone(setup),
    paint() { if (!resultsView.hidden) results.paint(); },
  };
}
