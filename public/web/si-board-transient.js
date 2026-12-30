// One board, one set of directed ports, one solve for both 1×1 and multi-source transients.
import { node, button } from './signal-integrity-screen.js';
import { stimulusEditor } from './si-board-stimulus.js';
import { ladderEditor } from './si-ladder.js';
import { needsSpice, newSetup, newPath, bindSetup, missingNetMessage, reversePath, blankPort, receiverShunts, resistors, terminalNet,
  transientConfig, SOURCE, RECEIVER, SETTINGS, FIELDS } from './si-board-setup.js';
import { references } from './si-board-routing.js';
import { routePanel, linkPanel } from './si-board-routing-editor.js';
import { createBoardResults } from './si-board-results.js';

const roles = ['sources', 'receivers'];
const label = { sources: '施扰', receivers: '受扰' };
const pins = { start: '入口', end: '出口', ref_start: '入口参考脚', ref_end: '出口参考脚' };
const block = (cls, ...items) => {
  const box = node('div', null, cls);
  box.append(...items);
  return box;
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

export function createBoardTransient({ pane, map, getProject, run, edit, redraw, locate, showNets }) {
  const form = node('form', null, 'si-board-options si-tr-setup');
  const fields = node('fieldset', null, 'si-tr-fields');
  const status = node('div', '', 'si-notice');
  status.id = 'si-transient-status';
  status.setAttribute('role', 'status');
  const confirm = check('已核实叠层、工况、回流方向及板外闭合假设');
  const partial = check('仅计算已知项，保留缺项提示');
  const start = node('button', '提取参数并计算', 'si-button si-primary');
  start.type = 'submit';
  start.id = 'si-transient-run';
  const show = button('查看波形', () => display(true));
  show.hidden = true;
  const actions = block('si-panel si-tr-submit', partial.item, confirm.item, status,
    block('si-action', start, show));
  form.append(fields, actions);

  const output = block('si-tr-output');
  const back = button('← 返回板图与端口', () => display(false));
  const resultsView = block('si-tr-view', back, output);
  resultsView.hidden = true;
  pane.append(form, resultsView);
  const hint = node('span', '', 'si-tr-target');
  const candidates = block('si-control-group si-tr-hits');
  map.querySelector('.si-map-tools').append(hint);
  map.querySelector('.si-map-foot').after(candidates);
  const picker = map.querySelector('#si-pick').parentElement;
  const screen = map.querySelector('#si-open-screen');
  const results = createBoardResults(output, {
    onLocate(i, j) {
      selected.receivers = i;
      selected.sources = j;
      target = 'sources.name';
      render();
      display(false);
      focusPair();
    },
  });
  let setup = newSetup(), board = null, active = false, busy = false;
  let target = 'sources.name', selected = { sources: 0, receivers: 0 };
  let advanced = false;
  const current = role => setup[role][selected[role]];
  const net = name => board?.nets.find(n => n.name === name);
  const pin = (name, id) => net(name)?.pins.find(p => p.id === id);
  const selectedNets = () => ({ aggressor: current('sources').name,
    victim: current('receivers').name,
    after: current('receivers').series?.other_net, ground: setup.reference,
    ...Object.fromEntries(roles.flatMap(role => Object.entries(references(current(role), setup.reference))
      .map(([side, name]) => ['ground_' + role + '_' + side, name]))) });

  function display(result) {
    resultsView.hidden = !result;
    form.hidden = result;
    if (active) map.hidden = result;
    if (!active) return;
    if (result) {
      resultsView.scrollTop = 0;
      results.paint();
    } else redraw();
  }
  function message(text, tone = '') {
    status.textContent = text;
    status.dataset.tone = tone;
  }
  function invalidate() {
    show.hidden = true;
    results.clear();
    confirm.el.checked = false;
    candidates.replaceChildren();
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
    highlight();
  }
  function highlight() {
    // A click result is delivered before the desktop solve releases its slot.
    queueMicrotask(() => {
      if (active && board) showNets(Object.values(selectedNets()).filter(Boolean));
    });
  }
  function change() { invalidate(); render(); }
  function syncRefs(row, before) {
    const after = references(row, setup.reference);
    if (before.start !== after.start) row.port.ref_start = '';
    if (before.end !== after.end) {
      row.port.ref_end = '';
      delete row.component;
    }
  }
  function changeNet(role, name) {
    if (name && !net(name)) return message(missingNetMessage(board, name), 'warn');
    if (role === 'reference') {
      if (name === setup.reference) return;
      const previous = setup.reference;
      setup.reference = name;
      for (const row of [...setup.sources, ...setup.receivers]) {
        if (name && row.series?.other_net === name) {
          delete row.component;
          delete row.series;
          row.port.end = '';
        }
        syncRefs(row, references(row, previous));
      }
    } else {
      const row = current(role);
      if (row.name === name) return;
      delete row.series;
      row.name = name;
      row.port = blankPort();
      delete row.component;
    }
    invalidate();
    target = !current('sources').name ? 'sources.name' : !current('receivers').name ?
      'receivers.name' : !setup.reference ? 'reference' : 'sources.start';
    render();
    highlight();
  }

  function choosePad(role, key, id) {
    const row = current(role);
    const isCap = key === 'pad' || key === 'ground_pad';
    const isR = key === 'r_pad' || key === 'other_pad';
    const expected = terminalNet(row, key, setup.reference);
    if (id && !pin(expected, id)) return message('请点选 ' + (expected || '已选网络') + ' 上的焊盘。', 'warn');
    if (isR) row.series[key === 'r_pad' ? 'pad' : 'other_pad'] = id;
    else if (isCap) row.component[key] = id;
    else row.port[key] = id;
    invalidate();
    if (id) {
      const next = isR ? (!row.series.pad ? 'r_pad' : !row.series.other_net ? 'other_net' :
        !row.series.other_pad ? 'other_pad' : 'end') : isCap ? ['pad', 'ground_pad'].find(k => !row.component[k]) :
        Object.keys(pins).find(k => !row.port[k]);
      target = next ? role + '.' + next : role === 'sources' ? 'receivers.start' : 'receivers.name';
    }
    render();
  }
  function accept(hit) {
    const [role, key] = target.split('.');
    if (role === 'reference' || key === 'name') return changeNet(role, hit.net);
    if (key === 'series') {
      const row = current('receivers');
      const part = resistors(board, row.name, references(row, setup.reference).end).find(r => [r.pad, r.other_pad].includes(hit.pin));
      if (!part) return message('请选择连接受扰网与另一独立信号网的两端电阻焊盘。', 'warn');
      return setSeries(row, part);
    }
    if (key === 'other_net') return setOtherNet(current('receivers'), hit.net);
    if (key === 'component') {
      const row = current('receivers');
      const found = receiverShunts(board, row, references(row, setup.reference).end).find(c => [c.pad, c.ground_pad].includes(hit.pin));
      if (!found) return message('请点选连接受扰网和参考网的两端电容焊盘。也可选择虚拟电容。', 'warn');
      row.component = found;
      invalidate();
      render();
      return;
    }
    if (!hit.pin) return message('已命中 ' + hit.net + ' 铜面，请点选该网的焊盘中心。', 'warn');
    choosePad(role, key, hit.pin);
  }
  function pick(layer, x, y, tolerance) {
    if (busy || !board) return;
    const [role, key] = target.split('.');
    if (key?.startsWith('harness_')) {
      const side = key.slice(8), row = current(role);
      row.harness ??= {};
      const points = row.harness[side] ??= [];
      if (points.length >= 16 || Math.max(Math.abs(x), Math.abs(y)) > 1000)
        return message('线束每端最多 16 个点，坐标范围为 ±1000 mm。', 'warn');
      points.push([+x.toFixed(3), +y.toFixed(3)]);
      change();
      return;
    }
    const armed = target;
    candidates.replaceChildren();
    run({ action: 'board_pick', layer, point_mm: [x, y], tolerance_mm: Math.min(0.8, tolerance) }, hit => {
      if (armed !== target) return;
      if (hit.net) accept(hit);
      else {
        message(hit.warnings?.join(' ') || '请选择网络或焊盘。', 'warn');
        for (const option of hit.candidates ?? []) {
          candidates.append(button(option.net + (option.pin ? ' · ' + option.pin : ''), () => {
            candidates.replaceChildren();
            accept(option);
          }));
        }
      }
    });
  }

  function arm(key, title) {
    const el = button('点选', () => {
      target = key;
      candidates.replaceChildren();
      updateTarget();
    }, 'si-button si-tr-pick');
    el.dataset.target = key;
    el.setAttribute('aria-label', '在板图点选' + title);
    el.title = '在板图点选' + title;
    return el;
  }
  function updateTarget() {
    for (const b of fields.querySelectorAll('[data-target]')) {
      const on = b.dataset.target === target;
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
    const previous = ref ? setup.reference : current(role).name;
    input.value = previous;
    input.placeholder = '输入网名，或点击板图';
    const commit = () => {
      if (input.value && !net(input.value)) {
        message(missingNetMessage(board, input.value), 'warn');
        input.value = previous;
      } else changeNet(role, input.value);
    };
    input.onchange = commit;
    input.onkeydown = event => {
      if (event.key === 'Enter') { event.preventDefault(); commit(); }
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
    const el = key === 'closure_mm' ? select([.5, 1, 1.5].map(v => [v, String(v)]), obj[key], value => {
      obj[key] = value;
      invalidate();
    }) : node('input');
    if (key !== 'closure_mm') {
      el.type = 'number';
      el.step = 'any';
      el.required = true;
      if (min != null) el.min = min;
      if (max != null) el.max = max;
      el.value = obj[key];
      el.oninput = () => {
        obj[key] = el.value;
        invalidate();
        if (key === 'value_ohm' || key === 'value_pF') redraw();
      };
    }
    el.dataset.setting = key;
    return field(title + (unit ? ' (' + unit + ')' : ''), el);
  }
  function padField(role, key, title, name, value) {
    const choices = (net(name)?.pins ?? []).map(p => [p.id, p.id + ' · L' + (p.layer + 1)]);
    const el = select([['', '选择焊盘'], ...choices], value, v => choosePad(role, key, v));
    el.dataset.pad = role + '.' + key;
    const pickButton = arm(role + '.' + key, label[role] + title);
    el.disabled = pickButton.disabled = !name;
    return block('si-tr-pad', field(title, el), pickButton);
  }
  function setSeries(row, series) {
    if (series) row.series = series;
    else delete row.series;
    row.port.end = '';
    delete row.component;
    target = series?.virtual ? 'receivers.r_pad' : 'receivers.end';
    invalidate();
    render();
    highlight();
  }

  function setOtherNet(row, name) {
    if (name && (!net(name) || Object.values(references(row, setup.reference)).includes(name) || name === setup.reference || name === row.name)) {
      message('电阻另一侧须选择独立信号网，连续铜面会短接串阻。', 'warn');
      return;
    }
    row.series.other_net = name;
    row.series.other_pad = '';
    row.port.end = '';
    delete row.component;
    target = name ? 'receivers.other_pad' : 'receivers.other_net';
    invalidate();
    render();
    highlight();
  }

  function seriesPanel(row) {
    const list = resistors(board, row.name, references(row, setup.reference).end);
    const r = row.series;
    const menu = select([['', '不跨接串阻'], ...list.map(item => [item.ref, item.ref + ' → ' + item.other_net]),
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
    }
    group.append(number(r, 'value_ohm'), node('p', '入口在 ' + row.name + '，测量点在 ' +
      (r.other_net || '后端网') + '。串阻两侧分别提取互容，基线按串阻短接、电容未装。', 'si-help'));
    return group;
  }

  function componentPanel(row) {
    const list = receiverShunts(board, row, references(row, setup.reference).end);
    const c = row.component;
    const menu = select([['', '不装电容'], ...list.map(item => [item.ref, item.ref + ' · ' + item.pad + ' ↔ ' + item.ground_pad]),
      ['@virtual', '虚拟电容 · 指定两焊盘']], c?.virtual ? '@virtual' : c?.ref ?? '', v => {
      if (v === '@virtual') {
        let i = 1;
        while (setup.receivers.some(rx => rx.component?.ref === 'VC' + i)) i++;
        row.component = { kind: 'C', ref: 'VC' + i, pad: '', ground_pad: '', virtual: true, value_pF: '' };
        if (row.series) row.component.side = 'input';
        target = 'receivers.pad';
      } else {
        const found = list.find(item => item.ref === v);
        if (found) row.component = found;
        else delete row.component;
        target = 'receivers.component';
      }
      invalidate();
      render();
    });
    menu.dataset.component = 'shunt';
    const group = block('si-tr-component', block('si-tr-pad', field('受扰端并联电容', menu),
      arm('receivers.component', '板上电容')));
    if (c?.virtual && row.series) {
      group.append(field('并联位置', select([['source', '串阻前 · ' + row.name],
        ['input', '串阻后 · ' + row.series.other_net]], c.side, side => {
        c.side = side;
        c.pad = '';
        target = 'receivers.pad';
        invalidate();
        render();
      })));
    }
    if (c?.virtual) group.append(block('si-fields',
      padField('receivers', 'pad', c.ref + ' 信号脚', terminalNet(row, 'pad', setup.reference), c.pad),
      padField('receivers', 'ground_pad', '参考脚', references(row, setup.reference).end, c.ground_pad)));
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
      change();
      highlight();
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
    const head = block('si-panel-head', node('h3', title + ' · ' + rows.length + ' / 6'),
      block('si-control-group', reverse, add, remove));
    if (rows.length > 1) rows.forEach((r, i) => {
      const tab = button(r.name || label[role] + (i + 1), () => {
        selected[role] = i;
        target = role + '.name';
        candidates.replaceChildren();
        render();
        highlight();
      });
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
    if (!row.stimulus) conditions.append(block('si-fields', ...(source ? SOURCE : RECEIVER).map(k => number(row, k))));
    const routing = routePanel(board, row, setup.reference, role, {
      arm, change, edit: () => { invalidate(); redraw(); },
      onReference(key, name) {
        const before = references(row, setup.reference);
        if (name) row[key] = name;
        else delete row[key];
        syncRefs(row, before);
        change();
        highlight();
      },
    });
    const group = block('si-panel si-tr-' + role, head, tabs, netField(role), routing, paths, conditions);
    if (!source && row.name && setup.reference) {
      group.insertBefore(seriesPanel(row), paths);
      if (!row.series || row.series.other_net) group.append(componentPanel(row));
    }
    if (!source) group.append(ladderEditor(row, (rebuild = true) => {
      invalidate();
      if (rebuild) render();
    }));
    return group;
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
        node('p', '按初始直流工作点启动，统计整个时窗。自定义激励或外接电路自动使用 ngspice。', 'si-help'));
    }
    return box;
  }
  function render() {
    const linkOpen = fields.querySelector('.si-tr-link')?.open;
    const routeOpen = [...fields.querySelectorAll('.si-tr-route')].map(el => el.open);
    const ladderOpen = fields.querySelector('.si-ladder')?.open ?? false;
    const open = [...fields.querySelectorAll('.si-tr-conditions')].map(d => d.open);
    const nets = node('datalist');
    nets.id = 'si-tr-nets';
    for (const n of board?.nets ?? []) nets.append(new Option(n.pins.length + ' 个焊盘', n.name));
    const settings = node('details', null, 'si-tr-physics');
    settings.open = advanced;
    settings.ontoggle = () => { if (fields.contains(settings)) advanced = settings.open; };
    const project = getProject?.();
    const unit = a => Array.isArray(a) && a.length ? a.join(' / ') : '待核实';
    settings.append(node('summary', '叠层、网格与板外闭合'),
      node('p', '铜厚 ' + unit(project?.cu) + ' µm · 介质 ' + unit(project?.gaps) +
        ' mm · 孔铜 ' + (project?.viaWall ?? '待核实') + ' µm', 'si-help'),
      block('si-fields', ...SETTINGS.slice(2).map(key => number(setup, key))),
      node('p', '板外线束按所选高度闭合。回流从出口参考脚流向入口参考脚。', 'si-help'));
    fields.replaceChildren(nets, block('si-panel', netField('reference'),
      block('si-fields', ...(!setup.sources.every(row => row.stimulus) ? [number(setup, 'frequency_kHz')] : []),
        number(setup, 'er')), settings, linkPanel(board, setup, change, number), simulation(),
      node('p', '展开施扰端激励可切换波形或导入 CSV。请核对初值与实际负载。', 'si-help')),
      ...roles.map(pathPanel));
    fields.querySelector('.si-tr-link').open = !!linkOpen;
    fields.querySelectorAll('.si-tr-route').forEach((d, i) => { d.open = routeOpen[i] ?? false; });
    fields.querySelector('.si-ladder').open = ladderOpen;
    fields.querySelectorAll('.si-tr-conditions').forEach((d, i) => { d.open = open[i] ?? false; });
    if (![...fields.querySelectorAll('[data-target]')].some(b => b.dataset.target === target)) target = 'sources.name';
    updateTarget();
    setBusy(busy);
    if (active) redraw();
  }
  function setBusy(value) {
    busy = value;
    fields.disabled = start.disabled = confirm.el.disabled = partial.el.disabled =
      value || !board?.nets?.length;
    show.disabled = value;
  }
  // Invalid numeric controls inside collapsed editors must be reachable.
  form.addEventListener('invalid', event => {
    for (let el = event.target; el && el !== form; el = el.parentElement) {
      if (el.tagName === 'DETAILS') el.open = true;
    }
  }, true);
  partial.el.onchange = invalidate;
  form.onsubmit = event => {
    event.preventDefault();
    if (busy) return;
    try {
      const config = transientConfig(setup, board, confirm.el.checked, partial.el.checked);
      run(config, data => {
        const project = getProject?.();
        results.show(data, { ...config, stack: { copper_um: project?.cu, gaps_mm: project?.gaps,
          board_mm: project?.thick, via_um: project?.viaWall } });
        show.hidden = false;
        display(true);
      });
    } catch (e) { message(e.message, 'error'); }
  };

  function reset(data, saved) {
    board = data;
    selected = { sources: 0, receivers: 0 };
    const bound = bindSetup(saved, board);
    setup = bound.setup;
    advanced = false;
    target = 'sources.name';
    show.hidden = true;
    results.clear();
    confirm.el.checked = partial.el.checked = false;
    candidates.replaceChildren();
    message('');
    display(false);
    render();
    if (data && !data.nets.length)
      message('当前板没有可定位的可信铜网。请用同版带网名、位号和脚号的 Gerber X2，或将 FlyingProbeTesting.json 与铜层、板框和镀孔文件放在同一 ZIP 中重新导入。', 'warn');
    if (data && saved) highlight();
    return bound.lost;
  }

  // The arrows are endpoint directions, never a trace guessed from a straight line.
  function drawing() {
    const contacts = [], links = [];
    for (const role of roles) {
      const row = current(role), p = row.port;
      const color = role === 'sources' ? 'aggressor' : 'victim';
      const add = (a, b, type, name = '') => {
        if (a && b) links.push({ a, b, type, role: color, name });
      };
      for (const [key, text] of Object.entries(pins)) {
        const point = pin(terminalNet(row, key, setup.reference), p[key]);
        if (point) contacts.push({ role: color, label: label[role] + text, point });
      }
      if (row.series) {
        const r = row.series;
        const a = pin(row.name, r.pad), b = pin(r.other_net, r.other_pad);
        add(pin(row.name, p.start), a, 'signal');
        add(a, b, 'resistor', r.ref + (r.value_ohm ? ' ' + r.value_ohm + ' Ω' : ''));
        add(b, pin(r.other_net, p.end), 'signal');
      } else add(pin(row.name, p.start), pin(row.name, p.end), 'signal');
      const refs = references(row, setup.reference);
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
        const signal = pin(terminalNet(row, side, setup.reference), p[side]);
        if (!points.length || !signal || points.some(pair => pair.some(v => String(v).trim() === '' || !Number.isFinite(+v)))) continue;
        const route = [signal, ...points.map(([x, y]) => ({ x: +x, y: +y, layer: signal.layer })), side === 'start' ? entry : exit];
        for (let i = 1; i < route.length; i++) add(route[i - 1], route[i], 'harness');
      }
      const c = row.component;
      if (c) add(pin(terminalNet(row, 'pad', setup.reference), c.pad), pin(refs.end, c.ground_pad), 'capacitor',
        c.ref + (c.value_pF ? ' ' + c.value_pF + ' pF' : ''));
    }
    if (setup.reference_link) {
      const l = setup.reference_link;
      const a = pin(l.net, l.pad), b = pin(l.other_net, l.other_pad);
      if (a && b && l.net !== l.other_net) links.push({ a, b, type: 'return', role: 'ground', name: '参考网跨接' });
    }
    return { selection: selectedNets(), contacts, links, closest: null, overlay: null };
  }
  return {
    pick, reset, setBusy, drawing, getDraft: () => structuredClone(setup),
    paint() { if (!resultsView.hidden) results.paint(); },
    activate(on, selection) {
      active = on;
      screen.hidden = picker.hidden = on;
      hint.hidden = candidates.hidden = !on;
      map.querySelector('.si-map-foot span').textContent = on ?
        '箭头只标端口方向，虚线为回流。滚轮缩放，拖动平移。' : '滚轮缩放，拖动平移。';
      if (!on) return;
      if (!setup.reference && !setup.sources[0].name && !setup.receivers[0].name && board) {
        setup.reference = selection.ground;
        setup.sources[0].name = selection.aggressor;
        setup.receivers[0].name = selection.victim;
        render();
      }
      display(!resultsView.hidden);
      if (resultsView.hidden) highlight();
    },
  };
}
