import {
  CHART_SERIES, GROUND_ROLES, WAVE_FIELDS, WAVE_SERIES, boardHit, boardTransform, clamp,
  FILTER_FIELDS, finite, formatValue, nearestSample, netBounds, portValue, waveRange, zoomRange,
} from './signal-integrity-core.js';
import { createBoardPainter, graphFraction, paintWave } from './signal-integrity-canvas.js';
import { createSignalDownloads } from './si-export.js';
import { prepareDialog } from './modal.js';
import { createBoardTransient } from './si-board-transient.js';
import { initSignalMulti } from './signal-integrity-multi.js';
import { initScreen, cellEvidence } from './signal-integrity-screen.js';
import { initReturns } from './signal-integrity-returns.js';
import { renderLocalField } from './si-local-field.js';
import { formValues, restoreForm, resolveBoardInputs, signalSummary, validateSignalDraft } from './si-project.js';

const NET_ROLES = [
  ['aggressor', '施扰网'], ['victim', '受扰网'], ['ground', '共地网'],
];
const WAVE_GROUPS = [
  ['PWM 激励', ['swing_V', 'current_A', 'frequency_kHz', 'duty_pct']],
  ['边沿与采样', ['rise_ns', 'fall_ns', 'current_rise_ns', 'current_fall_ns', 'delay_ns', 'sample_ns']],
  ['耦合与负载', ['cm_pF', 'mutual_nH', 'transfer_mOhm', 'receiver_ohm', 'input_pF', 'limit_mV']],
];
const fmt = (value, unit, digits) => finite(value) ? formatValue(value, digits) + ' ' + unit : '—';
const emptyChoice = '尚未选择';

// Only a signed, solved segment of this exact request can replace both inputs.
export function segmentCoupling(cfg, extraction, segment) {
  const p = segment?.parasitics;
  if (!cfg.reference || cfg.stack_confirmed !== true || !finite(cfg.er) || cfg.er < 1 || cfg.er > 30 ||
      ![1, -1].includes(cfg.direction) || extraction?.scope !== 'individual_segments' ||
      extraction.aggressor !== cfg.aggressor || extraction.victim !== cfg.victim ||
      extraction.reference !== cfg.reference || !Number.isInteger(extraction.section_index) ||
      extraction.section_index !== cfg.section_index || extraction.segments?.[cfg.section_index] !== segment ||
      segment?.grade !== 'uniform' || segment.restricted !== false || segment.reference_continuous !== true ||
      p?.status !== 'estimated' || p.detail?.er !== cfg.er || p.detail.direction !== cfg.direction ||
      !finite(p.cm_pF) || p.cm_pF <= 0 || !finite(p.m_nH) || cfg.direction * p.m_nH <= 0 ||
      p.m_abs_nH !== Math.abs(p.m_nH)) return null;
  return { cm_pF: p.cm_pF, mutual_nH: p.m_nH };
}

function traceWidth(segment, side) {
  const width = segment['width_' + side + '_mm'];
  const nominal = segment['nominal_width_' + side + '_mm'];
  if (finite(width)) return fmt(width, 'mm', 5);
  if (finite(nominal)) return '标称 ' + fmt(nominal, 'mm', 5) + ' · 截面变化';
  const kind = segment['source_' + side]?.kind;
  return ({ region: '铺铜', flash: '焊盘', ambiguous: '多种铜形' })[kind] || '未核实';
}

export function releaseSegmentFields(source, controls, edited) {
  if (!source) return null;
  // Editing one quantity transfers ownership of just that field to the user.
  if (edited) {
    const fields = source.fields.filter(key => key !== edited);
    return fields.length ? { ...source, fields } : null;
  }
  for (const key of source.fields) controls[key].value = source.previous[key];
  return null;
}

function numericField([id, label, unit, value, minimum, maximum]) {
  return '<label class="si-field"><span>' + label + ' <small>' + unit + '</small></span>' +
    '<input type="number" step="any" required name="' + id + '" value="' + value + '"' +
    (minimum === undefined ? '' : ' min="' + minimum + '"') +
    (maximum === undefined ? '' : ' max="' + maximum + '"') + '></label>';
}
function tabButton(id, label) {
  return '<button type="button" role="tab" id="si-tab-' + id + '" aria-controls="si-view-' + id +
    '" aria-selected="false" data-tab="' + id + '">' + label + '</button>';
}
function netField([role, label]) {
  return '<div class="si-select-row"><label class="si-field"><span><i class="si-dot si-' + role +
    '"></i>' + label + '</span><select id="si-net-' + role + '" data-net="' + role +
    '"></select></label><button type="button" class="si-button si-locate" data-locate="' + role +
    '" aria-label="定位' + label + '">定位</button></div>';
}
function pinField([role, label]) {
  return '<label class="si-field"><span>' + label + '</span><select id="si-port-' + role +
    '" data-port="' + role + '"></select></label>';
}

function buildDialog() {
  const dialog = document.createElement('dialog');
  dialog.className = 'cae-modal si-modal';
  dialog.setAttribute('aria-labelledby', 'si-title');
  dialog.innerHTML =
    '<header class="si-header">' +
      '<div><h2 id="si-title">信号完整性</h2><p>PWM 大电流对弱信号的耦合筛查</p></div>' +
      '<div class="si-control-group">' +
        '<button type="button" id="si-cancel" class="si-button" hidden>取消求解</button>' +
        '<button type="button" id="si-close" class="si-button si-close" aria-label="关闭">×</button>' +
      '</div>' +
    '</header>' +
    '<nav class="si-tabs" role="tablist" aria-label="信号完整性分析">' +
      tabButton('board', '板上分析') + tabButton('transient', '板图瞬态') + tabButton('wave', '耦合瞬态') + tabButton('multi', '多路瞬态') + '</nav>' +
    '<section id="si-view-board" class="si-pane si-board-layout" role="tabpanel" aria-labelledby="si-tab-board" hidden>' +
      '<section class="si-panel si-board-panel" aria-label="交互板图">' +
        '<div class="si-panel-head"><h3>PCB 选网与定位</h3>' +
          '<div class="si-control-group"><button class="si-button" type="button" id="si-inspect">读取当前板</button>' +
          '<button class="si-button si-primary" type="button" id="si-open-screen">多网筛查</button></div></div>' +
        '<div class="si-map-tools">' +
          '<label>铜层 <select id="si-layer" aria-label="板图铜层"></select></label>' +
          '<label>点选 <select id="si-pick" aria-label="板图点选目标">' +
            NET_ROLES.concat([['screen-victim', '加入筛查 · 接收脚'], ['screen-source', '加入筛查 · 施扰源']], GROUND_ROLES).map(([id, label]) =>
              '<option value="' + id + '">' + label + '</option>').join('') +
          '</select></label>' +
          '<div class="si-control-group" aria-label="板图缩放">' +
            '<button type="button" class="si-button" id="si-board-in" aria-label="放大板图">＋</button>' +
            '<button type="button" class="si-button" id="si-board-out" aria-label="缩小板图">−</button>' +
            '<button type="button" class="si-button" id="si-board-fit">适合窗口</button>' +
          '</div>' +
        '</div>' +
        '<div class="si-map-stage"><canvas id="si-board-canvas" aria-label="PCB 铜面、网名焊盘和端口定位"></canvas>' +
          '<div class="si-overlay" id="si-board-empty"></div></div>' +
        '<div class="si-map-foot"><span>滚轮缩放，拖动平移。</span><span id="si-board-coordinate"></span></div>' +
        '<div class="si-notice" id="si-inspect-status" role="status"></div><div id="si-inspect-warnings"></div>' +
      '</section>' +
      '<div class="si-board-options">' +
        '<section class="si-panel" aria-labelledby="si-pair-heading">' +
          '<div class="si-panel-head"><h3 id="si-pair-heading">线网几何风险</h3></div>' +
          '<div id="si-screen-origin"></div>' +
          NET_ROLES.slice(0, 2).map(netField).join('') +
          '<div class="si-fields">' +
            '<label class="si-field"><span>近邻距离 <small>mm</small></span>' +
            '<input id="si-distance" type="number" step="any" min="0.00001" max="50" value="1.5" required></label>' +
            '<label class="si-field"><span>相邻层参考网</span><select id="si-reference"></select></label>' +
          '</div>' +
          '<details class="si-section-options" id="si-section-options"><summary id="si-section-title">局部互容与互感</summary>' +
            '<p id="si-stack-preview" class="si-help"></p>' +
            '<div class="si-fields"><label class="si-field"><span>相对介电常数 Dk</span>' +
              '<input id="si-er" type="number" min="1" max="30" step="any" placeholder="按目标频段填写"></label>' +
              '<label class="si-field"><span>两支路正向</span><select id="si-direction">' +
                '<option value="">未知 · 只看幅值</option><option value="1">同向 · +M</option>' +
                '<option value="-1">反向 · −M</option></select></label></div>' +
            '<label class="si-check"><input type="checkbox" id="si-stack-confirmed">已核实叠层、相邻参考面与适用的 Dk</label>' +
            '<p class="si-help">先检查网对。Dk 和正向仅用于当前平行段，按回路选极性，勿按绘图方向推断。</p>' +
          '</details>' +
          '<div class="si-action"><button type="button" class="si-button si-primary" id="si-pair">检查选中网对</button></div>' +
          '<p class="si-help">可先定位平行段和间隙内的铜，再核实材料与回路后重新检查。</p>' +
          '<div id="si-pair-status" class="si-notice" role="status"></div><div id="si-pair-output"></div>' +
        '</section>' +
        '<section class="si-panel" aria-labelledby="si-ground-heading">' +
          '<div class="si-panel-head"><h3 id="si-ground-heading">共地转移电阻</h3></div>' +
          netField(NET_ROLES[2]) +
          '<form id="si-ground-form">' +
            '<div class="si-fields">' + GROUND_ROLES.map(pinField).join('') + '</div>' +
            '<p class="si-help">出入口承载驱动电流。高阻探针读 + 端相对 − 端的地电位差。可从下拉选焊盘，或在板图点选铜面。</p>' +
            '<div class="si-fields">' +
              numericField(['current_A', '驱动电流', 'A', 5]) +
              numericField(['temperature_C', '铜温', '°C', 20, -50, 200]) +
              numericField(['mesh_mm', '网格尺寸', 'mm', 1, 0.25, 3]) +
              numericField(['contact_mm', '接触直径', 'mm', 0.4, 0.05, 5]) +
            '</div><div class="si-action"><button class="si-button si-primary" id="si-ground">求解共地</button></div>' +
          '</form><div id="si-ground-status" class="si-notice" role="status"></div><div id="si-ground-output"></div>' +
        '</section>' +
      '</div>' +
      '<div class="si-board-matrices" id="si-matrices" hidden>' +
        '<div class="si-control-group"><button type="button" class="si-button" id="si-back-map">← 返回板图</button>' +
          '<button type="button" class="si-button" id="si-matrix-screen">网对筛查</button>' +
          '<button type="button" class="si-button" id="si-matrix-returns">共地矩阵</button></div>' +
        '<div class="si-screen-layout" id="si-screen-pane"></div>' +
        '<div class="si-screen-layout" id="si-returns-pane" hidden></div>' +
      '</div>' +
    '</section>' +
    '<section id="si-view-transient" class="si-pane si-board-layout" role="tabpanel" aria-labelledby="si-tab-transient" hidden></section>' +
    '<section id="si-view-wave" class="si-pane si-wave-layout" role="tabpanel" aria-labelledby="si-tab-wave" hidden>' +
      '<form id="si-wave-form" class="si-panel si-wave-form" aria-labelledby="si-wave-heading">' +
        '<div class="si-panel-head"><h3 id="si-wave-heading">耦合参数</h3>' +
          '<button type="button" class="si-button" id="si-wave-defaults">恢复示例</button></div>' +
        '<p class="si-help">初值是演示参数。互容与互感可从板上分析带入，也可手动输入。</p>' +
        '<div id="si-segment-origin" class="si-segment-origin" hidden>' +
          '<p id="si-segment-label"></p>' +
          '<label class="si-check"><input type="checkbox" id="si-drive-confirmed" disabled required>' +
            '已核对实际支路的电压、电流跳变、回流与接收负载</label></div>' +
        WAVE_GROUPS.map(([label, keys]) =>
          '<fieldset><legend>' + label + '</legend><div class="si-fields">' +
            keys.map(key => numericField(WAVE_FIELDS.find(field => field[0] === key))).join('') +
          '</div></fieldset>').join('') +
        '<label class="si-check"><input type="checkbox" name="periodic" checked>周期稳态</label>' +
        '<fieldset class="si-filter"><legend>接收端 RC / π 型滤波对比</legend>' +
          '<label class="si-check"><input type="checkbox" name="filter_enabled">显示滤波前后对照</label>' +
          '<div id="si-filter-fields" hidden><div class="si-fields">' + FILTER_FIELDS.map(numericField).join('') +
          '<label class="si-field"><span>Cf 位置</span><select name="filter_cap_side">' +
          '<option value="input">B · 接收侧</option><option value="source">A · 源侧</option>' +
          '</select></label></div>' +
          '<p class="si-help si-filter-topology">信号源 → 源内阻 → A → Rf → B（接收端）</p>' +
          '<p class="si-help">Cin 固定在 B。另一侧电容填 0 可试算单侧 RC，两侧都接电容可试算 C-R-C π 型。Rf 为零时两节点合并。互容占比 100% 表示全部在 A，0% 表示全部在 B。</p></div>' +
        '</fieldset>' +
        '<div class="si-action"><button class="si-button si-primary" id="si-wave-run">计算瞬态</button></div>' +
        '<div id="si-wave-status" class="si-notice" role="status"></div>' +
      '</form>' +
      '<section class="si-panel si-wave-panel" aria-labelledby="si-chart-heading">' +
        '<div class="si-panel-head"><h3 id="si-chart-heading">接收端电压</h3></div>' +
        '<div class="si-wave-tools">' +
          '<div class="si-control-group" aria-label="时间窗口">' +
            '<button type="button" class="si-button" data-window="rise" aria-pressed="true">上升沿</button>' +
            '<button type="button" class="si-button" data-window="fall" aria-pressed="false">下降沿</button>' +
            '<button type="button" class="si-button" data-window="cycle" aria-pressed="false">全周期</button>' +
            '<button type="button" class="si-button" id="si-wave-tail" aria-pressed="false">沿后衰减</button>' +
          '</div><div class="si-control-group" aria-label="波形缩放">' +
            '<button type="button" class="si-button" id="si-wave-in" aria-label="放大波形">＋</button>' +
            '<button type="button" class="si-button" id="si-wave-out" aria-label="缩小波形">−</button>' +
          '</div>' +
        '</div>' +
        '<div class="si-wave-stage"><canvas id="si-wave-canvas" aria-label="接收端合计和三项耦合电压随时间变化"></canvas>' +
        '<div class="si-overlay" id="si-wave-empty">运行瞬态以查看上升沿、下降沿和整个 PWM 周期。</div></div>' +
        '<div class="si-series" aria-label="波形曲线">' + CHART_SERIES.map(([key, label, color]) =>
          '<label' + (key === 'baseline_mV' ? ' id="si-baseline-series" hidden' : '') +
          '><input type="checkbox" data-series="' + key + '" checked><i class="si-dot" style="--dot:' + color +
          '"></i>' + label + '</label>').join('') + '</div>' +
        '<div id="si-wave-cursor" class="si-wave-cursor"></div>' +
        '<div id="si-wave-output" aria-live="polite"></div>' +
      '</section>' +
    '</section>' +
    '<section id="si-view-multi" class="si-pane si-multi-layout" role="tabpanel" aria-labelledby="si-tab-multi" hidden></section>';
  return dialog;
}

function fillSelect(select, rows, value) {
  select.replaceChildren(...rows.map(([id, text]) => new Option(text, id, false, value === String(id))));
}

function metrics(target, entries) {
  const list = document.createElement('dl');
  list.className = 'si-metrics';
  for (const [label, value, tone] of entries) {
    const cell = document.createElement('div');
    const term = document.createElement('dt');
    const def = document.createElement('dd');
    term.textContent = label;
    def.textContent = value;
    if (tone) cell.dataset.tone = tone;
    cell.append(term, def);
    list.append(cell);
  }
  target.append(list);
}

function appendWarning(target, messages) {
  const warnings = Array.isArray(messages) ? messages.filter(message => typeof message === 'string' && message) : [];
  if (!warnings.length) return;
  const list = document.createElement('ul');
  list.className = 'si-warnings';
  for (const message of warnings) {
    const item = document.createElement('li');
    item.textContent = message;
    list.append(item);
  }
  target.append(list);
}

function actionButton(title, callback) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'si-button';
  button.textContent = title;
  button.addEventListener('click', callback);
  return button;
}

function renderTable(container, headings, rows) {
  const table = document.createElement('table');
  table.className = 'si-results-table';
  const header = table.createTHead().insertRow();
  for (const title of headings) {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = title;
    header.append(th);
  }
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) {
      const cell = row.insertCell();
      if (typeof value === 'string') cell.textContent = value;
      else cell.append(value);
    }
  }
  container.append(table);
}

export function initSignalIntegrity({ button, request, getBoard, getProject, hasBoard, cancel, onDraftChange, onSave }) {
  const dialog = buildDialog();
  document.body.append(dialog);
  prepareDialog(dialog);
  const find = selector => dialog.querySelector(selector);
  const list = selector => [...dialog.querySelectorAll(selector)];
  const id = value => find('#si-' + value);
  const boardCanvas = id('board-canvas');
  const plotCanvas = id('wave-canvas');
  const boardPainter = createBoardPainter(boardCanvas);
  const waveForm = id('wave-form');
  const groundForm = id('ground-form');
  const activeSeries = new Set(CHART_SERIES.map(([key]) => key));
  const generation = { inspect: 0, pair: 0, ground: 0, wave: 0, multi: 0, highlight: 0,
    screen: 0, returns: 0, field: 0, transient: 0 };
  let working = null;
  let reloadBoard = false;
  let configured = false, pendingBoard = null, restoring = false, summary = '', stale = false;
  let localField = {};
  const description = find('.si-header p');
  const subtitle = description.textContent;
  description.setAttribute('role', 'status');
  let noticeTimer;
  function showSummary() {
    clearTimeout(noticeTimer);
    description.textContent = summary ? (stale ? '参数已变更 · 上次分析 ' : '上次分析 · ') + summary : subtitle;
  }
  function quiet(action) {
    const previous = restoring;
    restoring = true;
    try { return action(); } finally { restoring = previous; }
  }
  function edited() {
    if (restoring) return;
    configured = true;
    stale = Boolean(summary);
    showSummary();
    onDraftChange?.();
  }
  const state = {
    tab: null, board: null, layer: 0, camera: null,
    selection: { aggressor: '', victim: '', ground: '' },
    ports: {}, copperPoints: {}, supplemental: [],
    pair: null, closest: null, overlay: null, ground: null,
    wave: null, waveConfig: null, waveWindow: 'rise', range: null, cursor: null, showTail: false,
    transferApplied: false, segmentSource: null, sectionIndex: null, refreshSection: null,
  };
  const multi = initSignalMulti({
    pane: id('view-multi'),
    run: (config, receive) => solve('multi', config, receive),
    onEdit() {
      if (working?.kind === 'multi') cancelWork();
      setStatus('multi');
      edited();
    },
  });
  function discard(kind) {
    if (working?.kind === kind) cancelWork();
    else generation[kind]++;
    setStatus(kind);
  }
  function matrixMode(mode) {
    find('#si-view-board > .si-board-options').hidden = Boolean(mode);
    if (state.tab !== 'transient') map.hidden = Boolean(mode);
    id('matrices').hidden = !mode;
    for (const name of ['screen', 'returns']) {
      id(name + '-pane').hidden = name !== mode;
      id('matrix-' + name).setAttribute('aria-pressed', String(name === mode));
    }
    if (!mode) drawBoard();
  }
  function screenChanged(kind) {
    discard(kind);
    if (kind === 'screen' && id('screen-origin').childElementCount) invalidate('pair');
    edited();
  }
  async function bringToMulti(data, statusKey) {
    if (working) return;
    try {
      const apply = { board_caps: multi.applyBoard, loop: multi.applyLoop, returns: multi.applyReturns }[data.action];
      if (await apply(data)) setTab('multi');
    } catch (error) {
      setStatus(statusKey, error.message, 'error');
    }
  }
  const screen = initScreen({
    transfer: data => bringToMulti(data, 'screen'),
    pane: id('screen-pane'), run: solve, changed: screenChanged, openPair: openScreenPair,
    pick(role) {
      matrixMode(null);
      id('pick').value = 'screen-' + role;
      setStatus('inspect', '在板图点选后加入清单，点击「多网筛查」查看或移除。');
    },
    locate(pin, net) {
      matrixMode(null);
      state.closest = null;
      const { x, y } = pin;
      state.overlay = { layer: pin.layer, rings: [], label: net + ' · ' + pin.id,
        lines: [[[x-.15,y], [x+.15,y]], [[x,y-.15], [x,y+.15]]] };
      switchLayer(pin.layer);
      focusBounds([pin.x-.8, pin.y-.8, pin.x+.8, pin.y+.8]);
      setStatus('inspect', net + ' · ' + pin.id + ' · ' + layerLabel(pin.layer));
    },
    onCount(a, b) { id('open-screen').textContent = '多网筛查' + (a || b ? ' · ' + a + ' × ' + b : ''); },
  });
  const returns = initReturns({ pane: id('returns-pane'), run: solve, changed: screenChanged,
    transfer: data => bringToMulti(data, 'returns') });
  id('open-screen').onclick = id('matrix-screen').onclick = () => matrixMode('screen');
  id('matrix-returns').onclick = () => matrixMode('returns');
  id('back-map').onclick = () => matrixMode(null);

  const map = find('.si-board-panel');
  const transient = createBoardTransient({
    pane: id('view-transient'), map, getProject, edit: edited, redraw: drawBoard,
    run: (config, receive) => solve('transient', config, receive),
    locate(points) {
      if (!points.length) return;
      switchLayer(points[0].layer);
      const xs = points.map(p => p.x), ys = points.map(p => p.y);
      focusBounds([Math.min(...xs) - .5, Math.min(...ys) - .5, Math.max(...xs) + .5, Math.max(...ys) + .5]);
    },
    showNets(names) {
      const missing = names.filter(n => !highlightCache.some(item => item.net === n));
      if (!missing.length || working || !state.board) return;
      solve('highlight', { action: 'inspect', highlight_nets: names }, data => {
        state.supplemental = data.highlights ?? [];
        refreshHighlights();
        if (!state.supplemental.length) setStatus('inspect', '选中铜网轮廓过大，仅显示焊盘。点选和求解使用完整铜面。', 'warn');
        drawBoard();
      });
    },
  });
  for (const panel of [waveForm, find('.si-multi-form')]) {
    const link = actionButton('从当前板计算', () => setTab('transient'));
    link.classList.add('si-primary');
    panel.querySelector('.si-panel-head').append(link);
  }
  const haveBoard = () => hasBoard?.() !== false;
  const layerLabel = index => {
    if (!Number.isInteger(index) || index < 0) return '—';
    const side = index === 0 ? '顶层' : index === state.board?.layers?.length - 1 ? '底层' : '内层';
    return 'L' + (index + 1) + ' · ' + side;
  };
  const layerName = index => state.board?.layers?.[index] ?? '';
  function layerInfo(...indices) {
    const span = document.createElement('span');
    span.textContent = indices.map(layerLabel).join(' / ');
    span.title = indices.map(layerName).filter(Boolean).join(' / ');
    return span;
  }
  const nets = () => state.board?.nets ?? [];
  const getNet = name => nets().find(net => net.name === name);
  let highlightCache = [];
  function refreshHighlights() {
    const layerNets = new Map();
    for (const item of [...(state.board?.highlights ?? []), ...state.supplemental, ...(state.pair?.highlights ?? [])]) {
      layerNets.set(item.net + '\x00' + item.layer, item);
    }
    highlightCache = [...layerNets.values()];
  }

  function setStatus(key, text = '', tone = '') {
    const status = id(key + '-status');
    if (!status) return;
    status.textContent = text;
    status.dataset.tone = tone;
  }

  function setTab(tab) {
    state.tab = tab;
    for (const node of list('[data-tab]')) {
      const current = node.dataset.tab === tab;
      node.setAttribute('aria-selected', String(current));
      node.tabIndex = current ? 0 : -1;
    }
    const picking = tab === 'transient';
    const mapHome = id(picking ? 'view-transient' : 'view-board');
    if (map.parentElement !== mapHome) mapHome.prepend(map);
    map.hidden = !picking && !id('matrices').hidden;
    id('view-transient').hidden = !picking;
    id('view-board').hidden = tab !== 'board';
    transient.activate(picking, state.selection);
    id('view-wave').hidden = tab !== 'wave';
    id('view-multi').hidden = tab !== 'multi';
    paintVisible();
  }

  function paintVisible() {
    if (!dialog.open) return;
    if (state.tab === 'transient') {
      drawBoard();
      transient.paint();
    } else if (state.tab === 'board') drawBoard();
    else if (state.tab === 'wave') drawWave();
    else multi.paint();
  }

  function switchLayer(layer) {
    if (!Number.isInteger(layer) || layer < 0 || layer >= (state.board?.layers?.length ?? 0)) return;
    state.layer = layer;
    id('layer').value = String(layer);
    id('layer').title = layerName(layer);
    drawBoard();
  }

  function fitBoard() {
    if (!state.board) return;
    state.camera = { x: state.board.width_mm / 2, y: state.board.height_mm / 2, zoom: 1 };
    drawBoard();
  }

  function contactPositions() {
    const pins = getNet(state.selection.ground)?.pins ?? [];
    return GROUND_ROLES.flatMap(([role]) => {
      const selected = state.ports[role];
      const point = selected === '@point' ? state.copperPoints[role] : pins.find(pin => pin.id === selected);
      if (!point) return [];
      const label = { source: '入口', sink: '出口', positive: '+', negative: '−' }[role];
      return [{ role, label, point }];
    });
  }

  function drawBoard() {
    if (map.hidden || !['transient', 'board'].includes(state.tab)) return;
    const preview = getBoard?.();
    const view = state.tab === 'transient' ? transient.drawing() : { contacts: contactPositions() };
    boardPainter({ ...state, ...view, preview, highlights: highlightCache });
  }

  function renderBoardControls() {
    const board = state.board;
    const choices = nets().map(net => [net.name, net.name]);
    const canInspect = haveBoard();
    id('inspect').disabled = Boolean(working) || !canInspect;
    id('open-screen').disabled = !board;
    screen.busy(Boolean(working));
    returns.busy(Boolean(working));
    id('board-empty').hidden = Boolean(board);
    id('board-empty').textContent = working?.kind === 'inspect' ? '正在读取当前板…' :
      canInspect ? '读取当前板以显示铜层与可信网。' : '尚未导入 PCB。可切换到「耦合瞬态」直接试算。';
    for (const control of ['layer', 'pick', 'board-in', 'board-out', 'board-fit']) id(control).disabled = !board;
    fillSelect(id('layer'), board?.layers.map((_, index) => [index, layerLabel(index)]) ?? [], String(state.layer));
    for (const option of id('layer').options) option.title = layerName(Number(option.value));
    id('layer').title = layerName(state.layer);
    for (const [role] of NET_ROLES) {
      const control = id('net-' + role);
      const original = state.selection[role];
      fillSelect(control, [['', emptyChoice], ...choices], original);
      control.disabled = !choices.length;
      find('[data-locate="' + role + '"]').disabled = !getNet(original);
    }
    const reference = id('reference');
    const candidates = choices.filter(([name]) => name !== state.selection.aggressor && name !== state.selection.victim);
    const previous = reference.value;
    fillSelect(reference, [['', '不检查参考覆盖'], ...candidates], previous);
    reference.disabled = !candidates.length;
    id('distance').disabled = !choices.length;

    const ground = getNet(state.selection.ground);
    for (const [role] of GROUND_ROLES) {
      const point = state.copperPoints[role];
      const options = (ground?.pins ?? []).map(pin => [pin.id, pin.id + ' · L' + (pin.layer + 1)]);
      if (point) options.push(['@point', '铜面 · L' + (point.layer + 1) + ' · ' +
        formatValue(point.x, 2) + ', ' + formatValue(point.y, 2)]);
      const control = id('port-' + role);
      fillSelect(control, [['', emptyChoice], ...options], state.ports[role] ?? '');
      control.disabled = !ground;
    }
    id('pair').disabled = Boolean(working) || !state.selection.aggressor || !state.selection.victim ||
      state.selection.aggressor === state.selection.victim;
    id('ground').disabled = Boolean(working) || !ground || !GROUND_ROLES.every(([role]) =>
      portValue(state.ports[role], state.copperPoints[role]));
    transient.setBusy(Boolean(working));
    id('wave-run').disabled = Boolean(working);
    id('multi-run').disabled = Boolean(working);
    if (id('save-project')) id('save-project').disabled = Boolean(working);
    id('cancel').hidden = !working;
    drawBoard();
  }

  function resetSection() {
    discard('field');
    releaseSegment();
    localField = {};
    state.sectionIndex = null;
    state.refreshSection = null;
    id('er').value = '';
    id('direction').value = '';
    id('stack-confirmed').checked = false;
    id('section-title').textContent = '局部互容与互感';
    for (const key of ['er', 'direction', 'stack-confirmed']) id(key).disabled = true;
  }

  function clearBoard() {
    id('screen-origin').replaceChildren();
    matrixMode(null);
    screen.reset(null);
    returns.reset(null);
    transient.reset(null);
    resetSection();
    // Rereading the current board must withdraw an applied ground result
    // and its waveform just as changing a port would. Manual entries survive.
    invalidate('ground');
    for (const key of ['inspect', 'pair', 'highlight']) generation[key]++;
    Object.assign(state, {
      board: null, camera: null, layer: 0, supplemental: [], pair: null, closest: null, overlay: null,
      selection: { aggressor: '', victim: '', ground: '' }, ports: {}, copperPoints: {},
    });
    id('board-coordinate').textContent = '';
    id('pick').value = 'aggressor';
    id('distance').value = '1.5';
    const project = getProject?.();
    const thicknesses = values => Array.isArray(values) && values.length ? values.join(' / ') : '未填';
    id('stack-preview').textContent = '铜厚 ' + thicknesses(project?.cu) +
      ' µm · 介质厚度 ' + thicknesses(project?.gaps) + ' mm';
    for (const key of ['inspect', 'pair']) setStatus(key);
    for (const node of ['inspect-warnings', 'pair-output']) id(node).replaceChildren();
    refreshHighlights();
    multi.refreshNets([]);
    renderBoardControls();
  }

  function cancelWork() {
    if (!working || generation[working.kind] !== working.token) return;
    generation[working.kind]++;
    setStatus(working.statusKey, '已取消当前请求。');
    cancel?.();
  }

  function maybeInspect() {
    if (reloadBoard && dialog.open && haveBoard() && !working) {
      reloadBoard = false;
      inspect();
    }
  }

  async function solve(kind, config, receive) {
    if (working) return;
    const token = ++generation[kind];
    const statusKey = kind === 'highlight' ? 'inspect' : kind;
    working = { kind, token, statusKey };
    setStatus(statusKey, ({board_pick: '核对当前层的铜面和焊盘…',
      board_transient: '提取互容、互感与转移电阻，计算受扰波形…', board_caps: '计算全板互容与网格敏感性…', loop: '计算有向闭合回路互感…'})[config.action] || ({
      inspect: '读取铜层和网表…', pair: '分析铜边间距和覆盖…', ground: '求解共地回路…',
      wave: '计算周期波形…', multi: '计算各受扰端波形…', highlight: '读取参考网铜面…',
      screen: '筛查铜网与接收脚…', returns: '计算单位回流响应…', field: '计算局部电场灵敏度…',
    })[kind]);
    renderBoardControls();
    try {
      const result = await request(config);
      if (token !== generation[kind]) return;
      if (!result || typeof result !== 'object') throw new Error('求解器未返回有效结果。');
      setStatus(statusKey);
      receive(result);
      const text = signalSummary(config, result);
      if (text && token === generation[kind]) {
        configured = true;
        summary = text.slice(0, 150);
        stale = false;
        showSummary();
        onDraftChange?.();
      }
    } catch (error) {
      if (token === generation[kind]) setStatus(statusKey, error?.message || '求解请求失败，请重试。', 'error');
    } finally {
      working = null;
      renderBoardControls();
      maybeInspect();
    }
  }

  function inspect() {
    if (working || !haveBoard()) return;
    if (state.board) {
      pendingBoard = configured ? boardDraft() : null;
      quiet(clearBoard);
    }
    return solve('inspect', { action: 'inspect' }, data => {
      if (!(data.width_mm > 0 && data.height_mm > 0) || !Array.isArray(data.layers) || !data.layers.length) {
        throw new Error('没有可显示的铜层。请检查 Gerber 配置。');
      }
      state.board = data;
      refreshHighlights();
      fitBoard();
      setStatus('inspect', nets().length
        ? '已读取 ' + data.layers.length + ' 层、' + nets().length + ' 个可信网。'
        : '未识别可信网名。请导入同版 Gerber X2 焊盘属性或含 FlyingProbeTesting.json 的 Gerber ZIP。', nets().length ? '' : 'warn');
      appendWarning(id('inspect-warnings'), data.warnings);
      quiet(() => {
        screen.reset(data);
        returns.reset(data);
        multi.refreshNets(nets());
        if (!pendingBoard) transient.reset(data);
        if (pendingBoard) {
          restoreBoard(pendingBoard);
          pendingBoard = null;
        }
      });
    });
  }

  function invalidate(kind) {
    if (working?.kind === kind) cancelWork();
    else generation[kind]++;
    setStatus(kind);
    id(kind + '-output').replaceChildren();
    state[kind] = null;
    if (kind === 'pair') {
      id('screen-origin').replaceChildren();
      resetSection();
      state.closest = null;
      state.overlay = null;
      refreshHighlights();
      drawBoard();
    }
    if (kind === 'ground' && state.transferApplied) {
      setGroundTransfer(null);
      setStatus('wave', '共地设置已改变，先前带入的转移电阻已重置为演示值。', 'warn');
    }
    if (kind === 'wave') {
      state.range = null;
      state.cursor = null;
      drawWave();
    }
  }

  function loadGroundHighlight(net) {
    if (working || !net || highlightCache.some(item => item.net === net)) return;
    solve('highlight', { action: 'inspect', highlight_nets: [net] }, data => {
      if (state.selection.ground !== net) return;
      state.supplemental = data.highlights ?? [];
      refreshHighlights();
      if (!state.supplemental.length) setStatus('inspect', '参考网铜面不可用。可使用焊盘下拉列表。', 'warn');
      drawBoard();
    });
  }

  function setNet(role, net) {
    if (net === state.selection[role]) return;
    state.selection[role] = net;
    if (role === 'ground') {
      state.ports = {};
      state.copperPoints = {};
      state.supplemental = [];
      refreshHighlights();
      invalidate('ground');
      loadGroundHighlight(net);
    } else {
      invalidate('pair');
    }
    if (net && !getNet(net)?.layers?.includes(state.layer)) switchLayer(getNet(net)?.layers?.[0]);
    renderBoardControls();
    edited();
  }

  function openScreenPair(cfg, cell) {
    if (working) return;
    matrixMode(null);
    invalidate('pair');
    setNet('aggressor', cell.aggressor);
    setNet('victim', cell.victim);
    id('reference').value = cfg.reference;
    id('distance').value = String(cfg.distance_mm);
    edited();
    id('pick').value = 'aggressor';
    const origin = id('screen-origin');
    const note = document.createElement('details');
    note.className = 'si-chain';
    const label = document.createElement('summary');
    label.textContent = cell.aggressor + ' → ' + cell.victim + ' · 筛查证据与缺项';
    note.append(label);
    appendWarning(note, cellEvidence(cell));
    origin.append(actionButton('← 返回矩阵', () => matrixMode('screen')), note);
    find('.si-board-options').scrollTop = 0;
    id('pair').click();
  }

  function setPort(role, value, location) {
    state.ports[role] = value;
    if (location) state.copperPoints[role] = location;
    invalidate('ground');
    renderBoardControls();
    edited();
  }

  function locateNet(role) {
    const net = getNet(state.selection[role]);
    if (!net || !state.board) return;
    if (!net.layers?.includes(state.layer)) switchLayer(net.layers?.[0]);
    const bounds = netBounds(state.layer, net, highlightCache);
    if (!bounds) return;
    focusBounds(bounds);
  }

  function focusBounds(bounds) {
    const [x0, y0, x1, y1] = bounds;
    const base = boardTransform(boardCanvas.clientWidth, boardCanvas.clientHeight,
      state.board.width_mm, state.board.height_mm, { ...state.camera, zoom: 1 }).scale;
    const scale = Math.min(
      boardCanvas.clientWidth / Math.max(x1 - x0, 0.7),
      boardCanvas.clientHeight / Math.max(y1 - y0, 0.7),
    ) * 0.70;
    state.camera = { x: (x0 + x1) / 2, y: (y0 + y1) / 2, zoom: clamp(scale / base, 1, 72) };
    drawBoard();
  }

  function locateGap(detail) {
    switchLayer(detail.layer);
    if (detail.points_mm?.length !== 2) return;
    const [[ax, ay], [bx, by]] = detail.points_mm;
    state.camera.x = (ax + bx) / 2;
    state.camera.y = (ay + by) / 2;
    state.camera.zoom = clamp(Math.min(state.board.width_mm, state.board.height_mm) /
      Math.max(Math.hypot(ax - bx, ay - by) * 3, 1.5), 1, 60);
    state.closest = detail;
    state.overlay = null;
    drawBoard();
  }

  function showGeometry(layer, rings, lines, label) {
    state.overlay = { layer, rings, lines, label };
    state.closest = null;
    switchLayer(layer);
    const bounds = [Infinity, Infinity, -Infinity, -Infinity];
    for (const path of [...(rings ?? []), ...(lines ?? [])]) {
      for (const [x, y] of path) {
        bounds[0] = Math.min(bounds[0], x);
        bounds[1] = Math.min(bounds[1], y);
        bounds[2] = Math.max(bounds[2], x);
        bounds[3] = Math.max(bounds[3], y);
      }
    }
    if (finite(bounds[0])) focusBounds(bounds);
    else fitBoard();
  }

  function copperCrossing(item) {
    const known = Object.entries(item.between ?? {}).map(([net, length]) => net + ' ' + fmt(length, 'mm', 4));
    if (item.unnamed_mm > 0) known.push('未确认铜面 ' + fmt(item.unnamed_mm, 'mm', 4));
    return known.join('、') || '—';
  }

  function showSegmentSource() {
    const source = state.segmentSource;
    id('segment-origin').hidden = !source;
    id('drive-confirmed').disabled = !source;
    id('drive-confirmed').checked = false;
    if (!source) return;
    const { config, segment, fields } = source;
    const label = fields.map(key => key === 'cm_pF' ? 'Cm' : 'M').join('、');
    id('segment-label').textContent = label + ' 来自 ' + config.aggressor + ' → ' + config.victim +
      '，第 ' + (config.section_index+1) + ' 段 · L' + (segment.layer + 1) + ' · ' +
      fmt(segment.length_mm, 'mm', 4) + '，参考 ' + config.reference + '。请使用该支路的实际跳变，勿套用整相电流。';
  }

  function releaseSegment() {
    if (!state.segmentSource) return;
    state.segmentSource = releaseSegmentFields(state.segmentSource, waveForm.elements);
    showSegmentSource();
    invalidate('wave');
    setStatus('wave', '板图或截面设置已改变，已撤回上次带入的局部估值。', 'warn');
  }

  function applySegment(config, extraction, segment) {
    if (working || extraction !== state.pair?.extraction || config.section_index !== state.sectionIndex) return;
    const values = segmentCoupling(config, extraction, segment);
    if (!values) return;
    releaseSegment();
    const controls = waveForm.elements;
    const previous = {};
    for (const [key, value] of Object.entries(values)) {
      previous[key] = controls[key].value;
      controls[key].value = String(value);
    }
    state.segmentSource = { config, segment, previous, fields: Object.keys(values) };
    showSegmentSource();
    invalidate('wave');
    setTab('wave');
    edited();
    waveForm.scrollTop = 0;
    setStatus('wave', '已带入单段 Cm 和带符号互感。请按实际电路填写激励、共地、负载和采样参数。', 'warn');
  }

  function renderSegments(output, data, cfg) {
    const x = data.extraction;
    if (!x || x.aggressor !== cfg.aggressor || x.victim !== cfg.victim ||
        (x.reference || '') !== cfg.reference || !Array.isArray(x.segments)) {
      appendWarning(output, ['未取得当前网对的局部截面结果。']);
      return;
    }
    const extra = (x.warnings ?? []).filter(warning => !data.warnings?.includes(warning));
    if (!x.segments.length) {
      appendWarning(output, extra.length ? extra : ['近邻范围内无可核实的平行段。']);
      return;
    }
    const block = document.createElement('details');
    block.className = 'si-sections';
    block.open = true;
    const summary = document.createElement('summary');
    summary.textContent = '局部平行段 · ' + x.segments.length + ' 段';
    const row = document.createElement('div');
    row.className = 'si-select-row';
    const selector = document.createElement('select');
    selector.setAttribute('aria-label', '查看局部平行段');
    const first = Number.isInteger(x.section_index) && x.segments[x.section_index] ? x.section_index : 0;
    fillSelect(selector, x.segments.map((s, i) => [i, (i+1) + ' · L' + (s.layer+1) + ' · ' +
      fmt(s.length_mm, 'mm', 4) + ' · ' + (s.grade === 'uniform' ? '等截面' : '仅几何')]), String(first));
    const current = () => x.segments[selector.selectedIndex];
    const locate = actionButton('定位双边', () => {
      const s = current();
      showGeometry(s.layer, null, [s.a_edge_mm, s.b_edge_mm], '同层平行铜边');
    });
    row.append(selector, locate);
    const detail = document.createElement('div');
    block.append(summary, row, detail);
    output.append(block);
    const percent = v => finite(v) ? fmt(100*v, '%', 2) : '未核实';
    function describe(dirty = false) {
      detail.replaceChildren();
      const s = current();
      const eligible = s.grade === 'uniform' && !s.restricted;
      state.sectionIndex = eligible ? selector.selectedIndex : null;
      for (const key of ['er', 'direction', 'stack-confirmed']) id(key).disabled = !eligible;
      id('section-title').textContent = '局部互容与互感' + (eligible ?
        ' · 第 ' + (state.sectionIndex+1) + ' 段 · L' + (s.layer+1) + ' / L' + (s.reference_layer+1) : '');
      const p = !dirty && eligible && state.sectionIndex === x.section_index ? s.parasitics : null;
      locate.disabled = !s.a_edge_mm?.length || !s.b_edge_mm?.length;
      metrics(detail, [
        ['平行边长', fmt(s.length_mm, 'mm', 5)], ['净间距', fmt(s.gap_mm, 'mm', 5)],
        ['施扰侧线宽', traceWidth(s, 'a')], ['受扰侧线宽', traceWidth(s, 'b')],
      ]);
      const text = message => {
        const line = document.createElement('p');
        line.textContent = message;
        detail.append(line);
      };
      const occupants = Object.entries(s.between ?? {}).map(([net, fraction]) => net + ' ' + percent(fraction));
      if (s.unnamed_fraction > 0) occupants.push('未标注铜 ' + percent(s.unnamed_fraction));
      if (occupants.length) text('间隙内同层铜面积占比 · ' + occupants.join('、'));
      if (Number.isInteger(s.reference_layer)) {
        text('L' + (s.reference_layer+1) + ' ' + x.reference + ' · 间隙覆盖 ' +
          percent(s.reference_gap_coverage) + ' · 含两侧余量 ' + percent(s.reference_coverage));
      }
      if (s.branch_groups_a?.length) {
        text('施扰线虚拟切开后的连通组（仅拓扑）');
        for (const group of s.branch_groups_a) {
          text((group.pins?.join('、') || '无已标注引脚') + ' · ' + group.holes + ' 孔');
        }
      }
      if (p?.status === 'estimated') {
        metrics(detail, [['局部互容 Cm', fmt(p.cm_pF, 'pF', 6)],
          [finite(p.m_nH) ? '带符号互感 M' : '互感幅值 |M|', fmt(p.m_nH ?? p.m_abs_nH, 'nH', 6)]]);
        text('估算置信度 ' + (p.confidence === 'medium' ? '中' : '低') +
          ' · 介厚 ' + fmt(p.detail?.height_mm, 'mm', 5) + ' · Dk ' + (p.detail?.er ?? '—'));
        if (segmentCoupling(cfg, x, s)) {
          detail.append(actionButton('将此段 Cm 和 M 带入单路瞬态', () => applySegment(cfg, x, s)));
        }
      } else if (eligible) {
        text('选定此段后，在上方「局部互容与互感」中核实材料和回路。');
      }
      if (eligible && p?.status !== 'estimated') {
        detail.append(actionButton('计算此段', () => {
          id('section-options').open = true;
          if (!id('er').value) id('er').focus();
          else if (!id('stack-confirmed').checked) id('stack-confirmed').focus();
          else id('pair').click();
        }));
      }
      appendWarning(detail, [...(s.reasons ?? []), ...(p?.missing ?? []), ...(p?.warnings ?? [])]);
      const status = document.createElement('div');
      status.id = 'si-field-status';
      status.className = 'si-notice';
      status.setAttribute('role', 'status');
      renderLocalField(detail, s, x, cfg, selector.selectedIndex, getProject ?? (() => null), {
        run: (request, receive) => solve('field', request, receive),
        invalidate: () => discard('field'),
        inputs: localField,
      });
      detail.append(status);
    }
    state.refreshSection = () => {
      discard('field');
      if (working?.kind === 'pair') cancelWork();
      releaseSegment();
      setStatus('pair', '截面设置已变更，请重新计算此段。');
      id('pair-downloads')?.remove();
      describe(true);
    };
    selector.onchange = () => {
      localField = {};
      id('er').value = '';
      id('direction').value = '';
      id('stack-confirmed').checked = false;
      state.refreshSection();
      if (state.sectionIndex === null) setStatus('pair');
      else id('section-options').open = true;
      state.overlay = null;
      drawBoard();
      edited();
    };
    describe();
    appendWarning(block, extra);
  }

  function renderPair(data, cfg) {
    state.refreshSection = null;
    if (data.extraction?.section_index !== cfg.section_index) resetSection();
    state.pair = data;
    state.closest = data.closest;
    state.overlay = null;
    refreshHighlights();
    const output = id('pair-output');
    output.replaceChildren();
    metrics(output, [
      ['同层最近', fmt(data.closest?.gap_mm, 'mm', 4)],
      ['相邻层交叠组合', String(data.adjacent?.filter(item => item.overlap_mm2 > 0).length ?? 0)],
    ]);
    renderSegments(output, data, cfg);
    if (data.same_layer?.length) {
      renderTable(output, ['铜层', '最近间距', '线段穿越铜'], data.same_layer.map(item => [
        layerInfo(item.layer), actionButton(fmt(item.gap_mm, 'mm', 4), () => locateGap(item)), copperCrossing(item),
      ]));
    } else {
      appendWarning(output, ['两个网在同一铜层上没有可比较的铜面。']);
    }
    if (data.nearby?.length) {
      renderTable(output, ['同层近邻铜边', '长度 · ≤ ' + fmt(data.distance_mm, 'mm', 3)], data.nearby.map(item => [
        'L' + (item.layer + 1) + ' · ' + item.net,
        actionButton(fmt(item.length_mm, 'mm', 4), () =>
          showGeometry(item.layer, null, item.lines, '近邻铜边 · ' + item.net)),
      ]));
    }
    if (data.adjacent?.length) {
      renderTable(output, ['相邻铜层', '投影交叠面积'], data.adjacent.map(item => [
        layerInfo(item.a_layer, item.b_layer),
        actionButton(fmt(item.overlap_mm2, 'mm²', 4), () =>
          showGeometry(item.a_layer, item.rings, null, '相邻铜层投影交叠')),
      ]));
    }
    if (data.coverage?.length) {
      renderTable(output, ['受扰层 / 参考层', '参考覆盖', '覆盖缺口'], data.coverage.map(item => [
        layerInfo(item.victim_layer, item.reference_layer),
        fmt(item.fraction * 100, '%', 2),
        actionButton(fmt(item.gap_mm2, 'mm²', 4), () =>
          showGeometry(item.victim_layer, item.gap_rings, null, '参考覆盖缺口 · ' + data.reference)),
      ]));
    }
    if (data.coverage?.length || data.same_layer?.some(item => Object.keys(item.between ?? {}).length)) {
      appendWarning(output, ['穿越铜面及相邻层参考覆盖描述几何关系。屏蔽效果和实际回流需结合叠层、接地与回路验证。']);
    }
    appendWarning(output, data.warnings);
    if (data.closest) switchLayer(data.closest.layer);
    if (data.closest && id('screen-origin').childElementCount) locateGap(data.closest);
    drawBoard();
  }

  function setGroundTransfer(value) {
    const control = waveForm.elements.transfer_mOhm;
    state.transferApplied = value !== null;
    control.value = state.transferApplied ? String(value) : control.defaultValue;
    // Programmatic changes do not fire the waveform form's input handler.
    if (state.segmentSource) id('drive-confirmed').checked = false;
    invalidate('wave');
  }

  function renderGround(data) {
    state.ground = data;
    const output = id('ground-output');
    output.replaceChildren();
    metrics(output, [
      ['转移电阻', fmt(data.transfer_mOhm, 'mΩ', 6)],
      ['探针电位差', fmt(data.offset_mV, 'mV', 6)],
      ['驱动回路', fmt(data.drive_mOhm, 'mΩ', 5)],
      ['求解网格', finite(data.triangles) ? formatValue(data.triangles, 0) + ' 三角形' : '—'],
    ]);
    if (finite(data.transfer_mOhm)) {
      const context = document.createElement('div');
      context.className = 'si-action';
      context.append(actionButton('将直流转移电阻带入瞬态', () => {
        setGroundTransfer(data.transfer_mOhm);
        setTab('wave');
        edited();
        setStatus('wave', '已带入共地直流转移电阻。PWM 电流与其他参数可另行输入。');
      }));
      output.append(context);
    }
    appendWarning(output, ['直流结果基于导入的铜图和钻孔。器件、外部线束及手动补孔需另外评估。', ...(data.warnings ?? [])]);
  }

  function boardView() {
    if (!state.board || !state.camera) return null;
    return boardTransform(boardCanvas.clientWidth, boardCanvas.clientHeight,
      state.board.width_mm, state.board.height_mm, state.camera);
  }

  function boardMouse(event) {
    const bounds = boardCanvas.getBoundingClientRect();
    return [event.clientX - bounds.left, event.clientY - bounds.top];
  }

  function zoomBoard(factor, position) {
    const view = boardView();
    if (!view) return;
    const [x, y] = position ?? [boardCanvas.clientWidth / 2, boardCanvas.clientHeight / 2];
    const center = view.board(x, y);
    state.camera.zoom = clamp(state.camera.zoom * factor, 0.5, 96);
    const [nx, ny] = boardView().board(x, y);
    state.camera.x += center[0] - nx;
    state.camera.y += center[1] - ny;
    drawBoard();
  }

  function pickBoard(event) {
    const view = boardView();
    if (!view) return;
    const [x, y] = view.board(...boardMouse(event));
    if (state.tab === 'transient') return transient.pick(state.layer, x, y, 7 / view.scale);
    const role = id('pick').value;
    const isNet = role.startsWith('screen-') || NET_ROLES.some(([id]) => id === role);
    const reference = isNet ? '' : state.selection.ground;
    if (!isNet && !reference) {
      setStatus('ground', '先选定共地网，再在板图上选端口。', 'warn');
      return;
    }
    const found = boardHit(state.layer, x, y, 7 / view.scale, nets(), highlightCache, reference);
    if (!found) {
      setStatus(isNet ? 'inspect' : 'ground', isNet
        ? '此处没有可确认的网。也可在右侧列表选择。'
        : '此处没有可确认的参考网铜面。请切换铜层或选择焊盘。', 'warn');
      return;
    }
    if (role.startsWith('screen-')) {
      const problem = screen.add(role.slice(7), found.net, found.pin?.id);
      setStatus('inspect', problem || '已加入筛查 · ' + found.net + (found.pin ? ' · ' + found.pin.id : ''), problem ? 'warn' : '');
    } else if (isNet) {
      setNet(role, found.net);
      setStatus('inspect', '已点选 ' + found.net + ' · ' + layerLabel(state.layer));
      if (role === 'aggressor' && !state.selection.victim) id('pick').value = 'victim';
    } else if (found.pin) {
      setPort(role, found.pin.id);
    } else {
      setPort(role, '@point', { x, y, layer: state.layer });
    }
  }

  function validWave(data) {
    return Array.isArray(data.time_ns) && data.time_ns.length >= 2 && data.period_ns > 0 &&
      WAVE_SERIES.every(([field]) => Array.isArray(data[field]) && data[field].length === data.time_ns.length);
  }

  function drawWave() {
    const { wave, range, cursor, waveConfig } = state;
    id('wave-empty').hidden = Boolean(wave);
    id('baseline-series').hidden = !wave?.baseline_mV?.length;
    for (const control of list('[data-window], #si-wave-in, #si-wave-out')) control.disabled = !wave;
    id('wave-tail').disabled = !wave || state.waveWindow === 'cycle';
    paintWave(plotCanvas, wave, range, activeSeries, {
      limit: waveConfig?.limit_mV, sample: wave?.sample_ns,
    }, cursor);
    const display = id('wave-cursor');
    if (!wave) {
      display.textContent = '';
    } else if (finite(cursor)) {
      const index = nearestSample(wave.time_ns, cursor);
      display.textContent = fmt(wave.time_ns[index], 'ns', 4) + ' · ' +
        CHART_SERIES.filter(([key]) => wave[key] && activeSeries.has(key)).map(([key, label]) =>
          label + ' ' + fmt(wave[key][index], 'mV', 4)).join(' · ');
    } else {
      display.textContent = '指针移入图中可读取附近采样点。虚线标示可见范围内的阈值和采样时刻。';
    }
  }

  function setWaveWindow(mode) {
    if (!state.wave) return;
    state.waveWindow = mode;
    state.range = waveRange(state.waveConfig, state.wave.period_ns, mode, state.wave.tau_ns, state.showTail);
    state.cursor = null;
    for (const control of list('[data-window]')) {
      control.setAttribute('aria-pressed', String(control.dataset.window === mode));
    }
    drawWave();
  }

  function renderWave(data, config) {
    if (!validWave(data)) throw new Error('波形结果缺少有效的时间或电压数组。');
    state.wave = data;
    state.waveConfig = config;
    const output = id('wave-output');
    output.replaceChildren();
    metrics(output, [
      ['绝对峰值', fmt(data.peak_abs_mV, 'mV', 4), data.peak_abs_mV > config.limit_mV ? 'warn' : ''],
      ['峰值时刻／极性', fmt(data.peak_ns, 'ns', 3) + ' / ' + fmt(data.peak_mV, 'mV', 3)],
      ['采样电压', fmt(data.sample_mV, 'mV', 4) + ' @ ' + fmt(data.sample_ns, 'ns', 2)],
      ['超出阈值累计', fmt(data.over_limit_ns, 'ns', 4)],
      ['首次超过阈值', fmt(data.first_exceeded_ns, 'ns', 4)],
      ['主时间常数 τ', fmt(data.tau_ns, 'ns', 4)],
    ]);
    if (data.baseline_mV?.length) {
      renderTable(output, ['滤波效果', '未滤波', '已滤波'], [
        ['绝对峰值', fmt(data.baseline_peak_abs_mV, 'mV', 5), fmt(data.peak_abs_mV, 'mV', 5)],
        ['采样电压', fmt(data.baseline_sample_mV, 'mV', 5), fmt(data.sample_mV, 'mV', 5)],
        ['超阈值累计', fmt(data.baseline_over_limit_ns, 'ns', 4), fmt(data.over_limit_ns, 'ns', 4)],
        ['首次越限', fmt(data.baseline_first_exceeded_ns, 'ns', 4), fmt(data.first_exceeded_ns, 'ns', 4)],
        ['理想阶跃稳定到 1%', fmt(data.baseline_settling_1pct_ns, 'ns', 4), fmt(data.settling_1pct_ns, 'ns', 4)],
      ]);
      metrics(output, [['绝对峰值降幅', fmt(data.peak_reduction_pct, '%', 4), data.peak_reduction_pct < 0 ? 'warn' : '']]);
      appendWarning(output, ['滤波会改变信号边沿与建立时间。采样点应结合实际信号的有效窗口复核。']);
    }
    appendWarning(output, data.warnings);
    setWaveWindow(state.waveWindow);
  }

  function zoomWave(factor, portion = 0.5) {
    if (!state.wave || !state.range) return;
    const [left, right] = state.range;
    state.range = zoomRange(state.range, factor, left + portion * (right - left), state.wave.period_ns);
    drawWave();
  }

  id('close').onclick = () => dialog.close();
  id('cancel').onclick = cancelWork;
  if (onSave) {
    let saving = false;
    const save = actionButton('保存工程', async () => {
      if (working || saving) return;
      saving = true;
      try {
        if (!configured) edited();
        const meta = await onSave();
        if (meta) {
          clearTimeout(noticeTimer);
          description.textContent = '工程已保存到本地' + (meta.name ? ' · ' + meta.name : '');
          noticeTimer = setTimeout(showSummary, 2500);
        }
      } catch (error) {
        clearTimeout(noticeTimer);
        description.textContent = '保存失败 · ' + error.message;
      } finally {
        saving = false;
      }
    });
    save.id = 'si-save-project';
    save.title = '保存工程 (Ctrl+S)';
    id('cancel').before(save);
    // Running a calculation disables the focused button. Chromium then sends
    // shortcuts to the body, even though this modal remains open.
    document.addEventListener('keydown', event => {
      if (!dialog.open || document.querySelector('.pl-dialog[open]') ||
          (event.target !== document.body && !dialog.contains(event.target))) return;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
        event.preventDefault();
        event.stopPropagation();
        if (!event.repeat) save.click();
      }
    }, { capture: true });
  }
  dialog.addEventListener('close', () => { if (!dialog.open) cancelWork(); });
  for (const eventName of ['keydown', 'keyup', 'keypress']) {
    dialog.addEventListener(eventName, event => event.stopPropagation());
  }
  function open() {
    if (dialog.open) return;
    dialog.showModal();
    setTab(state.tab ?? (haveBoard() ? 'board' : 'wave'));
    renderBoardControls();
    reloadBoard = haveBoard() && !state.board;
    maybeInspect();
  }
  button.addEventListener('click', open);
  for (const control of list('[data-tab]')) {
    control.onclick = () => setTab(control.dataset.tab);
    control.onkeydown = event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const tabs = ['board', 'transient', 'wave', 'multi'];
      const step = event.key === 'ArrowLeft' ? -1 : 1;
      const tab = event.key === 'Home' ? 'board' : event.key === 'End' ? 'multi' :
        tabs[(tabs.indexOf(state.tab) + step + tabs.length) % tabs.length];
      setTab(tab);
      id('tab-' + tab).focus();
    };
  }
  id('inspect').onclick = inspect;
  id('layer').onchange = event => switchLayer(Number(event.target.value));
  id('board-fit').onclick = fitBoard;
  id('board-in').onclick = () => zoomBoard(1.4);
  id('board-out').onclick = () => zoomBoard(1 / 1.4);
  for (const select of list('[data-net]')) select.onchange = () => setNet(select.dataset.net, select.value);
  for (const select of list('[data-port]')) select.onchange = () => setPort(select.dataset.port, select.value);
  for (const control of list('[data-locate]')) control.onclick = () => locateNet(control.dataset.locate);
  id('reference').onchange = id('distance').oninput = () => { invalidate('pair'); edited(); };
  id('pair-output').addEventListener('input', event => {
    if (event.target.matches('input')) edited();
  });
  id('er').oninput = id('direction').onchange = id('stack-confirmed').onchange = () => {
    state.refreshSection?.();
    edited();
  };
  id('pair').onclick = () => {
    if (!id('er').validity.valid) id('section-options').open = true;
    if (!id('er').reportValidity()) return;
    if (!id('distance').reportValidity()) return;
    const cfg = { action: 'pair', aggressor: state.selection.aggressor, victim: state.selection.victim,
      reference: id('reference').value, distance_mm: id('distance').valueAsNumber,
      extract_parasitics: true, section_index: state.sectionIndex,
      er: id('er').value ? id('er').valueAsNumber : null,
      direction: id('direction').value ? Number(id('direction').value) : null,
      stack_confirmed: id('stack-confirmed').checked };
    solve('pair', cfg, data => {
      renderPair(data, cfg);
      const downloads = createSignalDownloads(cfg, data);
      downloads.id = 'si-pair-downloads';
      id('pair-output').append(downloads);
    });
  };
  groundForm.oninput = event => {
    if (event.target.matches('input')) {
      invalidate('ground');
      renderBoardControls();
      edited();
    }
  };
  groundForm.onsubmit = event => {
    event.preventDefault();
    if (id('ground').disabled) return;
    const config = { action: 'ground', net: state.selection.ground };
    for (const [role] of GROUND_ROLES) config[role] = portValue(state.ports[role], state.copperPoints[role]);
    for (const input of groundForm.querySelectorAll('input')) config[input.name] = input.valueAsNumber;
    solve('ground', config, data => {
      renderGround(data);
      id('ground-output').append(createSignalDownloads(config, data));
    });
  };

  let drag = null;
  boardCanvas.onpointerdown = event => {
    if (event.button !== 0 || !state.board) return;
    const [x, y] = boardMouse(event);
    drag = { pointer: event.pointerId, x, y, cx: state.camera.x, cy: state.camera.y, moved: false };
    boardCanvas.setPointerCapture(event.pointerId);
  };
  boardCanvas.onpointermove = event => {
    const view = boardView();
    if (!view) return;
    const [x, y] = boardMouse(event);
    const [bx, by] = view.board(x, y);
    id('board-coordinate').textContent = 'X ' + fmt(bx, 'mm', 2) + ' · Y ' + fmt(by, 'mm', 2);
    if (drag?.pointer !== event.pointerId) return;
    const dx = x - drag.x;
    const dy = y - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = true;
    boardCanvas.classList.add('si-dragging');
    state.camera.x = drag.cx - dx / view.scale;
    state.camera.y = drag.cy + dy / view.scale;
    drawBoard();
  };
  boardCanvas.onpointerup = event => {
    if (drag?.pointer !== event.pointerId) return;
    if (!drag.moved) pickBoard(event);
    drag = null;
    boardCanvas.classList.remove('si-dragging');
  };
  boardCanvas.onlostpointercapture = () => {
    drag = null;
    boardCanvas.classList.remove('si-dragging');
  };
  boardCanvas.addEventListener('wheel', event => {
    if (!state.board) return;
    event.preventDefault();
    zoomBoard(event.deltaY < 0 ? 1.18 : 1 / 1.18, boardMouse(event));
  }, { passive: false });

  function syncFilterFields() {
    const enabled = waveForm.elements.filter_enabled.checked;
    id('filter-fields').hidden = !enabled;
    for (const [field] of FILTER_FIELDS) waveForm.elements[field].disabled = !enabled;
    waveForm.elements.filter_cap_side.disabled = !enabled;
  }

  waveForm.oninput = event => {
    if (state.segmentSource && event.target !== id('drive-confirmed')) {
      state.segmentSource = releaseSegmentFields(state.segmentSource, waveForm.elements, event.target.name);
      showSegmentSource();
    }
    if (event.target.name === 'transfer_mOhm') state.transferApplied = false;
    if (event.target.name === 'filter_enabled') syncFilterFields();
    invalidate('wave');
    edited();
  };
  id('wave-defaults').onclick = () => {
    state.segmentSource = null;
    showSegmentSource();
    waveForm.reset();
    syncFilterFields();
    state.transferApplied = false;
    invalidate('wave');
    edited();
  };
  waveForm.onsubmit = event => {
    event.preventDefault();
    if (state.segmentSource && !id('drive-confirmed').reportValidity()) return;
    const config = { action: 'waveform', periodic: waveForm.elements.periodic.checked };
    for (const [key] of WAVE_FIELDS) config[key] = waveForm.elements[key].valueAsNumber;
    if (waveForm.elements.filter_enabled.checked) {
      for (const [key] of FILTER_FIELDS) config[key] = waveForm.elements[key].valueAsNumber;
      if (!config.filter_extra_pF) delete config.filter_extra_pF;
      config.filter_cap_side = waveForm.elements.filter_cap_side.value;
    }
    const source = state.segmentSource;
    const snapshot = source ? { ...config, local_segment: {
      pair: source.config, segment: source.segment, fields: source.fields, drive_confirmed: true,
    } } : config;
    solve('wave', config, data => {
      renderWave(data, config);
      id('wave-output').append(createSignalDownloads(snapshot, data));
    });
  };
  for (const control of list('[data-window]')) control.onclick = () => setWaveWindow(control.dataset.window);
  id('wave-tail').onclick = () => {
    state.showTail = !state.showTail;
    id('wave-tail').setAttribute('aria-pressed', String(state.showTail));
    setWaveWindow(state.waveWindow);
  };
  for (const control of list('[data-series]')) {
    control.onchange = () => {
      const key = control.dataset.series;
      if (control.checked) activeSeries.add(key);
      else activeSeries.delete(key);
      drawWave();
    };
  }
  id('wave-in').onclick = () => zoomWave(1.65);
  id('wave-out').onclick = () => zoomWave(1 / 1.65);
  plotCanvas.onpointermove = event => {
    if (!state.range) return;
    const [left, right] = state.range;
    state.cursor = left + graphFraction(plotCanvas, event.clientX) * (right - left);
    drawWave();
  };
  plotCanvas.onpointerleave = () => {
    state.cursor = null;
    drawWave();
  };
  plotCanvas.addEventListener('wheel', event => {
    if (!state.wave) return;
    event.preventDefault();
    zoomWave(event.deltaY < 0 ? 1.28 : 1 / 1.28, graphFraction(plotCanvas, event.clientX));
  }, { passive: false });

  function boardDraft() {
    return {
      layer: state.layer,
      matrix: id('matrices').hidden ? null : id('screen-pane').hidden ? 'returns' : 'screen',
      selection: state.selection, ports: state.ports, copperPoints: state.copperPoints,
      reference: id('reference').value, distance: id('distance').value,
      sectionIndex: state.sectionIndex, er: id('er').value, direction: id('direction').value,
      localField, screen: screen.getDraft(), returns: returns.getDraft(), transient: transient.getDraft(),
    };
  }

  function restoreBoard(saved) {
    const { selection, reference, ports, copperPoints, unmatched } = resolveBoardInputs(saved, state.board);
    Object.assign(state, { selection, ports, copperPoints });
    renderBoardControls();
    id('reference').value = reference;
    id('distance').value = saved.distance ?? '1.5';
    if (!unmatched) {
      state.sectionIndex = Number.isInteger(saved.sectionIndex) ? saved.sectionIndex : null;
      id('er').value = saved.er ?? '';
      id('direction').value = saved.direction ?? '';
      localField = saved.localField ?? {};
    } else {
      releaseSegment();
      if (state.transferApplied) setGroundTransfer(null);
    }
    const lostScreen = screen.restoreDraft(saved.screen);
    const lostPorts = returns.restoreDraft(saved.returns);
    const lostTransient = transient.reset(state.board, saved.transient);
    switchLayer(saved.layer);
    if (unmatched || lostScreen || lostPorts || lostTransient) {
      stale = Boolean(summary);
      showSummary();
      setStatus('inspect', '有已保存的信号网络或端点未在当前板图中找到，请重新核对。', 'warn');
    } else if (['screen','returns'].includes(saved.matrix)) matrixMode(saved.matrix);
    if (state.tab === 'transient') map.hidden = false;
  }

  function getDraft() {
    if (!configured) return null;
    const link = state.segmentSource;
    return structuredClone({
      version: 1, tab: state.tab, summary, stale, wave: formValues(waveForm), ground: formValues(groundForm),
      transferApplied: state.transferApplied, multi: multi.getDraft(),
      board: state.board ? boardDraft() : pendingBoard,
      segment: link ? {
        previous: link.previous, fields: link.fields, config: link.config,
        segment: { layer: link.segment.layer, length_mm: link.segment.length_mm },
      } : null,
    });
  }

  function restoreDraft(raw) {
    validateSignalDraft(raw);
    const saved = raw ? structuredClone(raw) : null;
    quiet(() => {
      cancelWork();
      clearBoard();
      invalidate('wave');
      configured = !!saved;
      pendingBoard = saved?.board ?? null;
      summary = typeof saved?.summary === 'string' ? saved.summary.slice(0, 160) : '';
      stale = !!saved?.stale;
      showSummary();
      state.waveConfig = null;
      state.waveWindow = 'rise';
      state.showTail = false;
      id('wave-tail').setAttribute('aria-pressed', 'false');
      for (const el of list('[data-series]')) {
        el.checked = true;
        activeSeries.add(el.dataset.series);
      }
      id('section-options').open = false;
      restoreForm(waveForm, saved?.wave);
      restoreForm(groundForm, saved?.ground);
      syncFilterFields();
      state.transferApplied = !!saved?.transferApplied;
      state.segmentSource = saved?.segment ?? null;
      showSegmentSource();
      multi.restoreDraft(saved?.multi);
      setStatus('multi');
      setTab(['wave','multi','board','transient'].includes(saved?.tab) ? saved.tab : haveBoard() ? 'board' : 'wave');
      reloadBoard = haveBoard();
      renderBoardControls();
    });
    maybeInspect();
  }

  const resize = new ResizeObserver(paintVisible);
  resize.observe(boardCanvas);
  resize.observe(plotCanvas);
  resize.observe(id('view-transient'));
  quiet(() => {
    screen.reset(null);
    returns.reset(null);
    resetSection();
  });
  syncFilterFields();
  drawWave();
  return {
    getDraft, restoreDraft, validateDraft: validateSignalDraft, open, isOpen: () => dialog.open,
    reset() {
      cancelWork();
      if (configured && state.board) pendingBoard = boardDraft();
      quiet(clearBoard);
      invalidate('wave');
      multi.clear();
      setStatus('multi');
      stale = Boolean(summary);
      showSummary();
      reloadBoard = haveBoard();
      maybeInspect();
    },
  };
}
