import { measurement } from './si-display.js';
import { GROUND_ROLES, boardHit, boardTransform, clamp, finite, formatValue, netBounds, portValue } from './signal-integrity-core.js';
import { createBoardPainter } from './signal-integrity-canvas.js';
import { createSignalDownloads } from './si-export.js';
import { prepareDialog, confirmAction } from './modal.js';
import { readLadder } from './si-ladder.js';
import { createBoardTransient } from './si-board-transient.js';
import { emptyMultiDraft } from './signal-integrity-multi.js';
import { selectionForScreen, mergeScreenSetup, boardTab, createOutlineQueue } from './si-workspace.js';
import { initScreen, cellEvidence } from './signal-integrity-screen.js';
import { initReturns } from './signal-integrity-returns.js';
import { renderLocalField } from './si-local-field.js';
import { dielectricAdvice, dielectricLabel, nearDistanceAdvice, returnGeometryAdvice } from './si-board-advice.js';
import { formValues, restoreForm, resolveBoardInputs, signalSummary, validateSignalDraft } from './si-project.js';

const NET_ROLES = [
  ['aggressor', '施扰网'], ['victim', '受扰网'], ['ground', '共地网'],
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
  return '<button type="button" role="tab" id="si-tab-' + id + '" aria-controls="si-right-page" aria-selected="false" data-tab="' + id + '">' + label + '</button>';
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
  dialog.className = 'cae-modal si-modal si-workspace-docked';
  dialog.setAttribute('aria-labelledby', 'si-title');
  dialog.innerHTML =
    '<header class="si-header">' +
      '<div><h2 id="si-title">信号完整性</h2><p>当前 PCBA 的回流与 PWM 耦合筛查</p></div>' +
      '<div class="si-control-group">' +
        '<button type="button" id="si-cancel" class="si-button" hidden>取消求解</button>' +
        '<button type="button" id="si-close" class="si-button si-close" title="返回板卡视图" aria-label="关闭">×</button>' +
      '</div>' +
    '</header>' +
    '<section class="si-pane si-workspace">' +
      '<section class="si-panel si-board-panel" aria-label="交互板图">' +
        '<div class="si-panel-head"><h3>当前 PCB</h3>' +
          '<div class="si-control-group"><button class="si-button" type="button" id="si-inspect">读取当前板</button>' +
          '<button type="button" class="si-button" id="si-locate-path">定位回路</button></div></div>' +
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
        '<div id="si-net-legend" aria-label="高亮网络"></div>' +
        '<div class="si-map-stage"><canvas id="si-board-canvas" aria-label="PCB 铜面、网名焊盘和端口定位"></canvas>' +
          '<div class="si-overlay" id="si-board-empty"></div>' +
          '<div id="si-return-legend" class="si-return-legend" hidden></div></div>' +
        '<div class="si-map-foot"><span>滚轮缩放，拖动平移。</span><span id="si-board-coordinate"></span></div>' +
        '<div class="si-notice" id="si-inspect-status" role="status"></div><div id="si-inspect-warnings"></div>' +
      '</section>' +
      '<section class="si-workbench">' +
        '<nav class="si-tabs" role="tablist" aria-label="信号完整性分析">' +
          tabButton('board', '选网与回流') + tabButton('conditions', '工况与滤波') + tabButton('results', '结果') +
        '</nav>' +
        '<div class="si-board-tools" id="si-board-tools">' +
          '<button type="button" class="si-button" id="si-path-mode">回路端口</button>' +
          '<button type="button" class="si-button" id="si-pair-mode">间距与共地</button>' +
          '<button type="button" class="si-button" id="si-open-screen">多网筛查</button>' +
          '<button type="button" class="si-button" id="si-matrix-returns">共地矩阵</button>' +
        '</div>' +
        '<div id="si-right-page" role="tabpanel" aria-labelledby="si-tab-board">' +
          '<div id="si-view-transient"></div>' +
          '<section id="si-view-board" hidden>' +
          '<div class="si-board-options">' +
        '<button type="button" class="si-button" id="si-use-pair">将所选网对带到回路端口</button>' +
        '<section class="si-panel" aria-labelledby="si-pair-heading">' +
          '<div class="si-panel-head"><h3 id="si-pair-heading">线网几何风险</h3></div>' +
          '<div id="si-screen-origin"></div>' +
          NET_ROLES.slice(0, 2).map(netField).join('') +
          '<div class="si-fields">' +
            '<label class="si-field"><span>近邻距离 <small>mm</small></span>' +
            '<input id="si-distance" type="number" step="any" min="0.00001" max="50" value="1.5" required>' +
            '<small id="si-distance-advice" class="si-help"></small></label>' +
            '<label class="si-field"><span>相邻层参考网</span><select id="si-reference"></select></label>' +
          '</div>' +
          '<button type="button" class="si-button" id="si-distance-auto">恢复推荐距离</button>' +
          '<details class="si-chain" id="si-reference-splits" hidden><summary></summary><div></div></details>' +
          '<details class="si-section-options" id="si-section-options"><summary id="si-section-title">局部互容与互感</summary>' +
            '<p id="si-stack-preview" class="si-help"></p>' +
            '<div class="si-fields"><label class="si-field"><span>相对介电常数 Dk</span>' +
              '<input id="si-er" type="number" min="1" max="30" step="any" placeholder="按目标频段填写">' +
              '<small id="si-er-advice" class="si-help"></small></label>' +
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
        '<button type="button" class="si-button" id="si-back-map">← 返回回路端口</button>' +
        '<div class="si-screen-layout" id="si-screen-pane"></div>' +
        '<div class="si-screen-layout" id="si-returns-pane" hidden></div>' +
      '</div>' +
    '</section>' +
        '</div>' +
      '</section>' +
    '</section>';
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
    if (/^钻孔统计：/.test(message.trim())) item.className = 'si-info-note';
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
  const boardPainter = createBoardPainter(boardCanvas);
  let archived = null;
  const groundForm = id('ground-form');
  const generation = { inspect: 0, pair: 0, ground: 0,
    screen: 0, returns: 0, field: 0, transient: 0 };
  let working = null, navigationRevision = 0;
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
    sectionIndex: null, refreshSection: null, tool: 'paths', distanceAuto: true,
  };
  function discard(kind) {
    if (working?.kind === kind) cancelWork();
    else generation[kind]++;
    setStatus(kind);
  }
  function matrixMode(mode) {
    const next = mode || 'paths';
    if (next === 'pair' && state.tool === 'paths' && state.board) {
      const selected = transient.getSelection();
      for (const [role] of NET_ROLES) {
        if (selected[role] && !state.selection[role]) setNet(role, selected[role]);
      }
      if (!id('reference').value && selected.ground) id('reference').value = selected.ground;
    }
    state.tool = next;
    setTab('board');
  }
  function screenChanged(kind) {
    discard(kind);
    if (kind === 'screen' && id('screen-origin').childElementCount) invalidate('pair');
    if (!restoring && state.board) drawBoard();
    edited();
  }
  async function useScreenInputs(cfg) {
    if (working || !state.board) return;
    const board = state.board;
    const active = transient.getDraft();
    try {
      const updated = mergeScreenSetup(active, cfg, screen.getDraft());
      if (active.sources.concat(active.receivers).some(r => r.name) &&
          !await confirmAction('带入当前板的网络', '仅补充筛查路径和空白端口，保留已有回路和滤波器。请核对端口及回流。', '更新回路', false)) return;
      if (board !== state.board || working || JSON.stringify(active) !== JSON.stringify(transient.getDraft())) return;
      transient.reset(board, updated, true);
      matrixMode(null);
      edited();
      setStatus('inspect', '已带入当前板的网络。请核实端口，求解时按已确认回路重新提取耦合参数。');
    } catch (error) { setStatus('screen', error.message, 'error'); }
  }
  const screen = initScreen({
    transfer: useScreenInputs,
    pane: id('screen-pane'), run: solve, changed: screenChanged, openPair: openScreenPair, getProject,
    pick(role) {
      id('pick').value = 'screen-' + role;
      setStatus('inspect', '在板图点选后加入清单，点击「多网筛查」查看或移除。');
    },
    locate(pin, net) {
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
  const returns = initReturns({ pane: id('returns-pane'), run: solve, changed: screenChanged });
  id('path-mode').onclick = id('back-map').onclick = () => matrixMode(null);
  id('pair-mode').onclick = () => matrixMode('pair');
  id('open-screen').onclick = () => matrixMode('screen');
  id('matrix-returns').onclick = () => matrixMode('returns');
  id('use-pair').onclick = () => {
    const { aggressor, victim, ground } = state.selection;
    matrixMode(null);
    transient.selectPair({ aggressor, victim, ground: id('reference').value || ground });
  };

  const map = find('.si-board-panel');
  const transient = createBoardTransient({
    fitRequest: request,
    pane: id('view-transient'), map, getProject, redraw: drawBoard, switchLayer, getLayer: () => state.layer,
    navigate: tab => tab === 'board' ? matrixMode(null) : setTab(tab),
    edit() {
      if (working?.kind === 'transient' && ['board_transient', 'peec_convergence'].includes(working.action)) cancelWork();
      edited();
    },
    run: (config, receive) => solve('transient', config, receive),
    locate(points) {
      if (!points.length) return;
      switchLayer(points[0].layer);
      const xs = points.map(p => p.x), ys = points.map(p => p.y);
      focusBounds([Math.min(...xs) - .5, Math.min(...ys) - .5, Math.max(...xs) + .5, Math.max(...ys) + .5]);
    },
  });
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
  function recommendDistance() {
    const a = getNet(state.selection.aggressor)?.layers ?? [];
    const b = getNet(state.selection.victim)?.layers ?? [];
    const layers = a.filter(layer => b.includes(layer));
    const advice = nearDistanceAdvice(getProject?.(), state.board, layers);
    if (state.distanceAuto) id('distance').value = advice.value;
    id('distance-advice').textContent = '推荐 ' + fmt(advice.value, 'mm', 4) + ' · ' + advice.basis;
  }

  function recommendDk(segment, fill) {
    const k = Number.isInteger(segment?.reference_layer) && Math.abs(segment.layer - segment.reference_layer) === 1 ?
      Math.min(segment.layer, segment.reference_layer) : null;
    const advice = dielectricAdvice(getProject?.(), k);
    id('er-advice').textContent = dielectricLabel(advice);
    if (fill && advice) id('er').value = advice.value;
  }

  function showSplitNets(board) {
    const details = id('reference-splits');
    const nets = Object.entries(board?.split ?? {});
    details.hidden = !nets.length;
    details.open = false;
    details.querySelector('summary').textContent = '同名网分离铜岛 · ' + nets.length + ' 个网';
    const names = details.querySelector('div');
    names.replaceChildren();
    if (nets.length) appendWarning(names, nets.map(([name, count]) => name + ' · ' + count + ' 个分离铜岛，需核对原板连通性。'));
  }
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

  const tools = { paths: 'path-mode', pair: 'pair-mode', screen: 'open-screen', returns: 'matrix-returns' };
  const inspecting = () => state.tab === 'board' && state.tool !== 'paths';
  const expanded = actionButton('展开结果', () => {
    const wide = find('.si-workbench').classList.toggle('si-expanded');
    expanded.setAttribute('aria-pressed', String(wide));
    expanded.textContent = wide ? '还原分栏' : '展开结果';
    paintVisible();
  });
  expanded.id = 'si-expand';
  expanded.hidden = true;
  id('cancel').before(expanded);

  function setTab(tab) {
    navigationRevision++;
    if (tab !== 'board') state.tool = 'paths';
    state.tab = tab;
    for (const node of list('.si-tabs [data-tab]')) {
      const current = node.dataset.tab === tab;
      node.setAttribute('aria-selected', String(current));
      node.tabIndex = current ? 0 : -1;
    }
    id('right-page').setAttribute('aria-labelledby', 'si-tab-' + tab);
    const auxiliary = inspecting();
    const matrix = auxiliary && state.tool !== 'pair';
    if (tab !== 'results' && !matrix && expanded.getAttribute('aria-pressed') === 'true') expanded.click();
    expanded.hidden = tab !== 'results' && !matrix;
    expanded.textContent = expanded.getAttribute('aria-pressed') === 'true' ? '还原分栏' : matrix ? '展开矩阵' : '展开结果';
    for (const [key, value] of Object.entries(tools))
      id(value).setAttribute('aria-pressed', String(state.tool === key));
    // Reserve the toolbar height before restoring the board scroll offset.
    // A setter on a taller viewport would clamp offsets close to the bottom.
    if (tab === 'board') id('board-tools').hidden = false;
    if (!auxiliary) id('view-transient').hidden = false;
    transient.activate(auxiliary ? null : tab);
    id('board-tools').hidden = tab !== 'board';
    id('view-transient').hidden = auxiliary;
    id('view-board').hidden = !auxiliary;
    find('#si-view-board > .si-board-options').hidden = state.tool !== 'pair';
    id('matrices').hidden = !matrix;
    for (const name of ['screen', 'returns']) id(name + '-pane').hidden = state.tool !== name;
    id('pick').parentElement.hidden = !['pair', 'screen'].includes(state.tool);
    for (const option of id('pick').options)
      option.hidden = option.value.startsWith('screen-') !== (state.tool === 'screen');
    if (state.tool === 'screen' && !id('pick').value.startsWith('screen-')) id('pick').value = 'screen-victim';
    if (state.tool === 'pair' && id('pick').value.startsWith('screen-')) id('pick').value = 'aggressor';
    paintVisible();
  }

  function paintVisible() {
    if (!dialog.open) return;
    drawBoard();
    if (state.tab === 'results') transient.paint();
  }

  function switchLayer(layer) {
    if (!Number.isInteger(layer) || layer < 0 || layer >= (state.board?.layers?.length ?? 0)) return;
    state.layer = layer;
    id('layer').value = String(layer);
    id('layer').title = layerName(layer);
    transient.layerChanged();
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

  // Outline retrieval is a display-only task. A real solve takes priority over
  // any pending previews, and a board replacement withdraws the entire cache.
  const outlines = createOutlineQueue({
    available: name => highlightCache.some(item => item.net === name),
    blocked: () => !!working || !state.board || !dialog.open,
    async fetch(name) {
      const response = await request({ action: 'inspect', highlight_nets: [name] });
      return response.highlights ?? [];
    },
    accept(name, items, pending) {
      state.supplemental = [...state.supplemental.filter(h => h.net !== name && pending.includes(h.net)), ...items];
      refreshHighlights();
      drawBoard();
    },
    warn: text => setStatus('inspect', text, 'warn'),
  });
  let lastLegend = '';
  function panelDrawing() {
    if (!inspecting()) return transient.drawing();
    if (state.tool === 'pair') {
      const selection = { ...state.selection, ground_pair: id('reference').value };
      return { selection, contacts: contactPositions() };
    }
    const paths = transient.drawing();
    const extra = state.tool === 'screen' ? selectionForScreen(screen.getDraft())
      : { ground: id('returns-net').value };
    if (!Object.values(extra).some(Boolean)) return paths;
    const selection = { ...extra, ...paths.selection, ground_screen: extra.ground };
    return { ...paths, selection, overlay: state.tool === 'screen' ? state.overlay : null };
  }
  function drawBoard() {
    if (!dialog.open) return;
    const view = state.board ? panelDrawing() : { selection: {}, contacts: [] };
    const roles = new Map();
    for (const [key, name] of Object.entries(view.selection)) {
      if (name && !roles.has(name) && getNet(name)) roles.set(name, key === 'after' ? 'victim' : key.split('_')[0]);
    }
    id('locate-path').disabled = !roles.size;
    const signature = JSON.stringify([state.layer, ...roles]);
    if (lastLegend !== signature) {
      lastLegend = signature;
      const legend = id('net-legend');
      legend.replaceChildren();
      if (!roles.size) legend.textContent = '从右侧选择网络，或在板图点选铜面';
      for (const [name, role] of roles) {
        const net = getNet(name);
        const chip = actionButton(name, () => locateCopper(name));
        chip.classList.add('si-net-chip', 'si-' + role);
        const elsewhere = !net.layers.includes(state.layer);
        const roleName = { aggressor: '施扰', victim: '受扰', ground: '参考', candidate: '候选' }[role];
        chip.textContent = roleName + ' · ' + name;
        if (elsewhere) chip.textContent += ' · L' + (net.layers[0] + 1);
        chip.title = (NET_ROLES.find(([key]) => key === role)?.[1] || '网络') + ' · ' + name +
          ' · ' + net.layers.map(k => 'L' + (k + 1)).join(' / ') + ' · 点击定位';
        legend.append(chip);
      }
    }
    outlines.select([...roles.keys()]);
    const heatLegend = id('return-legend');
    heatLegend.hidden = !view.returnGrid;
    if (view.returnGrid) {
      const { max, frequency, layer } = view.returnGrid;
      heatLegend.title = frequency + ' Hz';
      heatLegend.textContent = 'L' + (layer + 1) + ' · ' + measurement(frequency, 'Hz') +
        ' · 1 A 激励下的回流面电流幅值 · 0 – ' + measurement(max, 'A/m') + '（各层独立色标）';
    }
    boardPainter({ ...state, ...view, preview: getBoard?.(), highlights: highlightCache });
  }

  id('locate-path').onclick = () => {
    if (!state.board) return;
    const { selection } = panelDrawing();
    const selected = [...new Set(Object.values(selection))].map(getNet).filter(Boolean);
    const ground = new Set(Object.entries(selection).filter(([key]) => /^(ground|candidate)/.test(key)).map(([,name]) => name));
    const signal = selected.filter(n => !ground.has(n.name));
    const paths = signal.length ? signal : selected;
    if (!paths.length) return;
    if (!paths.some(n => n.layers.includes(state.layer))) switchLayer(paths[0].layers[0]);
    const boxes = paths.map(n => netBounds(state.layer, n, highlightCache)).filter(Boolean);
    if (boxes.length) focusBounds([0, 1, 2, 3].map(k => (k < 2 ? Math.min : Math.max)(...boxes.map(b => b[k]))));
  };

  function renderBoardControls() {
    const board = state.board;
    const choices = nets().map(net => [net.name, net.name]);
    const canInspect = haveBoard();
    id('inspect').disabled = Boolean(working) || !canInspect;
    for (const key of ['open-screen', 'pair-mode', 'matrix-returns']) id(key).disabled = !board;
    id('use-pair').disabled = !!working || !state.selection.aggressor || !state.selection.victim ||
      state.selection.aggressor === state.selection.victim;
    screen.busy(Boolean(working));
    returns.busy(Boolean(working));
    id('board-empty').hidden = Boolean(board);
    id('board-empty').textContent = working?.kind === 'inspect' ? '正在读取当前板…' :
      canInspect ? '读取当前板以显示铜层与可信网。' : '尚未导入 PCB。请先在当前工程导入带网名和焊盘信息的 Gerber。';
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
    id('distance-auto').disabled = !choices.length || state.distanceAuto;
    recommendDistance();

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
    if (id('save-project')) id('save-project').disabled = Boolean(working);
    id('cancel').hidden = !working;
    drawBoard();
  }

  function resetSection() {
    discard('field');
    localField = {};
    state.sectionIndex = null;
    state.refreshSection = null;
    id('er').value = '';
    recommendDk(null, false);
    id('direction').value = '';
    id('stack-confirmed').checked = false;
    id('section-title').textContent = '局部互容与互感';
    for (const key of ['er', 'direction', 'stack-confirmed']) id(key).disabled = true;
  }

  function clearBoard() {
    state.board = null;
    showSplitNets(null);
    id('screen-origin').replaceChildren();
    outlines.reset();
    lastLegend = '';
    matrixMode(null);
    screen.reset(null);
    returns.reset(null);
    transient.reset(null);
    resetSection();
    invalidate('ground');
    for (const key of ['inspect', 'pair']) generation[key]++;
    Object.assign(state, {
      board: null, camera: null, layer: 0, supplemental: [], pair: null, closest: null, overlay: null,
      selection: { aggressor: '', victim: '', ground: '' }, ports: {}, copperPoints: {},
    });
    id('board-coordinate').textContent = '';
    id('pick').value = 'aggressor';
    state.distanceAuto = true;
    const project = getProject?.();
    const thicknesses = values => Array.isArray(values) && values.length ? values.join(' / ') : '未填';
    id('stack-preview').textContent = '铜厚 ' + thicknesses(project?.cu) +
      ' µm · 介质厚度 ' + thicknesses(project?.gaps) + ' mm';
    for (const key of ['inspect', 'pair']) setStatus(key);
    for (const node of ['inspect-warnings', 'pair-output']) id(node).replaceChildren();
    refreshHighlights();
    renderBoardControls();
  }

  function cancelWork() {
    if (!working || generation[working.kind] !== working.token) return;
    generation[working.kind]++;
    setStatus(working.statusKey, '已取消当前请求。');
    if (working.action === 'board_transient') transient.failed('已取消');
    if (working.action === 'peec_convergence') transient.gridFailed('已取消');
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
    const statusKey = kind;
    working = { kind, token, statusKey, action: config.action };
    setStatus(statusKey, ({board_candidates: '核对同层铜距与相邻层投影…', board_pick: '核对当前层的铜面和焊盘…',
      peec_convergence: '正在按指定网格逐档验证转移阻抗和截面电流…',
      board_transient: '提取互容、互感与转移电阻，计算受扰波形…', board_caps: '计算全板互容与网格敏感性…', loop: '计算有向闭合回路互感…'})[config.action] || ({
      inspect: '读取铜层和网表…', pair: '分析铜边间距和覆盖…', ground: '求解共地回路…',
      screen: '筛查铜网与接收脚…', returns: '计算单位回流响应…', field: '计算局部电场灵敏度…',
    })[kind]);
    renderBoardControls();
    try {
      // Use one desktop worker. Let the current outline finish before solving,
      // but never drop a user click just because its preview is still loading.
      if (outlines.current()) await outlines.current();
      if (token !== generation[kind]) return;
      const result = await request(config);
      if (token !== generation[kind]) return;
      if (!result || typeof result !== 'object') throw new Error('求解器未返回有效结果。');
      setStatus(statusKey);
      if (receive(result) === false) return;
      const text = signalSummary(config, result);
      if (text && token === generation[kind]) {
        configured = true;
        summary = text.slice(0, 150);
        stale = false;
        showSummary();
        onDraftChange?.();
      }
    } catch (error) {
      if (token === generation[kind]) {
        const failure = error?.message || '求解请求失败，请重试。';
        setStatus(statusKey, failure, 'error');
        if (config.action === 'board_transient') transient.failed(failure);
        if (config.action === 'peec_convergence') transient.gridFailed(failure);
      }
    } finally {
      working = null;
      renderBoardControls();
      outlines.resume();
      maybeInspect();
    }
  }

  function inspect() {
    if (working || !haveBoard()) return;
    if (state.board) {
      pendingBoard = boardDraft();
      const tab = state.tab;
      quiet(clearBoard);
      if (tab === 'conditions') setTab(tab);
    }
    const nav = navigationRevision;
    return solve('inspect', { action: 'inspect' }, data => {
      if (!(data.width_mm > 0 && data.height_mm > 0) || !Array.isArray(data.layers) || !data.layers.length) {
        throw new Error('没有可显示的铜层。请检查 Gerber 配置。');
      }
      state.board = data;
      showSplitNets(data);
      refreshHighlights();
      fitBoard();
      setStatus('inspect', nets().length
        ? '已读取 ' + data.layers.length + ' 层、' + nets().length + ' 个可信网。'
        : '未识别可信网名。请导入同版 Gerber X2 焊盘属性或含 FlyingProbeTesting.json 的 Gerber ZIP。', nets().length ? '' : 'warn');
      appendWarning(id('inspect-warnings'), data.warnings);
      quiet(() => {
        screen.reset(data);
        returns.reset(data);
        if (!pendingBoard) transient.reset(data);
        if (pendingBoard) {
          restoreBoard(pendingBoard, nav === navigationRevision);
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
  }

  function setNet(role, net) {
    if (net === state.selection[role]) return;
    state.selection[role] = net;
    if (role === 'ground') {
      state.ports = {};
      state.copperPoints = {};
      refreshHighlights();
      invalidate('ground');
    } else {
      invalidate('pair');
    }
    renderBoardControls();
    edited();
  }

  function openScreenPair(cfg, cell) {
    if (working) return;
    matrixMode('pair');
    invalidate('pair');
    setNet('aggressor', cell.aggressor);
    setNet('victim', cell.victim);
    id('reference').value = cfg.reference;
    state.distanceAuto = false;
    id('distance').value = String(cfg.distance_mm);
    id('distance-auto').disabled = false;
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
    find('#si-view-board > .si-board-options').scrollTop = 0;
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
    locateCopper(state.selection[role]);
  }
  function locateCopper(name) {
    const net = getNet(name);
    if (!net || !state.board) return;
    if (!net.layers?.includes(state.layer)) switchLayer(net.layers?.[0]);
    const bounds = netBounds(state.layer, net, highlightCache);
    if (!bounds) {
      setStatus('inspect', name + ' · 当前层暂无可定位的铜面或焊盘，请等待轮廓加载或切换铜层。', 'warn');
      return;
    }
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
      recommendDk(s, !dirty && eligible && !id('er').value);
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
      else {
        recommendDk(current(), true);
        id('section-options').open = true;
      }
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
      const hints = document.createElement('details');
      hints.className = 'si-chain';
      const title = document.createElement('summary');
      title.textContent = '参考层开口、缺口和缝合过孔';
      hints.append(title);
      const radius = Math.min(2, Math.max(.3, nearDistanceAdvice(getProject?.(), state.board).value));
      for (const row of data.coverage) {
        const advice = returnGeometryAdvice(row, state.board, getNet(data.reference), radius);
        if (!advice) continue;
        const line = document.createElement('p');
        const description = advice.slots.length ? '参考缺口触及 ' + advice.slots.length + ' 处实体槽孔' :
          advice.absent ? '信号在相邻层没有参考铜投影覆盖' : '信号投影横跨局部参考铜缺口';
        const viaCount = advice.vias.length;
        line.textContent = 'L' + (row.victim_layer + 1) + ' / L' + (row.reference_layer + 1) + ' · ' + description +
          (advice.geometry && advice.hasViaData ? ' · 缺口 ' + fmt(radius, 'mm', 3) +
            ' 内发现 ' + viaCount + ' 个同网跨层过孔' : ' · 缺少可定位的缺口或过孔数据');
        hints.append(line);
        const via = advice.vias[0];
        if (via) hints.append(actionButton('定位最近跨层过孔 · ' + fmt(via.distance, 'mm', 3), () => {
          const { x, y } = via;
          showGeometry(row.reference_layer, null, [[[x-.22, y], [x+.22, y]], [[x, y-.22], [x, y+.22]]],
            data.reference + ' · 候选缝合过孔');
        }));
      }
      if (hints.childElementCount > 1) {
        hints.open = true;
        appendWarning(hints, ['跨层过孔位置用于核对缝合与绕行路径，实际回流及分层需通过闭合回路计算。']);
        output.append(hints);
      }
    }
    if (data.coverage?.length || data.same_layer?.some(item => Object.keys(item.between ?? {}).length)) {
      appendWarning(output, ['穿越铜面及相邻层参考覆盖描述几何关系。屏蔽效果和实际回流需结合叠层、接地与回路验证。']);
    }
    appendWarning(output, data.warnings);
    drawBoard();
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
    appendWarning(output, ['直流结果基于当前 PCBA 的导入铜图和钻孔。', ...(data.warnings ?? [])]);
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
    if (working || state.tab === 'results' || state.tool === 'returns') return;
    if (!inspecting()) return transient.pick(state.layer, x, y, 7 / view.scale);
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

  id('close').onclick = () => dialog.close();
  id('cancel').onclick = cancelWork;
  if (onSave) {
    let saving = false;
    const save = actionButton('保存工程', async () => {
      if (working || saving || !transient.commitSearch()) return;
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
  dialog.addEventListener('close', () => {
    if (!dialog.open) {
      cancelWork();
      delete document.documentElement.dataset.activeWorkspace;
      window.dispatchEvent(new CustomEvent('pcb-si-state', { detail: { open: false } }));
    }
  });
  for (const eventName of ['keydown', 'keyup', 'keypress']) {
    dialog.addEventListener(eventName, event => event.stopPropagation());
  }
  function open() {
    if (dialog.open) return;
    dialog.show();
    document.documentElement.dataset.activeWorkspace = 'si';
    window.dispatchEvent(new CustomEvent('pcb-si-state', { detail: { open: true } }));
    setTab(state.tab ?? 'board');
    renderBoardControls();
    reloadBoard = haveBoard() && !state.board;
    maybeInspect();
  }
  button.addEventListener('click', open);
  for (const control of list('.si-tabs [data-tab]')) {
    control.onclick = () => setTab(control.dataset.tab);
    control.onkeydown = event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const tabs = ['board', 'conditions', 'results'];
      const step = event.key === 'ArrowLeft' ? -1 : 1;
      const tab = event.key === 'Home' ? 'board' : event.key === 'End' ? 'results' :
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
  id('reference').onchange = () => { invalidate('pair'); edited(); };
  id('distance').oninput = () => {
    state.distanceAuto = false;
    id('distance-auto').disabled = false;
    invalidate('pair');
    edited();
  };
  id('distance-auto').onclick = () => {
    state.distanceAuto = true;
    id('distance-auto').disabled = true;
    recommendDistance();
    invalidate('pair');
    edited();
  };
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

  function boardDraft() {
    return {
      layer: state.layer, camera: state.camera && { ...state.camera, w: state.board.width_mm, h: state.board.height_mm },
      matrix: id('matrices').hidden ? null : id('screen-pane').hidden ? 'returns' : 'screen',
      selection: state.selection, ports: state.ports, copperPoints: state.copperPoints,
      reference: id('reference').value, distance: id('distance').value, distanceAuto: state.distanceAuto,
      sectionIndex: state.sectionIndex, er: id('er').value, direction: id('direction').value,
      localField, screen: screen.getDraft(), returns: returns.getDraft(), transient: transient.getDraft(),
    };
  }

  function restoreBoard(saved, restoreView) {
    const { selection, reference, ports, copperPoints, unmatched } = resolveBoardInputs(saved, state.board);
    const distanceAuto = typeof saved.distanceAuto === 'boolean' ? saved.distanceAuto : saved.distance == null;
    Object.assign(state, { selection, ports, copperPoints, distanceAuto });
    renderBoardControls();
    id('reference').value = reference;
    if (!state.distanceAuto) id('distance').value = saved.distance ?? '1.5';
    if (!unmatched) {
      state.sectionIndex = Number.isInteger(saved.sectionIndex) ? saved.sectionIndex : null;
      id('er').value = saved.er ?? '';
      id('direction').value = saved.direction ?? '';
      localField = saved.localField ?? {};
    }
    const lostScreen = screen.restoreDraft(saved.screen);
    const lostPorts = returns.restoreDraft(saved.returns);
    const lostTransient = transient.reset(state.board, saved.transient);
    const cam = saved.camera;
    if (cam?.w === state.board.width_mm && cam.h === state.board.height_mm &&
        [cam.x, cam.y, cam.zoom].every(Number.isFinite) && Math.abs(cam.x) <= cam.w * 10 &&
        Math.abs(cam.y) <= cam.h * 10 && cam.zoom >= .5 && cam.zoom <= 96) {
      state.camera = { x: cam.x, y: cam.y, zoom: cam.zoom };
    }
    switchLayer(saved.layer);
    if (unmatched || lostScreen || lostPorts || lostTransient) {
      stale = Boolean(summary);
      showSummary();
      setStatus('inspect', '有已保存的信号网络或端点未在当前板图中找到，请重新核对。', 'warn');
    } else if (restoreView && ['screen','returns'].includes(saved.matrix)) matrixMode(saved.matrix);
  }

  function getDraft() {
    if (!configured) return null;
    return structuredClone({
      version: 1, tab: state.tab, summary, stale, ground: formValues(groundForm),
      // Retain old independent inputs for v1 round trips, never as PCB results.
      ...(archived ?? { wave: {}, multi: emptyMultiDraft(), segment: null, transferApplied: false }),
      board: state.board ? boardDraft() : pendingBoard,
    });
  }

  function restoreDraft(raw) {
    validateSignalDraft(raw);
    const saved = raw ? structuredClone(raw) : null;
    // A pending board can be saved again before its first geometry bind.
    for (const row of saved?.board?.transient?.receivers ?? []) {
      if (row.ladder) row.ladder = readLadder(row.ladder, true);
    }
    quiet(() => {
      cancelWork();
      clearBoard();
      configured = !!saved;
      pendingBoard = saved?.board ?? null;
      archived = saved && { wave: saved.wave, multi: saved.multi, segment: saved.segment ?? null,
        transferApplied: !!saved.transferApplied };
      summary = typeof saved?.summary === 'string' ? saved.summary.slice(0, 160) : '';
      const legacy = ['wave', 'multi'].includes(saved?.tab) || /^(单路|多路) PWM/.test(summary);
      stale = !!saved?.stale || legacy;
      if (legacy && summary) summary = '旧独立试算 · ' + summary;
      showSummary();
      id('section-options').open = false;
      restoreForm(groundForm, saved?.ground);
      setTab(haveBoard() ? boardTab(saved?.tab) : 'board');
      reloadBoard = haveBoard();
      renderBoardControls();
    });
    maybeInspect();
  }

  const resize = new ResizeObserver(paintVisible);
  new MutationObserver(paintVisible).observe(document.documentElement, {
    attributes: true, attributeFilter: ['data-theme'],
  });
  resize.observe(boardCanvas);
  resize.observe(id('view-transient'));
  quiet(() => {
    screen.reset(null);
    returns.reset(null);
    transient.reset(null);
    resetSection();
  });
  return {
    getDraft, restoreDraft, validateDraft: validateSignalDraft, open, isOpen: () => dialog.open,
    reset() {
      cancelWork();
      if (configured && state.board) pendingBoard = boardDraft();
      quiet(clearBoard);
      stale = Boolean(summary);
      showSummary();
      reloadBoard = haveBoard();
      maybeInspect();
    },
  };
}
