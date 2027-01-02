import { frequencyLabels, measurement as fmt } from './si-display.js';
import { BASELINE_SERIES, WAVE_SERIES, finite, nearestSample, zoomRange } from './signal-integrity-core.js';
import { graphFraction, paintWave } from './signal-integrity-canvas.js';
import { multiWindow } from './signal-integrity-multi.js';
import { button, node } from './signal-integrity-screen.js';
import { createSignalDownloads } from './si-export.js';
import { downloadResult } from './result-export.js';
import { describeElement } from './si-ladder.js';
import { references } from './si-board-routing.js';
import { boardSpiceDeck } from './si-board-spice.js';
import { usesLegacyClosure } from './si-board-setup.js';

const SOURCE_COLORS = ['#64b3ff', '#f6c976', '#c99fff', '#84d887', '#ff979a', '#9db6c7'];
const CAP_TERMS = [['cm_pF', 'Cm', 'pF']];
const SERIES_CAP_TERMS = [['cm_source_pF', 'Cm 源侧', 'pF'], ['cm_input_pF', 'Cm 接收侧', 'pF']];
const LOOP_TERMS = [['mutual_nH', 'M', 'nH'], ['transfer_mOhm', 'Rt', 'mΩ']];
const TERM_LABELS = {
  cm_pF: '互容 Cm', cm_source_pF: '源侧互容 Cm', cm_input_pF: '接收侧互容 Cm',
  mutual_nH: '互感 M', transfer_mOhm: '回流转移电阻 Rt', drive_mOhm: '驱动端电阻',
};

function pcbaClosureNote(message) {
  return message
    .replace(/按两回路各 ([\d.]+) mm 的板外高度闭合，无折点时按直连。/, '各回路端点按 $1 mm 等效高度直连闭合。')
    .replace('的互感随板外闭合高度变号，请核对接线和回流方向。', '的互感随端部等效闭合高度变号，请核对已选端点和回流方向。')
    .replace('有网对的板外连接积分项超过总互感绝对值的一半，实际布线可能改变符号。',
      '有网对的端部等效闭合项超过总互感绝对值的一半，互感对该闭合假设敏感。')
    .replace('其他器件、跨网支路或线束。', '其他器件或跨网支路。');
}

export function boardPairTerms(pair, series) {
  const capacitive = series ? SERIES_CAP_TERMS : CAP_TERMS;
  const terms = [...capacitive, ...LOOP_TERMS].map(([key, label, unit]) => {
    const missing = !finite(pair[key]);
    return { missing, text: label + ' ' + (missing ? '未取得' : fmt(pair[key], unit)) };
  });
  const w = pair.harness_sensitivity;
  if (w) {
    terms.push({ missing: !finite(w.direct_mutual_nH), text: '直连 M ' + fmt(w.direct_mutual_nH, 'nH') },
      { missing: !finite(w.delta_nH), text: '线束 ΔM ' + fmt(w.delta_nH, 'nH') + (w.sign_change ? ' · 变号' : '') });
  }
  return terms;
}

export function boardFilterNotes(receiver, baseline) {
  const { series } = receiver;
  const notes = [];
  if (series) {
    notes.push('串联电阻 ' + series.ref + ' ' + fmt(series.value_ohm, 'Ω') + ' · ' +
      receiver.name + ' 源侧 ' + series.pad + ' → ' + series.other_net + ' 接收侧 ' + series.other_pad);
  }
  for (const component of [receiver.component, receiver.extra_component].filter(Boolean)) {
    const side = series ? (component.side === 'source' ? '源侧' : '接收侧') : '受扰网';
    notes.push(side + '并联电容' + (component.ref ? ' ' + component.ref : '') + ' ' +
      (component.value_pF > 0 ? fmt(component.value_pF, 'pF') : '未装') +
      ' · 信号焊盘 ' + component.pad + ' → 参考焊盘 ' + component.ground_pad);
  }
  if (receiver.ladder?.length) {
    notes.push('接收端等效电路从 ' + receiver.port.end + ' 接至输入电容，测量末端电压。');
    receiver.ladder.forEach((part, i) => notes.push((i + 1) + '. ' + describeElement(part)));
    notes.push('基线移除接收端等效电路、短接板上串阻并去掉附加并联电容。');
  } else if (baseline) notes.push(series ? '未滤波基线短接串联电阻，无附加并联电容。' : '未滤波基线无附加并联电容。');
  return notes;
}

function interpolate(time, values, axis) {
  let right = 1;
  return axis.map(instant => {
    while (right < time.length - 1 && time[right] < instant) right++;
    if (instant <= time[0]) return values[0];
    if (instant >= time[right]) return values[right];
    const left = right - 1;
    return values[left] + (values[right] - values[left]) * (instant - time[left]) / (time[right] - time[left]);
  });
}

export function boardReceiverChart(row, baseline, partial = false) {
  // The two runs record different extrema and crossings. Keep both time grids
  // in the plot so neither peak disappears, and leave the raw export intact.
  const axis = baseline ? [...new Set([...row.time_ns, ...baseline.time_ns])].sort((a, b) => a - b) : row.time_ns;
  const onAxis = (time, values) => baseline ? interpolate(time, values, axis) : values;
  const chart = { time_ns: axis, total_mV: onAxis(row.time_ns, row.total_mV) };
  if (baseline) chart.baseline_mV = onAxis(baseline.time_ns, baseline.total_mV);
  const extra = row.contributions.map((source, index) => {
    const key = 'source_' + index;
    chart[key] = onAxis(row.time_ns, source.signal_mV);
    return [key, '源 ' + source.name, SOURCE_COLORS[index]];
  });
  const withPeec = Array.isArray(row.peec_mV);
  const components = partial ? [] : WAVE_SERIES.slice(1).filter(([key]) => Array.isArray(row[key]) &&
    (!withPeec || key === 'capacitive_mV'));
  for (const [key] of components) chart[key] = onAxis(row.time_ns, row[key]);
  if (withPeec && !partial) {
    chart.peec_mV = onAxis(row.time_ns, row.peec_mV);
    extra.unshift(['peec_mV', 'PEEC 转移阻抗分量', '#f89ce0']);
  }
  const series = [WAVE_SERIES[0], ...(baseline ? [BASELINE_SERIES] : []), ...components, ...extra];
  return { chart, extra, series };
}

export function comparableBaseline(wave, before) {
  if (!wave || !before || !['engine', 'periodic', 'period_ns', 'duration_ns', 'step_ns']
    .every(key => wave[key] === before[key]) ||
    JSON.stringify(wave.sources) !== JSON.stringify(before.sources)) return false;
  return wave.receivers.every((row, i) => {
    const other = before.receivers[i];
    return other && ['name', 'engine', 'period_ns', 'sample_ns'].every(key => row[key] === other[key]) &&
      (wave.engine !== 'ngspice' || (row.time_ns?.length > 1 && row.time_ns.length === other.time_ns?.length &&
        row.time_ns.every((t, j) => t === other.time_ns[j])));
  });
}

export function commonBins(a, b) {
  return a?.available && b?.available && a.window && a.window === b.window && a.resolution_kHz > 0 && a.bandwidth_kHz > 0 &&
    a.frequency_kHz?.length > 0 && Array.isArray(b.frequency_kHz) &&
    Array.isArray(a.amplitude_mV) && Array.isArray(b.amplitude_mV) &&
    a.resolution_kHz === b.resolution_kHz && a.bandwidth_kHz === b.bandwidth_kHz &&
    a.frequency_kHz.length === b.frequency_kHz.length &&
    a.frequency_kHz.every((f, i) => f === b.frequency_kHz[i] &&
      finite(a.amplitude_mV[i]) && finite(b.amplitude_mV[i]));
}

function spectrumPanel(s, index, partial, before, stale) {
  if (!s.available) return node('p', '频谱不可用 · ' + s.reason, 'si-help');
  const panel = node('details', null, 'si-chain si-spectrum');
  const compare = commonBins(s, before);
  const full = compare ? Math.max(before.dominant_mV, s.dominant_mV) : s.dominant_mV;
  // Keep quantities and units together when comparison lines wrap.
  const labels = frequencyLabels(s.frequency_kHz.map(f => f * 1000));
  const quantity = (value, unit) => fmt(value, unit).replace(' ', '\u00a0');
  const strongest = data => labels[s.frequency_kHz.indexOf(data.dominant_kHz)] ?? fmt(data.dominant_kHz, 'kHz');
  const peak = '最强频点 ' + strongest(s) + ' · ' + fmt(s.dominant_mV, 'mV');
  panel.append(node('summary', (partial ? '已知项 · ' : '') + (compare ? '滤波前后频谱 · 滤后' : '受扰端频谱') + ' · ' + peak));
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 500 100');
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', '有限时窗单边幅度谱，' + peak);
  panel.firstChild.title = s.dominant_kHz + ' kHz';
  const path = document.createElementNS(svg.namespaceURI, 'path');
  path.setAttribute('stroke', 'currentColor');
  path.setAttribute('vector-effect', 'non-scaling-stroke');
  path.setAttribute('fill', 'none');
  const basePath = path.cloneNode();
  if (compare) {
    basePath.setAttribute('stroke', 'var(--si-before)');
    basePath.setAttribute('stroke-width', '4');
    path.setAttribute('stroke', 'var(--si-after)');
    path.setAttribute('stroke-width', '2.5');
    svg.append(basePath);
    panel.append(node('p', '橙色未滤波 · 最强频点 ' + strongest(before) +
      ' · ' + fmt(before.dominant_mV, 'mV') + '。蓝色为滤后，峰值位置可不同。', 'si-help'));
    panel.lastChild.title = before.dominant_kHz + ' kHz';
  }
  const binTitle = document.createElementNS(svg.namespaceURI, 'title');
  svg.prepend(binTitle);
  svg.append(path);
  const axis = node('div', null, 'si-help si-spectrum-axis');
  const cursor = node('p', null, 'si-help');
  const help = '移入图中读取最近的频点。纵轴满幅 ' + fmt(full, 'mV');
  const focus = Math.min(s.bandwidth_kHz, Math.max(4 * Math.max(s.dominant_kHz, compare ? before.dominant_kHz : 0), 16 * s.resolution_kHz));
  const toggle = button('全频带', () => plot(end === focus ? s.bandwidth_kHz : focus));
  toggle.hidden = focus === s.bandwidth_kHz;
  let end;
  function plot(max) {
    end = max;
    toggle.textContent = max === focus ? '查看全频带' : '放大低频段';
    const lines = [], base = [];
    for (const [i, f] of s.frequency_kHz.entries()) {
      if (f > max) break;
      const stem = 'M' + (1 + 498 * f / max).toFixed(3) + ',98v-';
      lines.push(stem + (95 * s.amplitude_mV[i] / full).toFixed(3));
      if (compare) base.push(stem + (95 * before.amplitude_mV[i] / full).toFixed(3));
    }
    if (compare) basePath.setAttribute('d', base.join(' '));
    path.setAttribute('d', lines.join(' '));
    axis.replaceChildren(...[0, .25, .5, .75, 1].map(t => {
      const tick = node('span', fmt(max * t, 'kHz'));
      tick.title = max * t + ' kHz';
      return tick;
    }));
    cursor.textContent = help;
  }
  svg.addEventListener('pointermove', event => {
    const rect = svg.getBoundingClientRect();
    const f = end * ((event.clientX - rect.left) / rect.width * 500 - 1) / 498;
    let i = nearestSample(s.frequency_kHz, f);
    if (i && s.frequency_kHz[i] > end) i--;
    binTitle.textContent = s.frequency_kHz[i] + ' kHz';
    cursor.textContent = readBin(i);
  });
  svg.addEventListener('pointerleave', () => { cursor.textContent = help; });
  function readBin(i) {
    const a = s.amplitude_mV[i];
    const label = labels[i].replace(' ', '\u00a0') + ' · ';
    if (!compare) return label + quantity(a, 'mV');
    const b = before.amplitude_mV[i];
    return label + '未滤波 ' + quantity(b, 'mV') + ' → 滤后 ' + quantity(a, 'mV') +
      ' · 差值 ' + quantity(a-b, 'mV') + (b <= Math.max(1e-12, full*1e-9) ? ' · 基线过小，不计算比值' : '');
  }
  if (compare) {
    const indices = new Set([before, s].map(item => s.frequency_kHz.indexOf(item.dominant_kHz)));
    for (const target of [115000, 175000]) {
      const i = s.frequency_kHz.findIndex(f => Math.abs(f-target) <= 1e-9);
      if (i >= 0) indices.add(i);
    }
    for (const i of indices) if (i >= 0) {
      const entry = node('p', readBin(i), 'si-help');
      entry.title = s.frequency_kHz[i] + ' kHz';
      panel.append(entry);
    }
  }
  plot(focus);
  const reduced = s.frequency_kHz.length < s.bin_count ? '图和 CSV 按频段保留峰值。' : '';
  panel.append(svg, axis, cursor, node('p', 'Hann 窗 · 频点间隔 ' + fmt(s.resolution_kHz, 'kHz') +
    ' · 单边峰值幅度。最强频点可能来自谐波或启动瞬态。' + reduced, 'si-help'));
  panel.append(toggle, button('导出频谱 CSV', () => {
    const data = s.frequency_kHz.map((f, i) => f + ',' + s.amplitude_mV[i]);
    downloadResult([partial ? 'frequency_kHz,partial_amplitude_mV' : 'frequency_kHz,amplitude_mV', ...data, ''].join('\r\n'), 'text/csv;charset=utf-8',
      'SI-RX-' + (index + 1) + (partial ? '-partial' : '') + '-spectrum.csv');
  }));
  if (compare) panel.append(button('导出前后同频 CSV', () => {
    const rows = s.frequency_kHz.map((f, i) => [f, before.amplitude_mV[i], s.amplitude_mV[i]].join(','));
    const header = partial ? 'frequency_kHz,partial_baseline_mV,partial_filtered_mV' :
      'frequency_kHz,baseline_mV,filtered_mV';
    downloadResult([header, ...rows, ''].join('\r\n'), 'text/csv;charset=utf-8',
      'SI-RX-' + (index + 1) + (partial ? '-partial' : '') + '-comparison.csv');
  }));
  if (stale) for (const btn of panel.querySelectorAll('button')) if (btn !== toggle) btn.disabled = true;
  return panel;
}

function table(headings, className = 'si-results-table') {
  const grid = node('table', null, className);
  const header = grid.createTHead().insertRow();
  for (const title of headings) {
    const th = node('th', title);
    th.scope = 'col';
    header.append(th);
  }
  const body = grid.createTBody();
  if (className !== 'si-results-table') return { grid, body };
  const scroll = node('div', null, 'si-result-scroll');
  scroll.append(grid);
  return { grid: scroll, body };
}

function rowHeader(row, content) {
  const th = node('th');
  th.scope = 'row';
  if (typeof content === 'string') th.textContent = content;
  else th.append(content);
  row.append(th);
  return th;
}

function rowValues(row, values) {
  for (const value of values) row.insertCell().textContent = value;
}

function warningList(messages) {
  const list = node('ul', null, 'si-warnings');
  for (const message of new Set(messages)) list.append(node('li', message));
  return list;
}

function warningDetails(label, messages) {
  const details = node('details', null, 'si-chain');
  details.append(node('summary', label), warningList(messages));
  return details;
}

const route = (start, end) => start + ' → ' + end;
const receiverName = receiver => receiver.series ? route(receiver.name, receiver.series.other_net) : receiver.name;

function addPort(heading, row, fallback) {
  const port = row.port, ref = references(row, fallback);
  heading.append(node('small', route(port.start, port.end)),
    node('small', '回流 ' + route(ref.end + ' / ' + port.ref_end, ref.start + ' / ' + port.ref_start)));
}

export function createBoardResults(root, { onLocate, onSelect }) {
  const section = node('section', null, 'si-panel si-multi-results si-board-results');
  section.setAttribute('aria-label', '当前板瞬态结果');
  const heading = node('div', null, 'si-panel-head');
  const downloads = node('div');
  heading.append(node('h3', '当前板瞬态结果'), downloads);
  const body = node('div');
  const empty = node('p', '完成计算后查看耦合矩阵和受扰端波形。', 'si-help');
  const reference = node('p', null, 'si-help');
  const omitted = node('div');
  const matrix = node('div', null, 'si-grid-scroll');
  const summary = node('div');
  const notes = node('div');
  const receiverLabel = node('h4');
  const tools = node('div', null, 'si-control-group');
  tools.dataset.waveTools = '';
  const windowButtons = new Map([
    ['cycle', button('全周期', () => setWindow('cycle'))],
    ['peak', button('峰值局部', () => setWindow('peak'))],
    ['sample', button('采样局部', () => setWindow('sample'))],
  ]);
  tools.append(...windowButtons.values(), button('放大', () => zoom(1.4, 0.5)), button('缩小', () => zoom(1 / 1.4, 0.5)));
  const spice = button('导出当前通道 ngspice 网表', downloadSpice);
  spice.dataset.siSpice = '';
  const csv = button('导出波形 CSV', () => {
    const { time_ns, total_mV, baseline_mV } = graph.chart;
    const rows = [result.known_terms_only
      ? 'time_ns,partial_total_mV' + (baseline_mV ? ',partial_baseline_mV' : '')
      : 'time_ns,total_mV' + (baseline_mV ? ',baseline_mV' : '')];
    time_ns.forEach((t, i) => rows.push([t, total_mV[i], ...(baseline_mV ? [baseline_mV[i]] : [])].join(',')));
    downloadResult(rows.join('\r\n') + '\r\n', 'text/csv;charset=utf-8', 'SI-RX-' + (selected + 1) +
      (result.known_terms_only ? '-partial' : '') + '.csv');
  });
  tools.append(csv, spice);
  const spiceHelp = node('p', null, 'si-help');
  const spiceError = node('div', null, 'si-notice');
  spiceError.dataset.tone = 'error';
  spiceError.setAttribute('role', 'status');
  const canvas = node('canvas');
  canvas.setAttribute('role', 'img');
  const stage = node('div', null, 'si-wave-stage');
  stage.append(canvas);
  const legend = node('div', null, 'si-series');
  const readout = node('div', null, 'si-wave-cursor');
  const detail = node('div');
  detail.dataset.detail = '';
  const margins = node('div', null, 'si-margin');
  const gridTitle = node('h4', '回路耦合与定位');
  body.append(omitted, summary, receiverLabel, margins, tools, stage, legend, readout, detail,
    gridTitle, reference, matrix, notes, spiceHelp, spiceError);
  section.append(heading, empty, body);
  root.replaceChildren(section);

  let stale = false;
  let result, cfg, selected, selectedCell, receiverButtons, graph, row, range, cursor;
  const active = new Set();

  function downloadSpice() {
    if (spice.disabled || !result) return;
    spiceError.hidden = true;
    try {
      if (result.waveform.engine === 'ngspice') {
        downloadResult(result.waveform.deck, 'text/plain;charset=utf-8', 'SI-board.cir');
        return;
      }
      const filename = 'SI-RX-' + String(selected + 1).padStart(2, '0') + '.cir';
      downloadResult(boardSpiceDeck(result, selected), 'text/plain;charset=utf-8', filename);
    } catch (error) {
      spiceError.textContent = '无法导出 ngspice 网表。' + (error instanceof Error ? error.message : String(error));
      spiceError.hidden = false;
    }
  }

  function paint() {
    if (!graph || !range) return;
    const { chart, series, extra } = graph;
    paintWave(canvas, chart, range, active, { limit: cfg.receivers[selected].limit_mV, sample: row.sample_ns }, cursor, extra);
    if (!finite(cursor)) {
      readout.textContent = '移入图中读取各曲线。Ctrl + 滚轮可在指针处缩放。';
      return;
    }
    const index = nearestSample(chart.time_ns, cursor);
    readout.textContent = [fmt(chart.time_ns[index], 'ns'),
      ...series.filter(([key]) => active.has(key)).map(([key, label]) => label + ' ' + fmt(chart[key][index], 'mV')),
    ].join(' · ');
  }

  function zoom(factor, fraction) {
    if (!range) return;
    const anchor = range[0] + fraction * (range[1] - range[0]);
    range = zoomRange(range, factor, anchor, row.period_ns);
    cursor = null;
    for (const control of windowButtons.values()) control.setAttribute('aria-pressed', 'false');
    paint();
  }

  function setWindow(mode) {
    if (result.waveform.engine === 'ngspice' && mode !== 'cycle') {
      const { duration_ns: duration, step_ns: dt } = result.waveform;
      const span = Math.min(duration, Math.max(duration / 50, 32 * dt));
      const center = mode === 'sample' ? row.sample_ns : row.peak_ns;
      const left = Math.max(0, Math.min(duration - span, center - .35 * span));
      range = [left, left + span];
    } else range = multiWindow(cfg.sources, row, mode);
    cursor = null;
    for (const [key, control] of windowButtons) control.setAttribute('aria-pressed', String(mode === key));
    paint();
  }

  canvas.addEventListener('wheel', event => {
    if (!range || !event.ctrlKey || !event.deltaY) return;
    event.preventDefault();
    zoom(event.deltaY < 0 ? 1.4 : 1 / 1.4, graphFraction(canvas, event.clientX));
  }, { passive: false });
  canvas.addEventListener('pointermove', event => {
    if (!range) return;
    cursor = range[0] + graphFraction(canvas, event.clientX) * (range[1] - range[0]);
    paint();
  });
  canvas.addEventListener('pointerleave', () => {
    cursor = null;
    paint();
  });

  function baselineRow(index) {
    const receiver = cfg.receivers[index];
    return receiver.series || receiver.component || receiver.ladder?.length ? result.baseline?.receivers[index] : null;
  }

  function makeMatrix() {
    const { grid, body: rows } = table(['受扰端 ↓ / 施扰源 →', ...cfg.sources.map(source => source.name)], 'si-screen-table');
    grid.setAttribute('aria-label', '耦合矩阵');
    for (const [j, source] of cfg.sources.entries()) addPort(grid.tHead.rows[0].cells[j + 1], source, cfg.reference);
    for (const [i, receiver] of cfg.receivers.entries()) {
      const tr = rows.insertRow();
      addPort(rowHeader(tr, receiverName(receiver)), receiver, cfg.reference);
      for (const [j, pair] of result.matrix[i].entries()) {
        const values = boardPairTerms(pair, receiver.series);
        const source = cfg.sources[j];
        const locate = button('', () => {
          selectedCell?.setAttribute('aria-pressed', 'false');
          selectedCell = locate;
          locate.setAttribute('aria-pressed', 'true');
          if (selected !== i) showReceiver(i);
          onLocate(i, j);
        }, 'si-grid-cell');
        locate.setAttribute('aria-pressed', 'false');
        locate.setAttribute('aria-label', '定位 ' + source.name + ' 对 ' + receiverName(receiver) + ' 的耦合 · ' +
          values.map(value => value.text).join(' · '));
        for (const { text, missing } of values) {
          const line = node('small', text);
          if (missing) line.classList.add('si-board-result-missing');
          locate.append(line);
        }
        tr.insertCell().append(locate);
      }
    }
    matrix.replaceChildren(grid);
  }

  function makeSummary() {
    const compare = cfg.receivers.some((_, index) => baselineRow(index));
    const { grid, body: rows } = table(['受扰端', '绝对峰值', ...(compare ? ['未滤波峰值'] : []), '采样电压', '超限累计']);
    receiverButtons = result.waveform.receivers.map((rx, index) => {
      const tr = rows.insertRow();
      const select = button(receiverName(cfg.receivers[index]), () => {
        onSelect?.(index);
        if (index === selected) return;
        selectedCell?.setAttribute('aria-pressed', 'false');
        selectedCell = null;
        showReceiver(index);
      });
      rowHeader(tr, select);
      rowValues(tr, [fmt(rx.peak_abs_mV, 'mV'), ...(compare ? [fmt(baselineRow(index)?.peak_abs_mV, 'mV')] : []),
        fmt(rx.sample_mV, 'mV'), fmt(rx.over_limit_ns, 'ns')]);
      return select;
    });
    if (result.waveform.engine === 'ngspice') {
      const w = result.waveform;
      summary.replaceChildren(node('p', 'ngspice · 时窗 ' + fmt(w.duration_ns, 'ns') + ' · 最大步长 ' +
        fmt(w.step_ns, 'ns') + ' · ' + w.raw_points.toLocaleString() +
        ' 个求解点。按直流工作点启动，统计整个时窗。所有施扰源同时激励。', 'si-help'), grid);
      return;
    }
    const period = result.waveform.mixed_frequency ? '联合周期' : 'PWM 周期';
    summary.replaceChildren(node('p', period + ' ' + fmt(result.waveform.period_ns, 'ns') +
      '。峰值和超限累计按完整周期统计。选择受扰端查看详情。', 'si-help'), grid);
  }

  function showReceiver(index) {
    selected = index;
    spiceError.hidden = true;
    row = result.waveform.receivers[index];
    const baseline = baselineRow(index);
    const receiver = cfg.receivers[index];
    const name = receiverName(receiver);
    graph = boardReceiverChart(row, baseline, result.omitted?.some(o => o.receiver === row.name));
    for (const [i, control] of receiverButtons.entries()) control.setAttribute('aria-pressed', String(i === index));
    receiverLabel.textContent = name + ' · 受扰端波形' + (result.known_terms_only ? '（仅已取得的耦合项）' : '');
    canvas.setAttribute('aria-label', name + ' 的受扰波形');
    active.clear();
    legend.replaceChildren();
    for (const [key, label, color] of graph.series) {
      const aggregate = key === 'total_mV' || key === 'baseline_mV';
      const source = key.startsWith('source_');
      if (aggregate || (source ? cfg.sources.length > 1 : cfg.sources.length === 1)) active.add(key);
      const control = node('input');
      control.type = 'checkbox';
      control.checked = active.has(key);
      control.onchange = () => {
        if (control.checked) active.add(key);
        else active.delete(key);
        paint();
      };
      const item = node('label');
      const dot = node('i', null, 'si-dot');
      dot.style.setProperty('--dot', key === 'baseline_mV' ? 'var(--si-before)' :
        key === 'total_mV' && baseline ? 'var(--si-after)' : color);
      item.append(control, dot, document.createTextNode(label));
      legend.append(item);
    }
    const partial = result.known_terms_only || result.omitted?.length || result.peec?.status === 'fallback';
    const margin = receiver.limit_mV - row.peak_abs_mV;
    // A partial trace cannot establish the sign or magnitude of total noise.
    margins.dataset.tone = stale || partial ? 'partial' : margin < 0 ? 'exceeded' : 'normal';
    margins.textContent = (partial ? '结果不完整或已降级，无法判定总余量' :
      (margin < 0 ? '峰值超出 ' : '峰值余量 ') + fmt(Math.abs(margin), 'mV')) +
      ' · 首次超限 ' + (finite(row.first_exceeded_ns) ? fmt(row.first_exceeded_ns, 'ns') :
        partial ? '已知项未超限' : '未超限');
    const limits = '绝对峰值时刻 ' + fmt(row.peak_ns, 'ns') + ' · 采样时刻 ' + fmt(row.sample_ns, 'ns') +
      ' · 电压阈值 ±' + fmt(receiver.limit_mV, 'mV');
    detail.replaceChildren(node('p', limits, 'si-help'),
      ...boardFilterNotes(receiver, baseline).map(message => node('p', message, 'si-help')));
    if (baseline) {
      const { grid, body: rows } = table(['滤波对照', '未滤波', '滤后', '变化量']);
      for (const [label, key, unit] of [['绝对峰值', 'peak_abs_mV', 'mV'], ['采样电压', 'sample_mV', 'mV'],
        ['超限累计', 'over_limit_ns', 'ns']]) {
        const tr = rows.insertRow();
        rowHeader(tr, label);
        rowValues(tr, [fmt(baseline[key], unit), fmt(row[key], unit), fmt(row[key] - baseline[key], unit)]);
      }
      detail.append(grid);
    }
    const { grid, body: rows } = table(['施扰源', '频率', '贡献绝对峰值', '采样贡献']);
    const frequencies = frequencyLabels(row.contributions.map(s => s.frequency_kHz * 1000));
    for (const [i, source] of row.contributions.entries()) {
      const tr = rows.insertRow();
      const sourceIndex = cfg.sources.findIndex(entry => entry.name === source.name);
      const link = sourceIndex < 0 ? source.name : button(source.name, () => onSelect?.(index, sourceIndex));
      if (sourceIndex >= 0) link.title = '在当前视图高亮该施扰网和受扰网';
      rowHeader(tr, link);
      rowValues(tr, [frequencies[i], fmt(source.peak_abs_mV, 'mV'), fmt(source.sample_mV, 'mV')]);
      if (finite(source.frequency_kHz)) tr.cells[1].title = source.frequency_kHz + ' kHz';
    }
    if (row.contributions.length) detail.append(grid);
    if (!baseline) detail.append(node('p', '此通道没有同次未滤波基线。', 'si-help'));
    else {
      detail.append(node('p', '基线保留原激励、板图耦合及接收负载。短接指定串阻和串联等效元件，移除附加并联电容及外接支路。', 'si-help'));
      if (!commonBins(row.spectrum, baseline.spectrum))
        detail.append(node('p', '无法同频对照 · ' + (baseline.spectrum?.reason || row.spectrum?.reason ||
          '未取得相同频格的有限记录频谱'), 'si-help'));
    }
    if (row.spectrum) detail.append(spectrumPanel(row.spectrum, index, result.known_terms_only || result.omitted?.length, baseline?.spectrum, stale));
    const cautions = [...(result.waveform.warnings ?? []), ...(row.warnings ?? [])];
    if (cautions.length) detail.append(warningDetails('波形模型说明', cautions));
    setWindow(result.waveform.engine === 'ngspice' ? 'cycle' : 'peak');
  }

  function expire() {
    stale = true;
    section.setAttribute('aria-label', '已过期的上次瞬态结果');
    heading.firstChild.textContent = '上次瞬态结果 · 已过期';
    downloads.hidden = true;
    csv.disabled = spice.disabled = true;
    spiceHelp.textContent = '过期结果已停用导出和板图定位。';
    reference.textContent = reference.textContent.replace('选择矩阵单元在板图定位对应端口。', '');
    for (const el of matrix.querySelectorAll('button')) el.disabled = true;
    for (const btn of detail.querySelectorAll('button')) if (btn.textContent.includes('导出')) btn.disabled = true;
    margins.dataset.tone = 'partial';
  }

  function clear() {
    stale = false;
    result = cfg = selected = selectedCell = receiverButtons = graph = row = range = cursor = null;
    active.clear();
    for (const element of [downloads, omitted, matrix, summary, notes, legend, detail]) element.replaceChildren();
    reference.textContent = margins.textContent = readout.textContent = '';
    spice.disabled = true;
    spiceHelp.textContent = '';
    spiceError.hidden = true;
    paintWave(canvas, null);
    empty.hidden = false;
    body.hidden = true;
  }

  function show(data, config, receiverIndex = 0) {
    clear();
    const matches = waveform => waveform?.multi && waveform.receivers?.length === config.receivers.length &&
      waveform.receivers.every((entry, index) => entry.name === config.receivers[index].name);
    if (!config.sources.length || !config.receivers.length || !matches(data.waveform) ||
        (data.baseline && (!matches(data.baseline) || !comparableBaseline(data.waveform, data.baseline))) || data.matrix?.length !== config.receivers.length ||
        data.matrix.some(pairs => pairs?.length !== config.sources.length)) {
      throw Error('板上求解返回的波形或耦合矩阵与端口配置不一致。');
    }
    result = data;
    cfg = config;
    const legacy = usesLegacyClosure(cfg);
    reference.textContent = '默认参考网 ' + cfg.reference + ' · Cm 互容 · M 有向互感 · Rt 有向回流转移电阻。' +
      '选择矩阵单元在板图定位对应端口。' + (data.extraction_reused ? '本次复用已提取的耦合参数。' : '');
    reference.textContent += legacy ? ' 本次使用旧工程保存的端部闭合设定。' : ' 本次使用当前 PCBA 端点等效直连。';
    if (data.peec?.applied) reference.textContent += ' 本次波形的 M/R 项由 PEEC 转移阻抗替换，矩阵内的原 M/R 供对照。';
    if (cfg.reference_link) {
      const l = cfg.reference_link;
      reference.textContent += ' 单点跨接 ' + route(l.net + ' / ' + l.pad, l.other_net + ' / ' + l.other_pad) +
        '，电阻 ' + fmt(l.resistance_mOhm, 'mΩ') + '。';
    }
    makeMatrix();
    makeSummary();
    if (data.known_terms_only || data.omitted?.length) {
      const notice = node('p', '仅计算已取得的耦合项。以下缺项未计入扰动，峰值、采样和超限统计均为部分结果。', 'si-notice');
      notice.dataset.tone = 'warn';
      notice.setAttribute('role', 'status');
      omitted.append(notice);
      if (data.omitted?.length) {
        const reasons = warningDetails('缺项原因 · ' + data.omitted.length, data.omitted.map(item => {
          const side = item.side === 'source' ? '源侧 ' : item.side === 'input' ? '接收侧 ' : '';
          const term = side + (TERM_LABELS[item.term] ?? item.term);
          return route(item.source, item.receiver) + ' · ' + term + (item.net ? '（' + item.net + '）' : '') + ' · ' + item.reason;
        }));
        reasons.open = data.omitted.length <= 3;
        omitted.append(reasons);
      }
    }
    const warnings = data.warnings ?? [];
    const critical = new Set([...(data.critical_warnings ?? []),
      ...warnings.filter(message => /变号|改变符号|极性|未通过.*复核/.test(message))]);
    const display = items => legacy ? [...items] : [...items].map(pcbaClosureNote);
    if (critical.size) notes.append(warningList(display(critical)));
    const assumptions = warnings.filter(message => !critical.has(message));
    if (assumptions.length) notes.append(warningDetails('板上提取假设与限制', display(assumptions)));
    downloads.replaceChildren(createSignalDownloads(config, { ...data, action: 'board_transient' }));
    const advanced = data.waveform.engine === 'ngspice';
    const tooLarge = advanced && !data.known_terms_only && !data.waveform.deck;
    spice.disabled = Boolean(tooLarge || data.known_terms_only || data.omitted?.length || data.peec?.applied);
    spice.textContent = advanced ? '导出整组 ngspice 网表' : '导出当前通道 ngspice 网表';
    spiceHelp.textContent = (spice.disabled ? '当前结果存在耦合缺项，补齐后可导出。' : '') +
      '网表用于独立电路复核，需使用外部 ngspice。';
    if (data.peec?.applied) spiceHelp.textContent = '当前多频转移阻抗波形可导出 CSV，集中参数网表无法复现该回流模型。';
    else if (tooLarge) spiceHelp.textContent = '网表超过导出上限，可缩短时窗后重算。';
    else if (advanced && !spice.disabled) spiceHelp.textContent =
      'CSV 为图上采样点。复算网表可用 ngspice -n -b -r trace.raw SI-board.cir';
    windowButtons.get('cycle').textContent = advanced ? '全时窗' : data.waveform.mixed_frequency ? '全联合周期' : '全周期';
    empty.hidden = true;
    body.hidden = false;
    showReceiver(cfg.receivers[receiverIndex] ? receiverIndex : 0);
  }

  clear();
  return { show, clear, paint, expire };
}
