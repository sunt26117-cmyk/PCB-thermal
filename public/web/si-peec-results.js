import { formatValue } from './signal-integrity-core.js';
import { node } from './signal-integrity-screen.js';

const format = (value, unit = '') => Number.isFinite(value) ? formatValue(value, 6) + (unit && ' ' + unit) : '—';

export function returnGrid(result, frequency, index) {
  if (result?.status !== 'estimated' || !Array.isArray(result.box_mm) || result.box_mm.length !== 4 ||
      !result.box_mm.every(Number.isFinite) || !Number.isFinite(result.mesh_mm) || result.mesh_mm <= 0 ||
      !Number.isInteger(result.nx) || !Number.isInteger(result.ny) || result.nx < 1 || result.ny < 1 ||
      result.nx * result.ny > 1_000_000 || !Array.isArray(frequency?.layers)) return null;
  const layer = frequency.layers.find(item => item.index === index);
  const cells = layer?.sheet_A_m;
  if (!Array.isArray(cells) || cells.length !== result.nx * result.ny) return null;
  let max = 0;
  for (const value of cells) {
    if (!Number.isFinite(value) || value < 0) return null;
    max = Math.max(max, value);
  }
  if (!max) return null;
  return { cells, max, nx: result.nx, ny: result.ny, pitch: result.mesh_mm, box: result.box_mm,
    layer: layer.index, share: layer.share_pct, frequency: frequency.frequency_Hz };
}

const field = (label, control) => {
  const host = node('label', null, 'si-field');
  host.append(node('span', label), control);
  return host;
};
const choices = (element, values, index) => {
  element.replaceChildren(...values.map(([value, text]) => new Option(text, value)));
  if (index !== undefined) element.value = index;
};

function table(host, headers, rows) {
  if (!rows.length) return;
  const el = node('table', null, 'si-screen-table');
  const head = el.createTHead().insertRow();
  for (const label of headers) {
    const cell = node('th', label);
    cell.scope = 'col';
    head.append(cell);
  }
  const body = el.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.insertCell().textContent = value;
  }
  const scroll = node('div', null, 'si-grid-scroll');
  scroll.append(el);
  host.append(scroll);
}

export function createPeecResults({ host, redraw, switchLayer, getLayer }) {
  const heading = node('h4', '多频 PEEC 回流');
  const status = node('p', null, 'si-notice');
  status.setAttribute('role', 'status');
  status.id = 'si-peec-status';
  const warnings = node('ul', null, 'si-help');
  const controls = node('div', null, 'si-fields');
  const source = node('select');
  const freq = node('select');
  const layer = node('select');
  source.id = 'si-peec-source';
  freq.id = 'si-peec-frequency';
  layer.id = 'si-peec-layer';
  controls.append(field('施扰源', source), field('回流频点', freq), field('回流图铜层', layer));
  const figures = node('div');
  const zt = node('details', null, 'si-chain');
  const transferRows = node('div');
  zt.append(node('summary', '复转移阻抗 Zt（mΩ）'), transferRows);
  const overlay = node('input');
  overlay.type = 'checkbox';
  overlay.id = 'si-peec-overlay';
  const show = node('label', null, 'si-check');
  show.append(overlay, document.createTextNode('在左侧显示单位激励回流云图'));
  host.append(heading, status, warnings, controls, show, figures, zt);
  let current, point, grid;

  function update() {
    const index = getLayer();
    layer.value = index;
    grid = returnGrid(current, point, index);
    const channel = point?.layers?.find(row => row.index === index);
    figures.replaceChildren(node('p', (point?.selected_by ? '频格 n=' : '谐波 ') + (point?.harmonic ?? '—') + ' · 激励峰值 ' +
      format(point?.current_peak_A, 'A') + ' · 当前层回流幅值占比 ' + format(channel?.share_pct, '%') +
      (grid ? ' · 1 A 云图最大值 ' + format(grid.max, 'A/m') : ' · 此层无可显示的回流网格'), 'si-help'));
    const drive = current?.drives?.[Number(source.value)];
    if (drive?.resolution_Hz) {
      if (!point) figures.replaceChildren();
      const describe = (key, unit) => {
        const meta = drive[key];
        const gap = meta.max_gap_ns == null ? '已定义折点' :
          '最大间隔 ' + format(meta.max_gap_ns, 'ns') + '，每周期至少 8 间隔，上限 ' + format(meta.limit_Hz, 'Hz');
        return unit + ' · DC ' + format(meta.dc, unit) + ' · ' + gap + ' · 扫描至 ' + format(meta.last_Hz, 'Hz');
      };
      figures.prepend(node('p', '记录 0–' + format(drive.duration_ns, 'ns') +
        ' · Δf ' + format(drive.resolution_Hz, 'Hz') + ' · 上限 500 MHz', 'si-help'),
        node('p', describe('current', 'A'), 'si-help'), node('p', describe('voltage', 'V'), 'si-help'));
      if (!point) {
        figures.append(node('p', '无有效电流频点，未生成回流图。', 'si-help'));
      } else {
        const phasor = (key, unit) => {
          if (!Number.isFinite(point[key + '_peak_' + unit])) return '超出扫描范围';
          if (!point.harmonic) return format(point[key + '_real_' + unit], unit);
          return format(point[key + '_peak_' + unit], unit) + ' ∠ ' + format(point[key + '_phase_deg'], '°');
        };
        figures.append(node('p', point.selected_by.join(' / ') + ' · I ' + phasor('current', 'A') +
          ' · V ' + phasor('voltage', 'V'), 'si-help'));
        if (grid) figures.append(node('p', '云图为 1 A 单位响应 · 本频点实际面电流幅值最大 ' +
          format(grid.max * point.current_peak_A, 'A/m'), 'si-help'));
      }
    }
    if (point?.cut) {
      const cut = point.cut;
      figures.append(node('p', cut.axis.toUpperCase() + ' = ' + format(cut.at_mm, 'mm') +
        ' 截面 · 1 A 激励的净电流分流 · 复数闭合误差 ' + format(cut.error_A, 'A'), 'si-help'));
      const rows = point.layers.map(row => ['L' + (row.index + 1) + ' · ' + row.name,
        format(row.cut_real_A), format(row.cut_imag_A)]);
      rows.push(['跨截面连接', format(cut.branch_real_A), format(cut.branch_imag_A)]);
      table(figures, ['层 / 跨接', '实部 (A)', '虚部 (A)'], rows);
      if (drive?.resolution_Hz) {
        const actual = [...point.layers, cut].map((row, i) => [
          row === cut ? '跨截面连接' : 'L' + (i + 1) + ' · ' + row.name,
          format(row.actual_real_A), format(row.actual_imag_A)]);
        table(figures, ['实际截面净流 · 含相位', '实部 (A)', '虚部 (A)'], actual);
      }
    }
    const branches = point?.branches ?? [];
    if (branches.length) {
      const details = node('details', null, 'si-chain si-peec-branches');
      details.append(node('summary', '过孔与参考网跨接电流 · 1 A 单位响应 · ' + branches.length + ' 条'));
      table(details, ['支路', '实部 (A)', '虚部 (A)'], branches.map(row =>
        [row.name, format(row.real_A), format(row.imag_A)]));
      figures.append(details);
    }
    transferRows.replaceChildren();
    const transfers = point?.transfers ?? [];
    zt.hidden = !transfers.length;
    table(transferRows, ['受扰端', '实部', '虚部', '幅值', '相位 (°)'], transfers.map(row =>
      [row.receiver, format(row.real_mOhm), format(row.imag_mOhm), format(Math.hypot(row.real_mOhm, row.imag_mOhm)),
        format(Math.atan2(row.imag_mOhm, row.real_mOhm) * 180 / Math.PI)]));
  }

  function setPoint(focusLayer) {
    point = current?.drives?.[Number(source.value)]?.frequencies?.[Number(freq.value)];
    const layers = point?.layers ?? [];
    choices(layer, layers.map(row => [row.index, 'L' + (row.index + 1) + ' · ' + row.name + ' · ' + format(row.share_pct, '%')]));
    if (focusLayer && !returnGrid(current, point, getLayer())) {
      const strongest = layers.reduce((a, b) => !a || b.share_pct > a.share_pct ? b : a, null);
      if (strongest && strongest.share_pct > 0) switchLayer(strongest.index);
    }
    update();
    redraw();
  }

  function setSource(index, focusLayer) {
    if (!current?.drives?.[index]) return;
    source.value = index;
    const frequencies = current.drives[index].frequencies;
    const finite = current.drives[index].resolution_Hz;
    choices(freq, frequencies.map((row, i) => [i, finite ?
      row.frequency_Hz + ' Hz · n=' + row.harmonic : format(row.frequency_Hz / 1000, 'kHz') + ' · H' + row.harmonic]), 0);
    setPoint(focusLayer);
  }

  source.onchange = () => setSource(Number(source.value), false);
  freq.onchange = () => setPoint(false);
  layer.onchange = () => { switchLayer(Number(layer.value)); update(); redraw(); };
  overlay.onchange = () => setPoint(overlay.checked);

  function present(data, config) {
    current = data?.mode === config?.mode && ['estimated', 'fallback'].includes(data?.status) ? data : null;
    point = grid = null;
    host.hidden = !config;
    overlay.checked = false;
    zt.open = false;
    const available = current?.status === 'estimated' && current.drives?.length > 0;
    controls.hidden = show.hidden = figures.hidden = zt.hidden = !available;
    status.dataset.tone = available ? '' : 'warn';
    status.textContent = available ? (current.applied ? '已用多频转移阻抗计算回流瞬态。' : 'PEEC 回流预览。波形采用原耦合模型。') :
      'PEEC 已降级，波形使用原耦合模型。';
    const messages = current?.warnings ?? (config ? ['求解器未返回 PEEC 结果。'] : []);
    warnings.replaceChildren(...messages.map(message => node('li', message)));
    warnings.hidden = !warnings.childElementCount;
    if (!available) return;
    choices(source, current.drives.map((row, index) => [index, row.source]), 0);
    setSource(0, false);
  }

  present(null);
  return { present, selectSource(index) { setSource(index, false); },
    layerChanged() { if (point) update(); }, drawing() { return overlay.checked && grid ? grid : null; } };
}
