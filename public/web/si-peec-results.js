import { frequencyLabels, measurement as format } from './si-display.js';
import { node } from './signal-integrity-screen.js';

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

export function table(host, headers, rows) {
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
  return body;
}

export function geometryNotes(data) {
  const notes = [];
  const via = data.via_contacts;
  if (via?.layer_contacts) {
    notes.push('孔壁 · ' + via.segments + ' 个实体段 / ' + via.branches + ' 条分支 · 多点接触 ' +
      via.multi_contacts + ' / ' + via.layer_contacts + ' · 实体接触弧映射最低 ' +
      format(100 * via.min_mapped_contact_fraction, '%') + '，平均 ' +
      format(100 * via.mean_mapped_contact_fraction, '%') + ' · 低于 90% 的层接触 ' + via.poorly_mapped_contacts + ' 个');
  }
  const routes = data.closure_geometry;
  if (routes?.length) {
    const describe = r => r.net + ' ' + (r.model === 'cad_anchor_approx' ? 'CAD 端点＋局部斜引线近似' : '原网格节点闭合');
    notes.push('板外闭合 · ' + routes.map(describe).join(' / '));
    if (routes.some(r => r.model === 'cad_anchor_approx'))
      notes.push('仅固定板外线的焊盘坐标，引线未提取实际接触阻抗。');
    if (routes.some(r => r.model === 'legacy_snapped') && data.mode === 'distributed')
      notes.push('部分路径沿用网格节点坐标。CAD 闭合限同一外层、直接且无过孔的焊盘路径。');
  } else if (data.mode === 'pair' && data.status === 'estimated') {
    notes.push('双回路沿用网格节点闭合。');
  }
  return notes;
}

function capacitanceSummary(host, cap) {
  const box = node('details', null, 'si-chain');
  box.id = 'si-peec-capacitance';
  box.append(node('summary', '相邻层平行板 · εr ' + format(cap.er) + ' · ' + cap.count +
    ' 条支路 · ΣC ' + format(cap.total_pF, 'pF')),
    node('p', '重叠面积 ' + format(cap.overlap_mm2, 'mm²') + ' · 已映射 ' + format(cap.mapped_mm2, 'mm²') +
      '。ΣC 是局部支路之和，不能作为端口等效电容。未计边缘场、介质损耗及未选铜网。', 'si-help'));
  table(box, ['层间', '间距 mm', '重叠 mm²', '映射 mm²', '支路数', 'ΣC pF'], cap.interfaces.map(r =>
    ['L' + r.upper + '–L' + r.lower, format(r.gap_mm), format(r.overlap_mm2), format(r.mapped_mm2), r.count, format(r.total_pF)]));
  const pairs = cap.interfaces.flatMap(r => (r.pairs ?? []).map(p => [
    'L' + r.upper + ' ' + p.top_net, 'L' + r.lower + ' ' + p.bottom_net, format(p.overlap_mm2), format(p.mapped_mm2), format(p.total_pF)]));
  table(box, ['上层铜网', '下层铜网', '交叠 mm²', '映射 mm²', 'ΣC pF'], pairs);
  host.append(box);
}

function pairResults(host, data) {
  const { ports, matrices, termination_ohm: r } = data;
  const ohm = value => value === 'open' ? '开路' : format(value, 'Ω');
  for (const [i, port] of ports.entries()) {
    host.append(node('p', (i ? 'N ' : 'P ') + port.net + ' · ' + port.start + ' → ' + port.end +
      ' · 回程 ' + port.reference + ' ' + port.ref_end + ' → ' + port.ref_start, 'si-help'));
  }
  host.append(node('p', '源串阻 P/N ' + ohm(r.rs_p) + ' / ' + ohm(r.rs_n) +
    ' · 对参考负载 ' + ohm(r.rl_p) + ' / ' + ohm(r.rl_n) + ' · 跨线 ' + ohm(r.rd), 'si-help'),
    node('p', '加载电压传输 · 幅值 V/V ∠ 相位 °。行是输出，列是激励。差模电压 P−N，共模电压 (P+N)/2。', 'si-help'));
  function polar([re, im]) {
    const mag = Math.hypot(re, im);
    return format(mag) + (mag < 1e-12 ? '\n∠ —' : '\n∠ ' + format(Math.atan2(im, re)*180/Math.PI) + '°');
  }
  const labels = frequencyLabels(matrices.map(f => f.frequency_Hz));
  const body = table(host, ['频率', 'Hdd', 'Hdc 共→差', 'Hcd 差→共', 'Hcc'],
    matrices.map((f, i) => [labels[i], ...f.h_mixed.flat().map(polar)]));
  host.append(node('p', '幅值小于 1e−12 不显示相位。网格 ' + format(data.mesh_mm, 'mm') +
    ' · 端部闭合高度 ' + format(data.closure_mm, 'mm') + ' · 单位列解通过残差检查仍需细化网格复核。', 'si-help'));
  for (const [i, f] of matrices.entries()) {
    body.rows[i].cells[0].title = f.frequency_Hz + ' Hz';
    const details = node('details', null, 'si-chain');
    details.append(node('summary', labels[i] + ' · 复矩阵与残差'));
    details.firstChild.title = f.frequency_Hz + ' Hz';
    const rows = [];
    for (const [label, values, suffix] of [
      ['Z (Ω)', f.z_ohm, ['PP', 'PN', 'NP', 'NN']],
      ['Zm (Ω)', f.zm_ohm, ['dd', 'dc', 'cd', 'cc']],
      ['H (V/V)', f.h_se, ['PP', 'PN', 'NP', 'NN']],
      ['H (V/V)', f.h_mixed, ['dd', 'dc', 'cd', 'cc']],
    ]) values.flat().forEach(([re, im], i) => rows.push([label + ' ' + suffix[i], format(re), format(im)]));
    table(details, ['输出 / 输入', '实部', '虚部'], rows);
    details.append(node('p', '最大节点 KCL ' + format(Math.max(...f.kcl_A), 'A') +
      ' · 互易差 ' + format(f.reciprocity_ohm, 'Ω') + ' · 损耗最小特征值 ' + format(f.min_loss_ohm, 'Ω') +
      ' · 1 V 加载 KCL ' + format(f.load_kcl_A, 'A') + ' · KVL ' + format(f.load_kvl_V, 'V'), 'si-help'));
    if (f.audits) {
      table(details, ['1 A 列', '平均有功 W', '功率差 W', '净位移残差 A'],
        f.audits.map((audit,j) => [j ? 'N' : 'P', format(audit.loss_W),
          format(audit.power_error_W), format(audit.conductor_balance_A)]));
    }
    host.append(details);
  }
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
  const pairHost = node('div');
  pairHost.id = 'si-peec-matrices';
  const scan = node('div', null, 'si-control-group');
  scan.id = 'si-peec-scan';
  host.append(heading, status, warnings, pairHost, controls, show, scan, figures, zt);
  let current, point, grid, expired = false;
  const remembered = new Map();
  function shortcuts(index) {
    scan.replaceChildren();
    const drive = current?.drives?.[Number(source.value)];
    if (!drive) return;
    function choice(text, pressed, click, disabled = false) {
      const btn = node('button', text, 'si-button');
      btn.type = 'button';
      btn.setAttribute('aria-pressed', String(pressed));
      btn.disabled = disabled;
      btn.onclick = click;
      scan.append(btn);
    }
    const labels = frequencyLabels(drive.frequencies.map(f => f.frequency_Hz));
    for (const [i, frame] of drive.frequencies.entries()) {
      const hz = frame.frequency_Hz;
      choice(hz ? labels[i] : '0 Hz · DC', frame === point, () => {
        freq.value = i;
        setPoint(false);
      });
      scan.lastChild.title = hz + ' Hz';
    }
    for (const row of point?.layers ?? []) {
      const usable = row.sheet_A_m?.some(v => v > 0);
      choice('L' + (row.index + 1) + (usable ? '' : ' · 无图'), row.index === index,
        () => { overlay.checked = true; switchLayer(row.index); }, expired || !usable);
    }
  }

  function update() {
    const index = getLayer();
    layer.value = index;
    grid = returnGrid(current, point, index);
    shortcuts(index);
    const channel = point?.layers?.find(row => row.index === index);
    const distributed = current?.mode === 'distributed';
    const excitation = distributed ? frequencyLabels([point.frequency_Hz])[0] + ' · 1 A 单位激励' :
      (point?.selected_by ? '频格 n=' : '谐波 ') + (point?.harmonic ?? '—') + ' · 激励峰值 ' + format(point?.current_peak_A, 'A');
    figures.replaceChildren(node('p', excitation + ' · 当前层回流幅值占比 ' + format(channel?.share_pct, '%') +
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
    if (distributed && point) {
      const z = point.z_loop_mOhm;
      table(figures, ['阻抗 (mΩ)', '实部', '虚部'], [
        ['施扰 Z · 压降 / I', format(z.real), format(z.imag)],
        ...point.transfers.map(r => [r.receiver + ' 开路感应 Zt', format(r.real_mOhm), format(r.imag_mOhm)]),
      ]);
      figures.append(node('p', '网格 ' + format(current.mesh_mm, 'mm') + ' · 最大节点 KCL 残差 ' +
        format(point.kcl_error_A, 'A') + ' · 电容支路幅值之和 ' + format(point.cap_abs_A, 'A') + '（含环流）', 'si-help'));
      const residuals = node('details', null, 'si-chain');
      residuals.append(node('summary', '电荷与功率残差'),
        node('p', '局部 I − jωCΔV 最大幅值 ' + format(point.cap_law_error_A, 'A') +
          ' · 导体净位移电流最大幅值 ' + format(point.conductor_balance_A, 'A') +
          ' · 有功损耗平衡误差 ' + format(point.power_error_W, 'W'), 'si-help'));
      if (point.signal_drop_mV && point.return_drop_mV) {
        table(residuals, ['端点电势差 (mV)', '实部', '虚部'], [
          ['去程 · 起点减终点', format(point.signal_drop_mV.real), format(point.signal_drop_mV.imag)],
          ['回程 · 回流方向', format(point.return_drop_mV.real), format(point.return_drop_mV.imag)],
        ]);
        residuals.append(node('p', '电势差未含外部闭合段。1 A ' + (point.frequency_Hz ? '峰值' : '直流') +
          '激励的平均有功损耗 ' + format(point.loss_W, 'W'), 'si-help'));
      }
      figures.append(residuals);
      if (!point.cut) figures.append(node('p', '无可用回流截面，无法分列导电与位移净电流。', 'si-help'));
    }
    if (point?.cut) {
      const cut = point.cut;
      figures.append(node('p', cut.axis.toUpperCase() + ' = ' + format(cut.at_mm, 'mm') +
        ' 截面 · 1 A 激励的净电流分流 · 复数闭合误差 ' + format(cut.error_A, 'A'), 'si-help'));
      const rows = point.layers.map(row => ['L' + (row.index + 1) + ' · ' + row.name,
        format(row.cut_real_A), format(row.cut_imag_A)]);
      rows.push(['跨截面连接', format(cut.branch_real_A), format(cut.branch_imag_A)]);
      if (distributed) {
        rows.push(['位移净电流', format(cut.displacement_real_A), format(cut.displacement_imag_A)]);
        figures.append(node('p', '各层导电电流与跨截面连接按回程取正。位移净电流从回程起点一侧的参考铜流向其他网络，三项复数之和应为 1 A。', 'si-help'));
      }
      table(figures, [distributed ? '导电 / 位移' : '层 / 跨接', '实部 (A)', '虚部 (A)'], rows);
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
    freq.title = point ? point.frequency_Hz + ' Hz' : '';
    const layers = point?.layers ?? [];
    choices(layer, layers.map(row => [row.index, 'L' + (row.index + 1) + ' · ' + row.name + ' · ' + format(row.share_pct, '%')]));
    if (point) remembered.set(current.drives[Number(source.value)].source, point.frequency_Hz);
    if (!expired && focusLayer && !returnGrid(current, point, getLayer())) {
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
    const previous = remembered.get(current.drives[index].source);
    const selected = Math.max(0, frequencies.findIndex(row => row.frequency_Hz === previous));
    const labels = frequencyLabels(frequencies.map(row => row.frequency_Hz));
    choices(freq, frequencies.map((row, i) => [i, current.mode === 'distributed' ? labels[i] : labels[i] + (finite ? ' · n=' : ' · H') + row.harmonic]), selected);
    frequencies.forEach((row, i) => { freq.options[i].title = row.frequency_Hz + ' Hz'; });
    setPoint(focusLayer);
  }

  source.onchange = () => setSource(Number(source.value), false);
  freq.onchange = () => setPoint(false);
  layer.onchange = () => { switchLayer(Number(layer.value)); update(); redraw(); };
  overlay.onchange = () => setPoint(overlay.checked);

  function present(data, config) {
    current = data?.mode === config?.mode && ['estimated', 'fallback'].includes(data?.status) ? data : null;
    const distributed = config?.mode === 'distributed' || config?.distributed;
    if (distributed && current?.status === 'estimated' && (!current.distributed?.interfaces?.length ||
        current.applied !== false || !(config.mode === 'pair' ? current.matrices?.length : current.drives?.[0]?.frequencies?.length))) {
      current = null;
    }
    point = grid = null;
    host.hidden = !config;
    expired = overlay.disabled = layer.disabled = overlay.checked = false;
    for (const element of [scan, source, freq, layer, figures, transferRows]) element.replaceChildren();
    if (!config) remembered.clear();
    else if (current?.drives) for (const name of remembered.keys()) {
      if (!current.drives.some(d => d.source === name)) remembered.delete(name);
    }
    zt.open = false;
    const available = current?.status === 'estimated' && current.drives?.length > 0;
    scan.hidden = controls.hidden = show.hidden = figures.hidden = zt.hidden = !available;
    status.dataset.tone = available ? '' : 'warn';
    status.textContent = available ? (current.applied ? '已用多频转移阻抗计算回流瞬态。' : 'PEEC 回流预览。波形采用原耦合模型。') :
      'PEEC 已降级，波形使用原耦合模型。';
    const messages = current?.warnings ?? (config ? ['求解器未返回 PEEC 结果。'] : []);
    warnings.replaceChildren(...[...messages, ...geometryNotes(current ?? {})].map(message => node('li', message)));
    warnings.hidden = !warnings.childElementCount;
    pairHost.replaceChildren();
    if (distributed && current?.status === 'estimated') {
      status.textContent = '分布电容与回流预览 · 原瞬态波形及集中互容 Cm 不变';
      capacitanceSummary(pairHost, current.distributed);
    }
    if (current?.mode === 'pair' && current.status === 'estimated' && current.matrices?.length) {
      status.dataset.tone = '';
      status.textContent = (distributed ? '含分布电容 · ' : '') + '双回路 Z 与加载共差模预览 · 原瞬态波形不变';
      pairResults(pairHost, current);
    }
    if (!available) return;
    choices(source, current.drives.map((row, index) => [index, row.source]), 0);
    setSource(0, false);
  }

  present(null);
  function expire() {
    expired = overlay.disabled = layer.disabled = true;
    overlay.checked = false;
    status.textContent = '过期快照 · 已停用板图投影。' + status.textContent;
    shortcuts(getLayer());
  }
  return { present, expire, selectSource(index) { setSource(index, false); },
    layerChanged() { if (point) update(); }, drawing() { return overlay.checked && grid ? grid : null; } };
}
