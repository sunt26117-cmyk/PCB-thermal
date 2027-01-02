import { node, button } from './signal-integrity-screen.js';
import { reading as fmt, frequencyLabels } from './si-display.js';

function plot(rows) {
  const x = rows.map(r => Math.log10(r[0]));
  const curves = [1, 3].map(i => rows.map(r => Math.log10(Math.max(1e-30, Math.hypot(r[i], r[i+1])))));
  const low = Math.min(...curves.flat()), high = Math.max(...curves.flat());
  const chart = node('div', null, 'si-fit-chart');
  const axis = node('div', null, 'si-fit-axis');
  axis.append(node('span', fmt(10**high) + ' Ω'), node('span', fmt(10**low) + ' Ω'));
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 500 180');
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', '原始与拟合阻抗幅值双对数图');
  curves.forEach((ys, i) => {
    const path = document.createElementNS(svg.namespaceURI, 'polyline');
    path.setAttribute('points', ys.map((v, j) => [
      3 + 494*(x[j]-x[0])/(x.at(-1)-x[0]), 176 - 172*(v-low)/(high-low || 1),
    ].join(',')).join(' '));
    path.setAttribute('vector-effect', 'non-scaling-stroke');
    path.setAttribute('fill', 'none');
    path.setAttribute('stroke', i ? 'var(--si-before)' : 'var(--si-after)');
    path.setAttribute('stroke-width', i ? '2' : '3');
    if (i) path.setAttribute('stroke-dasharray', '7 5');
    svg.append(path);
  });
  const ticks = node('div', null, 'si-spectrum-axis');
  const ends = [rows[0][0], rows.at(-1)[0]];
  frequencyLabels(ends).forEach((text, i) => {
    const tick = node('span', text);
    tick.title = ends[i] + ' Hz';
    ticks.append(tick);
  });
  chart.append(axis, svg, ticks);
  return chart;
}

export function fitEditor(part, request, apply) {
  const box = node('details', null, 'si-fit-editor');
  const file = node('input');
  file.type = 'file';
  file.accept = '.txt,.csv';
  file.style.maxWidth = '100%';
  const fields = node('div', null, 'si-fields');
  const controls = {};
  function field(key, title, value = '') {
    const label = node('label', null, 'si-field');
    const input = node('input');
    input.type = 'number';
    input.step = 'any';
    input.value = value;
    controls[key] = input;
    label.append(node('span', title), input);
    fields.append(label);
  }
  field('start_Hz', '起频 Hz（空为首点）');
  field('stop_Hz', '止频 Hz（空为末点）');
  if (part.kind !== 'C') field('dcr_ohm', '固定 DCR Ω（请核实）', part.dcr_ohm);
  field('rms_pct', 'RMS 上限 %', 5);
  field('max_pct', '最大误差上限 %', 10);
  const result = node('div', null, 'si-help');
  let version = 0;
  function clear() {
    version++;
    result.replaceChildren();
  }
  box.invalidate = key => {
    clear();
    if (key === 'dcr_ohm') controls[key].value = part[key];
  };
  box.oninput = clear;
  file.onchange = clear;
  const cancel = button('取消', () => {
    clear();
    box.open = false;
  });
  const run = button('预览拟合', async () => {
    clear();
    const token = version;
    try {
      const source = file.files[0];
      if (!source || source.size > 512000) throw Error('请选择 512 KB 以内的 UTF-8 TXT / CSV');
      const cfg = { action: 'impedance_fit', kind: part.kind };
      for (const [key, input] of Object.entries(controls)) {
        if (!input.validity.badInput && !input.value && key.endsWith('_Hz')) continue;
        if (!Number.isFinite(input.valueAsNumber)) throw Error('请检查频段、固定参数与误差上限');
        cfg[key] = input.valueAsNumber;
      }
      result.textContent = '拟合中…';
      cfg.text = await source.text();
      if (token !== version) return;
      const data = await request(cfg);
      if (token !== version) return;
      const rows = data.curve;
      const fields = { ohm: ['Rp', 'Ω'], nH: ['L', 'nH'], pF: ['C', 'pF'],
        esr_ohm: ['ESR', 'Ω'], esl_nH: ['ESL', 'nH'], dcr_ohm: ['DCR', 'Ω'] };
      const values = Object.entries(data.params).map(([key, v]) => {
        const [label, unit] = fields[key];
        return label + ' ' + fmt(v) + ' ' + unit;
      });
      result.textContent = rows.length + ' 点 · 复阻抗相对 RMS ' + fmt(data.rms_pct) +
        '% · 最大 ' + fmt(data.max_pct) + '%';
      const table = node('details');
      table.append(node('summary', '逐点频率 / 原 R、X / 拟合 R、X（Ω）/ 误差 %'));
      const labels = frequencyLabels(rows.map(row => row[0]));
      const pre = node('pre');
      rows.forEach(([hz, ...values], i) => {
        const line = node('span', [labels[i], ...values.map(v => fmt(v))].join('\t') + '\n');
        line.title = hz + ' Hz';
        pre.append(line);
      });
      pre.style.cssText = 'overflow:auto;max-height:180px';
      table.append(pre);
      result.append(node('p', values.join(' · ')), node('p', '|Z| 双对数图 · 蓝实线原始 / 橙虚线拟合'),
        plot(rows), table, node('p', data.reason || '达到选区数值门槛，不能保证物理精度或带外响应。'));
      if (data.applicable === true) result.append(button('确认应用到此元件', () => {
        if (token !== version || !box.isConnected) return;
        try {
          apply(data.params, {
            first_Hz: rows[0][0], last_Hz: rows.at(-1)[0], points: rows.length,
            rms_pct: data.rms_pct, max_pct: data.max_pct,
            rmsLimit: cfg.rms_pct, maxLimit: cfg.max_pct,
          });
        } catch (error) {
          result.textContent = error.message;
        }
      }));
    } catch (error) {
      if (token === version) result.textContent = error.message;
    }
  });
  box.append(node('summary', '导入阻抗曲线并拟合'),
    node('p', 'UTF-8 表头示例 Frequency(MHz),R(Ω),X(Ω) 或 Hz,|Z|(Ω),Phase(°)。支持 Hz/kHz/MHz/GHz，至少 6 个递增点。仅幅值不足。', 'si-help'),
    file, fields, node('p', '按文件测量偏置和温度固定，小信号模型不外推工况。仅更新接收端等效参数，不改变板图连接。', 'si-help'),
    run, cancel, result);
  return box;
}
