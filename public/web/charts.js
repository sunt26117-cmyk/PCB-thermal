// Precision Engineering Charts: Transient Temperature Curves, Colorbar, & Thermal Coupling Matrix

import { buildColormapLUT } from './physics-utils.js';

const CURVE_PALETTE = [
  '#0d9488',
  '#2563eb',
  '#e11d48',
  '#d97706',
  '#7c3aed',
  '#0891b2',
  '#65a30d',
  '#db2777',
];

export function renderColorbar(canvas, ticksEl, colormapName, minC, maxC) {
  if (!canvas || !ticksEl) return;
  const ctx = canvas.getContext('2d');
  const h = 256;
  canvas.width = 14;
  canvas.height = h;
  const lut = buildColormapLUT(colormapName);
  const img = ctx.createImageData(14, h);
  const d = img.data;
  for (let y = 0; y < h; y++) {
    const idx = (255 - y) * 4;
    for (let x = 0; x < 14; x++) {
      const o = (y * 14 + x) * 4;
      d[o] = lut[idx];
      d[o + 1] = lut[idx + 1];
      d[o + 2] = lut[idx + 2];
      d[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const steps = 5;
  const labels = [];
  for (let i = 0; i < steps; i++) {
    const val = maxC - ((maxC - minC) * i) / (steps - 1);
    labels.push(`<span>${val.toFixed(1)}</span>`);
  }
  ticksEl.innerHTML = labels.join('');
}

/**
 * Render crisp SVG transient temperature curves for probes, Tj nodes, heatsink blocks,
 * and optional measured CSV comparison series.
 */
export function renderTransientChart(host, resultData, project, view, measuredSeries = null) {
  if (!host) return;
  if (!resultData || !Array.isArray(resultData.t) || resultData.t.length < 2) {
    host.innerHTML =
      '<div style="height:100%;display:flex;align-items:center;justify-content:center;color:#64748b;font-size:12px;">点击右上角「开始仿真」后，此处将显示测点、结温与散热块瞬态温升曲线</div>';
    return;
  }

  const t = resultData.t;
  const amb = Number(project.ambient || 25);
  const cIdx = Math.max(0, Math.min((resultData.z[0]?.length || 1) - 1, view.caseIdx || 0));

  const series = [];
  // Probe curves
  (project.probes || []).forEach((probe, pIdx) => {
    const vals = t.map((_, ti) => amb + Number(resultData.z[ti]?.[cIdx]?.[pIdx] || 0));
    series.push({
      name: probe[0],
      values: vals,
      color: CURVE_PALETTE[series.length % CURVE_PALETTE.length],
      dashed: false,
    });
  });

  // Auxiliary nodes (Tj_*, HS_*, Shell_in)
  const auxNames = resultData.aux_names || [];
  auxNames.forEach((aname, aIdx) => {
    if (
      aname.startsWith('Tj_') ||
      aname.startsWith('HS_') ||
      aname === 'Shell_in' ||
      aname === 'Air'
    ) {
      const vals = t.map((_, ti) => amb + Number(resultData.aux?.[ti]?.[cIdx]?.[aIdx] || 0));
      series.push({
        name: aname,
        values: vals,
        color: CURVE_PALETTE[series.length % CURVE_PALETTE.length],
        dashed: aname.startsWith('Tj_') ? false : true,
      });
    }
  });

  if (!series.length && (!measuredSeries || !measuredSeries.length)) {
    host.innerHTML =
      '<div style="height:100%;display:flex;align-items:center;justify-content:center;color:#64748b;font-size:12px;">当前未配置测温点或结温节点；全层温度场已生成，请在 2D/3D 视图点击测温或查看「热点 Top-5」</div>';
    return;
  }

  const maxT = Math.max(t[t.length - 1], 1e-4);
  let yMin = amb;
  let yMax = amb + 5;
  for (const s of series) {
    for (const v of s.values) {
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    }
  }
  if (measuredSeries && measuredSeries.length) {
    for (const pt of measuredSeries) {
      if (pt.tempC > yMax) yMax = pt.tempC;
      if (pt.tempC < yMin) yMin = pt.tempC;
    }
  }
  const yPad = Math.max(1.5, (yMax - yMin) * 0.08);
  yMax += yPad;
  yMin = Math.floor(yMin - yPad * 0.3);

  const W = Math.max(520, host.clientWidth || 720);
  const H = Math.max(150, host.clientHeight || 168);
  const ml = 48;
  const mr = 16;
  const mt = 20;
  const mb = 26;
  const pw = W - ml - mr;
  const ph = H - mt - mb;

  const sx = (tv) => ml + (tv / maxT) * pw;
  const sy = (yv) => mt + ph - ((yv - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  let gridSvg = '';
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + ((yMax - yMin) * i) / 4;
    const py = sy(yv);
    gridSvg += `<line x1="${ml}" y1="${py.toFixed(1)}" x2="${W - mr}" y2="${py.toFixed(1)}" stroke="#e2e8f0" stroke-width="1"/>`;
    gridSvg += `<text x="${ml - 6}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="10" font-family="IBM Plex Mono, monospace">${yv.toFixed(1)}</text>`;
  }
  for (let i = 0; i <= 5; i++) {
    const tv = (maxT * i) / 5;
    const px = sx(tv);
    gridSvg += `<line x1="${px.toFixed(1)}" y1="${mt}" x2="${px.toFixed(1)}" y2="${mt + ph}" stroke="#f1f5f9" stroke-width="1"/>`;
    gridSvg += `<text x="${px.toFixed(1)}" y="${H - 7}" text-anchor="middle" fill="#64748b" font-size="10" font-family="IBM Plex Mono, monospace">${tv < 10 ? tv.toFixed(2) : tv.toFixed(1)}s</text>`;
  }

  let pathsSvg = '';
  const visibleSeries = series.slice(0, 10);
  for (const s of visibleSeries) {
    const d = s.values
      .map((v, i) => `${i === 0 ? 'M' : 'L'}${sx(t[i]).toFixed(1)},${sy(v).toFixed(1)}`)
      .join(' ');
    pathsSvg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="1.8" ${
      s.dashed ? 'stroke-dasharray="4 3"' : ''
    }/>`;
  }

  // Measured CSV points overlay
  let measSvg = '';
  if (measuredSeries && measuredSeries.length) {
    for (const pt of measuredSeries) {
      if (pt.t <= maxT * 1.05) {
        measSvg += `<circle cx="${sx(Math.min(maxT, pt.t)).toFixed(1)}" cy="${sy(pt.tempC).toFixed(1)}" r="3" fill="#0f172a" stroke="#ffffff" stroke-width="1"/>`;
      }
    }
  }

  const legendHtml = visibleSeries
    .map((s) => {
      const peakVal = Math.max(...s.values);
      return `<span style="display:inline-flex;align-items:center;gap:4px;margin-right:10px;font-size:11px;"><span style="width:10px;height:2.5px;background:${s.color};display:inline-block;"></span><span class="mono">${s.name}: 峰 ${peakVal.toFixed(1)}°C</span></span>`;
    })
    .join('');

  host.innerHTML = `
    <div style="display:flex;flex-wrap:wrap;gap:2px;margin-bottom:3px;color:#334155;">${legendHtml}</div>
    <svg width="100%" height="${H - 22}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      ${gridSvg}
      ${pathsSvg}
      ${measSvg}
      <text x="${ml - 6}" y="11" text-anchor="end" fill="#475569" font-size="10" font-weight="600" font-family="IBM Plex Mono, monospace">°C</text>
    </svg>
  `;
}

/**
 * Render the steady-state or transient thermal coupling matrix Z_ij (K/W) or actual load response.
 */
export function renderCouplingMatrix(container, resultData, project) {
  if (!container) return;
  if (!resultData || !resultData.steady) {
    container.innerHTML =
      '<p style="color:#94a3b8;font-size:13px;">完成仿真后此处展示热源-测点稳态热阻 / 温升耦合矩阵（在「单器件 1 W 矩阵」模式下为标准 K/W 热耦合矩阵）。</p>';
    return;
  }

  const isUnit = resultData.steady.length === project.sources.length && !resultData.nonlinearMode;
  const rows = isUnit
    ? project.sources.map((s) => `${s[0]} (1 W)`)
    : ['实际同时发热总工况'];
  const cols = (project.probes || []).map((p) => p[0]);
  if (!cols.length) {
    container.innerHTML =
      '<p style="color:#94a3b8;font-size:13px;">当前未配置测温点，热耦合矩阵需至少 1 个测温点；全板温度场请在 2D / 3D 视图查看。</p>';
    return;
  }
  const mat = resultData.steady;

  let maxVal = 0.01;
  for (const r of mat) {
    for (const v of r) if (v > maxVal) maxVal = v;
  }

  const header = `<tr><th>激励热源 \\ 测点 (${isUnit ? 'K/W' : 'ΔT K'})</th>${cols
    .map((c) => `<th>${c}</th>`)
    .join('')}</tr>`;

  const body = mat
    .map((r, ri) => {
      const cells = r
        .map((v) => {
          const alpha = Math.min(0.68, Math.max(0.05, (v / maxVal) * 0.68));
          return `<td style="background:rgba(13, 148, 136, ${alpha.toFixed(2)});color:#f8fafc;">${Number(
            v
          ).toFixed(2)}</td>`;
        })
        .join('');
      return `<tr><th style="text-align:left;">${rows[ri] || `Case ${ri + 1}`}</th>${cells}</tr>`;
    })
    .join('');

  container.innerHTML = `
    <div style="margin-bottom:10px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
      <strong style="font-size:13px;color:#f1f5f9;">${
        isUnit ? '三相桥多热源稳态热耦合阻抗矩阵 Z_ij (K/W)' : '当前负载工况各测点稳态温升 ΔT (K)'
      }</strong>
      <span style="font-size:11.5px;color:#94a3b8;">${
        isUnit
          ? '主对角线为自热阻，非对角线为相邻 MOS / 分流电阻间的热耦合强度'
          : '如需查看每个器件 1 W 独立耦合阻抗，请在「求解设置」切换为单器件 1 W 矩阵模式'
      }</span>
    </div>
    <table class="matrix-table"><thead>${header}</thead><tbody>${body}</tbody></table>
  `;
}
