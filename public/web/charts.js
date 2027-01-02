// Precision Engineering Charts: Transient Temperature Curves, Colorbar, & Thermal Coupling Matrix

import { buildColormapLUT, formatTimeLabel } from './physics-utils.js';
import { isUnitResponse, steadyOnly, temperatureSeries } from './thermal-response.js';

const CURVE_PALETTE_DARK = [
  '#2dd4bf',
  '#60a5fa',
  '#fb7185',
  '#fbbf24',
  '#c084fc',
  '#4ade80',
  '#38bdf8',
  '#f472b6',
];

const CURVE_PALETTE_LIGHT = [
  '#0f766e',
  '#2563eb',
  '#e11d48',
  '#b45309',
  '#7c3aed',
  '#0891b2',
  '#65a30d',
  '#db2777',
];

const PICKED_PALETTE_DARK = [
  '#f87171',
  '#d8b4fe',
  '#fb923c',
  '#38bdf8',
  '#4ade80',
  '#fda4af',
];

const PICKED_PALETTE_LIGHT = [
  '#dc2626',
  '#9333ea',
  '#ea580c',
  '#0284c7',
  '#16a34a',
  '#be123c',
];

function isLightUiTheme() {
  return typeof document !== 'undefined' && document.documentElement?.dataset?.theme === 'light';
}

function escapeSvgText(text) {
  return String(text ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function getChartTheme() {
  if (typeof document === 'undefined' || typeof getComputedStyle === 'undefined') {
    return {
      grid: '#252b37',
      gridSub: '#1c212b',
      axis: '#8b95a7',
      empty: '#697386',
      pointStroke: '#171a21',
      measFill: '#f1f5f9',
      textPrimary: '#e6eaf2',
      textSecondary: '#9aa4b5',
    };
  }
  const cs = getComputedStyle(document.documentElement);
  const v = (k, fb) => cs.getPropertyValue(k).trim() || fb;
  return {
    grid: v('--chart-grid', '#252b37'),
    gridSub: v('--chart-grid-sub', '#1c212b'),
    axis: v('--chart-axis-text', '#8b95a7'),
    empty: v('--chart-empty-text', '#697386'),
    pointStroke: v('--chart-point-stroke', '#171a21'),
    measFill: v('--chart-meas-fill', '#f1f5f9'),
    textPrimary: v('--text-primary', '#e6eaf2'),
    textSecondary: v('--text-secondary', '#9aa4b5'),
  };
}

function interpSeriesAt(times, values, targetT) {
  if (!Array.isArray(times) || !Array.isArray(values) || !times.length) return null;
  const last = times.length - 1;
  if (targetT < times[0] || targetT > times[last]) return null;
  if (targetT === times[0]) return values[0];
  if (targetT === times[last]) return values[last];
  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= targetT) lo = mid;
    else hi = mid;
  }
  const dt = times[hi] - times[lo];
  if (!(dt > 0)) return null;
  const f = (targetT - times[lo]) / dt;
  return values[lo] + f * (values[hi] - values[lo]);
}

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
  // Small gradients on inner/bottom layers can make every tick round to 25.0.
  const spacing = (maxC - minC) / (steps - 1);
  const digits = spacing > 0 ? Math.max(1, Math.min(5, Math.ceil(-Math.log10(spacing) - 1e-9))) : 1;
  const labels = [];
  for (let i = 0; i < steps; i++) {
    const val = maxC - spacing * i;
    labels.push(`<span>${val.toFixed(digits)}</span>`);
  }
  ticksEl.innerHTML = labels.join('');
}

/**
 * Render crisp interactive SVG transient temperature curves for probes, Tj nodes,
 * heatsink blocks, user-picked hotspot points, and optional measured CSV series.
 */
export function renderTransientChart(
  host,
  snapshot,
  view,
  measuredSeries = null,
  callbacks = {}
) {
  if (!host) return;
  const ct = getChartTheme();
  const resultData = snapshot?.data;
  if (resultData && steadyOnly(snapshot)) {
    host.innerHTML = '<p class="note-hint">本次只计算了稳态温度。请在「热点与测点」查看稳态值，切换到脉冲或多段功耗并重新仿真可查看升温曲线。</p>';
    return;
  }
  if (!resultData || !Array.isArray(resultData.t) || resultData.t.length < 2) {
    host.innerHTML =
      `<div style="height:100%;display:flex;align-items:center;justify-content:center;color:${ct.empty};font-size:12px;">点击右上角「开始仿真」后，此处将显示测点、结温、散热块与任意选点瞬态温升曲线</div>`;
    return;
  }

  const t = resultData.t;
  const amb = snapshot.snapshotAmbient;
  const seriesPalette = isLightUiTheme() ? CURVE_PALETTE_LIGHT : CURVE_PALETTE_DARK;
  const pickedPalette = isLightUiTheme() ? PICKED_PALETTE_LIGHT : PICKED_PALETTE_DARK;
  const series = temperatureSeries(snapshot, view.caseIdx).map((s, i) => ({
    ...s, color: seriesPalette[i % seriesPalette.length], isPicked: false,
  }));

  const hideDefaults = Boolean(view?.hideDefaultCurves);
  const hiddenSet = new Set(Array.isArray(view?.hiddenSeriesKeys) ? view.hiddenSeriesKeys : []);
  // Saved projects may hide curves by name. A per-column toggle overrides that legacy state.
  const seriesHidden = (s) => hiddenSet.has(s.key) !== hiddenSet.has(s.name);
  const visibleDefaults = hideDefaults ? [] : series.filter((s) => !seriesHidden(s));

  // User picked-point time-series curves
  const pickedList = Array.isArray(view?.pickedCurves) ? view.pickedCurves : [];
  const hasMultipleCases = (resultData.fields_meta?.cases ?? snapshot.snapshotCases?.length) > 1;
  const pickedSeries = pickedList
    .filter((pc) => Array.isArray(pc?.times) && pc.times.length >= 2)
    .map((pc, idx) => ({
      id: pc.id,
      name: (pc.label || `L${pc.layer}(${pc.xMm},${pc.yMm})`) +
        (hasMultipleCases && !Number.isInteger(pc.caseIdx) ? ' · 原激励未记录' : ''),
      times: pc.times,
      values: pc.tempsC,
      color: pickedPalette[idx % pickedPalette.length],
      dashed: false,
      isPicked: true,
    }));

  if (!series.length && !pickedSeries.length && (!measuredSeries || !measuredSeries.length)) {
    host.innerHTML =
      `<div style="height:100%;display:flex;align-items:center;justify-content:center;color:${ct.empty};font-size:12px;">当前未配置测温点或结温节点；可在 2D/3D 热图点选发热点后点击「+ 追踪曲线」，或查看「热点 Top-5」</div>`;
    return;
  }

  const allSeries = [...visibleDefaults, ...pickedSeries];

  let maxT = t.at(-1);
  if (!Number.isFinite(maxT) || maxT <= 0) {
    host.textContent = '瞬态时间范围无效';
    return;
  }
  for (const ps of pickedSeries) {
    const ptLast = ps.times[ps.times.length - 1];
    if (Number.isFinite(ptLast) && ptLast > maxT) maxT = ptLast;
  }

  let yMin = amb;
  let yMax = amb + 5;
  if (allSeries.length || (measuredSeries && measuredSeries.length)) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const s of allSeries) {
      for (const v of s.values) {
        if (Number.isFinite(v)) {
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
    }
    if (measuredSeries && measuredSeries.length) {
      for (const pt of measuredSeries) {
        if (pt.tempC > hi) hi = pt.tempC;
        if (pt.tempC < lo) lo = pt.tempC;
      }
    }
    if (Number.isFinite(lo) && Number.isFinite(hi)) {
      yMin = lo;
      yMax = Math.max(hi, lo + 2);
    }
  }
  const yPad = Math.max(1.5, (yMax - yMin) * 0.08);
  yMax += yPad;
  yMin = Math.floor(yMin - yPad * 0.3);

  // Determine active cursor time: when bound, follow timeline moment_times_s[momentIdx]; otherwise local chartCursorT
  const isBound = Boolean(view?.timelineSyncBound);
  const momentTimes = Array.isArray(resultData.moment_times_s) ? resultData.moment_times_s : null;
  const activeMomentT =
    momentTimes?.[view?.momentIdx] != null && Number.isFinite(Number(momentTimes[view.momentIdx]))
      ? Number(momentTimes[view.momentIdx])
      : null;
  const selectedT = isBound
    ? activeMomentT
    : view?.chartCursorT != null && Number.isFinite(Number(view.chartCursorT))
      ? Number(view.chartCursorT)
      : activeMomentT;
  const cursorT = selectedT !== null && selectedT >= 0 && selectedT <= maxT ? selectedT : null;

  const W = Math.max(520, host.clientWidth || 720);
  const availH = host.clientHeight || 215;
  const showLegendChips = series.length > 0 && !hideDefaults;
  const headerReserve =
    (showLegendChips ? (series.length > 6 ? 44 : 24) : 22) +
    (cursorT !== null ? 20 : 0) +
    (pickedList.length ? 26 : 0);
  const H = Math.max(120, availH - headerReserve);
  const ml = 48;
  const mr = 16;
  const mt = 22;
  const mb = 22;
  const pw = W - ml - mr;
  const ph = Math.max(66, H - mt - mb);

  const sx = (tv) => ml + (Math.max(0, Math.min(maxT, tv)) / maxT) * pw;
  const sy = (yv) => mt + ph - ((yv - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  let gridSvg = '';
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + ((yMax - yMin) * i) / 4;
    const py = sy(yv);
    gridSvg += `<line x1="${ml}" y1="${py.toFixed(1)}" x2="${W - mr}" y2="${py.toFixed(1)}" stroke="${ct.grid}" stroke-width="1"/>`;
    gridSvg += `<text x="${ml - 6}" y="${(py + 4).toFixed(1)}" text-anchor="end" fill="${ct.axis}" font-size="11" font-family="JetBrains Mono, Consolas, monospace">${yv.toFixed(1)}</text>`;
  }
  for (let i = 0; i <= 5; i++) {
    const tv = (maxT * i) / 5;
    const px = sx(tv);
    gridSvg += `<line x1="${px.toFixed(1)}" y1="${mt}" x2="${px.toFixed(1)}" y2="${mt + ph}" stroke="${ct.gridSub}" stroke-width="1"/>`;
    gridSvg += `<text x="${px.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="${ct.axis}" font-size="11" font-family="JetBrains Mono, Consolas, monospace">${formatTimeLabel(tv)}</text>`;
  }

  let pathsSvg = '';
  for (const s of allSeries) {
    const d = s.values
      .map((v, i) => `${i === 0 ? 'M' : 'L'}${sx(s.times[i]).toFixed(1)},${sy(v).toFixed(1)}`)
      .join(' ');
    pathsSvg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.isPicked ? '2.5' : '1.7'}" ${
      s.dashed ? 'stroke-dasharray="4 3"' : ''
    }/>`;
    if (s.isPicked && s.times.length <= 45) {
      for (let i = 0; i < s.times.length; i++) {
        pathsSvg += `<circle cx="${sx(s.times[i]).toFixed(1)}" cy="${sy(s.values[i]).toFixed(1)}" r="2.5" fill="${s.color}" stroke="${ct.pointStroke}" stroke-width="0.9"/>`;
      }
    }
  }

  // Empty hint when all default curves are hidden and no picked point curve exists yet
  let emptyOverlaySvg = '';
  if (!allSeries.length && (!measuredSeries || !measuredSeries.length)) {
    const msg = hideDefaults
      ? '已隐藏默认曲线 · 点「显示默认曲线」，或在 2D/3D 热图选点后点「+ 追踪曲线」'
      : '当前曲线已全部隐藏 · 点击上方图例重新显示';
    emptyOverlaySvg = `<text x="${(ml + pw / 2).toFixed(1)}" y="${(mt + ph / 2 + 4).toFixed(1)}" text-anchor="middle" fill="${ct.empty}" font-size="12">${msg}</text>`;
  }

  // Measured CSV points overlay
  let measSvg = '';
  if (measuredSeries && measuredSeries.length) {
    for (const pt of measuredSeries) {
      if (pt.t <= maxT * 1.05) {
        measSvg += `<circle cx="${sx(Math.min(maxT, pt.t)).toFixed(1)}" cy="${sy(pt.tempC).toFixed(1)}" r="3" fill="${ct.measFill}" stroke="${ct.pointStroke}" stroke-width="1"/>`;
      }
    }
  }

  // Vertical time cursor line + highlight dots
  let cursorSvg = '';
  let readoutHtml = '';
  if (cursorT !== null && Number.isFinite(cursorT)) {
    const cx = sx(cursorT);
    const lineColor = isBound ? '#f59e0b' : '#38bdf8';
    cursorSvg += `<line x1="${cx.toFixed(1)}" y1="${mt}" x2="${cx.toFixed(1)}" y2="${mt + ph}" stroke="${lineColor}" stroke-width="1.5" stroke-dasharray="4 2"/>`;
    const items = [];
    for (const s of allSeries.slice(0, 8)) {
      const yv = interpSeriesAt(s.times, s.values, cursorT);
      if (yv !== null && Number.isFinite(yv)) {
        cursorSvg += `<circle cx="${cx.toFixed(1)}" cy="${sy(yv).toFixed(1)}" r="3.2" fill="${s.color}" stroke="${ct.pointStroke}" stroke-width="1.1"/>`;
        items.push(`<span class="mono" style="color:${s.color};font-weight:600;">${escapeSvgText(s.label ?? s.name)} ${yv.toFixed(1)}°C</span>`);
      }
    }
    readoutHtml = `<span class="chart-cursor-readout mono">${isBound ? '联动' : '游标'} t=${formatTimeLabel(cursorT)}${items.length ? ' · ' + items.slice(0, 4).join(' · ') : ''}</span>`;
  }

  const toggleBtnHtml = series.length
    ? `<button type="button" id="btnToggleDefaultCurves" class="btn btn-xs chart-toggle-defaults ${hideDefaults ? 'is-hidden' : ''}" aria-pressed="${hideDefaults ? 'true' : 'false'}" title="${hideDefaults ? '恢复显示测点与结温默认曲线' : '一键隐藏默认测点与结温曲线，突出显示选点曲线'}">${hideDefaults ? `显示默认曲线 (${series.length})` : '隐藏默认曲线'}</button>`
    : '';

  const legendHtml = hideDefaults
    ? `<span style="font-size:11px;color:${ct.empty};margin-left:4px;">已隐藏 ${series.length} 条默认曲线</span>`
    : series
        .map((s) => {
          const isHidden = seriesHidden(s);
          const peakVal = Math.max(...s.values);
          const label = escapeSvgText(s.label);
          return `<button type="button" class="legend-item-btn ${isHidden ? 'is-hidden' : ''}" data-series-key="${escapeSvgText(s.key)}" aria-pressed="${isHidden ? 'false' : 'true'}" title="点击${isHidden ? '显示' : '隐藏'} ${label}"><span class="legend-swatch" style="background:${s.color};"></span><span class="mono">${label}: 峰 ${peakVal.toFixed(1)}°C</span></button>`;
        })
        .join('');

  const pickedChipsHtml = pickedSeries.length
    ? `<div class="picked-curves-bar">
        <span style="font-size:11px;font-weight:600;color:${ct.textSecondary};">选点温升曲线：</span>
        ${pickedSeries
          .map((ps) => {
            const peakVal = Math.max(...ps.values);
            return `<span class="picked-curve-chip" style="border-color:${ps.color};">
              <span class="swatch" style="background:${ps.color};"></span>
              <span class="mono">${escapeSvgText(ps.name)} 峰 ${peakVal.toFixed(1)}°C</span>
              <button type="button" class="chip-del" data-curve-id="${escapeSvgText(ps.id)}" aria-label="删除曲线 ${escapeSvgText(ps.name)}">×</button>
            </span>`;
          })
          .join('')}
        <button type="button" id="btnClearPickedCurves" class="btn btn-xs">清空选点曲线</button>
      </div>`
    : '';

  const syncHint = isBound
    ? '<span class="chart-sync-pill bound">已绑定联动 · 点击/拖动曲线同步云图</span>'
    : '<span class="chart-sync-pill">未绑定联动 · 仅曲线游标（点「绑定联动」可同步云图）</span>';

  const oldLegend = host.querySelector('[data-series-legend]');
  const legendScrollTop = oldLegend?.scrollTop ?? 0;
  const focusedItem = globalThis.document?.activeElement;
  const focusedKey = oldLegend?.contains(focusedItem) ? focusedItem.dataset.seriesKey : undefined;
  host.innerHTML = `
    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:4px;margin-bottom:2px;color:${ct.textSecondary};">
      <div style="display:flex;align-items:center;gap:4px;max-width:100%;">
        <div style="flex-shrink:0;">${toggleBtnHtml}</div>
        <div data-series-legend style="display:flex;flex-wrap:wrap;align-items:center;gap:4px;max-height:44px;overflow-y:auto;">${legendHtml}</div>
      </div>
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">${readoutHtml}${syncHint}</div>
    </div>
    ${pickedChipsHtml}
    <svg id="transientChartSvg" data-testid="transient-chart-svg" width="100%" height="${H}" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="cursor:crosshair;display:block;user-select:none;">
      ${gridSvg}
      ${pathsSvg}
      ${measSvg}
      ${emptyOverlaySvg}
      ${cursorSvg}
      <rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="transparent" data-plot-area="1"/>
      <text x="${ml - 6}" y="11" text-anchor="end" fill="${ct.axis}" font-size="11" font-weight="600" font-family="JetBrains Mono, Consolas, monospace">°C</text>
    </svg>
  `;

  // Wire default-curve hide/show button & individual legend toggles
  const legend = host.querySelector('[data-series-legend]');
  if (legend) legend.scrollTop = legendScrollTop;
  const toggleBtn = host.querySelector('#btnToggleDefaultCurves');
  if (toggleBtn) {
    toggleBtn.onclick = () => callbacks.onToggleDefaultCurves?.();
  }
  host.querySelectorAll('.legend-item-btn').forEach((btn) => {
    btn.onclick = () => callbacks.onToggleSeries?.(btn.dataset.seriesKey);
    if (btn.dataset.seriesKey === focusedKey) btn.focus({ preventScroll: true });
  });

  // Wire removable chips
  host.querySelectorAll('.chip-del').forEach((btn) => {
    btn.onclick = (e) => {
      e.stopPropagation();
      callbacks.onRemovePickedCurve?.(btn.dataset.curveId);
    };
  });
  const clearBtn = host.querySelector('#btnClearPickedCurves');
  if (clearBtn) {
    clearBtn.onclick = () => callbacks.onClearPickedCurves?.();
  }

  // Wire interactive click/drag cursor on SVG plot area
  const svg = host.querySelector('#transientChartSvg');
  if (svg) {
    let dragging = false;
    const clientXToTime = (clientX) => {
      const rect = svg.getBoundingClientRect();
      if (rect.width <= 0) return 0;
      const svgX = ((clientX - rect.left) / rect.width) * W;
      const frac = Math.max(0, Math.min(1, (svgX - ml) / Math.max(1, pw)));
      return frac * maxT;
    };
    const handlePointer = (ev) => {
      const tVal = clientXToTime(ev.clientX);
      if (isBound) {
        callbacks.onScrubTime?.(tVal);
      } else {
        callbacks.onInspectTime?.(tVal);
      }
    };
    svg.onpointerdown = (ev) => {
      dragging = true;
      svg.setPointerCapture?.(ev.pointerId);
      handlePointer(ev);
    };
    svg.onpointermove = (ev) => {
      if (!dragging) return;
      handlePointer(ev);
    };
    svg.onpointerup = (ev) => {
      if (!dragging) return;
      dragging = false;
      svg.releasePointerCapture?.(ev.pointerId);
    };
    svg.onpointercancel = () => {
      dragging = false;
    };
  }
}

/**
 * Render the steady-state or transient thermal coupling matrix Z_ij (K/W) or actual load response.
 */
export function renderCouplingMatrix(container, snapshot) {
  if (!container) return;
  const resultData = snapshot?.data;
  if (!resultData || !resultData.steady) {
    container.innerHTML =
      '<p class="matrix-note">完成仿真后此处展示热源与测点的热耦合矩阵。</p>';
    return;
  }

  const isUnit = isUnitResponse(snapshot);
  if (!isUnit && snapshot.snapshotInputs?.mode !== 'load' && !resultData.nonlinearMode && !resultData.electrical) {
    container.innerHTML = '<p class="matrix-note">该结果缺少有效的求解模式或矩阵数据，请重新仿真后查看。</p>';
    return;
  }
  const rows = isUnit
    ? snapshot.snapshotInputs.sources.map((s) => `${s[0]} (1 W)`)
    : [resultData.independent_thermal?.feedback ? '温度反馈后稳态' : resultData.independent_thermal?.schedule ? '各源全程平均功率' : '实际同时发热总工况'];
  const cols = snapshot.snapshotProbes ?? snapshot.snapshotInputs?.probes?.map(p => p[0]) ?? [];
  if (!cols.length) {
    container.innerHTML =
      '<p class="matrix-note">请添加测温点以查看热耦合矩阵。</p>';
    return;
  }
  const mat = resultData.steady;

  let maxVal = 0.01;
  for (const r of mat) {
    for (const v of r) if (v > maxVal) maxVal = v;
  }

  const header = `<tr><th>激励热源 \\ 测点 (${isUnit ? 'K/W' : 'ΔT K'})</th>${cols
    .map((c) => `<th>${escapeSvgText(c)}</th>`)
    .join('')}</tr>`;

  const body = mat
    .map((r, ri) => {
      const cells = cols
        .map((_, i) => {
          const v = r[i];
          if (!Number.isFinite(v)) return '<td>—</td>';
          const alpha = Math.min(0.68, Math.max(0.05, (v / maxVal) * 0.68));
          return `<td style="--matrix-cell-opacity:${alpha.toFixed(2)}">${Number(
            v
          ).toFixed(2)}</td>`;
        })
        .join('');
      return `<tr><th scope="row">${escapeSvgText(rows[ri] || `工况 ${ri + 1}`)}</th>${cells}</tr>`;
    })
    .join('');

  container.innerHTML = `
    <div class="matrix-caption">
      <strong>${
        isUnit ? '稳态热耦合阻抗矩阵 Z_ij (K/W)' : resultData.independent_thermal?.feedback
          ? '非线性稳态参考 · 测点温升 ΔT (K)' : resultData.independent_thermal?.schedule
          ? '平均功率稳态参考 · 测点温升 ΔT (K)' : '实际负载工况各测点稳态温升 ΔT (K)'
      }</strong>
      <span>${
        isUnit
          ? '每行对应一个热源单独施加 1 W，每列对应一个测点。'
          : resultData.independent_thermal?.feedback
            ? '此行对应热路反馈后的稳态结果。请在求解诊断中查看各帧功率。'
            : resultData.independent_thermal?.schedule
            ? '此行对应全记录的平均耗散。各时刻的测点和结温请查看温升曲线。'
            : '如需查看每个器件 1 W 独立耦合阻抗，请在「求解设置」切换为单器件 1 W 矩阵模式'
      }</span>
    </div>
    <table class="matrix-table"><thead>${header}</thead><tbody>${body}</tbody></table>
  `;
}
