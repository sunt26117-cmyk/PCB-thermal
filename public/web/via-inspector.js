import { sampleActiveThermalAtMM } from './physics-utils.js';

const finite = Number.isFinite;
const fmt = (v, digits = 4) => finite(v) ? v.toFixed(digits) : '—';
const pct = v => finite(v) && v >= 0 && v <= 1 ? (100 * v).toFixed(1) + '%' : '—';
const sameTime = (a, b) => finite(a) && finite(b) && Math.abs(a - b) <= 0.00000051;
const phaseLabel = phase => phase === 'cool' ? '冷却' : '加热';
const timeLabel = time => String(Number(time.toFixed(6))) + ' s';
const maxHistoryVias = 4;

// /preview returns the deduplicated plated round holes in mm, followed by
// project.vias (legacy manual additions). Slots and NPTH are not in this list.
export function importedViaSummary(project, board) {
  if (!project.files?.length) return null;
  if (!project.drill) return { label: '未识别钻孔文件', note: '请将钻孔文件与铜层一起打包导入。' };
  const rows = board?.vias;
  const manual = project.vias ?? [];
  const unavailable = { label: '暂无统计', note: '预览成功后显示钻孔文件中的金属化圆孔孔径。' };
  if (!Array.isArray(rows) || !Array.isArray(manual) || manual.length > rows.length) return unavailable;
  const count = rows.length - manual.length;
  for (const [i, via] of manual.entries()) {
    const expected = Array.isArray(via) ? via : [via?.x_mm, via?.y_mm, via?.diameter_mm ?? 0.3];
    const row = rows[count + i];
    if (![0, 1, 2].every(k => finite(row?.[k]) && Math.abs(row[k] - expected[k]) < 1e-8)) return unavailable;
  }
  if (!count) return { label: '0 个', note: '钻孔文件中无可用的金属化圆孔。非金属化孔和槽孔单独处理。' };
  const sizes = new Map();
  for (let i = 0; i < count; ++i) {
    const d = rows[i]?.[2];
    if (!finite(d) || d <= 0) return unavailable;
    const mm = Number(d.toFixed(6)); // Ignore roundoff from the mm → m → mm conversion.
    sizes.set(mm, (sizes.get(mm) || 0) + 1);
  }
  const distribution = [...sizes].sort(([a], [b]) => a - b).map(([mm, n]) => `Ø${mm} mm × ${n}`);
  return { label: `${count} 个 · ${sizes.size} 种孔径`, note: `按钻孔文件逐孔取值，${distribution.join('、')}。` };
}

export function parseViaHistoryIndices(text) {
  const tokens = text.trim().split(/[\s,，、]+/).filter(Boolean);
  const ids = tokens.map(token => /^#?\d+$/.test(token) ? Number(token.replace(/^#/, '')) : NaN);
  if (ids.some(id => !Number.isSafeInteger(id))) throw new Error('过孔历史请输入非负整数孔号，以逗号或空格分隔。');
  const unique = [...new Set(ids)];
  if (unique.length > maxHistoryVias) throw new Error(`过孔历史最多记录 ${maxHistoryVias} 个孔。`);
  return unique;
}

export function viaPeaks(vias) {
  const peak = key => vias.reduce((best, row) =>
    finite(row[key]) && (!best || row[key] > best[key]) ? row : best, null);
  return { current: peak('peak_A'), density: peak('peak_A_mm2') };
}

// Slots have their own index space and signed layer-to-layer currents.
// Return plain text; the results renderer escapes every cell, including net names.
export function platedSlotTable(report) {
  const slots = report?.plated_slots;
  if (!Array.isArray(slots) || !slots.length) return null;
  const named = slots.some(row => row?.network_name != null);
  const snapshot = finite(report.sample_s) ? ` · ${timeLabel(report.sample_s)} 脉冲快照` : '';
  const milliwatts = watts => finite(watts) ? fmt(1000 * watts) : '—';
  return {
    title: `金属化槽孔 · ${slots.length} 个${snapshot}`,
    columns: ['槽号', ...(named ? ['网络'] : []), '周长 (mm)', '层间净电流 (A)',
      '总损耗 (mW)', '轴向 / 环向 / 接触 (mW)'],
    rows: slots.map(row => {
      const currents = row?.axial_A;
      const axial = !Array.isArray(currents) ? '—' : currents.length
        ? currents.map((amps, i) => `L${i + 1}→L${i + 2} ${fmt(amps)}`).join(' / ')
        : '单层，无层间电流';
      return [
        Number.isSafeInteger(row?.slot_index) && row.slot_index >= 0 ? `槽 ${row.slot_index + 1}` : '—',
        ...(named ? [String(row?.network_name ?? '—')] : []),
        fmt(row?.perimeter_mm, 3), axial, milliwatts(row?.copper_W),
        [row?.axial_W, row?.tangential_W, row?.contact_W].map(milliwatts).join(' / '),
      ];
    }),
  };
}

export function nearbyVias(runtime, x, y, scale) {
  if (!runtime?.data?.vias?.length || runtime.stale || !(scale > 0)) return [];
  const dist = v => Math.hypot(v.x_mm - x, v.y_mm - y);
  return runtime.data.vias.filter(v => finite(v.x_mm) && finite(v.y_mm) && dist(v) * scale <= 11)
    .sort((a, b) => dist(a) - dist(b) || a.via_index - b.via_index);
}

export function filterVias(vias, query) {
  const id = query.trim().replace(/^#/, '');
  if (!id) return vias;
  return vias.filter(v => String(v.via_index).includes(id))
    .sort((a, b) => Number(String(b.via_index) === id) - Number(String(a.via_index) === id));
}

const historyByResult = new WeakMap();

export function viaHistory(st, via) {
  const rt = st.electricalRuntime;
  const history = rt.data?.via_history;
  if (rt.action !== 'coupled' || rt.stale || st.result.stale || !Array.isArray(history?.samples) ||
      !Array.isArray(history.via_indices) || !history.via_indices.includes(via.via_index)) return [];
  if (!historyByResult.has(history)) {
    const byVia = new Map(history.via_indices.map(id => [id, []]));
    for (const sample of history.samples) {
      if (!finite(sample?.time_s) || !['heat', 'cool'].includes(sample.phase) || !Array.isArray(sample.vias)) continue;
      for (const row of sample.vias) {
        byVia.get(row?.via_index)?.push({ time_s: sample.time_s, phase: sample.phase, row });
      }
    }
    historyByResult.set(history, byVia);
  }
  return historyByResult.get(history).get(via.via_index) ?? [];
}

function linkedFields(st) {
  const { electricalRuntime: rt, result } = st;
  return Boolean(rt.action === 'coupled' && result.data?.electrical?.vias === rt.data.vias &&
    result.fieldData && result.data?.fields_meta && !result.stale);
}

export function viaHistoryMoment(st, time) {
  if (!linkedFields(st)) return -1;
  return st.result.data.moment_times_s?.findIndex(t => sameTime(t, time)) ?? -1;
}

// A cooling frame may follow the powered sample. Compare actual times, never array positions.
export function viaFrame(st, via) {
  const { electricalRuntime: rt, result, view } = st;
  const coupled = rt.action === 'coupled';
  const sampled = via.sample_s ?? rt.data.sample_s;
  const times = result.data?.moment_times_s;
  const hasFrame = linkedFields(st);
  const time = hasFrame ? times?.[view.momentIdx] : undefined;
  const index = viaHistoryMoment(st, sampled);
  const available = !rt.stale && (!coupled || !result.stale) &&
    (!hasFrame || sameTime(time, sampled) || (!finite(sampled) && time === null && !rt.data.history?.length));
  const label = finite(sampled) ? `通电末 ${sampled} s` :
    rt.action === 'dc' ? '冷态直流 · 给定温度' : via.sample_s === null ? '稳态' : '结果快照';
  const frame = !hasFrame ? '无配套云图，仅显示快照，无法逐帧对照' : finite(time) ? `当前帧 ${time} s` : time === null ? '当前帧为稳态' : '当前帧时间未知';
  return { available, hasFrame, index, label, frame, time };
}

export function viaHistoryStep(st, via, explicitStep = null) {
  const steps = viaHistory(st, via);
  if (steps[explicitStep]) return explicitStep;
  const time = viaFrame(st, via).time;
  return steps.findIndex(step => sameTime(step.time_s, time));
}

export function sectionHTML(st, via, explicitStep = null) {
  const { view, result, electricalRuntime: rt } = st;
  if (rt.stale || (rt.action === 'coupled' && result.stale)) return '';
  const { available, hasFrame, index, label, frame, time } = viaFrame(st, via);
  const steps = viaHistory(st, via);
  const stepIndex = viaHistoryStep(st, via, explicitStep);
  const step = steps[stepIndex];
  const data = step?.row ?? (available ? via : null);
  const board = data?.board_layer_C ?? data?.layer_C;
  const n = st.board?.layers || st.project.layers;
  const useMap = hasFrame && (!step || sameTime(step.time_s, time));
  const sampleLabel = step ? `${phaseLabel(step.phase)} · ${timeLabel(step.time_s)}` : label;
  const mapLabel = step && !useMap ? '该步无同刻云图' : frame;
  const rows = [];
  for (let i = 0; i < n; i++) {
    const map = useMap && sampleActiveThermalAtMM(result.fieldData, result.data, view.momentIdx,
      view.caseIdx, i, via.x_mm, via.y_mm, st.board?.w || st.project.w, st.board?.h || st.project.h,
      result.snapshotAmbient);
    const contact = (data?.rim_contact ?? via.rim_contact)?.[i];
    rows.push(`<button type="button" class="via-layer" data-via-layer="${i}" aria-pressed="${view.activeLayer === i}">
      <b class="via-disc ${contact === 0 ? 'isolated' : ''}">L${i+1}</b>
      <span>${fmt(board?.[i])}</span><span>${fmt(data?.barrel_layer_C?.[i])}</span>
      <span>${contact === 0 ? '无接触' : pct(contact)}</span>
      <span>${fmt(map?.tempC)}</span><span>${fmt(map?.bilinearTempC)}</span>
    </button>`);
    if (i + 1 === n) continue;
    const watts = data?.segment_W?.[i];
    rows.push(`<div class="via-segment"><i></i><span>L${i+1}→${i+2}　${fmt(data?.segments_A?.[i])} A　${fmt(finite(watts) ? watts*1000 : null)} mW</span>
      <span>壁中点 ${fmt(data?.barrel_mid_C?.[i])} °C</span>
      <span>段峰 ${fmt(data?.barrel_peak_C?.[i])} °C · 距上端 ${pct(data?.barrel_peak_fraction?.[i])}</span></div>`);
  }
  const segment = Math.min(view.activeLayer, n - 2);
  const historyControls = steps.length ? `<div class="via-bar via-history-steps">
      <button type="button" class="btn" data-via-step="${stepIndex - 1}" ${stepIndex <= 0 ? 'disabled' : ''}>上一步</button>
      <label>历史步 <input type="number" data-via-step-number min="1" max="${steps.length}" step="1" value="${step ? stepIndex + 1 : ''}" placeholder="步号"></label>
      <span>/ ${steps.length}</span>
      <button type="button" class="btn" data-via-step="${stepIndex + 1}" ${stepIndex + 1 >= steps.length ? 'disabled' : ''}>${step ? '下一步' : '第一步'}</button>
      ${explicitStep != null && step ? '<button type="button" class="btn" data-via-follow>跟随云图</button>' : ''}
    </div><div class="via-bar via-history-legend"><span class="via-curve-wall">L${view.activeLayer + 1} 孔壁</span>
      <span class="via-curve-board">孔位板温</span>${segment >= 0 ? `<span class="via-curve-current">L${segment + 1}→${segment + 2} 电流</span>` : ''}
    </div><canvas class="via-history-chart" width="860" height="175" aria-label="过孔温度与带符号电流随时间变化曲线"></canvas>` :
    rt.action === 'coupled' && (result.data?.runMode ?? st.project.runMode) === 'pulse'
      ? '<div class="via-note">本次结果未记录此孔的加热与冷却历史。</div>' : '';
  return `<div class="via-bar"><strong>#${Number(via.via_index)} · (${fmt(via.x_mm,5)}, ${fmt(via.y_mm,5)}) mm</strong>
    <button type="button" class="btn" data-via-focus>放大定位</button>
    ${st.project.runMode === 'pulse' && st.project.electrical?.enabled && st.project.electrical.action === 'coupled'
      ? `<button type="button" class="btn" data-via-record="${Number(via.via_index)}">下次记录此孔</button>` : ''}
    <span>${sampleLabel} · ${mapLabel}</span>
    ${data ? '' : `<strong class="via-warning">当前帧无对应的过孔记录</strong>${index >= 0 ? '<button type="button" class="btn" data-via-time="'+index+'">回到采样帧</button>' : ''}`}</div>
    ${historyControls}
    <div class="via-section"><div class="via-head"><span>点层切换</span>
      <span>${rt.action === 'dc' ? '给定温度' : '孔位板温'}</span><span>孔壁重建</span><span>孔缘接触</span>
      <span>云图单元</span><span>云图插值</span></div>${rows.join('')}</div>
    <div class="via-note">截面示意 · 温度 °C · 电流向下为正 · — 无数据。云图按孔心取样，无独立孔缘或周向温度。放大不改变网格。</div>`;
}

const chartLeft = 58;
const chartRight = 14;

export function pickViaChartStep(canvas, steps, clientX) {
  if (!steps.length) return -1;
  const bounds = canvas.getBoundingClientRect();
  const px = (clientX - bounds.left) * canvas.width / bounds.width;
  const fraction = Math.max(0, Math.min(1, (px - chartLeft) / (canvas.width - chartLeft - chartRight)));
  const start = steps[0].time_s;
  const time = start + fraction * (steps.at(-1).time_s - start);
  return steps.reduce((best, step, i) =>
    Math.abs(step.time_s - time) < Math.abs(steps[best].time_s - time) ? i : best, 0);
}

export function drawViaHistory(canvas, st, via, explicitStep) {
  const steps = viaHistory(st, via);
  if (!canvas || !steps.length) return;
  const ctx = canvas.getContext('2d');
  const style = getComputedStyle(canvas);
  const color = name => style.getPropertyValue(name).trim();
  const left = chartLeft;
  const right = canvas.width - chartRight;
  const start = steps[0].time_s;
  const end = steps.at(-1).time_s;
  const x = t => left + (right - left) * (end === start ? 0.5 : (t - start) / (end - start));
  const layer = st.view.activeLayer;
  const segment = Math.min(layer, (st.board?.layers || st.project.layers) - 2);
  const active = steps[viaHistoryStep(st, via, explicitStep)];
  const firstCooling = steps.findIndex(step => step.phase === 'cool');
  const lastHeat = steps[firstCooling - 1];
  const neutral = color('--text-secondary');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = '12px system-ui';

  function plot(top, bottom, unit, series) {
    ctx.fillStyle = neutral;
    ctx.textAlign = 'left';
    ctx.fillText(unit, 8, top + 27);
    let min = Infinity;
    let max = -Infinity;
    for (const curve of series) {
      for (const val of curve.values) {
        if (!finite(val)) continue;
        min = Math.min(min, val);
        max = Math.max(max, val);
      }
    }
    if (min === Infinity) {
      ctx.fillText('无历史数据', left + 10, (top + bottom) / 2);
      return;
    }
    const minimumRange = Math.max(Math.abs(min) * 1e-4, Math.abs(max) * 1e-4, 0.02);
    if (max - min < minimumRange) {
      const middle = (min + max) / 2;
      min = middle - minimumRange / 2;
      max = middle + minimumRange / 2;
    }
    if (lastHeat) {
      ctx.fillStyle = color('--accent-soft');
      const coolX = x(lastHeat.time_s);
      ctx.fillRect(coolX, top, right - coolX, bottom - top);
    }
    ctx.strokeStyle = color('--border-strong');
    ctx.lineWidth = 1;
    ctx.strokeRect(left, top, right - left, bottom - top);
    ctx.textAlign = 'right';
    ctx.fillStyle = neutral;
    ctx.fillText(fmt(max, 2), left - 4, top + 10);
    ctx.fillText(fmt(min, 2), left - 4, bottom);
    const y = v => bottom - (bottom - top) * (v - min) / (max - min);
    for (const curve of series) {
      ctx.strokeStyle = ctx.fillStyle = color(curve.color);
      ctx.lineWidth = 2;
      ctx.beginPath();
      const joins = (from, to) => !curve.splitAtCooling || steps[from].phase === steps[to].phase;
      curve.values.forEach((val, i) => {
        if (!finite(val)) return;
        const px = x(steps[i].time_s);
        const py = y(val);
        const hasPrevious = finite(curve.values[i - 1]) && joins(i - 1, i);
        const hasNext = finite(curve.values[i + 1]) && joins(i, i + 1);
        if (hasPrevious) ctx.lineTo(px, py);
        else ctx.moveTo(px, py);
        if (!hasPrevious && !hasNext) ctx.fillRect(px - 2, py - 2, 4, 4);
      });
      ctx.stroke();
    }
    if (active) {
      const px = x(active.time_s);
      ctx.strokeStyle = neutral;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, bottom);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  plot(12, 72, '°C', [
    { color: '--via-board-curve', values: steps.map(({row}) => row.board_layer_C?.[layer]) },
    { color: '--via-wall-curve', values: steps.map(({row}) => row.barrel_layer_C?.[layer]) },
  ]);
  plot(83, 145, 'A', [{ color: '--via-current-curve', splitAtCooling: true,
    values: steps.map(({row}) => row.segments_A?.[segment]) }]);
  ctx.fillStyle = neutral;
  ctx.textAlign = 'left';
  ctx.fillText(timeLabel(start), left, 164);
  if (end !== start) {
    ctx.textAlign = 'right';
    ctx.fillText(timeLabel(end), right, 164);
  }
}
