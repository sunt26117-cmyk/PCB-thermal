// Pure engineering calculation utilities for BLDC PCB Thermal CAE (v1.0.0)
// Zero DOM dependencies — shared across browser UI, 3D viewer, and Node unit tests.

import { createDefaultElectrical, normalizeElectrical } from './electrical-utils.js';
import { normalizeHybridQuality } from './hybrid-quality.js';
import { validatePackagePaths } from './source-pads.js';
import { powerUnitScale } from './power-units.js';
import { validateP3Schedule } from './p3-power.js';
import { p3DcRequest } from './p3-feedback.js';

export const STACKUP_TEMPLATES = {
  1: { name: '单面板 (1L)', ratios: [], labels: [] },
  2: { name: '标准双面板 (2L)', ratios: [1.0], labels: ['Core (FR-4)'] },
  3: { name: '三层板 (3L)', ratios: [0.5, 0.5], labels: ['Prepreg 1-2', 'Core 2-3'] },
  4: {
    name: '标准四层板 (4L · 2116/Core/2116)',
    ratios: [210.4, 1065.0, 210.4],
    labels: ['Prepreg (L1-L2)', 'Core (L2-L3)', 'Prepreg (L3-L4)'],
  },
  5: {
    name: '五层板 (5L)',
    ratios: [160.0, 480.0, 480.0, 160.0],
    labels: ['Prepreg 1-2', 'Core 2-3', 'Prepreg 3-4', 'Core 4-5'],
  },
  6: {
    name: '标准六层板 (6L · 功率控制板推荐)',
    ratios: [115.2, 519.4, 200.0, 519.4, 115.2],
    labels: [
      'Prepreg (L1-L2)',
      'Core (L2-L3)',
      'Prepreg (L3-L4)',
      'Core (L4-L5)',
      'Prepreg (L5-L6)',
    ],
  },
  8: {
    name: '标准八层板 (8L)',
    ratios: [115.0, 200.0, 150.0, 350.0, 150.0, 200.0, 115.0],
    labels: [
      'Prepreg 1-2',
      'Core 2-3',
      'Prepreg 3-4',
      'Core 4-5',
      'Prepreg 5-6',
      'Core 6-7',
      'Prepreg 7-8',
    ],
  },
  10: {
    name: '标准十层板 (10L)',
    ratios: [100, 150, 120, 180, 200, 180, 120, 150, 100],
    labels: [
      'PP 1-2',
      'Core 2-3',
      'PP 3-4',
      'Core 4-5',
      'PP 5-6',
      'Core 6-7',
      'PP 7-8',
      'Core 8-9',
      'PP 9-10',
    ],
  },
  12: {
    name: '标准十二层板 (12L)',
    ratios: [90, 120, 100, 140, 120, 180, 120, 140, 100, 120, 90],
    labels: [
      'PP 1-2',
      'Core 2-3',
      'PP 3-4',
      'Core 4-5',
      'PP 5-6',
      'Core 6-7',
      'PP 7-8',
      'Core 8-9',
      'PP 9-10',
      'Core 10-11',
      'PP 11-12',
    ],
  },
};

export const CONVECTION_PRESETS = {
  bare_natural: {
    id: 'bare_natural',
    label: '裸板自然对流',
    desc: '典型实验室水平裸板 (8 / 5 / 6 W/(m²·K))',
    topH: 8.0,
    botH: 5.0,
    sideH: 6.0,
  },
  sealed_cavity: {
    id: 'sealed_cavity',
    label: '密闭 ECU 腔体',
    desc: '无风封闭金属壳体内对流 (3 / 2 / 3 W/(m²·K))',
    topH: 3.0,
    botH: 2.0,
    sideH: 3.0,
  },
  mild_airflow: {
    id: 'mild_airflow',
    label: '轻度强制风冷',
    desc: '约 1.5~2 m/s 机箱风道 (25 / 20 / 20 W/(m²·K))',
    topH: 25.0,
    botH: 20.0,
    sideH: 20.0,
  },
};

export const MATERIAL_PRESETS = {
  fr4_standard: {
    label: '标准 FR-4 (Tg150)',
    kCu: 385,
    kFr4: 0.35,
    kZ: 0.3,
    rho: 1850,
    cp: 1100,
    rhoCu: 8960,
    cpCu: 385,
  },
  fr4_high_tg: {
    label: '车规高 Tg FR-4 (Tg170)',
    kCu: 390,
    kFr4: 0.42,
    kZ: 0.35,
    rho: 1900,
    cp: 1050,
    rhoCu: 8960,
    cpCu: 385,
  },
  high_k_fr4: {
    label: '高导热绝缘板 (1.0 W/m·K)',
    kCu: 395,
    kFr4: 1.0,
    kZ: 0.9,
    rho: 2100,
    cp: 950,
    rhoCu: 8960,
    cpCu: 385,
  },
};

export const HEATSINK_MATERIALS = {
  al6063: { name: '6063 铝合金', k: 200, rho: 2700, cp: 900 },
  adc12: { name: 'ADC12 压铸铝壳', k: 96, rho: 2740, cp: 963 },
  cu: { name: '紫铜散热块', k: 390, rho: 8960, cp: 385 },
};

/**
 * Recommend dielectric gap thicknesses (mm) for a given total PCB thickness (mm)
 * and copper layer thicknesses (µm), preserving exact thickness closure:
 *   sum(gaps_mm) = totalThickMm - sum(cuUmArray) / 1000
 */
export function recommendStackup(totalThickMm, cuUmArray, opts = {}) {
  const layers = Array.isArray(cuUmArray) ? cuUmArray.length : 0;
  const sumCuMm = (cuUmArray || []).reduce((s, v) => s + Number(v || 0) / 1000, 0);
  const availMm = Number(totalThickMm) - sumCuMm;
  const nGaps = Math.max(0, layers - 1);

  if (nGaps === 0) {
    return {
      gaps: [],
      labels: [],
      sumCuMm: round4(sumCuMm),
      sumGapMm: 0,
      totalMm: round4(sumCuMm),
      errorMm: round4(sumCuMm - totalThickMm),
      valid: availMm >= -1e-6,
      message: '单层板无层间介质',
    };
  }

  if (!Number.isFinite(availMm) || availMm <= 0.02 * nGaps) {
    return {
      gaps: Array(nGaps).fill(0.05),
      labels: Array.from({ length: nGaps }, (_, i) => `介质 L${i + 1}-L${i + 2}`),
      sumCuMm: round4(sumCuMm),
      sumGapMm: round4(0.05 * nGaps),
      totalMm: round4(sumCuMm + 0.05 * nGaps),
      errorMm: round4(sumCuMm + 0.05 * nGaps - totalThickMm),
      valid: false,
      message: `可用介质总厚 (${availMm.toFixed(3)} mm) 过薄，请增大总板厚或减小铜厚`,
    };
  }

  const tpl = STACKUP_TEMPLATES[layers];
  let ratios =
    opts.customRatios && opts.customRatios.length === nGaps
      ? opts.customRatios.map((v) => Math.max(1e-6, Number(v)))
      : tpl && tpl.ratios.length === nGaps
        ? tpl.ratios.slice()
        : Array(nGaps).fill(1.0);

  if (opts.symmetric !== false && nGaps >= 2) {
    for (let i = 0; i < Math.floor(nGaps / 2); i++) {
      const avg = 0.5 * (ratios[i] + ratios[nGaps - 1 - i]);
      ratios[i] = avg;
      ratios[nGaps - 1 - i] = avg;
    }
  }

  const rSum = ratios.reduce((a, b) => a + b, 0);
  const gaps = ratios.map((r) => round4((availMm * r) / rSum));

  // Fix rounding residual on the thickest (center core) gap so sum closes to 0.0001 mm
  const rawGapSum = gaps.reduce((a, b) => a + b, 0);
  const diff = round4(availMm - rawGapSum);
  if (Math.abs(diff) > 0) {
    const midIdx = Math.floor(nGaps / 2);
    gaps[midIdx] = round4(Math.max(0.02, gaps[midIdx] + diff));
  }

  const sumGapMm = round4(gaps.reduce((a, b) => a + b, 0));
  const labels =
    tpl && tpl.labels.length === nGaps
      ? tpl.labels.slice()
      : Array.from({ length: nGaps }, (_, i) => `介质 L${i + 1}-L${i + 2}`);

  return {
    gaps,
    labels,
    sumCuMm: round4(sumCuMm),
    sumGapMm,
    totalMm: round4(sumCuMm + sumGapMm),
    errorMm: round4(sumCuMm + sumGapMm - totalThickMm),
    valid: true,
    message: tpl ? tpl.name : `${layers}层均匀推荐叠层`,
  };
}

/**
 * Rebalance remaining dielectric gaps after the user edits one gap,
 * preserving total PCB thickness closure and optional symmetry.
 */
export function rebalanceGaps(totalThickMm, cuUmArray, currentGaps, editedIdx, newValMm, symmetric = true) {
  const nGaps = currentGaps.length;
  if (nGaps === 0 || editedIdx < 0 || editedIdx >= nGaps) return currentGaps.slice();

  const sumCuMm = (cuUmArray || []).reduce((s, v) => s + Number(v || 0) / 1000, 0);
  const availMm = Math.max(0.02 * nGaps, Number(totalThickMm) - sumCuMm);
  const next = currentGaps.map((v) => Math.max(0.02, Number(v || 0.1)));

  const mirrorIdx = symmetric ? nGaps - 1 - editedIdx : -1;
  const lockedIndices = new Set([editedIdx]);
  if (mirrorIdx >= 0 && mirrorIdx !== editedIdx) lockedIndices.add(mirrorIdx);

  const minForOthers = 0.02 * (nGaps - lockedIndices.size);
  const maxLockedEach = Math.max(0.02, (availMm - minForOthers) / lockedIndices.size);
  const clamped = round4(Math.min(maxLockedEach, Math.max(0.02, Number(newValMm))));
  for (const idx of lockedIndices) next[idx] = clamped;

  const freeIndices = [];
  for (let i = 0; i < nGaps; i++) {
    if (!lockedIndices.has(i)) freeIndices.push(i);
  }
  if (freeIndices.length === 0) return next;

  const remAvail = availMm - clamped * lockedIndices.size;
  const prevFreeSum = freeIndices.reduce((s, i) => s + next[i], 0);
  for (const i of freeIndices) {
    const share = prevFreeSum > 1e-9 ? next[i] / prevFreeSum : 1 / freeIndices.length;
    next[i] = round4(Math.max(0.02, remAvail * share));
  }

  // Exact closure adjustment on center-most free index
  const totalGaps = next.reduce((a, b) => a + b, 0);
  const residual = round4(availMm - totalGaps);
  if (Math.abs(residual) > 0) {
    const target = freeIndices[Math.floor(freeIndices.length / 2)];
    next[target] = round4(Math.max(0.02, next[target] + residual));
  }
  return next;
}

export function checkThicknessClosure(totalThickMm, cuUmArray, gaps) {
  const sumCuMm = (cuUmArray || []).reduce((s, v) => s + Number(v || 0) / 1000, 0);
  const sumGapMm = (gaps || []).reduce((s, v) => s + Number(v || 0), 0);
  const actualTotalMm = sumCuMm + sumGapMm;
  const diffMm = actualTotalMm - Number(totalThickMm);
  return {
    sumCuMm: round4(sumCuMm),
    sumGapMm: round4(sumGapMm),
    actualTotalMm: round4(actualTotalMm),
    targetTotalMm: round4(Number(totalThickMm)),
    diffMm: round4(diffMm),
    ok: Math.abs(diffMm) <= 0.005,
  };
}

/**
 * Compute equivalent thermal resistances, heat transfer coefficients, and
 * lumped thermal capacitance for a PCB -> TIM -> Heatsink -> Enclosure/Ambient path.
 */
export function computeHeatsinkEquivalent({
  areaMm2,
  timThickMm = 1.0,
  timK = 3.0,
  timContactR = 50.0, // mm^2*K/W
  blockHeightMm = 5.0,
  blockK = 200.0,
  massG = 25.0,
  cp = 900.0,
  rSinkKW = 3.0,
}) {
  const area = Math.max(1e-3, Number(areaMm2));
  const areaM2 = area * 1e-6;
  const rTim = (Math.max(0, Number(timThickMm)) * 1e-3) / (Math.max(0.05, Number(timK)) * areaM2);
  const rContact = Math.max(0, Number(timContactR)) / area; // (mm^2*K/W) / mm^2 = K/W
  const rBlock =
    (Math.max(0, Number(blockHeightMm)) * 1e-3) / (Math.max(1.0, Number(blockK)) * areaM2);
  const rSink = Math.max(0, Number(rSinkKW));
  const rTimPath = rTim + rContact;
  const rTotal = rTimPath + rBlock + rSink;

  const hTimOnly = rTimPath > 1e-9 ? 1.0 / (areaM2 * rTimPath) : 50000;
  const hEq = rTotal > 1e-9 ? 1.0 / (areaM2 * rTotal) : 50000;
  const cBlock = Math.max(0, Number(massG)) * 1e-3 * Math.max(100, Number(cp));

  return {
    areaM2,
    rTim: round4(rTim),
    rContact: round4(rContact),
    rBlock: round4(rBlock),
    rSink: round4(rSink),
    rTimPath: round4(rTimPath),
    rTotal: round4(rTotal),
    hTimOnly: round2(hTimOnly),
    hEq: round2(hEq),
    cBlock: round3(cBlock),
  };
}

function sortedPowerPoints(points) {
  if (points.length < 2) throw Error('温度功耗表至少需要两个温度点');
  if (points.some(([t, p]) => !Number.isFinite(t) || t < -273.15 || t > 2000 ||
      !Number.isFinite(p) || p < 0 || p > 5000)) {
    throw Error('温度须在 −273.15 至 2000 °C 内，功耗须在 0 至 5000 W 内');
  }
  points.sort((a, b) => a[0] - b[0]);
  if (points.some(([t], i) => i && points[i-1][0] === t)) throw Error('同一器件不能重复填写同一温度');
  return points;
}

const temperatureColumn = /^(?:temperature|temp|t|温度)(?:_?C|\s*\((?:°?C|℃)\)|℃)?$/i;
const powerColumn = /^(power|p|功耗|功率)(?=$|[_\s(\[])/i;

// Only the field name is case-insensitive. Keep the complete unit for validation.
function wattColumn(headers, name, slope = false) {
  let index = -1, scale = 1;
  for (const [i, header] of headers.entries()) {
    const field = header.match(name);
    if (!field) continue;
    if (index !== -1) throw Error(`功耗表头重复：${headers[index]}、${header}`);
    index = i;
    const suffix = header.slice(field[0].length).trim();
    if (!suffix) continue;
    let unit = suffix.replace(/^_(.*)$|^\((.*)\)$|^\[(.*)\]$/, '$1$2$3').trim();
    if (slope) unit = unit.match(/^(.+?)(?:_per_|\/)(?:K|°C|℃)$/i)?.[1];
    if (!unit) throw Error(`不支持的单位：${header}，请使用${slope ? ' W/K 或 mW/K' : ' W 或 mW'}`);
    scale = powerUnitScale(unit);
  }
  return { index, scale };
}

/** Two columns for a single component, as pasted from a spreadsheet. */
export function parsePowerTable(text) {
  const points = [];
  let scale = 1, first = true;
  for (const raw of String(text || '').split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = /[,;，\t]/.test(line) ? line.split(/[,;，\t]/).map(s => s.trim()) : line.split(/\s+/);
    if (first && parts.length === 2 && temperatureColumn.test(parts[0])) {
      const power = wattColumn([parts[1]], powerColumn);
      if (power.index < 0) throw Error(`未识别功耗表头或单位：${parts[1]}`);
      scale = power.scale;
      first = false;
      continue;
    }
    first = false;
    if (parts.length !== 2 || !parts.every(v => v && Number.isFinite(Number(v))))
      throw Error('每行请填写温度 (°C) 和功耗 (W)，用逗号或制表符分隔');
    points.push([Number(parts[0]), Number(parts[1]) * scale]);
  }
  return sortedPowerPoints(points);
}

/** Live preview mirrors the solver's piecewise interpolation and endpoint hold. */
export function lookupPower(points, temperature) {
  if (!Number.isFinite(temperature)) throw Error('请输入试算温度');
  const first = points[0], last = points[points.length - 1];
  if (temperature <= first[0]) return { watts: first[1], clamped: temperature < first[0] };
  if (temperature >= last[0]) return { watts: last[1], clamped: temperature > last[0] };
  const i = points.findIndex(([t]) => t > temperature);
  const [a, x] = points[i-1], [b, y] = points[i];
  return { watts: x + (y - x) * ((temperature - a) / (b - a)), clamped: false };
}

export function totalHeatPower(data, deviceCount, mode, caseIndex = 0) {
  if (mode === 'unit') return data.power_W?.[caseIndex] ?? null;
  const loads = data.nonlinear_log?.final_powers_W;
  // Whole-board thermal Q sums retain full precision in archived results
  // whose component diagnostics were rounded. Submodels store one value
  // per source and coupled loads have their own copper accounting below.
  if (!data.electrical && !data.submodel && data.power_W?.length === 1)
    return data.power_W[0];
  // Coupled Picard appends one distributed copper load after all components.
  // Older snapshots may report it only under electrical.copper_W.
  const sum = (loads || data.power_W || []).reduce((a, b) => a + b, 0);
  if (loads?.length > deviceCount) return sum;
  return sum + Number(data.electrical?.copper_W || 0);
}

export function snapshotHeatPower(snapshot, caseIndex = 0) {
  const {data, snapshotInputs: inputs, snapshotSummary: summary} = snapshot;
  if (!data?.power_W?.length && !data?.nonlinear_log?.final_powers_W?.length) return summary?.totalP;
  return totalHeatPower(data, inputs?.sources?.length ?? snapshot.snapshotSources?.length ?? 0,
                        inputs?.mode, caseIndex);
}

export function formatHeatPower(value, digits = 2) {
  if (!Number.isFinite(value)) return '—';
  const magnitude = Math.abs(value);
  if (!magnitude || magnitude >= .01) return value.toFixed(digits) + ' W';
  return magnitude >= 1e-3 ? Number((value*1e3).toPrecision(4)) + ' mW'
    : Number((value*1e6).toPrecision(4)) + ' µW';
}

/**
 * Parse temperature-dependent power CSV in either:
 *  - Parameter table format: Ref,P0_W,Tref_C,Alpha_per_K,TempNode (or Slope_W_per_K)
 *  - Measured points format: Ref,Temperature_C,Power_W (lookup or legacy fit)
 */
export function parsePowerCsv(text, measuredMode = 'fit') {
  const cleaned = String(text || '').replace(/^\uFEFF/, '');
  if (!cleaned.trim()) return { format: 'empty', models: {}, warnings: ['CSV 内容为空'] };

  const lines = cleaned
    .split(/\r\n?|\n/)
    .map((line, i) => ({ line, row: i + 1 }))
    .filter(({ line }) => line.trim() && !line.trimStart().startsWith('#'));
  if (lines.length < 2) {
    return { format: 'invalid', models: {}, warnings: ['CSV 至少需要表头与一行数据'] };
  }

  // Keep empty fields, including leading and trailing tabs. Collapsing
  // delimiters turns an absolute W/K slope into a relative coefficient.
  const splitRow = (line) => line.split(/[,\t;，]/).map((s) => s.trim());
  const headers = splitRow(lines[0].line);
  const findCol = (aliases) => headers.findIndex(h => aliases.includes(h.toLowerCase()));
  let power, base, slope;
  try {
    power = wattColumn(headers, powerColumn);
    base = wattColumn(headers, /^(p0|pref)(?=$|[_\s(\[])/i);
    slope = wattColumn(headers, /^(slope|beta|斜率)(?=$|[_\s(\[])/i, true);
  } catch (err) {
    return { format: 'invalid', models: {}, warnings: [err.message] };
  }

  const refIdx = findCol(['ref', 'name', '器件', '热源', 'designator']);
  const tempIdx = headers.findIndex(h => temperatureColumn.test(h));
  const powerIdx = power.index;
  const p0Idx = base.index;
  const trefIdx = findCol(['tref_c', 'tref']);
  const alphaIdx = findCol(['alpha_per_k', 'alpha', '温漂系数']);
  const unsupported = headers.find((h, i) =>
    (/^tref[_\s(\[]/i.test(h) && i !== trefIdx) ||
    (/^(?:alpha|温漂系数)[_\s(\[]/i.test(h) && i !== alphaIdx));
  if (unsupported) return { format: 'invalid', models: {}, warnings: [`表头重复或单位不支持：${unsupported}，请使用 Tref_C 和 Alpha_per_K`] };
  const slopeIdx = slope.index;
  const nodeIdx = findCol(['tempnode', 'node', '反馈节点']);

  const warnings = [];
  const models = {};
  const readNode = (value) => {
    if (!value || /^(junction|tj|结温|芯片结温)$/i.test(value)) return 'Junction';
    if (/^(pad|焊盘|焊盘温度)$/i.test(value)) return 'Pad';
    return null;
  };

  // Format A: Parameter table
  if (refIdx >= 0 && p0Idx >= 0 && (alphaIdx >= 0 || slopeIdx >= 0)) {
    const firstRows = new Map();
    for (const { line, row } of lines.slice(1)) {
      const cols = splitRow(line);
      const ref = cols[refIdx];
      if (ref && firstRows.has(ref)) {
        delete models[ref];
        warnings.push(`${ref} 在第 ${firstRows.get(ref)} 行和第 ${row} 行重复填写参数，已跳过该器件的全部参数`);
        continue;
      }
      if (ref) firstRows.set(ref, row);
      const p0 = Number(cols[p0Idx]) * base.scale;
      const beta = Number(cols[slopeIdx]) * slope.scale;
      const tRef = cols[trefIdx] ? Number(cols[trefIdx]) : 25.0;
      const tempNode = readNode(cols[nodeIdx]);
      if (!tempNode) {
        warnings.push(`第 ${row} 行 (${ref}) 反馈节点仅支持 Pad 或 Junction，已跳过`);
        continue;
      }
      if (!ref || !cols[p0Idx] || !Number.isFinite(p0) || p0 < 0 || !Number.isFinite(tRef)) {
        warnings.push(`第 ${row} 行 (${ref}) 数值无效已跳过`);
        continue;
      }
      if (!!cols[alphaIdx] === !!cols[slopeIdx] || !Number.isFinite(cols[alphaIdx] ? Number(cols[alphaIdx]) : beta)) {
        warnings.push(`第 ${row} 行 (${ref}) 请填写且只填写 α 或 β 中的一项有效数值，已跳过`);
        continue;
      }
      if (cols[slopeIdx]) {
        models[ref] = {
          enabled: true,
          kind: 'beta',
          p0, tRef, beta,
          alpha: p0 > 0 ? beta / p0 : 0,
          tempNode,
        };
      } else {
        const alpha = Number(cols[alphaIdx]);
        models[ref] = {
          enabled: true,
          kind: 'alpha',
          p0, tRef, alpha,
          beta: p0 * alpha,
          tempNode,
        };
      }
    }
    return { format: 'params', models, warnings };
  }

  // Reject the entire table for a malformed component. Dropping one row
  // could otherwise interpolate across a missing knee in the loss curve.
  if (refIdx >= 0 && tempIdx >= 0 && powerIdx >= 0) {
    const groups = new Map();
    const rejected = new Set();
    for (const { line, row } of lines.slice(1)) {
      const cols = splitRow(line);
      const ref = cols[refIdx];
      const T = Number(cols[tempIdx]);
      const P = Number(cols[powerIdx]) * power.scale;
      if (!ref || !cols[tempIdx] || !cols[powerIdx] || !Number.isFinite(T) || !Number.isFinite(P) || P < 0) {
        if (measuredMode === 'table' && ref) {
          rejected.add(ref);
          warnings.push(`第 ${row} 行数据无效，已跳过 ${ref} 的整张表`);
        } else warnings.push(`第 ${row} 行数据格式无效已跳过`);
        continue;
      }
      if (!groups.has(ref)) groups.set(ref, []);
      groups.get(ref).push([T, P, readNode(cols[nodeIdx])]);
    }

    for (const [ref, pts] of groups.entries()) {
      if (rejected.has(ref)) continue;
      const tempNode = pts[0][2];
      if (!tempNode || pts.some(p => p[2] !== tempNode)) {
        warnings.push(`${ref} 的实测点须统一使用 Pad 或 Junction，已跳过`);
        continue;
      }
      if (measuredMode === 'table') {
        try {
          const powerTable = sortedPowerPoints(pts.map(([t, p]) => [t, p]));
          models[ref] = { enabled: true, kind: 'power_table', tempNode, tRef: 25, powerTable };
        } catch (err) {
          warnings.push(`${ref} ${err.message}，已跳过`);
        }
        continue;
      }
      if (pts.length < 2) {
        warnings.push(`${ref} 仅有 ${pts.length} 个实测点，至少需要 2 个点才能拟合线性斜率`);
        continue;
      }
      const n = pts.length;
      const meanT = pts.reduce((s, p) => s + p[0], 0) / n;
      const meanP = pts.reduce((s, p) => s + p[1], 0) / n;
      let sTT = 0;
      let sTP = 0;
      for (const [T, P] of pts) {
        sTT += (T - meanT) ** 2;
        sTP += (T - meanT) * (P - meanP);
      }
      if (sTT < 1e-12) {
        warnings.push(`${ref} 所有实测温度相同，无法拟合斜率`);
        continue;
      }
      const beta = sTP / sTT;
      const tRef = 25.0;
      const p0 = meanP + beta * (tRef - meanT);

      // Scale both sums equally before squaring, keeping maxRes in watts.
      const scale = pts.reduce((m, [, p]) => Math.max(m, Math.abs(p - meanP)), 0) || 1;
      let ssTot = 0;
      let ssRes = 0;
      let maxRes = 0;
      let minT = Infinity;
      let maxT = -Infinity;
      for (const [T, P] of pts) {
        minT = Math.min(minT, T);
        maxT = Math.max(maxT, T);
        const pred = p0 + beta * (T - tRef);
        const err = Math.abs(P - pred);
        maxRes = Math.max(maxRes, err);
        ssRes += ((P - pred) / scale) ** 2;
        ssTot += ((P - meanP) / scale) ** 2;
      }
      // The variance is in W². A fixed cutoff makes the same curve look
      // perfect merely by scaling the power from watts to microwatts.
      const constant = pts.every(([, p]) => p === pts[0][1]);
      const r2 = constant ? 1 : Math.max(0, 1 - ssRes / ssTot);
      if (r2 < 0.98) {
        warnings.push(`${ref} 线性拟合 R²=${r2.toFixed(4)} < 0.98，建议改用分段 Rds(on)-Tj 曲线`);
      }

      models[ref] = {
        enabled: true,
        kind: 'beta',
        p0,
        tRef,
        beta,
        alpha: p0 > 0 ? beta / p0 : 0,
        tempNode,
        r2: round5(r2),
        maxResidual: maxRes,
        validMinC: round2(minT),
        validMaxC: round2(maxT),
        pointsCount: n,
      };
    }
    return { format: 'measured', models, warnings };
  }

  return {
    format: 'invalid',
    models: {},
    warnings: [`未识别表头或单位（${headers.join(',')}），请使用 (Ref,P0_W,Tref_C,Alpha_per_K,TempNode) 或 (Ref,Temperature_C,Power_W)`],
  };
}

// The helper writes a single operating point. Never overwrite fitted
// measurements or decompose a MOS loss into a shunt resistance.
export function shuntPowerInput(amps, milliohms, model) {
  const watts = amps * amps * milliohms * 1e-3;
  if (!Number.isFinite(amps) || !Number.isFinite(milliohms) || !Number.isFinite(watts) ||
      amps < 0 || milliohms <= 0)
    throw new Error('请填写非负的有效电流和大于零的阻值');
  if (!model || model.enabled === false) return { watts };
  if (model.pointsCount || model.r2 != null || !['alpha', 'beta'].includes(model.kind ?? 'alpha'))
    throw new Error('该热源使用拟合或分项功耗。请先在功耗温漂面板调整模型，或选择其他热源。');
  const next = { ...model, p0: watts };
  if (model.kind === 'beta') next.alpha = watts > 0 ? (model.beta ?? 0) / watts : 0;
  else next.beta = watts * (model.alpha ?? 0);
  return { watts, model: next };
}

// A measured combined h already includes radiation. Natural convection
// replaces the measured h, so the independent radiation switch is available.
export function thermalInputs(project) {
  const nl = project.nonlinear || {};
  const manual = nl.convectionInputMode === 'conv_only';
  const radiation = manual && Boolean(nl.radiation?.enabled);
  return {
    rhoCu: project.rhoCu ?? 8960,
    cpCu: project.cpCu ?? 385,
    nonlinear: {
      ...nl,
      convectionInputMode: nl.autoNaturalConv || manual ? 'conv_only' : 'combined',
      // A saved, disabled checkbox from an older combined-h project must
      // never enable a new heat path merely by reloading the project.
      radiation: { ...nl.radiation, enabled: nl.autoNaturalConv ? (nl.autoRadiation ?? radiation) : radiation },
    },
  };
}

export function rdsTableText(model) {
  return (model?.krTable ?? []).map(([t, k]) => `${t}, ${k}`).join('\n');
}

/** Reject partial tables rather than silently substituting the default slope. */
export function parseRdsOnTable(text) {
  const pts = [];
  for (const raw of String(text || '').split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = line.split(/\s*[,;，]\s*|\s+/);
    if (parts.length !== 2 || !parts.every(s => s && Number.isFinite(Number(s))) || Number(parts[1]) <= 0)
      throw Error('倍率表每行需填写一个温度和一个正倍率');
    pts.push(parts.map(Number));
  }
  pts.sort((a, b) => a[0] - b[0]);
  if (pts.length === 1 || pts.some(([t], i) => i > 0 && t === pts[i-1][0]))
    throw Error('倍率表至少需要两个不同温度，不能重复填写同一温度');
  return pts;
}

/**
 * Recommend a practical mesh cell size (mm) for boards up to 200x200 mm within the 650k cell cap.
 */
export function recommendMeshForBoard(wMm, hMm, layers = 4) {
  const area = Math.max(100, Number(wMm) * Number(hMm));
  const L = Math.max(1, Number(layers));
  // Aim for ~15k–45k total cells (fast in browser Pyodide while resolving MOS pads cleanly)
  const targetCells = 28000;
  let cell = Math.sqrt((area * L) / targetCells);
  // Snap to clean engineering steps
  const steps = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0];
  let chosen = steps.find((s) => s >= cell) || Math.ceil(cell * 2) / 2;
  // Guarantee hard solver cap (w*h/cell^2 * L < 650000)
  while ((area / (chosen * chosen)) * L >= 600000) {
    chosen = round2(chosen + 0.5);
  }
  const estCells = Math.round((area / (chosen * chosen)) * L);
  return {
    cellMm: chosen,
    estCells,
    hint:
      wMm > 140 || hMm > 140
        ? `大尺寸板 (${wMm.toFixed(0)}×${hMm.toFixed(0)} mm) 推荐基础网格 ${chosen} mm 并可开启局部聚焦`
        : `推荐网格 ${chosen} mm（约 ${(estCells / 1000).toFixed(1)}k 单元，兼顾速度与焊盘边缘精度）`,
  };
}

/**
 * Compute 3 engineering mesh presets (fast / engineering / fine) plus live coverage
 * statistics for the current cell size against the smallest heat source on the board.
 */
export function computeMeshPresetsAndStats(wMm, hMm, layers = 4, cellMm = 1.5, sources = []) {
  const w = Math.max(5, Number(wMm) || 100);
  const h = Math.max(5, Number(hMm) || 72);
  const L = Math.max(1, Math.round(Number(layers) || 4));
  const area = w * h;
  const steps = [0.25, 0.35, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0];

  const pickForTarget = (targetCells, floorMm = 0.25) => {
    const raw = Math.max(floorMm, Math.sqrt((area * L) / targetCells));
    let chosen = steps.find((s) => s >= raw) || Math.ceil(raw * 2) / 2;
    while ((area / (chosen * chosen)) * L >= 560000) {
      chosen = round2(chosen + 0.25);
    }
    return chosen;
  };

  const engineering = recommendMeshForBoard(w, h, L).cellMm;
  const fast = Math.max(engineering, pickForTarget(10000, 0.75));
  const fine = Math.min(engineering, pickForTarget(85000, 0.35));

  const curCell = Math.max(0.1, Number(cellMm) || engineering);
  const nx = Math.max(2, Math.round(w / curCell));
  const ny = Math.max(2, Math.round(h / curCell));
  const dx = w / nx;
  const dy = h / ny;
  const totalCells = nx * ny * L;
  // Rough browser Pyodide working-set estimate (sparse LU + history arrays)
  const estRamMB = Math.max(4, Math.round((totalCells * 1.45) / 1024));

  let smallestSource = null;
  for (const s of sources || []) {
    const name = s[0];
    const sw = Math.max(0.1, Number(s[4]) || 0);
    const sh = Math.max(0.1, Number(s[5]) || 0);
    const cx = sw / dx;
    const cy = sh / dy;
    const minSide = Math.min(cx, cy);
    if (!smallestSource || minSide < smallestSource.minSide) {
      smallestSource = {
        name,
        cellsX: round2(cx),
        cellsY: round2(cy),
        minSide: round2(minSide),
      };
    }
  }

  let quality = 'ok';
  if (totalCells >= 600000) quality = 'overload';
  else if (smallestSource && smallestSource.minSide < 1.5) quality = 'coarse';
  else if (smallestSource && smallestSource.minSide < 3.0) quality = 'warn';

  return {
    presets: { fast, engineering, fine },
    nx,
    ny,
    dx: round3(dx),
    dy: round3(dy),
    totalCells,
    estRamMB,
    smallestSource,
    quality,
  };
}

/**
 * Pure cursor-anchored 2D zoom math: keeps the exact PCB point under (cursorX, cursorY)
 * pinned to the same screen pixel as zoom changes.
 */
export function computeZoomAtCursor({
  cssW,
  cssH,
  boardW,
  boardH,
  pad = 28,
  zoom = 1,
  pan = [0, 0],
  cursorX,
  cursorY,
  zoomFactor,
  minZoom = 0.35,
  maxZoom = 20.0,
}) {
  const w = Math.max(1, Number(boardW) || 100);
  const h = Math.max(1, Number(boardH) || 72);
  const baseScale = Math.min((cssW - pad * 2) / w, (cssH - pad * 2) / h);
  const oldZoom = Math.max(minZoom, Math.min(maxZoom, Number(zoom) || 1));
  const oldScale = baseScale * oldZoom;
  const oldOx = (cssW - w * oldScale) / 2 + Number(pan[0] || 0);
  const oldOy = (cssH - h * oldScale) / 2 + Number(pan[1] || 0);

  const xMm = (cursorX - oldOx) / oldScale;
  const yMm = h - (cursorY - oldOy) / oldScale;

  const nextZoom = Math.max(minZoom, Math.min(maxZoom, oldZoom * zoomFactor));
  const newScale = baseScale * nextZoom;
  const nextPanX = cursorX - xMm * newScale - (cssW - w * newScale) / 2;
  const nextPanY = cursorY - (h - yMm) * newScale - (cssH - h * newScale) / 2;

  return {
    zoom: round4(nextZoom),
    pan: [round2(nextPanX), round2(nextPanY)],
  };
}

/**
 * Compute target zoom & pan to smoothly center a PCB point/component inside the 2D canvas.
 */
export function computeFocusViewForPoint({
  cssW,
  cssH,
  boardW,
  boardH,
  pad = 28,
  targetX,
  targetY,
  targetW = 5,
  targetH = 5,
  currentZoom = 1,
  maxZoom = 20.0,
}) {
  const w = Math.max(1, Number(boardW) || 100);
  const h = Math.max(1, Number(boardH) || 72);
  const baseScale = Math.min((cssW - pad * 2) / w, (cssH - pad * 2) / h);
  // Frame the component to occupy roughly 16% of the shorter viewport dimension, clamped to [2.2x, 8x]
  const desiredScale = Math.min(
    (cssW * 0.22) / Math.max(2.5, targetW),
    (cssH * 0.22) / Math.max(2.5, targetH)
  );
  const idealZoom = Math.max(2.2, Math.min(8.0, desiredScale / Math.max(1e-6, baseScale)));
  const nextZoom = Math.max(currentZoom, Math.min(maxZoom, round3(idealZoom)));
  const newScale = baseScale * nextZoom;

  const panX = (w / 2 - targetX) * newScale;
  const panY = (targetY - h / 2) * newScale;
  return {
    zoom: nextZoom,
    pan: [round2(panX), round2(panY)],
  };
}

/**
 * Remove orphaned Cauer package bindings, nonlinear powerModels, and multistage keys
 * whenever heat sources are deleted, renamed, or cleared to 0.
 */
export function pruneOrphanedSourceBindings(project, renameMap = null) {
  if (!project) return { removedPackages: 0, removedPowerModels: 0 };
  const sources = Array.isArray(project.sources) ? project.sources : [];
  const validNames = new Set(sources.map((s) => s[0]));
  for (const key of ['sourcePads','sourcePadRefs','packagePaths']) {
    if (!project[key]) continue;
    project[key] = Object.fromEntries(Object.entries(project[key])
      .map(([name,value])=>[renameMap && Object.hasOwn(renameMap,name) ? renameMap[name] : name,value])
      .filter(([name])=>validNames.has(name)));
  }

  // Optional rename pass first so renaming a source preserves its package & P(T) model
  if (renameMap && typeof renameMap === 'object') {
    for (const row of project.packages || []) {
      const nm = getPackageName(row);
      if (nm && renameMap[nm]) {
        if (Array.isArray(row)) row[0] = renameMap[nm];
        else row.name = renameMap[nm];
      }
    }
    if (project.nonlinear?.powerModels) {
      for (const [oldName, newName] of Object.entries(renameMap)) {
        if (oldName !== newName && project.nonlinear.powerModels[oldName]) {
          project.nonlinear.powerModels[newName] = project.nonlinear.powerModels[oldName];
          delete project.nonlinear.powerModels[oldName];
        }
      }
    }
    for (const st of project.multistage || []) {
      if (!st.powers) continue;
      for (const [oldName, newName] of Object.entries(renameMap)) {
        if (oldName !== newName && Object.prototype.hasOwnProperty.call(st.powers, oldName)) {
          st.powers[newName] = st.powers[oldName];
          delete st.powers[oldName];
        }
      }
    }
  }

  const prevPkgCount = (project.packages || []).length;
  project.packages = (project.packages || []).filter((row) => validNames.has(getPackageName(row)));
  const removedPackages = prevPkgCount - project.packages.length;

  let removedPowerModels = 0;
  if (project.nonlinear?.powerModels) {
    for (const key of Object.keys(project.nonlinear.powerModels)) {
      if (!validNames.has(key)) {
        delete project.nonlinear.powerModels[key];
        removedPowerModels++;
      }
    }
  }

  for (const st of project.multistage || []) {
    if (!st.powers) continue;
    for (const key of Object.keys(st.powers)) {
      if (!validNames.has(key)) delete st.powers[key];
    }
    // A new source has no recorded load. The P3 editor requires an explicit
    // rebuild or import before calculating with the changed source list.
    if (project.independent_pitch_mm != null) continue;
    for (const s of sources) {
      if (!Object.prototype.hasOwnProperty.call(st.powers, s[0])) {
        st.powers[s[0]] = Number(s[6] || 0);
      }
    }
  }

  if (project.submodel && project.submodel.target_source) {
    if (renameMap && renameMap[project.submodel.target_source]) {
      project.submodel.target_source = renameMap[project.submodel.target_source];
    }
    if (!validNames.has(project.submodel.target_source)) {
      project.submodel.target_source = '';
    }
  }

  return { removedPackages, removedPowerModels };
}

/**
 * Extract a zero-copy Float32Array slice (length ny * nx) for a specific
 * (momentIdx, caseIdx, layerIdx) from the packed binary buffer.
 */
export function extractFieldSlice(fieldData, meta, momentIdx, caseIdx, layerIdx) {
  if (!fieldData || !meta) return null;
  const { moments, cases, layers, ny, nx } = meta;
  if (!moments || !cases || !layers || !ny || !nx) return null;
  const m = Math.max(0, Math.min(moments - 1, momentIdx | 0));
  const c = Math.max(0, Math.min(cases - 1, caseIdx | 0));
  const l = Math.max(0, Math.min(layers - 1, layerIdx | 0));
  const baseOffset = Number(meta.offset_floats || 0);
  const strideLayer = ny * nx;
  const strideCase = layers * strideLayer;
  const strideMoment = cases * strideCase;
  const offset = baseOffset + m * strideMoment + c * strideCase + l * strideLayer;
  if (offset < 0 || offset + strideLayer > fieldData.length) return null;
  return fieldData.subarray(offset, offset + strideLayer);
}

export function localFieldMetadata(result) {
  return result?.window_fields_meta?.length ? result.window_fields_meta
    : result?.submodel_fields_meta ? [result.submodel_fields_meta] : [];
}

// Keep measured extrema exact, including uniform fields. Null means no valid reading.
export function computeFieldBounds(
  fieldData,
  meta,
  momentIdx,
  caseIdx,
  layerIdxOrAll,
  ambientC = 25,
  fillLayers = null,
  subMeta = null
) {
  if (!fieldData || !meta || !Number.isFinite(ambientC)) {
    return { minC: null, maxC: null, minRise: null, maxRise: null };
  }
  const layersToScan =
    layerIdxOrAll === 'all'
      ? Array.from({ length: meta.layers }, (_, i) => i)
      : [Math.max(0, Math.min(meta.layers - 1, layerIdxOrAll | 0))];

  const momentsToScan =
    momentIdx === 'timeline'
      ? meta.moments > 1
        ? Array.from({ length: meta.moments - 1 }, (_, i) => i + 1)
        : [0]
      : momentIdx === 'all'
        ? Array.from({ length: meta.moments }, (_, i) => i)
        : [momentIdx];

  let minRise = Infinity;
  let maxRise = -Infinity;
  const subList = Array.isArray(subMeta) ? subMeta : subMeta ? [subMeta] : [];
  for (const m of momentsToScan) {
    for (const l of layersToScan) {
      const slice = extractFieldSlice(fieldData, meta, m, caseIdx, l);
      if (!slice) continue;
      const fill = fillLayers && fillLayers[l] ? fillLayers[l] : null;
      for (let j = 0; j < meta.ny; j++) {
        const fRow = fill ? fill[j] : null;
        const base = j * meta.nx;
        for (let i = 0; i < meta.nx; i++) {
          if (fRow && fRow[i] < 0) continue;
          const v = slice[base + i];
          if (!Number.isFinite(v)) continue;
          if (v < minRise) minRise = v;
          if (v > maxRise) maxRise = v;
        }
      }
      for (const sub of subList) {
        if (l >= sub.layers) continue;
        const subSlice = extractFieldSlice(fieldData, sub, m, caseIdx, l);
        if (subSlice) {
          for (let k = 0; k < subSlice.length; k++) {
            const v = subSlice[k];
            if (!Number.isFinite(v)) continue;
            if (v < minRise) minRise = v;
            if (v > maxRise) maxRise = v;
          }
        }
      }
    }
  }
  if (!Number.isFinite(minRise) || !Number.isFinite(maxRise)) {
    return { minC: null, maxC: null, minRise: null, maxRise: null };
  }
  return {
    minC: ambientC + minRise,
    maxC: ambientC + maxRise,
    minRise,
    maxRise,
  };
}

// Only the color lookup table needs a nonzero span.
export function computeFieldColorRange(...args) {
  const bounds = computeFieldBounds(...args);
  if (bounds.minRise !== null && bounds.maxRise - bounds.minRise < 1e-4) {
    return { ...bounds, maxRise: bounds.minRise + 0.1, maxC: bounds.minC + 0.1 };
  }
  return bounds;
}

/**
 * Sample temperature directly from raw Float32Array thermal field (NEVER reverse-mapped from RGB).
 * Coordinates (xMm, yMm) use PCB engineering axes: x left->right, y bottom->top.
 */
export function sampleFieldAtMM(fieldData, meta, momentIdx, caseIdx, layerIdx, xMm, yMm, wMm, hMm, ambientC = 25) {
  const slice = extractFieldSlice(fieldData, meta, momentIdx, caseIdx, layerIdx);
  if (!slice || wMm <= 0 || hMm <= 0) return null;
  const { nx, ny } = meta;
  const fx = Math.max(0, Math.min(nx - 1e-6, (xMm / wMm) * nx));
  const fy = Math.max(0, Math.min(ny - 1e-6, (yMm / hMm) * ny));
  const ix = Math.min(nx - 1, Math.max(0, Math.floor(fx)));
  const iy = Math.min(ny - 1, Math.max(0, Math.floor(fy)));

  const riseK = slice[iy * nx + ix];

  // Also compute bilinear interpolated value for smooth probe inspection
  const cx = Math.max(0, Math.min(nx - 1, fx - 0.5));
  const cy = Math.max(0, Math.min(ny - 1, fy - 0.5));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(nx - 1, x0 + 1);
  const y1 = Math.min(ny - 1, y0 + 1);
  const tx = cx - x0;
  const ty = cy - y0;
  const v00 = slice[y0 * nx + x0];
  const v10 = slice[y0 * nx + x1];
  const v01 = slice[y1 * nx + x0];
  const v11 = slice[y1 * nx + x1];
  const bilinearRiseK =
    v00 * (1 - tx) * (1 - ty) +
    v10 * tx * (1 - ty) +
    v01 * (1 - tx) * ty +
    v11 * tx * ty;

  return {
    xMm: round2(xMm),
    yMm: round2(yMm),
    ix,
    iy,
    layer: layerIdx + 1,
    riseK: round3(riseK),
    tempC: round3(ambientC + riseK),
    bilinearRiseK: round3(bilinearRiseK),
    bilinearTempC: round3(ambientC + bilinearRiseK),
  };
}

/**
 * Sample temperature from the highest-resolution active thermal field at (xMm, yMm):
 * prefers the fine local submodel inside its interior window, falling back to the global field.
 */
export function sampleActiveThermalAtMM(
  fieldData,
  resultData,
  momentIdx,
  caseIdx,
  layerIdx,
  xMm,
  yMm,
  wMm,
  hMm,
  ambientC = 25
) {
  if (!fieldData || !resultData) return null;
  for (const subMeta of localFieldMetadata(resultData)) {
    if (!(
    subMeta.w_mm > 0 &&
    subMeta.h_mm > 0 &&
    xMm >= subMeta.x0_mm &&
    xMm <= subMeta.x0_mm + subMeta.w_mm &&
    yMm >= subMeta.y0_mm &&
    yMm <= subMeta.y0_mm + subMeta.h_mm
    )) continue;
    const s = sampleFieldAtMM(
      fieldData,
      subMeta,
      momentIdx,
      caseIdx,
      layerIdx,
      xMm - subMeta.x0_mm,
      yMm - subMeta.y0_mm,
      subMeta.w_mm,
      subMeta.h_mm,
      ambientC
    );
    if (s) {
      return {
        ...s,
        xMm: round2(xMm),
        yMm: round2(yMm),
        source: 'submodel',
        cellMm: round2(subMeta.dx_mm || subMeta.w_mm / subMeta.nx),
      };
    }
  }
  const meta = resultData.fields_meta;
  if (!meta) return null;
  const s = sampleFieldAtMM(fieldData, meta, momentIdx, caseIdx, layerIdx, xMm, yMm, wMm, hMm, ambientC);
  if (!s) return null;
  return {
    ...s,
    source: 'global',
    cellMm: round2(wMm / Math.max(1, meta.nx)),
  };
}

/**
 * Find Top-K local-peak hotspots with minimum spacing (minDistMm) so adjacent cells
 * on a single MOSFET do not occupy all 5 hotspot slots.
 */
export function findTopHotspots(
  fieldData,
  meta,
  momentIdx,
  caseIdx,
  layerIdx,
  wMm,
  hMm,
  ambientC = 25,
  fillGrid = null,
  { count = 5, minDistMm = 4.0 } = {}
) {
  const slice = extractFieldSlice(fieldData, meta, momentIdx, caseIdx, layerIdx);
  if (!slice) return [];
  const { nx, ny } = meta;
  const dx = wMm / nx;
  const dy = hMm / ny;
  const candidates = [];

  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      if (fillGrid && fillGrid[j] && fillGrid[j][i] < 0) continue;
      const v = slice[j * nx + i];
      if (!Number.isFinite(v) || v <= 1e-4) continue;
      // Check 8-neighborhood local maximum (strictly above at least one neighbor)
      let isPeak = true;
      let hasLowerNeighbor = false;
      for (let dj = -1; dj <= 1 && isPeak; dj++) {
        const nj = j + dj;
        if (nj < 0 || nj >= ny) continue;
        for (let di = -1; di <= 1; di++) {
          if (di === 0 && dj === 0) continue;
          const ni = i + di;
          if (ni < 0 || ni >= nx) continue;
          if (fillGrid && fillGrid[nj] && fillGrid[nj][ni] < 0) continue;
          const nv = slice[nj * nx + ni];
          if (nv > v) {
            isPeak = false;
            break;
          }
          if (nv < v) hasLowerNeighbor = true;
        }
      }
      if (isPeak && hasLowerNeighbor) {
        candidates.push({
          ix: i,
          iy: j,
          xMm: (i + 0.5) * dx,
          yMm: (j + 0.5) * dy,
          riseK: v,
          tempC: ambientC + v,
          layer: layerIdx + 1,
        });
      }
    }
  }

  candidates.sort((a, b) => b.riseK - a.riseK);

  const selected = [];
  const minDistSq = minDistMm * minDistMm;
  for (const c of candidates) {
    let tooClose = false;
    for (const s of selected) {
      const d2 = (c.xMm - s.xMm) ** 2 + (c.yMm - s.yMm) ** 2;
      if (d2 < minDistSq) {
        tooClose = true;
        break;
      }
    }
    if (!tooClose) {
      selected.push({
        rank: selected.length + 1,
        layer: c.layer,
        xMm: c.xMm,
        yMm: c.yMm,
        riseK: round2(c.riseK),
        tempC: round2(c.tempC),
      });
      if (selected.length >= count) break;
    }
  }
  return selected;
}

// 4 scientific colormaps (piecewise RGB stops, 0..1)
const COLORMAP_STOPS = {
  turbo: [
    [0.0, [48, 18, 59]],
    [0.14, [69, 91, 205]],
    [0.28, [34, 168, 224]],
    [0.44, [45, 214, 146]],
    [0.6, [164, 240, 62]],
    [0.75, [249, 188, 36]],
    [0.88, [239, 92, 24]],
    [1.0, [122, 4, 3]],
  ],
  inferno: [
    [0.0, [10, 8, 24]],
    [0.2, [66, 10, 104]],
    [0.4, [147, 38, 103]],
    [0.6, [221, 81, 58]],
    [0.8, [252, 165, 10]],
    [1.0, [252, 255, 164]],
  ],
  viridis: [
    [0.0, [68, 1, 84]],
    [0.25, [59, 82, 139]],
    [0.5, [33, 145, 140]],
    [0.75, [94, 201, 98]],
    [1.0, [253, 231, 37]],
  ],
  engineering: [
    [0.0, [15, 42, 107]],
    [0.25, [0, 152, 209]],
    [0.5, [48, 209, 108]],
    [0.75, [250, 204, 21]],
    [1.0, [225, 29, 46]],
  ],
};

export const COLORMAP_NAMES = Object.keys(COLORMAP_STOPS);

export function sampleColormap(name, t) {
  const stops = COLORMAP_STOPS[name] || COLORMAP_STOPS.turbo;
  const u = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (u <= t1) {
      const f = (u - t0) / Math.max(1e-9, t1 - t0);
      return [
        Math.round(c0[0] + f * (c1[0] - c0[0])),
        Math.round(c0[1] + f * (c1[1] - c0[1])),
        Math.round(c0[2] + f * (c1[2] - c0[2])),
      ];
    }
  }
  return stops[stops.length - 1][1].slice();
}

export function buildColormapLUT(name = 'turbo') {
  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = sampleColormap(name, i / 255);
    lut[i * 4] = r;
    lut[i * 4 + 1] = g;
    lut[i * 4 + 2] = b;
    lut[i * 4 + 3] = 255;
  }
  return lut;
}

// Validate before the legacy normalizer can discard invalid stages or truncate a ladder.
function checkP3Packages(p) {
  const seen = new Set();
  const positive = v => Number.isFinite(v) && v > 0;
  if (!Array.isArray(p.packages ?? [])) throw new Error('P3 封装格式无效');
  for (const row of p.packages ?? []) {
    const name = getPackageName(row);
    const valid = Array.isArray(row)
      ? row.length === 5 && row.slice(1).every(positive)
      : row && Object.keys(row).every(k => k === 'name' || k === 'stages') &&
        Array.isArray(row.stages) && row.stages.length >= 1 && row.stages.length <= 12 &&
        row.stages.every(pair => Array.isArray(pair) && pair.length === 2 && pair.every(positive));
    if (!valid || !name || name !== name.trim() || name === '__proto__' || seen.has(name) ||
        !Array.isArray(p.sources) || p.sources.filter(s => s?.[0] === name).length !== 1)
      throw new Error('P3 仅支持唯一绑定的固定 Cauer 正值热路，请核对热源与各级 R/C。');
    seen.add(name);
  }
}

export function independentThermalRequest(p, native) {
  const pitch_mm = p.independent_pitch_mm;
  if (pitch_mm == null) return null;
  if (!native || ![.3,.4,.6,.8,1.2].includes(pitch_mm) || p.electrical?.enabled || p.ecu?.enabled ||
      p.thermal_rom?.enabled || p.submodel?.enabled || p.mode !== 'load' || p.focus || !(p.files?.length >= 2))
    throw new Error('P3 需桌面版多层 Gerber、同时发热直算和有效间距，请关闭聚焦、电热、STEP 装配、子模型和降阶。');
  if (p.runMode === 'multistage') validateP3Schedule(p.multistage, p.sources ?? [], p.steps);
  else if (p.runMode !== 'steady' && (p.runMode !== 'pulse' || p.cool !== 0))
    throw new Error('P3 支持稳态、冷却时间为 0 的单次脉冲及多段功耗。冷却请在多段表内填 0 W。');
  if (!['bare','metal','plastic','sealed'].includes(p.environment?.mode ?? 'bare'))
    throw new Error('P3 仅支持裸板、集中金属壳或塑料壳。');
  const { nonlinear } = thermalInputs(p);
  if (nonlinear.autoNaturalConv)
    throw Error('P3 需手动换热系数，请关闭自然对流自动估算。');
  if (!nonlinear.enabled && (nonlinear.radiation.enabled || nonlinear.copperK?.enabled ||
      Object.keys(nonlinear.powerModels ?? {}).length))
    throw Error('P3 已配置温变或辐射，请开启电热非线性耦合，或清除这些设置。');
  if (nonlinear.copperK?.enabled && ![1,2].includes(nonlinear.copperK.level))
    throw Error('P3 铜箔导热仅支持层均值或逐单元。');
  if (nonlinear.radiation.enabled && (!Number.isFinite(nonlinear.radiation.emissivity) ||
      nonlinear.radiation.emissivity < 0 || nonlinear.radiation.emissivity > 1))
    throw Error('P3 表面辐射发射率须在 0 至 1 之间。');
  checkP3Packages(p);
  if (p.packages?.length && p.copperOnly !== true) throw new Error('P3 封装需开启「热源仅注入铜焊盘」，热路终点为铜焊盘。');
  if (p.packages?.some(row => ![1,p.files.length].includes(p.sources.find(s => s[0] === getPackageName(row))[1])))
    throw new Error('P3 封装仅支持外层单矩形铜焊盘，请核对热源层号。');
  if (Object.keys(p.packagePaths ?? {}).length || Object.keys(p.sourcePads ?? {}).length)
    throw new Error('P3 暂不支持多焊盘或多端热路。');
  const dc = p3DcRequest(p);
  if (p.runMode === 'pulse' && p.heat < .01 && !(dc && [dc,...(dc.additional_networks ?? [])].some(n=>n.waveform)))
    throw Error('P3 仅在导入 I(t) 时支持短于 0.01 s 的加热记录。');
  return { independent_thermal: { pitch_mm, ...(dc && {dc}) } };
}

/**
 * Build clean starter sources, probes, packages, and multistage schedule sized to a newly
 * imported Gerber board so NO demo/previous board components leak onto the new Gerber.
 */
export function buildStarterBoardItems(wMm, hMm, layers = 2, isSampleBldc = false) {
  const w = Math.max(10, Number(wMm) || 100);
  const h = Math.max(10, Number(hMm) || 72);
  const L = Math.max(1, Math.round(Number(layers) || 2));
  const cx = round2(w * 0.5);
  const cy = round2(h * 0.5);
  const sw = round2(Math.min(6.0, Math.max(2.0, w * 0.12)));
  const sh = round2(Math.min(5.0, Math.max(2.0, h * 0.12)));
  const px = round2(Math.min(w - 1.5, cx + sw * 0.5 + 1.2));

  let sources;
  let probes;
  let packages = [];

  if (isSampleBldc && w >= 40 && h >= 30) {
    // Cleanly proportioned starter 3-phase bridge pads for the shipped BLDC sample Gerber
    const x1 = round2(w * 0.25);
    const x2 = round2(w * 0.5);
    const x3 = round2(w * 0.75);
    const yTop = round2(h * 0.65);
    const yBot = round2(h * 0.35);
    sources = [
      ['Q1_UH', 1, x1, yTop, sw, sh, 4.0],
      ['Q2_UL', 1, x1, yBot, sw, sh, 3.5],
      ['Q3_VH', 1, x2, yTop, sw, sh, 4.0],
      ['Q4_VL', 1, x2, yBot, sw, sh, 3.5],
      ['Q5_WH', 1, x3, yTop, sw, sh, 4.0],
      ['Q6_WL', 1, x3, yBot, sw, sh, 3.5],
    ];
    probes = [
      ['P_Q1_edge', 1, round2(Math.min(w - 1.5, x1 + sw * 0.5 + 1.0)), yTop, 1.5, 1.5],
      ['P_Q3_edge', 1, round2(Math.min(w - 1.5, x2 + sw * 0.5 + 1.0)), yTop, 1.5, 1.5],
      ['P_Bot_center', L, x2, yTop, 2.5, 2.5],
    ];
    packages = [createCauerPackage('Q3_VH', 4)];
  } else {
    // User Gerber import: start completely clean with 0 sources, 0 probes, 0 packages
    sources = [];
    probes = [];
    packages = [];
  }

  const pOn = {};
  const pOff = {};
  for (const s of sources) {
    pOn[s[0]] = Number(s[6]);
    pOff[s[0]] = 0;
  }
  const multistage = [
    { t: 0, powers: pOn },
    { t: 2.0, powers: pOff },
  ];

  return { sources, probes, packages, multistage };
}

export function submodelDesktopOptions(sub) {
  return {
    smart_mesh: sub?.smart_mesh === true,
    cpu_solver: ['auto', 'direct', 'amgcl'].includes(sub?.cpu_solver) ? sub.cpu_solver : 'auto',
    reuse_cache: sub?.reuse_cache !== false,
  };
}

/**
 * Default BLDC 4-layer 3-phase bridge + shunt resistor demo project.
 * Sized for crisp 3D visualization, multi-layer heat spreading, and fast Pyodide solve.
 */
export function createDefaultProject() {
  const cu = [70, 35, 35, 70];
  const rec = recommendStackup(1.6, cu, { symmetric: true });
  return {
    version: '1.0.0',
    w: 100,
    h: 72,
    thick: 1.6,
    layers: 4,
    cu,
    gaps: rec.gaps,
    stackupSymmetric: true,
    kCu: 385,
    kFr4: 0.35,
    kZ: 0.3,
    rho: 1850,
    cp: 1100,
    rhoCu: 8960,
    cpCu: 385,
    vias: [],
    viaD: 0.3,
    viaWall: 20,
    topH: 8.0,
    botH: 5.0,
    sideH: 6.0,
    ambient: 25.0,
    cell: 1.5,
    heat: 2.0,
    cool: 2.0,
    steps: 12,
    mode: 'load', // 'load' (simultaneous) | 'unit' (1W matrix)
    runMode: 'pulse', // 'steady' | 'pulse' | 'multistage' | 'periodic'
    focus: 0,
    copperOnly: true,
    files: [],
    edge: null,
    drill: null,
    pth: true,
    parts: {},
    silkscreen: { top: null, bottom: null },
    sources: [
      ['Q1_UH', 1, 22, 50, 6.0, 5.0, 4.5],
      ['Q2_UL', 1, 22, 34, 6.0, 5.0, 4.0],
      ['Q3_VH', 1, 44, 50, 6.0, 5.0, 4.5],
      ['Q4_VL', 1, 44, 34, 6.0, 5.0, 4.0],
      ['Q5_WH', 1, 66, 50, 6.0, 5.0, 4.5],
      ['Q6_WL', 1, 66, 34, 6.0, 5.0, 4.0],
      ['Rs', 1, 44, 18, 6.4, 3.2, 2.5],
    ],
    probes: [
      ['P_Q1_edge', 1, 26.0, 50, 1.5, 1.5],
      ['P_Q3_edge', 1, 48.0, 50, 1.5, 1.5],
      ['P_Q4_edge', 1, 48.0, 34, 1.5, 1.5],
      ['P_Q5_edge', 1, 70.0, 50, 1.5, 1.5],
      ['P_Rs_pad', 1, 44.0, 18, 2.0, 2.0],
      ['P_L4_underQ3', 4, 44.0, 50, 3.0, 3.0],
    ],
    pads: [],
    heatsinkBlocks: [],
    packages: [
      createCauerPackage('Q1_UH', 4),
      createCauerPackage('Q3_VH', 4),
      createCauerPackage('Q5_WH', 4),
    ],
    environment: {
      mode: 'bare', // 'bare' | 'plastic' | 'metal'
      length: 120,
      width: 90,
      height: 28,
      wall: 2.5,
      wallK: 150,
      wallRho: 2700,
      wallCp: 900,
      inside: 5.0,
      outH: 10,
      base: 0,
      grams: 0,
      topGap: 12,
      botGap: 6,
    },
    multistage: [
      { t: 0, powers: { Q1_UH: 6.0, Q2_UL: 5.0, Q3_VH: 6.0, Q4_VL: 5.0, Q5_WH: 6.0, Q6_WL: 5.0, Rs: 3.5 } },
      { t: 1.0, powers: { Q1_UH: 2.5, Q2_UL: 2.0, Q3_VH: 2.5, Q4_VL: 2.0, Q5_WH: 2.5, Q6_WL: 2.0, Rs: 1.2 } },
      { t: 3.0, powers: { Q1_UH: 0, Q2_UL: 0, Q3_VH: 0, Q4_VL: 0, Q5_WH: 0, Q6_WL: 0, Rs: 0 } },
    ],
    periodic: {
      period_s: 2.0,
      duty_pct: 40,
      peak_scale: 1.6,
      valley_scale: 0.2,
      cycles: 4,
      duration_s: 10.0,
    },
    nonlinear: {
      enabled: false,
      convectionInputMode: 'combined', // 'combined' | 'conv_only'
      autoNaturalConv: false,
      deductTimOcclusion: true,
      orientation: 'horizontal',
      radiation: { enabled: false, emissivity: 0.9 },
      copperK: { enabled: false, kRef: 398.0, aK: -0.13, tRef: 25.0, level: 1 },
      powerModels: {},
      tolT: 0.02,
      tolP: 0.001,
      maxIter: 50,
      relax: 0.5,
      tLimitC: 175.0,
    },
    thermal_rom: { enabled: false },
    hybrid_quality: 'balanced', hybrid_primary: true, mixed_backend: '', pure_thermal_backend: '', independent_pitch_mm: null,
    submodel: {
      enabled: false,
      ...submodelDesktopOptions(),
      window_strategy: 'fixed', // 'adaptive' | 'fixed' | 'full_board'
      margin_mm: 15,
      fine_cell_mm: 0.5,
      bidirectional_power: true,
      adaptive: false,
      multi_window: false,
      flux_tol_pct: 5,
      seam_tol_K: 1,
      max_margin_trials: 3,
      target_source: '',
    },
    snapshot: {
      auto: true,
      stepSec: 0.2,
      unit: 'ms',
    },
    timelineSyncBound: false,
    sourcePads: {},
    packagePaths: {},
    sourcePadRefs: {},
    electrical: createDefaultElectrical(),
  };
}

/**
 * Migrate a v0.6.1 or earlier project JSON cleanly into v1.0.0 schema without losing fields.
 */
export function migrateProjectV061(raw) {
  const base = createDefaultProject();
  if (!raw || typeof raw !== 'object') return base;
  const p = { ...base, ...raw };
  p.thermal_rom = { enabled: raw.thermal_rom?.enabled === true };
  p.hybrid_quality = normalizeHybridQuality(raw.hybrid_quality);
  p.hybrid_primary = raw.hybrid_primary !== false;
  p.mixed_backend = ['auto','direct','cg','amgcl','amgx','cudss','mkl'].includes(raw.mixed_backend) ? raw.mixed_backend : '';
  p.independent_pitch_mm = raw.independent_pitch_mm ?? null;
  p.pure_thermal_backend = raw.pure_thermal_backend === 'cudss' ? 'cudss' : '';

  p.layers = Math.max(1, Math.min(12, Math.round(Number(p.layers || (p.cu ? p.cu.length : 2)))));
  if (!Array.isArray(p.cu) || p.cu.length !== p.layers) {
    p.cu = Array.from({ length: p.layers }, (_, i) =>
      i === 0 || i === p.layers - 1 ? 70 : 35
    );
  }
  if (!Array.isArray(p.gaps) || p.gaps.length !== Math.max(0, p.layers - 1)) {
    p.gaps = recommendStackup(p.thick || 1.6, p.cu, { symmetric: true }).gaps;
  }

  p.runMode = ['steady', 'pulse', 'multistage', 'periodic'].includes(p.runMode)
    ? p.runMode
    : 'pulse';
  p.mode = p.mode === 'unit' || p.mode === 'load' ? p.mode : 'load';
  p.pads = Array.isArray(p.pads) ? p.pads : [];
  p.heatsinkBlocks = Array.isArray(p.heatsinkBlocks) ? p.heatsinkBlocks : [];
  if (p.independent_pitch_mm != null) {
    // Preserve incomplete drafts for repair. Missing records must not inherit
    // example loads or be replaced with an implicit nominal-power pulse.
    p.sources = Array.isArray(raw.sources) ? raw.sources : [];
    p.multistage = Array.isArray(raw.multistage)
      ? raw.multistage.map(row => row && typeof row === 'object' && !Array.isArray(row) ? row : {})
      : [];
    p.packages = raw.packages ?? [];
    checkP3Packages(p);
  }
  p.packages = Array.isArray(p.packages)
    ? p.packages.map((row) => normalizeCauerPackage(row)).filter(Boolean)
    : [];
  p.vias = Array.isArray(p.vias) ? p.vias : [];
  p.silkscreen = raw.silkscreen && typeof raw.silkscreen === 'object' ? raw.silkscreen : { top: null, bottom: null };
  if (!Array.isArray(p.sources)) p.sources = base.sources;
  p.sourcePads = Object.fromEntries(Object.entries(raw.sourcePads || {}).filter(([key,pads]) =>
    p.sources.some(row=>row[0]===key) && Array.isArray(pads) && pads.length));
  p.packagePaths = validatePackagePaths({...p, packagePaths: raw.packagePaths});
  p.sourcePadRefs = Object.fromEntries(Object.entries(raw.sourcePadRefs || {}).filter(([key,ref]) =>
    Object.hasOwn(p.sourcePads,key) && typeof ref === 'string'));
  p.probes = Array.isArray(raw.probes) ? raw.probes : base.probes;
  const rawEnv = raw.environment || {};
  const rawMode = rawEnv.mode === 'sealed' ? 'metal' : rawEnv.mode;
  const envMode = ['bare', 'plastic', 'metal'].includes(rawMode) ? rawMode : 'bare';
  p.environment = { ...base.environment, ...rawEnv, mode: envMode };
  p.periodic = { ...base.periodic, ...(raw.periodic || {}) };
  p.nonlinear = {
    ...base.nonlinear,
    ...(raw.nonlinear || {}),
    radiation: { ...base.nonlinear.radiation, ...((raw.nonlinear && raw.nonlinear.radiation) || {}) },
    copperK: { ...base.nonlinear.copperK, ...((raw.nonlinear && raw.nonlinear.copperK) || {}) },
    powerModels: { ...((raw.nonlinear && raw.nonlinear.powerModels) || {}) },
  };
  const rawSub = raw.submodel || {};
  const rawStrat = String(rawSub.window_strategy || '').toLowerCase();
  const windowStrategy = ['adaptive', 'fixed', 'full_board'].includes(rawStrat)
    ? rawStrat
    : rawSub.adaptive
      ? 'adaptive'
      : 'fixed';
  p.submodel = {
    ...base.submodel,
    ...rawSub,
    ...submodelDesktopOptions(rawSub),
    window_strategy: windowStrategy,
    adaptive: windowStrategy === 'adaptive',
  };
  if (p.independent_pitch_mm == null && (!Array.isArray(p.multistage) || p.multistage.length < 2)) {
    const pMap = {};
    for (const s of p.sources) pMap[s[0]] = Number(s[6] || 0);
    const zMap = {};
    for (const s of p.sources) zMap[s[0]] = 0;
    p.multistage = [
      { t: 0, powers: pMap },
      { t: Math.max(1, Number(p.heat || 2)), powers: zMap },
    ];
  }
  const totalDur = computeProjectTotalDuration(p);
  const autoRec = recommendSnapshotStep(totalDur);
  const rawSnap = raw.snapshot && typeof raw.snapshot === 'object' ? raw.snapshot : {};
  const snapAuto = rawSnap.auto !== false;
  const rawStep = Number(rawSnap.stepSec);
  const snapStep = !snapAuto && Number.isFinite(rawStep) && rawStep > 0 ? rawStep : autoRec.stepSec;
  const snapUnit = rawSnap.unit === 'ms' || rawSnap.unit === 's'
    ? (snapAuto ? autoRec.unit : rawSnap.unit)
    : (snapStep < 1 ? 'ms' : 's');
  p.snapshot = {
    auto: snapAuto,
    stepSec: snapStep,
    unit: snapUnit,
  };
  p.timelineSyncBound = Boolean(raw.timelineSyncBound);
  p.electrical = normalizeElectrical(raw.electrical);
  delete p.savedSimulation;
  p.version = '1.0.0';
  return p;
}

function round2(n) {
  return Math.round(n * 100) / 100;
}
function round3(n) {
  return Math.round(n * 1000) / 1000;
}
function round4(n) {
  return Math.round(n * 10000) / 10000;
}
function round5(n) {
  return Math.round(n * 100000) / 100000;
}


export function verificationRequest(payload, result, kind) {
  if (payload.independent_thermal || result.independent_thermal)
    throw Error('自动加密复核不支持 P3，请保持 P3 模式手动加密并重新求解。');
  const local = Boolean(result.submodel);
  if (local !== Boolean(payload.submodel?.enabled)) throw Error('求解模式已变更，请重新仿真');
  const path = local ? '/submodel' : '/run';
  if (kind === 'steps') {
    if (payload.runMode === 'steady') throw Error('稳态工况没有时间步');
    const limit = payload.runMode === 'pulse' ? 60 : 12;
    const steps = Math.min(limit, payload.steps * 2);
    if (steps <= payload.steps) throw Error('当前工况已达到有效步数上限');
    return { path, body: { ...payload, steps }, label: `每阶段 ${payload.steps} → ${steps} 步` };
  }
  if (local) {
    const mesh = result.submodel.mesh;
    const size = Math.min(mesh.dx_f_mm, mesh.dy_f_mm);
    const fine = Math.max(0.05, size * 0.6);
    if (fine >= size) throw Error('已达到局部网格下限');
    const submodel = { ...payload.submodel, fine_cell_mm: fine };
    return { path, body: { ...payload, submodel }, label: '局部网格' };
  }
  const cell = Math.max(0.4, Math.round(payload.cell * 75) / 100);
  if (cell >= payload.cell) throw Error('已达到整板复核网格下限');
  return { path, body: { ...payload, cell }, label: `${payload.cell} → ${cell} mm` };
}

export const ENCLOSURE_MATERIAL_PRESETS = {
  metal: { wallK: 150, wallRho: 2700, wallCp: 900, wall: 2.5, outH: 10, inside: 5.0 },
  plastic: { wallK: 0.25, wallRho: 1200, wallCp: 1300, wall: 2.5, outH: 8, inside: 4.5 },
};

export const STOP_REASON_LABELS = {
  completed: '正常完成',
  converged: '窗口收敛停止',
  fixed_complete: '固定窗口单次完成',
  full_board_complete: '整板细网格完成',
  window_unchanged: '扩边边界未变，已跳过重算',
  window_full_board: '已扩展至整板',
  max_trials_reached: '达到最大试算轮次',
  review_stopped: '一致性待复核，已停止扩边',
  not_converged: '未达迭代容差',
  extreme_temp_fuse: '极端高温熔断早停',
  thermal_runaway_risk: '正反馈热失控熔断',
  non_finite: '数值非有限熔断',
};

export function evaluateThermalVerdict({
  peakC,
  tLimitC = 175,
  converged = true,
  fuse = false,
  stopReason = 'completed',
  hasCauerTj = false,
} = {}) {
  const limit = Number(tLimitC);
  const tjConclusion = hasCauerTj ? 'available' : '无结温结论';
  if (!Number.isFinite(peakC) || !Number.isFinite(limit) || fuse || !converged) {
    return {
      verdict: 'undetermined',
      label: '无法判定',
      tLimitC: Number.isFinite(limit) ? round2(limit) : 175,
      peakC: Number.isFinite(peakC) ? round3(peakC) : null,
      marginK: Number.isFinite(peakC) && Number.isFinite(limit) ? round3(limit - peakC) : null,
      stopReason: stopReason || (fuse ? 'extreme_temp_fuse' : 'not_converged'),
      hasCauerTj: Boolean(hasCauerTj),
      tjConclusion,
    };
  }
  const marginK = limit - peakC;
  const exceeded = peakC > limit;
  return {
    verdict: exceeded ? 'exceeded' : 'pass',
    label: exceeded ? '超限' : '通过',
    tLimitC: round2(limit),
    peakC: round3(peakC),
    marginK: round3(marginK),
    stopReason: stopReason || 'completed',
    hasCauerTj: Boolean(hasCauerTj),
    tjConclusion,
  };
}

export function validateEnvironmentCombo(mode, presetKey) {
  const norm = mode === 'sealed' ? 'metal' : (mode || 'bare');
  if (norm === 'bare' && presetKey === 'sealed_cavity') {
    return {
      ok: false,
      message: '“裸板直面空气”不能与“密闭腔体”对流预设组合，请先将 ECU 外壳切换为塑料壳或金属壳。',
    };
  }
  return { ok: true, message: '' };
}

export function validateEnclosureClearance(env, boardThickMm) {
  if (!env || env.mode === 'bare') return { ok: true, message: '', innerHeightMm: null };
  const h = Number(env.height || 0);
  const wall = Number(env.wall || 0);
  const thick = Number(boardThickMm || 1.6);
  const innerH = h - 2 * wall;
  const free = innerH - thick;
  const topGap = Number(env.topGap ?? (env.botGap == null ? free / 2 : free - Number(env.botGap)));
  const botGap = Number(env.botGap ?? (free - topGap));
  if (innerH <= thick) {
    return {
      ok: false,
      innerHeightMm: round2(innerH),
      message: `壳体净高 ${innerH.toFixed(2)} mm 不大于板厚 ${thick.toFixed(2)} mm`,
    };
  }
  if (!Number.isFinite(topGap) || !Number.isFinite(botGap)) {
    return { ok: false, innerHeightMm: round2(innerH), message: '请填写有效的顶净空与底净空' };
  }
  if (topGap < 0 || botGap < 0) {
    return { ok: false, innerHeightMm: round2(innerH), message: '顶净空与底净空不能为负数' };
  }
  if (Math.min(topGap, botGap) <= 1e-12) {
    return { ok: false, innerHeightMm: round2(innerH), message: '顶净空和底净空必须大于零。接触面请单独定义导热垫或接触热阻，不能用零净空空气层代替。' };
  }
  const needed = topGap + thick + botGap;
  if (needed > innerH + 0.001) {
    return {
      ok: false,
      innerHeightMm: round2(innerH),
      message: `顶净空 + 板厚 + 底净空 = ${needed.toFixed(2)} mm，超出壳体净高 ${innerH.toFixed(2)} mm`,
    };
  }
  return { ok: true, innerHeightMm: round2(innerH), message: '' };
}

export function findActiveTopHotspots(
  fieldData,
  resultData,
  momentIdx,
  caseIdx,
  layerIdx,
  wMm,
  hMm,
  ambientC = 25,
  fillGrid = null,
  { count = 5, minDistMm = 4.0 } = {}
) {
  if (!fieldData || !resultData?.fields_meta) return [];
  const locals = localFieldMetadata(resultData);
  const insideAnyLocal = (x, y) =>
    locals.some(
      (m) =>
        m.w_mm > 0 &&
        m.h_mm > 0 &&
        x >= m.x0_mm &&
        x <= m.x0_mm + m.w_mm &&
        y >= m.y0_mm &&
        y <= m.y0_mm + m.h_mm
    );

  const candidates = [];
  // 1. Collect local-peak candidates from every fine submodel window
  for (const subMeta of locals) {
    const localHits = findTopHotspots(
      fieldData,
      subMeta,
      momentIdx,
      caseIdx,
      layerIdx,
      subMeta.w_mm,
      subMeta.h_mm,
      ambientC,
      null,
      { count: count * 3, minDistMm }
    );
    const cellMm = round2(subMeta.dx_mm || subMeta.w_mm / Math.max(1, subMeta.nx));
    for (const h of localHits) {
      candidates.push({
        layer: h.layer,
        xMm: subMeta.x0_mm + h.xMm,
        yMm: subMeta.y0_mm + h.yMm,
        riseK: h.riseK,
        tempC: h.tempC,
        source: 'submodel',
        cellMm,
      });
    }
  }

  // 2. Collect coarse global peaks outside fine submodel windows
  const gMeta = resultData.fields_meta;
  const gCellMm = round2(wMm / Math.max(1, gMeta.nx));
  const globalHits = findTopHotspots(
    fieldData,
    gMeta,
    momentIdx,
    caseIdx,
    layerIdx,
    wMm,
    hMm,
    ambientC,
    fillGrid,
    { count: count * 3, minDistMm }
  );
  for (const h of globalHits) {
    if (!insideAnyLocal(h.xMm, h.yMm)) {
      candidates.push({
        layer: h.layer,
        xMm: h.xMm,
        yMm: h.yMm,
        riseK: h.riseK,
        tempC: h.tempC,
        source: 'global',
        cellMm: gCellMm,
      });
    }
  }

  candidates.sort((a, b) => b.riseK - a.riseK);
  const selected = [];
  const minDistSq = minDistMm * minDistMm;
  for (const c of candidates) {
    if (selected.some((s) => (c.xMm - s.xMm) ** 2 + (c.yMm - s.yMm) ** 2 < minDistSq)) continue;
    selected.push({ rank: selected.length + 1, ...c });
    if (selected.length >= count) break;
  }
  return selected;
}

export function buildSourceAuditRows(sources, ports) {
  const portByName = new Map();
  for (const pt of ports || []) {
    if (pt?.role === 'source' && pt.name) portByName.set(pt.name, pt);
  }
  return (sources || []).map((row) => {
    const [name, layer, , , a, c, powerW] = row;
    const pt = portByName.get(name) || null;
    if (!pt) {
      return {
        name,
        layer: Number(layer),
        powerW: Number(powerW || 0),
        areaMm2: round2(Number(a || 0) * Number(c || 0)),
        fillPct: null,
        rawPct: null,
        cells: null,
        copperOnly: false,
        viaCount: null,
        warnings: [],
        available: false,
      };
    }
    const warnings = Array.isArray(pt.warnings) ? [...pt.warnings] : [];
    const rawPct = pt.raw != null ? round2(Number(pt.raw) * 100) : null;
    if (!pt.copperOnly && !pt.pad_shares?.length && rawPct != null && rawPct >= 0 && rawPct < 100) {
      warnings.push(`几何面约 ${round2(100 - rawPct)}% 未覆铜，请核对实际导热焊盘`);
    }
    return {
      name,
      layer: Number(pt.layer ?? layer),
      powerW: Number(pt.power_W ?? powerW ?? 0),
      areaMm2: round2(Number(pt.area_mm2 ?? Number(a || 0) * Number(c || 0))),
      fillPct: pt.fill != null ? round2(Number(pt.fill) * 100) : null,
      rawPct,
      cells: pt.cells != null ? round2(Number(pt.cells)) : null,
      copperOnly: Boolean(pt.copperOnly),
      viaCount: pt.via_count != null ? Number(pt.via_count) : null,
      warnings,
      available: true,
    };
  });
}

export function formatSubmodelMesh(perf) {
  const mesh = perf?.mesh;
  const labels = { native: '原生四叉树网格', smart: '窗内智能加密（细网格投影）', uniform: '均匀细网格' };
  if (!Object.hasOwn(labels, mesh?.mode)) return '';
  const items = [labels[mesh.mode]];
  if (Number.isInteger(mesh.leaves) && Number.isInteger(mesh.reference) && mesh.reference > 0) {
    items.push(`求解自由度 / 均匀参考自由度 ${mesh.leaves} / ${mesh.reference}`);
    if (mesh.leaves < mesh.reference) items.push(`减少 ${(100 * (1 - mesh.leaves / mesh.reference)).toFixed(1)}%`);
  }
  if (Number.isInteger(mesh.multi_island_cells) && mesh.multi_island_cells > 0) {
    if (Number.isInteger(mesh.xy_leaves) && Number.isInteger(mesh.xy_reference))
      items.push(`平面叶元 / 均匀参考单元 ${mesh.xy_leaves} / ${mesh.xy_reference}`);
    items.push(`多铜岛平面单元 ${mesh.multi_island_cells}`);
    if (Number.isInteger(mesh.multi_island_layer_cells)) items.push(`逐层多岛单元 ${mesh.multi_island_layer_cells}`);
    if (Number.isInteger(mesh.island_cut_cells)) items.push(`其中定温截断带单元 ${mesh.island_cut_cells}`);
    if (Number.isInteger(mesh.island_via_contacts)) items.push(`铜岛过孔接触 ${mesh.island_via_contacts}`);
  }
  if (Number.isInteger(mesh.island_nodes) && mesh.island_nodes > 0) items.push(`新增独立铜岛节点 ${mesh.island_nodes}`);
  if (mesh.reduction_bypassed === true) items.push('为保留独立铜岛，已放宽自由度缩减要求');
  if (mesh.mode !== 'native' && typeof mesh.native_reason === 'string' && mesh.native_reason) {
    items.push(`原生四叉树回退原因：${mesh.native_reason}`);
  }
  if (typeof mesh.reason === 'string' && mesh.reason) items.push(mesh.reason);
  return items.join(' · ');
}

export function formatSubmodelFlux(quality) {
  const fields = [['cut_pct_of_steady_power', '净差'], ['side_pct_of_steady_power', '各边绝对差之和']];
  return fields.filter(([key]) => Number.isFinite(quality?.[key]))
    .map(([key, label]) => `${label} ${Number(quality[key].toPrecision(4))}%`).join(' · ');
}

export function formatSubmodelSolver(perf) {
  const phases = perf?.phases;
  if (!phases?.coarse || !phases.local) return '';
  const describe = (name, phase) => {
    const methods = [phase.native?.calls > 0 && 'AMGCL/PCG', phase.pardiso > 0 && 'MKL Pardiso',
      phase.superlu > 0 && 'SuperLU'].filter(Boolean);
    const seconds = Number.isFinite(phase.seconds) ? ` ${phase.seconds.toFixed(2)} s` : '';
    const reuse = phase.symbolic_reuses > 0 ? `，复用结构 ${Number(phase.symbolic_reuses)} 次` : '';
    return `${name} ${methods.join(' + ') || '其他'}${seconds}${reuse}`;
  };
  const items = [describe('粗板', phases.coarse), describe('细窗', phases.local)];
  const native = phases.local.native;
  if (native?.calls > 0) {
    items.push(`PCG 校验通过 ${Number(native.calls)} 次`);
    if (Number.isInteger(native.iterations)) items.push(`累计迭代 ${native.iterations} 次`);
    if (native.warm_starts > 0) items.push(`热启动 ${Number(native.warm_starts)} 次`);
    if (Number.isFinite(native.max_residual_W)) items.push(`最大残差 ${native.max_residual_W.toExponential(2)} W`);
    if (native.threads > 0) items.push(`AMGCL 请求 ${Number(native.threads)} 线程`);
    if (native.actual_threads > 0) items.push(`末次实测 ${Number(native.actual_threads)} 线程`);
    if (native.team_samples > 1 && native.min_observed_threads > 0) {
      items.push(`实测最少 ${Number(native.min_observed_threads)} 线程（${Number(native.team_samples)} 次采样）`);
    }
  }
  if (native?.fallback) {
    const reasons = {
      cpu_thread_limit: '线程数受限', thread_limit_changed: '线程上限变化',
      native_library: '运行库不可用', memory_budget: '内存预算不足', allocation: '内存分配失败',
      solution_rejected: '解未通过校验', true_residual: '残差未达标', convergence: '未收敛',
    };
    const reason = Object.hasOwn(reasons, native.fallback) ? reasons[native.fallback] : native.fallback;
    items.push(`AMGCL 回退到直接法（${reason}）`);
  }
  if (Number.isFinite(perf.elapsed_ms) && Number.isFinite(phases.coarse.seconds) && Number.isFinite(phases.local.seconds)) {
    const rest = Math.max(0, perf.elapsed_ms / 1000 - phases.coarse.seconds - phases.local.seconds);
    items.push(`建网及其他 ${rest.toFixed(2)} s`);
  }
  if (Number.isFinite(perf.mean_active_cores)) items.push(`进程平均用核 ${perf.mean_active_cores.toFixed(2)}`);
  if (perf.mkl_thread_limit > 0 && (phases.local.pardiso || phases.coarse.pardiso)) {
    items.push(`MKL 线程上限 ${Number(perf.mkl_thread_limit)}`);
  }
  if (perf.face_worker_limit > 1) items.push(`铜层建网线程上限 ${Number(perf.face_worker_limit)}`);
  if (perf.raster?.max_workers > 0) items.push(`光栅化最多 ${Number(perf.raster.max_workers)} 线程`);
  const cache = perf.cache;
  if (cache?.enabled === false) items.push('求解缓存已关闭');
  if (cache?.enabled === true) {
    items.push(`求解缓存：粗板${cache.global_hit ? '命中' : '未命中'}，窗口命中 ${Number(cache.window_hits)} 次，因子命中 ${Number(cache.factor_hits)} 次`);
  }
  return items.join(' · ');
}

export function formatPeakMemory(perf) {
  if (!perf) return { osLabel: '—', pythonLabel: '—', summary: '无内存统计' };
  const osVal = perf.peak_os_mb;
  const pyVal = perf.peak_python_mb;
  const osLabel = osVal != null && Number.isFinite(Number(osVal))
    ? `${Number(osVal).toFixed(1)} MB (OS 进程峰值)`
    : '不可用 (WASM 浏览器环境)';
  const pythonLabel = pyVal != null && Number.isFinite(Number(pyVal))
    ? `${Number(pyVal).toFixed(2)} MB (Python tracemalloc)`
    : '—';
  return {
    osLabel,
    pythonLabel,
    scope: perf.memory_scope || (osVal != null ? 'native_process_peak' : 'wasm_python_tracemalloc'),
    summary: pythonLabel === '—' ? osLabel : `OS 峰值: ${osLabel} · ${pythonLabel}`,
  };
}

// ============================================================================
// Multi-Stage Cauer Thermal Network (1–6 stages, legacy 2-stage compatible)
// ============================================================================

export const CAUER_MAX_STAGES = 6;

// Independent passive fit to Nexperia BUK7Q6R0-40H, 7 May 2025, Fig. 5
// single shot at fixed Tmb (1 us to 1 s). Sum R = Table 6 maximum.
// Each pair is [K/W, J/K] from junction to drain mounting base.
// No separate source path, PCB or solder. These are equivalent nodes.
export const BUK7Q6R0_CAUER = [
  [0.041303346, 0.000284997015],
  [0.608240458, 0.000308523354],
  [0.781224729, 0.001234129651],
  [0.869231467, 0.009457699554],
];

export const CAUER_PRESETS = {
  2: {
    label: '2 阶简化（结-壳-板）',
    stageLabels: ['结层 (Tj)', '壳/焊盘'],
    stages: [
      [0.8, 0.015],
      [1.2, 0.06],
    ],
  },
  4: {
    label: '4 阶典型功率 MOS（TOLL/D2PAK）',
    stageLabels: ['结层 (Tj)', '芯片体层', '引线框架/铜底', '焊料/焊盘'],
    stages: [
      [0.12, 0.0005],
      [0.28, 0.0035],
      [0.45, 0.025],
      [0.55, 0.12],
    ],
  },
  6: {
    label: '6 阶高保真功率 MOS',
    stageLabels: ['有源结层 (Tj)', '硅片体层', '固晶焊料', '铜底板/热沉块', '塑封/界面层', '回流锡膏层'],
    stages: [
      [0.06, 0.00018],
      [0.14, 0.0009],
      [0.18, 0.0035],
      [0.28, 0.014],
      [0.34, 0.048],
      [0.40, 0.16],
    ],
  },
};

export function createCauerPackage(name, order = 4) {
  const key = CAUER_PRESETS[order] ? order : 4;
  return {
    name: String(name || '').trim(),
    stages: CAUER_PRESETS[key].stages.map(([r, c]) => [Number(r), Number(c)]),
  };
}

export function getPackageName(row) {
  if (Array.isArray(row)) return typeof row[0] === 'string' ? row[0] : '';
  if (row && typeof row === 'object') return typeof row.name === 'string' ? row.name : '';
  return '';
}

export function normalizeCauerPackage(row) {
  if (!row) return null;
  if (Array.isArray(row)) {
    const [name, r1, r2, c1, c2] = row;
    if (!name || typeof name !== 'string') return null;
    const stages = [];
    if (Number(r1) > 0 && Number(c1) > 0) stages.push([Number(r1), Number(c1)]);
    if (Number(r2) > 0 && Number(c2) > 0) stages.push([Number(r2), Number(c2)]);
    return stages.length ? { name, stages } : null;
  }
  if (typeof row === 'object' && typeof row.name === 'string' && row.name.trim()) {
    const rawStages = Array.isArray(row.stages) ? row.stages : [];
    const stages = rawStages
      .slice(0, 12)
      .map((pair) => [Number(pair?.[0]), Number(pair?.[1])])
      .filter(([r, c]) => Number.isFinite(r) && Number.isFinite(c) && r > 0 && c > 0);
    if (!stages.length) return null;
    return { name: row.name.trim(), stages };
  }
  return null;
}

export function summarizeCauerStages(stages) {
  const valid = (stages || []).filter(([r, c]) => Number.isFinite(Number(r)) && Number.isFinite(Number(c)) && Number(r) > 0 && Number(c) > 0);
  if (!valid.length) return { order: 0, totalR: 0, totalC: 0, minTau: 0, maxTau: 0 };
  let totalR = 0;
  let totalC = 0;
  let minTau = Infinity;
  let maxTau = 0;
  for (const [rRaw, cRaw] of valid) {
    const r = Number(rRaw);
    const c = Number(cRaw);
    const tau = r * c;
    totalR += r;
    totalC += c;
    if (tau < minTau) minTau = tau;
    if (tau > maxTau) maxTau = tau;
  }
  return {
    order: valid.length,
    totalR,
    totalC,
    minTau: Number.isFinite(minTau) ? minTau : 0,
    maxTau,
  };
}

export function buildCauerSolverDict(sources, packages) {
  const validSourceNames = new Set((sources || []).map((s) => s[0]));
  const dict = {};
  for (const row of packages || []) {
    const norm = normalizeCauerPackage(row);
    if (norm && validSourceNames.has(norm.name) && norm.stages.length >= 1) {
      dict[norm.name] = norm.stages.slice(0, 12).map(([r, c]) => [Number(r), Number(c)]);
    }
  }
  return dict;
}

/**
 * Exact Foster RC -> Cauer RC ladder synthesis via symmetric Lanczos tridiagonalization
 * with two-pass full Gram-Schmidt re-orthogonalization.
 * Input: [{ r, tau }] or [[r, tau], ...] where Z_foster(s) = sum r_i / (1 + s * tau_i).
 * Output: [[R_1, C_1], ..., [R_n, C_n]] ordered from junction (Tj) to case/pad.
 */
export function fosterToCauer(fosterItems) {
  const raw = (fosterItems || [])
    .map((item) => (Array.isArray(item) ? { r: Number(item[0]), tau: Number(item[1]) } : { r: Number(item?.r), tau: Number(item?.tau) }))
    .filter(({ r, tau }) => Number.isFinite(r) && Number.isFinite(tau) && r > 0 && tau > 0);
  if (!raw.length) throw new Error('请至少输入 1 组有效的 Foster (R, τ) 参数');
  if (raw.length > CAUER_MAX_STAGES) throw new Error(`当前界面最多支持 ${CAUER_MAX_STAGES} 阶转换`);

  // Merge duplicate time constants (within 1e-6 relative) to keep distinct eigenvalues
  raw.sort((a, b) => a.tau - b.tau);
  const merged = [];
  for (const pt of raw) {
    const prev = merged[merged.length - 1];
    if (prev && Math.abs(pt.tau - prev.tau) / prev.tau < 1e-6) {
      prev.r += pt.r;
    } else {
      merged.push({ r: pt.r, tau: pt.tau });
    }
  }

  const n = merged.length;
  const lambda = merged.map((p) => 1.0 / p.tau);
  const b = merged.map((p) => Math.sqrt(p.r / p.tau));
  const bNormSq = b.reduce((acc, v) => acc + v * v, 0);
  const bNorm = Math.sqrt(bNormSq);
  if (!Number.isFinite(bNorm) || bNorm <= 0) throw new Error('Foster 参数范数无效');

  const Q = [];
  const alpha = new Array(n).fill(0);
  const beta = new Array(Math.max(0, n - 1)).fill(0);
  let q = b.map((v) => v / bNorm);
  let actualN = n;

  for (let k = 0; k < n; k++) {
    Q.push(q);
    // w = A * q
    const w = q.map((v, i) => lambda[i] * v);
    const ak = w.reduce((acc, v, i) => acc + v * q[i], 0);
    alpha[k] = ak;
    // Two-pass full Gram-Schmidt re-orthogonalization against all previous basis vectors
    for (let pass = 0; pass < 2; pass++) {
      for (let j = 0; j <= k; j++) {
        const qj = Q[j];
        const dot = w.reduce((acc, v, i) => acc + v * qj[i], 0);
        for (let i = 0; i < n; i++) w[i] -= dot * qj[i];
      }
    }
    if (k < n - 1) {
      const bk = Math.sqrt(w.reduce((acc, v) => acc + v * v, 0));
      if (!Number.isFinite(bk) || bk < 1e-12 * bNorm) {
        actualN = k + 1;
        break;
      }
      beta[k] = bk;
      q = w.map((v) => v / bk);
    }
  }

  // Extract Cauer (R_k, C_k) from tridiagonal matrix T
  const stages = [];
  let cCurr = 1.0 / bNormSq;
  let gPrev = 0.0;
  for (let k = 0; k < actualN; k++) {
    const gCurr = cCurr * alpha[k] - gPrev;
    if (!Number.isFinite(gCurr) || gCurr <= 0 || !Number.isFinite(cCurr) || cCurr <= 0) {
      throw new Error('该组 Foster 参数数值病态，无法生成正定 Cauer 梯形网络，请检查 τ 是否跨越过大或重复');
    }
    stages.push([1.0 / gCurr, cCurr]);
    if (k < actualN - 1) {
      const bk = beta[k];
      cCurr = (gCurr * gCurr) / (cCurr * bk * bk);
      gPrev = gCurr;
    }
  }
  return stages;
}

export function evalCauerImpedanceComplex(stages, omega) {
  // Continued fraction from bottom (ground/pad) up to junction (Tj):
  // Z_n = R_n; for k = n-1..0: Y = j*omega*C_k + 1/Z_{k+1}; Z_k = R_k + 1/Y
  let zRe = 0;
  let zIm = 0;
  for (let k = stages.length - 1; k >= 0; k--) {
    const [r, c] = stages[k];
    if (k === stages.length - 1) {
      // Bottom resistor connects to ground in parallel with nothing below:
      // node k has C_k to ground and R_k to ground -> Z_node = 1 / (1/R_k + j*w*C_k)
      const yRe = 1 / r;
      const yIm = omega * c;
      const denom = yRe * yRe + yIm * yIm;
      zRe = yRe / denom;
      zIm = -yIm / denom;
    } else {
      // Series R_k to previous node, then shunt C_k to ground
      const sRe = zRe + r;
      const sIm = zIm;
      const sDen = sRe * sRe + sIm * sIm;
      const yRe = sRe / sDen;
      const yIm = -sIm / sDen + omega * c;
      const yDen = yRe * yRe + yIm * yIm;
      zRe = yRe / yDen;
      zIm = -yIm / yDen;
    }
  }
  return { re: zRe, im: zIm };
}

export function evalFosterImpedanceComplex(fosterItems, omega) {
  let re = 0;
  let im = 0;
  for (const item of fosterItems) {
    const r = Array.isArray(item) ? Number(item[0]) : Number(item.r);
    const tau = Array.isArray(item) ? Number(item[1]) : Number(item.tau);
    const wt = omega * tau;
    const denom = 1 + wt * wt;
    re += r / denom;
    im += (-r * wt) / denom;
  }
  return { re, im };
}

// =========================================================================
// Transient Heatmap Snapshot Scheduling, Point Time-Series & Serialization
// =========================================================================

const NICE_SNAPSHOT_STEPS_S = [
  0.001, 0.002, 0.005, 0.01, 0.02, 0.05,
  0.1, 0.2, 0.25, 0.5,
  1, 2, 5, 10, 15, 20, 30, 60, 100, 120, 300, 600,
];

/**
 * Recommend an engineering snapshot interval for transient heatmap playback:
 * e.g. 1 s -> 100 ms (11 frames), 20 s -> 1 s (21 frames), 4 s -> 200 ms (21 frames).
 */
export function recommendSnapshotStep(totalSec) {
  const dur = Number(totalSec);
  if (!Number.isFinite(dur) || dur <= 0) {
    return { stepSec: 0.2, unit: 'ms', displayVal: 200 };
  }
  const maxIntervals = dur <= 1.5 ? 12 : 20;
  let chosen = NICE_SNAPSHOT_STEPS_S.find((s) => dur / s <= maxIntervals + 1e-9);
  if (!chosen) {
    chosen = Math.ceil(dur / maxIntervals / 60) * 60;
  }
  const unit = chosen < 1 ? 'ms' : 's';
  const displayVal = unit === 'ms' ? round3(chosen * 1000) : round3(chosen);
  return { stepSec: chosen, unit, displayVal };
}

/**
 * Compute total transient simulation duration (seconds) for any operating mode.
 */
export function computeProjectTotalDuration(project) {
  if (!project || project.runMode === 'steady') return 0;
  if (project.runMode === 'multistage') {
    const stages = Array.isArray(project.multistage) ? project.multistage : [];
    let maxT = 0;
    for (const s of stages) {
      const t = Number(s?.t);
      if (Number.isFinite(t) && t > maxT) maxT = t;
    }
    return maxT;
  }
  if (project.runMode === 'periodic') {
    const per = project.periodic || {};
    const periodS = Math.max(1e-5, Number(per.period_s || 2.0));
    if (periodS < 0.005) return Math.max(0.01, Number(per.duration_s || 10.0));
    const cycles = Math.max(1, Math.min(50, Math.round(Number(per.cycles || 4))));
    return round5(periodS * cycles);
  }
  // Default: 'pulse'
  return round5(Math.max(0, Number(project.heat || 0)) + Math.max(0, Number(project.cool || 0)));
}

/**
 * Estimate transient snapshot frame count and Float32 memory footprint with browser safety cap.
 */
export function estimateSnapshotFrames(
  totalSec,
  stepSec,
  { layers = 4, nx = 67, ny = 48, cases = 1, maxFrames = 120, maxBytesMb = 64 } = {}
) {
  const dur = Math.max(0, Number(totalSec) || 0);
  const bytesPerFrame = Math.max(1, layers) * Math.max(1, nx) * Math.max(1, ny) * Math.max(1, cases) * 4;
  if (dur <= 0) {
    return {
      count: 0,
      totalMoments: 1,
      estMb: round2(bytesPerFrame / (1024 * 1024)),
      capped: false,
      effectiveStepSec: 0,
      maxAllowedFrames: maxFrames,
    };
  }
  const safeStep = Math.max(1e-4, Number(stepSec) || recommendSnapshotStep(dur).stepSec);
  const stepsExact = dur / safeStep;
  const nFull = Math.floor(stepsExact + 1e-6);
  const hasTail = dur - nFull * safeStep > 1e-5 * Math.max(1, dur);
  const rawCount = nFull + 1 + (hasTail ? 1 : 0);

  const memCapFrames = Math.max(4, Math.floor((maxBytesMb * 1024 * 1024) / bytesPerFrame) - 1);
  const maxAllowedFrames = Math.max(4, Math.min(maxFrames, memCapFrames));
  const capped = rawCount > maxAllowedFrames;
  const count = capped ? maxAllowedFrames : rawCount;
  const effectiveStepSec = capped ? dur / Math.max(1, maxAllowedFrames - 1) : safeStep;
  const totalMoments = 1 + count;
  const estMb = round2((totalMoments * bytesPerFrame) / (1024 * 1024));
  return {
    count,
    totalMoments,
    estMb,
    capped,
    effectiveStepSec: round5(effectiveStepSec),
    maxAllowedFrames,
  };
}

/**
 * Format simulation time concisely in s or ms (e.g. 0 s, 100 ms, 1.5 s, 20 s).
 */
export function formatTimeLabel(sec) {
  if (sec === null || sec === undefined || !Number.isFinite(Number(sec))) return '稳态';
  const v = Number(sec);
  if (v === 0) return '0 s';
  if (Math.abs(v) < 1e-6) return Number((v * 1e9).toPrecision(5)) + ' ns';
  if (Math.abs(v) < 1e-3) return Number((v * 1e6).toPrecision(5)) + ' µs';
  if (Math.abs(v) < 1.0) {
    const ms = round2(v * 1000);
    return `${ms} ms`;
  }
  if (Math.abs(v) < 10.0) {
    return `${Number(v.toFixed(2))} s`;
  }
  return `${Number(v.toFixed(1))} s`;
}

/**
 * Find the closest transient moment index for a target time (ignoring steady-state null entries).
 */
export function findClosestTransientMoment(momentTimes, targetSec) {
  if (!Array.isArray(momentTimes) || !Number.isFinite(Number(targetSec))) return null;
  const target = Number(targetSec);
  let bestIdx = -1;
  let bestT = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < momentTimes.length; i++) {
    const t = momentTimes[i];
    if (t === null || t === undefined || !Number.isFinite(Number(t))) continue;
    const diff = Math.abs(Number(t) - target);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = i;
      bestT = Number(t);
    }
  }
  if (bestIdx < 0) return null;
  return { momentIdx: bestIdx, timeSec: bestT };
}

/**
 * Extract full transient temperature-vs-time series for any picked point (layer, xMm, yMm)
 * directly from packed Float32 thermal fields (preferring fine submodel windows when present).
 */
export function extractPointTimeSeries(
  fieldData,
  resultData,
  point,
  { caseIdx: requestedCaseIdx = 0, caseLabel = '', ambientC = 25, wMm = 100, hMm = 72, label = '' } = {}
) {
  if (!fieldData || !resultData?.fields_meta || !point) return null;
  const nMoments = Number(resultData.fields_meta.moments || 0);
  const nCases = Number(resultData.fields_meta.cases || 1);
  const caseIdx = Math.max(0, Math.min(nCases - 1, requestedCaseIdx | 0));
  const layer = Math.max(1, Math.round(Number(point.layer || 1)));
  const layerIdx = layer - 1;
  const xMm = Number(point.xMm);
  const yMm = Number(point.yMm);
  if (!Number.isFinite(xMm) || !Number.isFinite(yMm)) return null;

  const momentTimes = Array.isArray(resultData.moment_times_s) ? resultData.moment_times_s : null;
  const times = [];
  const tempsC = [];
  const riseKs = [];
  let source = 'global';
  let cellMm = null;
  let peakC = -Infinity;
  let peakT = 0;

  for (let m = 0; m < nMoments; m++) {
    const t = momentTimes ? momentTimes[m] : (m === 0 ? null : m);
    if (t === null || t === undefined || !Number.isFinite(Number(t))) continue;
    const s = sampleActiveThermalAtMM(
      fieldData,
      resultData,
      m,
      caseIdx,
      layerIdx,
      xMm,
      yMm,
      wMm,
      hMm,
      ambientC
    );
    if (!s) continue;
    const tVal = Number(t);
    const tempVal = Number.isFinite(s.bilinearTempC) ? s.bilinearTempC : s.tempC;
    const riseVal = Number.isFinite(s.bilinearRiseK) ? s.bilinearRiseK : s.riseK;
    times.push(tVal);
    tempsC.push(round3(tempVal));
    riseKs.push(round3(riseVal));
    source = s.source || source;
    cellMm = s.cellMm ?? cellMm;
    if (tempVal > peakC) {
      peakC = tempVal;
      peakT = tVal;
    }
  }

  let steadyC = null;
  if (nMoments > 0) {
    const s0 = sampleActiveThermalAtMM(fieldData, resultData, 0, caseIdx, layerIdx, xMm, yMm, wMm, hMm, ambientC);
    if (s0) {
      steadyC = round3(Number.isFinite(s0.bilinearTempC) ? s0.bilinearTempC : s0.tempC);
      source = s0.source || source;
      cellMm = s0.cellMm ?? cellMm;
    }
  }

  if (!times.length && steadyC === null) return null;
  // Use micrometre precision for identity; sample and store the original coordinates.
  const x = xMm.toFixed(3);
  const y = yMm.toFixed(3);
  const excitation = caseLabel ? ` · 1W #${caseIdx + 1} ${caseLabel}`
    : nCases > 1 ? ` · 激励 #${caseIdx + 1}` : '';
  return {
    id: `L${layer}_${x}_${y}_C${caseIdx}`,
    label: `${label || '点'} L${layer}(${x},${y})${excitation}`,
    caseIdx,
    layer,
    xMm,
    yMm,
    source,
    cellMm,
    times,
    tempsC,
    riseKs,
    steadyC,
    peakC: Number.isFinite(peakC) ? round3(peakC) : steadyC,
    peakT,
  };
}

/**
 * Lossless pure-JS base64 encoder/decoder for Float32Array thermal field persistence in project JSON.
 */
export function encodeFloat32Base64(f32) {
  if (!(f32 instanceof Float32Array) || f32.length === 0) return '';
  const bytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  const chunkSize = 0x8000;
  let bin = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
  }
  return btoa(bin);
}

export function decodeFloat32Base64(b64) {
  if (typeof b64 !== 'string' || !b64.length) return null;
  const bin = atob(b64);
  if (bin.length % 4 !== 0) return null;
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}



