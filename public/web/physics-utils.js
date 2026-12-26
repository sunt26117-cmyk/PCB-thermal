// Pure engineering calculation utilities for BLDC PCB Thermal CAE (v1.0.0)
// Zero DOM dependencies — shared across browser UI, 3D viewer, and Node unit tests.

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

/**
 * Parse temperature-dependent power CSV in either:
 *  - Parameter table format: Ref,P0_W,Tref_C,Alpha_per_K,TempNode (or Slope_W_per_K)
 *  - Measured points format: Ref,Temperature_C,Power_W (OLS linear fit per Ref)
 */
export function parsePowerCsv(text) {
  const cleaned = String(text || '')
    .replace(/^\uFEFF/, '')
    .trim();
  if (!cleaned) return { format: 'empty', models: {}, warnings: ['CSV 内容为空'] };

  const lines = cleaned
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith('#'));
  if (lines.length < 2) {
    return { format: 'invalid', models: {}, warnings: ['CSV 至少需要表头与一行数据'] };
  }

  const splitRow = (line) => line.split(/[,\t;]+/).map((s) => s.trim());
  const headers = splitRow(lines[0]).map((h) => h.toLowerCase());

  const findCol = (aliases) => headers.findIndex((h) => aliases.some((a) => h === a || h.includes(a)));

  const refIdx = findCol(['ref', 'name', '器件', '热源', 'designator']);
  const tempIdx = findCol(['temperature_c', 'temp_c', 'temp', '温度']);
  const powerIdx = findCol(['power_w', 'power', 'p_w', '功耗']);
  const p0Idx = findCol(['p0_w', 'p0', 'pref']);
  const trefIdx = findCol(['tref_c', 'tref']);
  const alphaIdx = findCol(['alpha_per_k', 'alpha', '温漂系数']);
  const slopeIdx = findCol(['slope_w_per_k', 'beta', 'slope', '斜率']);
  const nodeIdx = findCol(['tempnode', 'node', '反馈节点']);

  const warnings = [];
  const models = {};

  // Format A: Parameter table
  if (refIdx >= 0 && p0Idx >= 0 && (alphaIdx >= 0 || slopeIdx >= 0)) {
    for (let i = 1; i < lines.length; i++) {
      const cols = splitRow(lines[i]);
      const ref = cols[refIdx];
      if (!ref) continue;
      const p0 = Number(cols[p0Idx]);
      const tRef = trefIdx >= 0 && cols[trefIdx] !== '' ? Number(cols[trefIdx]) : 25.0;
      const rawNode = nodeIdx >= 0 ? (cols[nodeIdx] || 'Junction') : 'Junction';
      const tempNode = /pad|焊盘/i.test(rawNode)
        ? 'Pad'
        : /body|壳/i.test(rawNode)
          ? 'Body'
          : 'Junction';

      if (!Number.isFinite(p0) || !Number.isFinite(tRef)) {
        warnings.push(`第 ${i + 1} 行 (${ref}) 数值无效已跳过`);
        continue;
      }

      if (slopeIdx >= 0 && cols[slopeIdx] !== '' && Number.isFinite(Number(cols[slopeIdx]))) {
        const beta = Number(cols[slopeIdx]);
        models[ref] = {
          enabled: true,
          kind: 'beta',
          p0: round4(p0),
          tRef: round2(tRef),
          beta: round5(beta),
          alpha: p0 > 1e-6 ? round5(beta / p0) : 0,
          tempNode,
        };
      } else {
        const alpha = Number(cols[alphaIdx]);
        if (!Number.isFinite(alpha)) {
          warnings.push(`第 ${i + 1} 行 (${ref}) Alpha 无效已跳过`);
          continue;
        }
        models[ref] = {
          enabled: true,
          kind: 'alpha',
          p0: round4(p0),
          tRef: round2(tRef),
          alpha: round5(alpha),
          beta: round5(p0 * alpha),
          tempNode,
        };
      }
    }
    return { format: 'params', models, warnings };
  }

  // Format B: Measured (Ref, Temperature_C, Power_W) points -> OLS linear fit
  if (refIdx >= 0 && tempIdx >= 0 && powerIdx >= 0) {
    const groups = new Map();
    for (let i = 1; i < lines.length; i++) {
      const cols = splitRow(lines[i]);
      const ref = cols[refIdx];
      const T = Number(cols[tempIdx]);
      const P = Number(cols[powerIdx]);
      if (!ref || !Number.isFinite(T) || !Number.isFinite(P)) {
        warnings.push(`第 ${i + 1} 行数据格式无效已跳过`);
        continue;
      }
      if (!groups.has(ref)) groups.set(ref, []);
      groups.get(ref).push([T, P]);
    }

    for (const [ref, pts] of groups.entries()) {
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
        ssRes += (P - pred) ** 2;
        ssTot += (P - meanP) ** 2;
      }
      const r2 = ssTot < 1e-12 ? 1.0 : Math.max(0, 1.0 - ssRes / ssTot);
      if (r2 < 0.98) {
        warnings.push(`${ref} 线性拟合 R²=${r2.toFixed(4)} < 0.98，建议改用分段 Rds(on)-Tj 曲线`);
      }

      models[ref] = {
        enabled: true,
        kind: 'beta',
        p0: round4(p0),
        tRef,
        beta: round5(beta),
        alpha: Math.abs(p0) > 1e-6 ? round5(beta / p0) : 0,
        tempNode: 'Junction',
        r2: round5(r2),
        maxResidual: round4(maxRes),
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
    warnings: ['未识别表头，请使用 (Ref,P0_W,Tref_C,Alpha_per_K,TempNode) 或 (Ref,Temperature_C,Power_W)'],
  };
}

/**
 * Parse piecewise Rds(on) normalized Kr(Tj) table lines like "25,1.0\n100,1.45\n150,1.85"
 */
export function parseRdsOnTable(text) {
  const pts = [];
  for (const raw of String(text || '').split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = line.split(/[,\t;\s]+/).map(Number);
    if (parts.length >= 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1]) && parts[1] > 0) {
      pts.push([parts[0], parts[1]]);
    }
  }
  pts.sort((a, b) => a[0] - b[0]);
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

  // Optional rename pass first so renaming a source preserves its package & P(T) model
  if (renameMap && typeof renameMap === 'object') {
    for (const row of project.packages || []) {
      if (renameMap[row[0]]) row[0] = renameMap[row[0]];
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
  project.packages = (project.packages || []).filter((row) => validNames.has(row[0]));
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

/**
 * Compute min/max temperature (°C) and rise (K) across either a single layer or all layers,
 * optionally including a fine local submodel field so peak hotspots are never clipped.
 */
export function localFieldMetadata(result) {
  return result?.window_fields_meta?.length ? result.window_fields_meta
    : result?.submodel_fields_meta ? [result.submodel_fields_meta] : [];
}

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
  if (!fieldData || !meta) {
    return { minC: ambientC, maxC: ambientC + 1, minRise: 0, maxRise: 1 };
  }
  const layersToScan =
    layerIdxOrAll === 'all'
      ? Array.from({ length: meta.layers }, (_, i) => i)
      : [Math.max(0, Math.min(meta.layers - 1, layerIdxOrAll | 0))];

  let minRise = Infinity;
  let maxRise = -Infinity;
  for (const l of layersToScan) {
    const slice = extractFieldSlice(fieldData, meta, momentIdx, caseIdx, l);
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
    for (const sub of (Array.isArray(subMeta) ? subMeta : subMeta ? [subMeta] : [])) {
      if (l >= sub.layers) continue;
      const subSlice = extractFieldSlice(fieldData, sub, momentIdx, caseIdx, l);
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
  if (!Number.isFinite(minRise) || !Number.isFinite(maxRise)) {
    return { minC: ambientC, maxC: ambientC + 1, minRise: 0, maxRise: 1 };
  }
  if (maxRise - minRise < 1e-4) maxRise = minRise + 0.1;
  return {
    minC: ambientC + minRise,
    maxC: ambientC + maxRise,
    minRise,
    maxRise,
  };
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
          xMm: round2((i + 0.5) * dx),
          yMm: round2((j + 0.5) * dy),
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
    packages = [['Q3_VH', 0.8, 1.2, 0.015, 0.06]];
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
      ['Q1_UH', 0.8, 1.2, 0.015, 0.06],
      ['Q3_VH', 0.8, 1.2, 0.015, 0.06],
      ['Q5_WH', 0.8, 1.2, 0.015, 0.06],
    ],
    environment: {
      mode: 'bare', // 'bare' | 'sealed'
      length: 120,
      width: 90,
      height: 28,
      wall: 2.5,
      wallK: 150,
      wallRho: 2700,
      wallCp: 900,
      outH: 10,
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
    submodel: {
      enabled: false,
      margin_mm: 15,
      fine_cell_mm: 0.5,
      bidirectional_power: true,
      target_source: '',
    },
  };
}

/**
 * Migrate a v0.6.1 or earlier project JSON cleanly into v1.0.0 schema without losing fields.
 */
export function migrateProjectV061(raw) {
  const base = createDefaultProject();
  if (!raw || typeof raw !== 'object') return base;
  const p = { ...base, ...raw };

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
  p.packages = Array.isArray(p.packages) ? p.packages : [];
  p.vias = Array.isArray(p.vias) ? p.vias : [];
  p.silkscreen = raw.silkscreen && typeof raw.silkscreen === 'object' ? raw.silkscreen : { top: null, bottom: null };
  p.sources = Array.isArray(raw.sources) ? raw.sources : base.sources;
  p.probes = Array.isArray(raw.probes) ? raw.probes : base.probes;
  p.environment = { ...base.environment, ...(raw.environment || {}) };
  p.periodic = { ...base.periodic, ...(raw.periodic || {}) };
  p.nonlinear = {
    ...base.nonlinear,
    ...(raw.nonlinear || {}),
    radiation: { ...base.nonlinear.radiation, ...((raw.nonlinear && raw.nonlinear.radiation) || {}) },
    copperK: { ...base.nonlinear.copperK, ...((raw.nonlinear && raw.nonlinear.copperK) || {}) },
    powerModels: { ...((raw.nonlinear && raw.nonlinear.powerModels) || {}) },
  };
  p.submodel = { ...base.submodel, ...(raw.submodel || {}) };
  if (!Array.isArray(p.multistage) || p.multistage.length < 2) {
    const pMap = {};
    for (const s of p.sources) pMap[s[0]] = Number(s[6] || 0);
    const zMap = {};
    for (const s of p.sources) zMap[s[0]] = 0;
    p.multistage = [
      { t: 0, powers: pMap },
      { t: Math.max(1, Number(p.heat || 2)), powers: zMap },
    ];
  }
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
