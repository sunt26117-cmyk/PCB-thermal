// Pure electrical & electrothermal data helpers (shared by browser UI and unit tests).
// Coordinates: board bottom-left origin, mm, 1-indexed copper layers.

export function createDefaultElectrical() {
  return {
    enabled: false,
    action: 'coupled', // 'pick' | 'dc' | 'coupled' | 'ampacity'
    current_A: 20,
    temperature_C: 25,
    thermal_mode: 'board',
    transient_backend: 'auto',
    auto_time_step: false,
    quadtree_gpu: false,
    fine_cell_mm: 0.5,
    region_mm: null,
    adaptive_mesh: { enabled: false },
    pixel_mm: 0.1,
    cell_mm: 0.2,
    maps: true,
    rho_ohm_m: 1.724e-8,
    reference_C: 20,
    alpha_per_K: 0.00393,
    return_mode: 'shared', // 'shared' | 'split'
    rise_limit_K: null,
    drop_limit_mV: null,
    event_mode: 'engineering', // 'fast' | 'engineering' | 'high' | 'off'
    search: {
      max_A: 80,
      tolerance_A: 0.2,
      max_trials: 16,
    },
    ports: [],
    rects: [],
    via_arrays: [],
  };
}

function finiteOr(v, fallback) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function optionalFinite(v) {
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? n : null;
}

export function normalizeElectrical(raw) {
  const base = createDefaultElectrical();
  if (!raw || typeof raw !== 'object') return { ...base, thermal_mode: 'legacy' };
  const mode = raw.thermal_mode ?? 'legacy';
  if (!['legacy', 'board', 'smart', 'region', 'full_fine'].includes(mode)) throw Error('未知电热网格模式');
  const action = ['pick', 'dc', 'coupled', 'ampacity'].includes(raw.action) ? raw.action : base.action;
  const returnMode = raw.return_mode === 'split' ? 'split' : 'shared';
  const eventMode = ['fast', 'engineering', 'high', 'off'].includes(raw.event_mode)
    ? raw.event_mode
    : base.event_mode;
  const rawSearch = raw.search && typeof raw.search === 'object' ? raw.search : {};
  const ports = Array.isArray(raw.ports)
    ? raw.ports
        .filter((p) => p && typeof p === 'object')
        .map((p, idx) => {
          const isVia = p.via_index !== null && p.via_index !== undefined && Number.isInteger(Number(p.via_index));
          const wMm = Math.max(0, finiteOr(p.w_mm, 0));
          const hMm = Math.max(0, finiteOr(p.h_mm, 0));
          const mode = isVia ? 'via' : wMm > 0 && hMm > 0 ? 'rect' : 'point';
          const role = p.role === 'in' || (p.role !== 'out' && idx === 0) ? 'in' : 'out';
          return {
            name: String(p.name || (role === 'in' ? 'IN' : `OUT${idx}`)),
            role,
            mode,
            layer: Math.max(1, Math.round(finiteOr(p.layer, 1))),
            x_mm: finiteOr(p.x_mm, 0),
            y_mm: finiteOr(p.y_mm, 0),
            w_mm: mode === 'rect' ? wMm : 0,
            h_mm: mode === 'rect' ? hMm : 0,
            via_index: isVia ? Math.max(0, Math.round(Number(p.via_index))) : null,
            share: p.share != null && Number.isFinite(Number(p.share)) ? Number(p.share) : null,
          };
        })
    : [];
  const rects = Array.isArray(raw.rects)
    ? raw.rects
        .filter((r) => r && typeof r === 'object')
        .map((r) => ({
          layer: Math.max(1, Math.round(finiteOr(r.layer, 1))),
          x_mm: finiteOr(r.x_mm, 10),
          y_mm: finiteOr(r.y_mm, 5),
          w_mm: Math.max(0.1, finiteOr(r.w_mm, 20)),
          h_mm: Math.max(0.1, finiteOr(r.h_mm, 2)),
        }))
    : [];
  const viaArrays = Array.isArray(raw.via_arrays)
    ? raw.via_arrays
        .filter((a) => a && typeof a === 'object')
        .map((a) => ({
          x_mm: finiteOr(a.x_mm, 10),
          y_mm: finiteOr(a.y_mm, 5),
          w_mm: Math.max(0.2, finiteOr(a.w_mm, 2)),
          h_mm: Math.max(0.2, finiteOr(a.h_mm, 4)),
          nx: Math.max(1, Math.round(finiteOr(a.nx, 1))),
          ny: Math.max(1, Math.round(finiteOr(a.ny, 2))),
          diameter_mm: Math.max(0.05, finiteOr(a.diameter_mm, 0.4)),
        }))
    : [];

  return {
    enabled: Boolean(raw.enabled),
    thermal_mode: mode,
    transient_backend: ['cpu', 'auto', 'gpu'].includes(raw.transient_backend) ? raw.transient_backend : 'cpu',
    auto_time_step: raw.auto_time_step === true,
    quadtree_gpu: raw.quadtree_gpu === true,
    fine_cell_mm: raw.fine_cell_mm ?? 0.5,
    region_mm: Array.isArray(raw.region_mm) && raw.region_mm.length === 4 ? [...raw.region_mm] : null,
    adaptive_mesh: {
      enabled: Boolean(raw.adaptive_mesh?.enabled),
      max_level: Math.max(0, Math.min(8, Math.round(finiteOr(raw.adaptive_mesh?.max_level, 2)))),
      halo: raw.adaptive_mesh?.halo === 1 ? 1 : 2,
      ...(raw.adaptive_mesh?.refine_radius_mm != null
        ? { refine_radius_mm: Math.max(0, finiteOr(raw.adaptive_mesh.refine_radius_mm, 0)) }
        : {}),
    },
    action,
    current_A: Math.max(1e-6, finiteOr(raw.current_A, base.current_A)),
    temperature_C: finiteOr(raw.temperature_C, base.temperature_C),
    pixel_mm: Math.max(0.005, Math.min(0.2, finiteOr(raw.pixel_mm, base.pixel_mm))),
    cell_mm: Math.max(0.005, Math.min(2.0, finiteOr(raw.cell_mm, base.cell_mm))),
    maps: raw.maps !== false,
    rho_ohm_m: Math.max(1e-10, Math.min(1e-5, finiteOr(raw.rho_ohm_m, base.rho_ohm_m))),
    reference_C: finiteOr(raw.reference_C, base.reference_C),
    alpha_per_K: Math.max(0, Math.min(0.02, finiteOr(raw.alpha_per_K, base.alpha_per_K))),
    return_mode: returnMode,
    rise_limit_K: optionalFinite(raw.rise_limit_K),
    drop_limit_mV: optionalFinite(raw.drop_limit_mV),
    event_mode: eventMode,
    search: {
      max_A: Math.max(0.01, finiteOr(rawSearch.max_A, base.search.max_A)),
      tolerance_A: Math.max(1e-4, finiteOr(rawSearch.tolerance_A, base.search.tolerance_A)),
      max_trials: Math.max(3, Math.min(64, Math.round(finiteOr(rawSearch.max_trials, base.search.max_trials)))),
    },
    ports,
    rects,
    via_arrays: viaArrays,
  };
}

/**
 * Strip any derived runtime data before persisting project.electrical.
 */
export function serializeElectricalConfig(raw) {
  const norm = normalizeElectrical(raw);
  return {
    enabled: norm.enabled,
    thermal_mode: norm.thermal_mode,
    transient_backend: norm.transient_backend,
    ...(norm.auto_time_step && { auto_time_step: true }),
    ...(norm.quadtree_gpu && { quadtree_gpu: true }),
    fine_cell_mm: norm.fine_cell_mm,
    region_mm: norm.region_mm,
    adaptive_mesh: { ...norm.adaptive_mesh },
    action: norm.action,
    current_A: norm.current_A,
    temperature_C: norm.temperature_C,
    pixel_mm: norm.pixel_mm,
    cell_mm: norm.cell_mm,
    maps: norm.maps,
    rho_ohm_m: norm.rho_ohm_m,
    reference_C: norm.reference_C,
    alpha_per_K: norm.alpha_per_K,
    return_mode: norm.return_mode,
    rise_limit_K: norm.rise_limit_K,
    drop_limit_mV: norm.drop_limit_mV,
    event_mode: norm.event_mode,
    search: { ...norm.search },
    ports: norm.ports.map((p) => ({ ...p })),
    rects: norm.rects.map((r) => ({ ...r })),
    via_arrays: norm.via_arrays.map((a) => ({ ...a })),
  };
}

/**
 * Validate and prune electrical ports after board/layer/via-order changes.
 * Returns { cleared, removedCount, reason }.
 */
export function revalidateElectricalPorts(el, { clearAll = false, layers = 4, w = 100, h = 72, viasChanged = false } = {}) {
  if (!el) return { cleared: false, removedCount: 0, reason: '' };
  if (clearAll) {
    const had = (el.ports?.length || 0) + (el.rects?.length || 0) + (el.via_arrays?.length || 0);
    el.ports = [];
    el.rects = [];
    el.via_arrays = [];
    return { cleared: had > 0, removedCount: had, reason: '板卡已切换，已清空原有电端口' };
  }
  const before = (el.ports || []).length;
  el.ports = (el.ports || []).filter((p) => {
    if (viasChanged && p.via_index != null) return false;
    if (p.layer < 1 || p.layer > layers) return false;
    if (p.via_index == null) {
      const hw = (p.w_mm || 0) / 2;
      const hh = (p.h_mm || 0) / 2;
      if (p.x_mm - hw < -1e-4 || p.x_mm + hw > w + 1e-4 || p.y_mm - hh < -1e-4 || p.y_mm + hh > h + 1e-4) {
        return false;
      }
    }
    return true;
  });
  el.rects = (el.rects || []).filter((r) => r.layer >= 1 && r.layer <= layers);
  const removed = before - el.ports.length;
  return {
    cleared: removed > 0,
    removedCount: removed,
    reason: removed > 0 ? `因叠层/板框或过孔变化，已移除 ${removed} 个失效端口，请重新确认` : '',
  };
}

/**
 * Build solver-ready `electrical` object and validate physical electrode rules.
 */
export function buildElectricalPayload(project, actionOverride = null, portsOverride = null) {
  const el = normalizeElectrical(project?.electrical);
  const action = actionOverride || el.action || 'coupled';
  const hasGerber = Array.isArray(project?.files) && project.files.length > 0;
  const rawPorts = Array.isArray(portsOverride) ? portsOverride : el.ports;

  if (!rawPorts || rawPorts.length === 0) {
    throw new Error('请先在 2D 视图中添加电端口（入口 / 出口，或点选铜皮预览网络）');
  }

  // Put inlet port first, then outlets.
  const inPorts = rawPorts.filter((p) => p.role === 'in');
  const outPorts = rawPorts.filter((p) => p.role !== 'in');
  const ordered =
    action === 'pick'
      ? rawPorts
      : inPorts.length > 0
        ? [inPorts[0], ...inPorts.slice(1), ...outPorts]
        : rawPorts;

  if (action !== 'pick') {
    if (ordered.length < 2) {
      throw new Error('直流/电热/载流求解需要 1 个入口端口和至少 1 个出口端口');
    }
    if (inPorts.length === 0) {
      throw new Error('请指定至少 1 个入口端口 (IN)');
    }
    if (inPorts.length > 1) {
      throw new Error('当前求解器仅支持 1 个入口端口 (IN) 和 1~63 个出口端口 (OUT)');
    }
  }

  const outCount = Math.max(1, ordered.length - 1);
  const solverPorts = ordered.map((p, idx) => {
    const isVia = p.via_index !== null && p.via_index !== undefined && Number.isInteger(Number(p.via_index));
    const row = {
      name: String(p.name || (idx === 0 ? 'IN' : `OUT${idx}`)),
      layer: Math.max(1, Math.min(project.layers || 12, Math.round(Number(p.layer || 1)))),
    };
    if (isVia) {
      row.via_index = Math.round(Number(p.via_index));
    } else {
      const wMm = Math.max(0, Number(p.w_mm || 0));
      const hMm = Math.max(0, Number(p.h_mm || 0));
      if (action !== 'pick' && (wMm <= 0 || hMm <= 0)) {
        throw new Error(`端口 ${row.name} 当前为点选预览，计算前请确认物理接触区宽高 (w×h) 或吸附至过孔`);
      }
      row.x_mm = Number(p.x_mm || 0);
      row.y_mm = Number(p.y_mm || 0);
      if (wMm > 0 && hMm > 0) {
        row.w_mm = wMm;
        row.h_mm = hMm;
      }
    }
    if (action !== 'pick' && idx > 0 && el.return_mode === 'split') {
      row.share = Number.isFinite(Number(p.share)) && Number(p.share) > 0 ? Number(p.share) : 1 / outCount;
    }
    return row;
  });

  // Normalize split shares if user left slight rounding drift, or reject non-positive
  if (action !== 'pick' && el.return_mode === 'split') {
    const sumShare = solverPorts.slice(1).reduce((s, r) => s + Number(r.share || 0), 0);
    if (Math.abs(sumShare - 1) > 1e-4) {
      throw new Error(`分流模式 (split) 所有出口份额之和必须为 1（当前为 ${sumShare.toFixed(4)}）`);
    }
    if (sumShare > 0) {
      for (let i = 1; i < solverPorts.length; i++) {
        solverPorts[i].share = solverPorts[i].share / sumShare;
      }
    }
  }

  const out = {
    enabled: true,
    action,
    current_A: Number(el.current_A || 20),
    pixel_mm: Number(el.pixel_mm || 0.1),
    cell_mm: Math.max(Number(el.pixel_mm || 0.1), Number(el.cell_mm || 0.2)),
    maps: el.maps !== false,
    rho_ohm_m: Number(el.rho_ohm_m || 1.724e-8),
    reference_C: Number(el.reference_C ?? 20),
    alpha_per_K: Number(el.alpha_per_K ?? 0.00393),
    return_mode: el.return_mode === 'split' ? 'split' : 'shared',
    event_locator: el.event_mode || 'engineering',
    ports: solverPorts,
  };

  if (['coupled', 'ampacity'].includes(action)) {
    out.transient_backend = el.transient_backend;
    const mode = el.thermal_mode;
    if (mode === 'smart' && action === 'coupled' && project.runMode === 'pulse') {
      if (el.auto_time_step) out.auto_time_step = true;
      if (globalThis.window?.__NATIVE_DESKTOP__ && el.quadtree_gpu && el.transient_backend === 'gpu') {
        out.quadtree_gpu = true;
      }
    }
    if (mode !== 'legacy') out.thermal_mode = mode;
    if (mode === 'smart' || mode === 'region' || (mode === 'legacy' && el.adaptive_mesh.enabled)) {
      out.adaptive_mesh = { ...el.adaptive_mesh, enabled: true };
    }
    if (mode === 'full_fine') {
      if (!Number.isFinite(el.fine_cell_mm) || el.fine_cell_mm < 0.1 || el.fine_cell_mm > 10) throw Error('整板精算步长须为 0.1–10 mm');
      out.fine_cell_mm = el.fine_cell_mm;
    }
    if (mode === 'region') {
      const [x, y, w, h] = el.region_mm || [];
      if (![x, y, w, h].every(Number.isFinite) || w <= 0 || h <= 0 || x < w / 2 || y < h / 2 ||
          x + w / 2 > project.w || y + h / 2 > project.h) throw Error('请输入板内加密矩形的中心坐标和正宽高（mm）');
      out.region_mm = el.region_mm;
    }
  }
  if (action === 'dc') {
    out.temperature_C = Number(el.temperature_C ?? project.ambient ?? 25);
  }
  if (el.rise_limit_K != null && Number.isFinite(el.rise_limit_K) && el.rise_limit_K > 0) {
    out.rise_limit_K = Number(el.rise_limit_K);
  }
  if (el.drop_limit_mV != null && Number.isFinite(el.drop_limit_mV) && el.drop_limit_mV > 0) {
    out.drop_limit_mV = Number(el.drop_limit_mV);
  }
  if (action === 'ampacity') {
    out.search = {
      max_A: Number(el.search?.max_A || 80),
      tolerance_A: Number(el.search?.tolerance_A || 0.2),
      max_trials: Math.round(Number(el.search?.max_trials || 16)),
    };
  }
  if (!hasGerber) {
    if (el.rects && el.rects.length > 0) {
      out.rects = el.rects.map((r) => ({
        layer: Math.max(1, Math.min(project.layers || 12, Math.round(Number(r.layer || 1)))),
        x_mm: Number(r.x_mm),
        y_mm: Number(r.y_mm),
        w_mm: Number(r.w_mm),
        h_mm: Number(r.h_mm),
      }));
    }
    if (el.via_arrays && el.via_arrays.length > 0) {
      out.via_arrays = el.via_arrays.map((a) => ({
        x_mm: Number(a.x_mm),
        y_mm: Number(a.y_mm),
        w_mm: Number(a.w_mm),
        h_mm: Number(a.h_mm),
        nx: Math.max(1, Math.round(Number(a.nx || 1))),
        ny: Math.max(1, Math.round(Number(a.ny || 1))),
        diameter_mm: Number(a.diameter_mm || 0.4),
      }));
    }
  }
  return out;
}

function base64ToBytes(b64) {
  if (!b64) return new Uint8Array(0);
  if (typeof Buffer !== 'undefined') {
    const buf = Buffer.from(b64, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/**
 * Decode packed little-endian network bitmask and optional sparse Float32 fields.
 * Non-conductor pixels are NaN so canvas rendering keeps them transparent.
 */
export function decodeElectricalMaps(electrical) {
  const net = electrical?.network;
  if (!net || !Array.isArray(net.shape) || net.shape.length !== 3 || !net.mask_bits_le) {
    return null;
  }
  const [layers, ny, nx] = net.shape;
  const total = layers * ny * nx;
  const layerSize = ny * nx;
  const maskBits = base64ToBytes(net.mask_bits_le);
  const mask = new Uint8Array(total);
  let setCount = 0;
  for (let i = 0; i < total; i++) {
    if (maskBits[i >> 3] & (1 << (i & 7))) {
      mask[i] = 1;
      setCount++;
    }
  }

  const decodeScalar = (b64) => {
    if (!b64) return null;
    const raw = base64ToBytes(b64);
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const dense = new Float32Array(total);
    dense.fill(Number.NaN);
    let minAll = Infinity;
    let maxAll = -Infinity;
    const layerBounds = Array.from({ length: layers }, () => ({ min: Infinity, max: -Infinity }));
    let j = 0;
    const maxVals = Math.floor(raw.byteLength / 4);
    for (let i = 0; i < total && j < maxVals; i++) {
      if (mask[i]) {
        const val = dv.getFloat32(4 * j++, true);
        dense[i] = val;
        if (Number.isFinite(val)) {
          if (val < minAll) minAll = val;
          if (val > maxAll) maxAll = val;
          const k = Math.floor(i / layerSize);
          if (val < layerBounds[k].min) layerBounds[k].min = val;
          if (val > layerBounds[k].max) layerBounds[k].max = val;
        }
      }
    }
    return {
      data: dense,
      min: Number.isFinite(minAll) ? minAll : 0,
      max: Number.isFinite(maxAll) ? maxAll : 1,
      layerBounds: layerBounds.map((b) => ({
        min: Number.isFinite(b.min) ? b.min : 0,
        max: Number.isFinite(b.max) ? b.max : 1,
      })),
    };
  };

  const fields = electrical?.fields || {};
  return {
    layers,
    ny,
    nx,
    pitch_mm: Number(net.pitch_mm || 0.1),
    origin_mm: Array.isArray(net.origin_mm) ? [Number(net.origin_mm[0]), Number(net.origin_mm[1])] : [0, 0],
    via_indices: Array.isArray(net.via_indices) ? net.via_indices.slice() : [],
    pixel_count: setCount,
    mask,
    J_A_mm2: decodeScalar(fields.J_A_mm2),
    drop_mV: decodeScalar(fields.drop_mV),
    copper_W: decodeScalar(fields.copper_W),
  };
}

export function sampleElectricalAtMM(decoded, layerIdx, xMm, yMm) {
  if (!decoded || layerIdx < 0 || layerIdx >= decoded.layers) return null;
  const col = Math.floor((xMm - decoded.origin_mm[0]) / decoded.pitch_mm);
  const row = Math.floor((yMm - decoded.origin_mm[1]) / decoded.pitch_mm);
  if (col < 0 || col >= decoded.nx || row < 0 || row >= decoded.ny) return null;
  const flat = (layerIdx * decoded.ny + row) * decoded.nx + col;
  const inNet = decoded.mask[flat] === 1;
  if (!inNet) return { inNet: false, J: null, drop_mV: null, copper_W: null };
  return {
    inNet: true,
    J: decoded.J_A_mm2 ? decoded.J_A_mm2.data[flat] : null,
    drop_mV: decoded.drop_mV ? decoded.drop_mV.data[flat] : null,
    copper_W: decoded.copper_W ? decoded.copper_W.data[flat] : null,
  };
}

function csvCell(value) {
  if (value == null) return '';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : '';
  const text = String(value);
  const safe = /^[\s]*[=+@-]/.test(text) ? "'" + text : text;
  return '"' + safe.replaceAll('"', '""') + '"';
}

export function buildElectricalCsv(electrical) {
  if (!electrical) return '';
  const rows = [];
  if (Array.isArray(electrical.ports) && electrical.ports.length > 0) {
    rows.push(['[Ports]', 'name', 'current_A', 'potential_mV', 'drop_mV']);
    for (const p of electrical.ports) {
      rows.push(['port', p.name, p.current_A, p.potential_mV, p.drop_mV]);
    }
    rows.push([]);
  }
  if (Array.isArray(electrical.vias) && electrical.vias.length > 0) {
    rows.push(['[Vias]', 'via_index', 'x_mm', 'y_mm', 'peak_A', 'peak_A_mm2', 'copper_W', 'segments_A', 'layer_C']);
    for (const v of electrical.vias) {
      rows.push([
        'via',
        v.via_index,
        v.x_mm,
        v.y_mm,
        v.peak_A,
        v.peak_A_mm2,
        v.copper_W,
        (v.segments_A || []).map((x) => Number(x).toFixed(4)).join(';'),
        (v.layer_C || []).map((x) => Number(x).toFixed(2)).join(';'),
      ]);
    }
    rows.push([]);
  }
  if (Array.isArray(electrical.history) && electrical.history.length > 0) {
    rows.push(['[CoupledHistory]', 'time_s', 'copper_W', 'max_drop_mV']);
    for (const h of electrical.history) {
      rows.push(['step', h[0], h[1], h[2]]);
    }
    rows.push([]);
  }
  const amp = electrical.ampacity;
  if (amp && Array.isArray(amp.trials) && amp.trials.length > 0) {
    rows.push(['[AmpacityTrials]', 'current_A', 'resolved', 'exceeded', 'peak_C', 'limit_C', 'max_drop_mV', 'status']);
    for (const t of amp.trials) {
      rows.push(['trial', t.current_A, t.resolved, t.exceeded, t.peak_C, t.limit_C, t.max_drop_mV, t.status]);
    }
    rows.push([]);
  }
  const findings = electrical.diagnostics?.findings;
  if (Array.isArray(findings) && findings.length > 0) {
    rows.push([
      '[Diagnostics]',
      'id',
      'category',
      'severity',
      'score',
      'layer',
      'x_mm',
      'y_mm',
      'title',
      'reason',
      'suggestion',
      'estimated_gain',
      'co_causes',
    ]);
    for (const f of findings) {
      rows.push([
        'finding',
        f.id,
        f.category_label || f.category,
        f.severity,
        f.score,
        f.layer ?? 'all',
        f.x_mm,
        f.y_mm,
        f.title,
        f.reason,
        f.suggestion,
        f.estimated_gain,
        (f.co_causes || []).join(';'),
      ]);
    }
  }
  return '\uFEFF' + rows.map((r) => r.map(csvCell).join(',')).join('\r\n');
}
