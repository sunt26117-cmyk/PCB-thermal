// Pure electrical & electrothermal data helpers (shared by browser UI and unit tests).
// Coordinates: board bottom-left origin, mm, 1-indexed copper layers.
import { p3CurrentSettings } from './p3-current.js';

// A standalone electrical result has no co-registered transient thermal
// raster. Leave earlier runs available in history, never use them for a pick.
export function standaloneElectricalView(state) {
  const cfg = state?.project?.electrical;
  const rt = state?.electricalRuntime;
  return !!(cfg?.enabled && rt?.data && rt.action === cfg.action &&
    (cfg.action === 'dc' || cfg.action === 'ampacity'));
}

// Snap the two edges before deriving a centre, so odd hundredths are retained.
export function refinementRegion(x0, y0, x1, y1, width, height) {
  if (![x0, y0, x1, y1, width, height].every(Number.isFinite) || width <= 0 || height <= 0) return null;
  const edge = (v, max) => Math.max(0, Math.min(Math.floor(max * 100 + 1e-9), Math.round(v * 100)));
  const l = edge(x0, width), r = edge(x1, width), b = edge(y0, height), t = edge(y1, height);
  if (l === r || b === t) return null;
  return [(l + r) / 200, (b + t) / 200, Math.abs(r - l) / 100, Math.abs(t - b) / 100];
}

export function createDefaultElectrical() {
  return {
    enabled: false,
    action: 'coupled', // 'pick' | 'dc' | 'coupled' | 'ampacity'
    name: '网络 1',
    current_A: null,
    temperature_C: 25,
    thermal_mode: 'board',
    pause_after_mesh: false,
    solver_policy: 'auto_fast',
    transient_backend: 'auto',
    auto_time_step: false,
    fast_auto_step: false,
    quick_estimate: false,
    large_board_cpu: true,
    large_board_amgx: false,
    fast_pulse_cpu: false,
    variable_copper_amg: false,
    reuse_thermal_pattern: false,
    thermal_rom: { enabled: false },
    bordered_amg_cpu: false,
    krylov_history: false,
    fast_pulse_reference: false,
    cpu_chebyshev: false,
    reject_over_target: false,
    gpu_cpu_fallback: false,
    quadtree_gpu: false,
    quadtree_gpu_extended: false,
    quadtree_amgx: false,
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
    additional_networks: [],
    rects: [],
    via_arrays: [],
  };
}

function finiteOr(v, fallback) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

const electricalLimits = {
  rise_limit_K: { label: '温升限值', unit: 'K', max: 2000 },
  drop_limit_mV: { label: '压降限值', unit: 'mV', max: 1e12 },
};

function normalizeOptionalLimit(raw) {
  if (raw == null) return null;
  if (typeof raw === 'string') {
    const value = raw.trim();
    if (value === '') return null;
    if (/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value) && Number.isFinite(Number(value))) {
      return Number(value);
    }
  }
  // Keep malformed project values visible and editable. JSON encodes nonfinite numbers as null.
  return typeof raw === 'number' && !Number.isFinite(raw) ? String(raw) : raw;
}

export function readElectricalLimit(raw, field) {
  const value = normalizeOptionalLimit(raw);
  if (value === null) return null;
  const { label, unit, max } = electricalLimits[field];
  if (!Number.isFinite(value)) throw Error(`${label}须填写有限数字，或留空。`);
  if (value <= 0 || value > max) throw Error(`${label}须大于 0 且不超过 ${max} ${unit}。`);
  return value;
}

// P3-only override travels with its network, never with the editor's selected index.
function p3Direction(net) {
  if (net?.p3_current !== undefined) return p3CurrentSettings(net);
  if (net?.p3_direction === undefined) return {};
  if (!['reverse', 'off'].includes(net.p3_direction)) throw Error('无效的 P3 恒流方向');
  return {p3_direction:net.p3_direction};
}

function normalizePorts(ports) {
  return Array.isArray(ports)
    ? ports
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
            ...(p.outlet_A != null && { outlet_A: readCurrent(p.outlet_A, '出口') }),
            share: p.share != null && Number.isFinite(Number(p.share)) ? Number(p.share) : null,
          };
        })
    : [];
}

export function activeNetwork(el, index) {
  return el?.additional_networks?.[index-1] ?? el;
}

// A draft may be saved or previewed before its excitation is known.
function readCurrent(value, name) {
  if (value == null) return null;
  if (typeof value === 'string') {
    if (!value.trim()) return null;
    if (/^[+]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(value.trim())) value = Number(value);
  }
  if (!Number.isFinite(value) || value < 1e-9 || value > 1e6)
    throw Error(`${name} 的电流必须在 1e-9 至 1e6 A 之间`);
  return value;
}

function returnModeFor(mode) {
  return ['split', 'amps'].includes(mode) ? mode : 'shared';
}

export function networkCurrent(net) {
  if (net.return_mode !== 'amps') return net.current_A ?? null;
  const outlets = net.ports.filter(p => p.role === 'out');
  if (!outlets.length || outlets.some(p => !Number.isFinite(p.outlet_A) || p.outlet_A <= 0)) return null;
  return outlets.reduce((amps, p) => amps + p.outlet_A, 0);
}

function profileFields(net, name) {
  const points = net.current_profile;
  if (points === undefined) return {};
  if (!Array.isArray(points) || points.length > 17) throw Error(`${name} 电流曲线最多 17 段`);
  if (!points.length) return {};
  return { current_profile: points.map(p => {
    if (!Number.isFinite(p?.time_s) || !Number.isFinite(p.scale) || p.scale < 0 || p.scale > 1)
      throw Error(`${name} 电流曲线须指定起始秒数和 0 至 1 的倍率`);
    return { time_s: p.time_s, scale: p.scale };
  }) };
}

// Preserve the physical split when applying a total-current table after typing outlet amps.
export function setReturnMode(net, mode) {
  if (mode === 'amps' && net.current_profile?.length) throw Error('请先清空本路电流表');
  const total = networkCurrent(net);
  if (net.return_mode === 'amps' && mode === 'split') {
    if (!total) throw Error('请填全出口电流再转换份额，或切换至自动分流');
    for (const p of net.ports) if (p.role === 'out') p.share = p.outlet_A / total;
  }
  net.return_mode = mode;
  net.current_A = networkCurrent({ ...net, current_A: total });
}

export function validateProfiles(project, el, action) {
  const nets = [el, ...el.additional_networks];
  if (!nets.some(n => n.current_profile)) return;
  if (project.runMode !== 'pulse' || !['coupled','ampacity'].includes(action))
    throw Error('电流表仅适用于单脉冲电热耦合或反推，请切换工况或清空曲线');
  const heat = Number(project.heat);
  const edges = new Set([0, heat]);
  for (const n of nets) {
    const points = n.current_profile;
    if (!points) continue;
    const name = n.name || '网络 1';
    if (n.return_mode === 'amps') throw Error(`${name} 已指定出口安培数，请选等电位或固定份额后再使用电流表`);
    if (!points.some(p => p.scale > 0)) throw Error(`${name} 电流曲线不能始终关断`);
    points.forEach(({time_s:t}, i) => {
      if (!(t < heat && (i ? t > points[i-1].time_s : t === 0)))
        throw Error(`${name} 电流曲线需从 0 s 递增且早于加热结束 (${heat} s)`);
      edges.add(t);
    });
  }
  if (edges.size > 18) throw Error('各路电流切换时刻合计最多 16 个');
  if ([...edges].sort((a,b) => a-b).some((v,i,a) => i && v-a[i-1] < Math.max(1e-9, heat*1e-12)))
    throw Error('电流曲线切换时刻过密');
}

// An unchecked default is distinct from a user veto. Only these three controls
// participate in automatic CPU selection. Never send UI preferences to the solver.
const cpuOptions = ['fast_pulse_cpu', 'cpu_chebyshev', 'bordered_amg_cpu'];

export function setCpuOption(el, key, checked) {
  if (!cpuOptions.includes(key)) throw Error('未知 CPU 加速选项');
  el[key] = checked;
  const off = cpuOptions.filter(name => name === key ? !checked : el.cpu_opt_out?.includes(name));
  if (off.length) el.cpu_opt_out = off;
  else delete el.cpu_opt_out;
}

export function normalizeElectrical(raw) {
  const base = createDefaultElectrical();
  if (!raw || typeof raw !== 'object') return { ...base, thermal_mode: 'legacy', solver_policy: 'manual' };
  const mode = raw.thermal_mode ?? 'legacy';
  const off = Array.isArray(raw.cpu_opt_out) ? cpuOptions.filter(name => raw.cpu_opt_out.includes(name)) : [];
  if (!['legacy', 'board', 'smart', 'region', 'full_fine'].includes(mode)) throw Error('未知电热网格模式');
  const action = ['pick', 'dc', 'coupled', 'ampacity'].includes(raw.action) ? raw.action : base.action;
  const returnMode = returnModeFor(raw.return_mode);
  const eventMode = ['fast', 'engineering', 'high', 'off'].includes(raw.event_mode)
    ? raw.event_mode
    : base.event_mode;
  const rawSearch = raw.search && typeof raw.search === 'object' ? raw.search : {};
  const ports = normalizePorts(raw.ports);
  const extra = raw.additional_networks ?? [];
  if (!Array.isArray(extra) || extra.length > 7) throw Error('同算最多支持 8 个网络');
  let first = String(raw.name ?? '').trim();
  if (!first) {
    const reserved = new Set(extra.map(n => String(n?.name ?? '').trim()));
    let i = 1;
    while (reserved.has(`网络 ${i}`)) i++;
    first = `网络 ${i}`;
  }
  if (first.length > 64) throw Error('网络名称最长为 64 个字符');
  const used = new Set([first]);
  if (!raw.name) used.add('主网络'); // Legacy projects reserved this label for rail one.
  const additional_networks = extra.map((net,i) => {
    const name = String(net?.name ?? '').trim() || `网络 ${i+2}`;
    if (name.length > 64 || used.has(name)) throw Error('网络名称不能重复，且最长为 64 个字符');
    used.add(name);
    const ports = normalizePorts(net?.ports);
    const return_mode = returnModeFor(net?.return_mode);
    const current_A = readCurrent(networkCurrent({ports, return_mode, current_A:net?.current_A}), name);
    return { name, current_A, return_mode, ...profileFields(net, name), ...p3Direction(net), ports };
  });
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
    // Saved projects predate the automatic policy. Keep their hardware choices.
    solver_policy: raw.solver_policy === 'auto_fast' ? 'auto_fast' : 'manual',
    pause_after_mesh: raw.pause_after_mesh === true,
    transient_backend: ['cpu', 'auto', 'gpu'].includes(raw.transient_backend) ? raw.transient_backend : 'cpu',
    ...(off.length && { cpu_opt_out: off }),
    auto_time_step: raw.auto_time_step === true,
    fast_auto_step: raw.fast_auto_step === true && raw.reject_over_target !== true,
    quick_estimate: raw.fast_auto_step === true && raw.quick_estimate === true && raw.reject_over_target !== true,
    large_board_cpu: raw.large_board_cpu === true ||
      (raw.large_board_cpu === undefined && !off.includes('fast_pulse_cpu')),
    large_board_amgx: raw.quadtree_amgx === true && raw.large_board_amgx === true,
    fast_pulse_cpu: raw.fast_pulse_cpu === true,
    variable_copper_amg: raw.variable_copper_amg === true,
    reuse_thermal_pattern: raw.reuse_thermal_pattern === true,
    thermal_rom: { enabled: raw.thermal_rom?.enabled === true },
    bordered_amg_cpu: raw.bordered_amg_cpu === true,
    krylov_history: raw.krylov_history === true,
    fast_pulse_reference: raw.fast_pulse_reference === true,
    cpu_chebyshev: raw.cpu_chebyshev === true,
    reject_over_target: raw.reject_over_target === true,
    gpu_cpu_fallback: raw.gpu_cpu_fallback === true,
    quadtree_gpu: raw.quadtree_gpu === true,
    quadtree_gpu_extended: raw.quadtree_gpu === true && raw.quadtree_gpu_extended === true,
    quadtree_amgx: raw.transient_backend === 'gpu' && raw.quadtree_gpu === true
      && raw.quadtree_gpu_extended === true && raw.quadtree_amgx === true,
    fine_cell_mm: raw.fine_cell_mm ?? 0.5,
    region_mm: Array.isArray(raw.region_mm) && raw.region_mm.length === 4 ? [...raw.region_mm] : null,
    adaptive_mesh: {
      enabled: Boolean(raw.adaptive_mesh?.enabled),
      ...(raw.adaptive_mesh?.protect_high_loss === true && { protect_high_loss: true }),
      ...(raw.adaptive_mesh?.load_focus === true && { load_focus: true }),
      ...(raw.adaptive_mesh?.load_focus === true && raw.adaptive_mesh.balanced_focus === true
        && { balanced_focus: true }),
      ...(raw.adaptive_mesh?.source_edge_detail === true && { source_edge_detail: true }),
      ...(raw.adaptive_mesh?.source_patch_detail === true && { source_patch_detail: true }),
      ...(raw.adaptive_mesh?.net_coarsen === true && { net_coarsen: true }),
      ...(['auto','cg','direct'].includes(raw.adaptive_mesh?.solver) && {solver:raw.adaptive_mesh.solver}),
      ...(Number.isInteger(raw.adaptive_mesh?.max_extra_level) &&
         {max_extra_level: Math.max(0, Math.min(2, raw.adaptive_mesh.max_extra_level))}),
      max_level: Math.max(0, Math.min(8, Math.round(finiteOr(raw.adaptive_mesh?.max_level, 2)))),
      halo: raw.adaptive_mesh?.halo === 1 ? 1 : 2,
      ...(raw.adaptive_mesh?.refine_radius_mm != null
        ? { refine_radius_mm: Math.max(0, finiteOr(raw.adaptive_mesh.refine_radius_mm, 0)) }
        : {}),
    },
    action,
    name: first,
    ...p3Direction(raw),
    current_A: readCurrent(networkCurrent({ports, return_mode:returnMode, current_A:raw.current_A}), first),
    ...profileFields(raw, first),
    temperature_C: finiteOr(raw.temperature_C, base.temperature_C),
    pixel_mm: Math.max(0.005, Math.min(0.2, finiteOr(raw.pixel_mm, base.pixel_mm))),
    cell_mm: Math.max(0.005, Math.min(2.0, finiteOr(raw.cell_mm, base.cell_mm))),
    maps: raw.maps !== false,
    rho_ohm_m: Math.max(1e-10, Math.min(1e-5, finiteOr(raw.rho_ohm_m, base.rho_ohm_m))),
    reference_C: finiteOr(raw.reference_C, base.reference_C),
    alpha_per_K: Math.max(0, Math.min(0.02, finiteOr(raw.alpha_per_K, base.alpha_per_K))),
    return_mode: returnMode,
    rise_limit_K: normalizeOptionalLimit(raw.rise_limit_K),
    drop_limit_mV: normalizeOptionalLimit(raw.drop_limit_mV),
    event_mode: eventMode,
    search: {
      ...(rawSearch.fixed_ratio === true && { fixed_ratio: true }),
      ...(rawSearch.response_model === true && { response_model: true }),
      max_A: Math.max(0.01, finiteOr(rawSearch.max_A, base.search.max_A)),
      tolerance_A: Math.max(1e-4, finiteOr(rawSearch.tolerance_A, base.search.tolerance_A)),
      max_trials: Math.max(3, Math.min(64, Math.round(finiteOr(rawSearch.max_trials, base.search.max_trials)))),
    },
    ports,
    additional_networks,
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
    solver_policy: norm.solver_policy,
    ...(norm.pause_after_mesh && { pause_after_mesh: true }),
    transient_backend: norm.transient_backend,
    ...(norm.cpu_opt_out && { cpu_opt_out: norm.cpu_opt_out }),
    ...(norm.auto_time_step && { auto_time_step: true }),
    ...(norm.fast_auto_step && { fast_auto_step:true }),
    ...(norm.quick_estimate && { quick_estimate:true }),
    ...(!norm.large_board_cpu && { large_board_cpu:false }),
    ...(norm.quadtree_amgx && norm.large_board_amgx && { large_board_amgx:true }),
    ...(norm.fast_pulse_cpu && { fast_pulse_cpu: true }),
    ...(norm.variable_copper_amg && { variable_copper_amg: true }),
    ...(norm.reuse_thermal_pattern && { reuse_thermal_pattern: true }),
    ...(norm.thermal_rom.enabled && { thermal_rom: { enabled: true } }),
    ...(norm.bordered_amg_cpu && { bordered_amg_cpu: true }),
    ...(norm.krylov_history && { krylov_history: true }),
    ...(norm.fast_pulse_reference && { fast_pulse_reference: true }),
    ...(norm.cpu_chebyshev && { cpu_chebyshev: true }),
    ...(norm.reject_over_target && { reject_over_target: true }),
    ...(norm.gpu_cpu_fallback && { gpu_cpu_fallback: true }),
    ...(norm.quadtree_gpu && { quadtree_gpu: true }),
    ...(norm.quadtree_gpu_extended && { quadtree_gpu_extended: true }),
    ...(norm.quadtree_amgx && { quadtree_amgx: true }),
    fine_cell_mm: norm.fine_cell_mm,
    region_mm: norm.region_mm,
    adaptive_mesh: { ...norm.adaptive_mesh },
    action: norm.action,
    name: norm.name,
    ...p3Direction(norm),
    current_A: norm.current_A,
    ...profileFields(norm, norm.name),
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
    ports: norm.ports,
    additional_networks: norm.additional_networks,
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
    const had = (el.additional_networks || []).reduce((n, net) => n + net.ports.length, 0) + (el.ports?.length || 0) + (el.rects?.length || 0) + (el.via_arrays?.length || 0);
    el.ports = [];
    el.additional_networks = [];
    delete el.p3_direction;
    delete el.p3_current;
    if (el.current_profile?.length || el.return_mode === 'amps') el.current_A = null;
    delete el.current_profile;
    if (el.search) delete el.search.fixed_ratio;
    el.rects = [];
    el.via_arrays = [];
    return { cleared: had > 0, removedCount: had, reason: '板卡已切换，已清空原有电端口' };
  }
  const validPort = (p) => {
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
  };
  el.rects = (el.rects || []).filter((r) => r.layer >= 1 && r.layer <= layers);
  let removed = 0;
  for (const net of [el,...(el.additional_networks || [])]) {
    const before = net.ports?.length || 0;
    net.ports = (net.ports || []).filter(validPort);
    removed += before - net.ports.length;
  }
  return {
    cleared: removed > 0,
    removedCount: removed,
    reason: removed > 0 ? `因叠层/板框或过孔变化，已移除 ${removed} 个失效端口，请重新确认` : '',
  };
}

// P3 binding uses exactly the ports and shares the solver receives, IN first.
export function currentTerminals(project, index) {
  const el = normalizeElectrical(project.electrical);
  const n = [el,...el.additional_networks][index];
  if (!n || n.return_mode === 'amps' || n.current_profile?.length)
    throw Error('请在冷态直流中选择等电位回流或固定份额，并清空旧电流表。');
  const ports = solverPortsFor(project,n,'dc');
  if (ports.length > 64) throw Error('P3 每路最多 63 个出口。');
  return {name:n.name,return_mode:n.return_mode,ports};
}

function solverNetwork(project, el, action, portsOverride) {
  try {
    const ports = solverPortsFor(project, el, action, portsOverride);
    if (action !== 'pick' && el.current_A == null && !(action === 'p3' && el.p3_current))
      throw Error('请填写本路标称电流或导入时间电流表');
    return { name: el.name, current_A: el.current_A,
      return_mode: el.return_mode === 'amps' ? 'split' : el.return_mode, ports,
      ...(action !== 'pick' && el.current_profile && { current_profile: el.current_profile }) };
  } catch (err) {
    throw Error(`${el.name || '网络 1'} · ${err.message}`);
  }
}

function solverPortsFor(project, el, action, portsOverride) {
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
    if (action !== 'pick' && idx > 0 && el.return_mode === 'amps') {
      if (!(p.outlet_A > 0)) throw Error(`请填写 ${row.name} 的出口电流 (A)`);
      if (!(el.current_A > 0)) throw Error('请填写全部出口电流 (A)');
      row.share = p.outlet_A / el.current_A;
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

  return solverPorts;
}

function treeFilmChanges(nl) {
  return nl.autoNaturalConv || (nl.convectionInputMode === 'conv_only' && nl.radiation?.enabled);
}

export function fixedTreeCoefficients(project) {
  const nl = project.nonlinear;
  return !nl?.enabled || !(nl.copperK?.enabled || treeFilmChanges(nl));
}

// Mirrors engine.solve_prepared before the native size, budget, and residual
// checks. This is eligibility only. A separate explicit opt-in is required.
function bareCopperPulse(project) {
  const el = project.electrical;
  const nl = project.nonlinear;
  return project.runMode === 'pulse' && el?.enabled === true && el.action === 'coupled'
    && el.thermal_mode === 'smart' && !el.auto_time_step && !el.additional_networks?.length
    && nl?.enabled === true && nl.copperK?.enabled === true && Number(nl.copperK.level ?? 1) === 1
    && !treeFilmChanges(nl) && (project.environment?.mode ?? 'bare') === 'bare'
    && !project.ecu?.enabled && !project.heatsinkBlocks?.length && !project.sources?.length;
}

export function variableCopperCandidate(project) {
  const el = project.electrical;
  return bareCopperPulse(project) && el.transient_backend === 'cpu'
    && el.fast_pulse_cpu === true && !el.quadtree_gpu;
}

export function pulseReuseCandidate(project) {
  const el = project.electrical;
  if (!globalThis.window?.__NATIVE_DESKTOP__ || !bareCopperPulse(project)) return false;
  if (el.transient_backend === 'cpu') return variableCopperCandidate(project) && el.variable_copper_amg === true;
  return el.transient_backend === 'gpu' && el.quadtree_gpu === true && el.quadtree_gpu_extended === true;
}

// The solver verifies the assembled matrix and memory budget independently.
export function schurBorderForProject(project) {
  if (!fixedTreeCoefficients(project)) return 0;
  if (project.ecu?.enabled === true) return 1; // STEP keeps the wall partitions in the main block.
  if (!['metal', 'plastic'].includes(project.environment?.mode)) return 0;
  return project.heatsinkBlocks?.some(block => block.dynamic && block.pads?.length) ? 0 : 3;
}

// Consent belongs to a live checkbox and the currently loaded board. It is
// deliberately never obtained from saved input, restored state or a result.
export function bindStageArchiveOption(checkbox, currentProject) {
  let owner = null;
  let files = null;
  function clear() {
    owner = files = null;
    checkbox.checked = false;
  }
  function selected() {
    if (owner !== currentProject() || owner?.files !== files || !checkbox.checked) clear();
    return checkbox.checked;
  }
  clear();
  checkbox.addEventListener('change', () => {
    if (!checkbox.checked) return clear();
    owner = currentProject();
    files = owner.files;
  });
  return { selected, clear };
}

export function renderStageArchive(target, archive) {
  const path = typeof archive?.path === 'string' ? archive.path.trim() : '';
  const warnings = Array.isArray(archive?.warnings) ? archive.warnings.filter(x => typeof x === 'string' && x) : [];
  const count = Array.isArray(archive?.stages) ? archive.stages.length : 0;
  target.hidden = !archive;
  target.textContent = !archive ? '' : [
    path && `本机测试存档 · ${path}`,
    count > 0 && `已保存 ${count} 个阶段`,
    (warnings.length || !path) && `测试数据未完整保存 · ${warnings.join(' / ') || '未返回存档路径'}`,
  ].filter(Boolean).join('\n');
}

export function sourcePatchCandidate(project, action = project.electrical?.action) {
  const el = project.electrical;
  return Boolean(globalThis.window?.__NATIVE_DESKTOP__ && el?.enabled === true
    && ['coupled', 'ampacity'].includes(action) && el.thermal_mode === 'smart'
    && project.runMode === 'steady' && Array.isArray(project.files) && project.files.length
    && (project.environment?.mode ?? 'bare') === 'bare' && !project.ecu?.enabled
    && !project.heatsinkBlocks?.length && !el.additional_networks?.length);
}

export function highLossCandidate(project, action = project.electrical?.action, el = project.electrical) {
  return Boolean(action === 'coupled' && el?.thermal_mode === 'smart'
    && ['pulse', 'steady'].includes(project.runMode) && (el.transient_backend ?? 'cpu') === 'cpu'
    && Array.isArray(project.files) && project.files.length && (el.adaptive_mesh?.max_level ?? 2) >= 1
    && !(el.adaptive_mesh?.source_patch_detail === true && sourcePatchCandidate(project, action)));
}

export function netCoarsenCandidate(project, action = project.electrical?.action, el = project.electrical) {
  const mesh = el?.adaptive_mesh;
  return Boolean(globalThis.window?.__NATIVE_DESKTOP__ && el?.enabled === true
    && action === 'coupled' && el.thermal_mode === 'smart' && (el.transient_backend ?? 'cpu') === 'cpu'
    && ['steady', 'pulse'].includes(project.runMode) && Array.isArray(project.files) && project.files.length
    && (mesh?.max_level ?? 2) === 2 && (mesh?.max_extra_level ?? 2) === 2
    && !project.ecu?.enabled && !project.electrical?.adaptive_mesh?.via_refine_indices?.length
    && mesh?.load_focus !== true && mesh?.balanced_focus !== true && mesh?.source_patch_detail !== true);
}

export function netCoarsenResultLabel(status) {
  if (!status || typeof status.active !== 'boolean') return '';
  const reason = typeof status.reason === 'string' ? status.reason.trim() : '';
  if (!status.active) return ['沿用原网格', reason].filter(Boolean).join(' · ');
  const count = n => Number.isInteger(n) && n >= 0 ? n.toLocaleString('zh-CN') : '';
  const before = count(status.before_leaves), after = count(status.after_leaves);
  const groups = count(status.merged_groups);
  return ['已合并', before && after && `平面叶格 ${before} → ${after}`, groups && `${groups} 组`, reason]
    .filter(Boolean).join(' · ');
}

export function highLossResultLabel(status) {
  if (!status || typeof status.active !== 'boolean') return '';
  const reason = typeof status.reason === 'string' ? status.reason.trim() : '';
  if (!status.active) return reason ? `未启用 · ${reason}` : '未启用，沿用原网格';
  return ['已启用',
    Number.isInteger(status.networks) && `${status.networks} 路电网`,
    Number.isInteger(status.power_pixels) && `${status.power_pixels.toLocaleString('zh-CN')} 个高铜耗像素`,
    Number.isInteger(status.protected_cells) && `保护 ${status.protected_cells.toLocaleString('zh-CN')} 个基础格`,
    reason,
  ].filter(Boolean).join(' · ');
}

export function sourceEdgeResultLabel(status) {
  if (!status || typeof status.active !== 'boolean') return '';
  if (!status.active) return (typeof status.reason === 'string' && status.reason.trim()) || '沿用原网格';
  const count = Number.isInteger(status.promoted_cells) && status.promoted_cells >= 0
    ? `${status.promoted_cells.toLocaleString('zh-CN')} 个基础格` : '';
  const positive = n => Number.isFinite(n) && n > 0;
  if (status.method === 'overlap') {
    const pitch = status.pitch_mm;
    const steps = Array.isArray(pitch) && pitch.length === 2 && pitch.every(positive)
      ? pitch : [status.step_mm].filter(positive);
    const size = [...new Set(steps.map(mm => +(mm * 1000).toFixed(3)))].join(' × ');
    return [`按面积交叠补细 ${count}`.trim(), size && `小格 ${size} μm`, '原图分辨率不变'].filter(Boolean).join(' · ');
  }
  return positive(status.native_mm) ? `${count}细化至 ${+(1000 * status.native_mm).toFixed(2)} μm` : '已启用';
}

export function sourcePatchResultLabel(status) {
  if (!status || typeof status !== 'object') return '';
  const reason = typeof status.reason === 'string' ? status.reason.trim() : '';
  const positive = value => Number.isFinite(value) && value > 0;
  const pitch = positive(status.native_mm) ? `${+(status.native_mm * 1000).toFixed(3)} μm` : '';
  const scale = positive(status.scale) ? `${status.scale}×` : '';
  const resolution = pitch && scale ? `${pitch}（${scale}）` : pitch || scale;
  const details = [
    resolution,
    positive(status.sampled_mm2) && `${+status.sampled_mm2.toFixed(3)} mm²`,
    positive(status.leaves) && `${status.leaves.toLocaleString('zh-CN')} 个叶元`,
    positive(status.halo) && `${status.halo} 圈缓冲`,
  ].filter(Boolean);
  if (status.active === true) return ['已启用', ...details, reason].filter(Boolean).join(' · ');
  return [reason ? '已回退' : '沿用原网格', reason, details.length && `候选网格 ${details.join(' · ')}`]
    .filter(Boolean).join(' · ');
}

// Called for the submitted solve only. Probes and geometry previews never wait.
export function configureMeshReview(project, electrical, native, saveStageData = false) {
  if (!native || electrical?.action !== 'coupled' || !['steady', 'pulse'].includes(project.runMode)
      || !['smart', 'region'].includes(electrical.thermal_mode)) return false;
  if (project.electrical.pause_after_mesh === true) electrical.pause_after_mesh = true;
  // Never read the archive opt-in from imported or recovered project data.
  if (saveStageData === true) {
    electrical.save_stage_data = true;
    if (electrical.adaptive_mesh?.source_patch_detail) delete electrical.adaptive_mesh.source_patch_detail;
  }
  return true;
}

// Legacy full-order searches predate ROM metadata. When supplied, the
// solver's final two-sided verification is required before publishing an ampere limit.
export function reportableAmpacity(amp) {
  return amp?.status === 'bracketed' && Number.isFinite(amp.allowable_A)
    && (!amp.thermal_rom || amp.thermal_rom.verified_bounds === true);
}

// Use the actual CPU and mesh settings after applying solver policy. Source
// P(T) and electrical resistivity can change loads on a fixed thermal matrix.
export function electricalRomEligible(project, electrical, native) {
  if (!native || !project.electrical?.enabled || !['coupled', 'ampacity'].includes(electrical?.action)
      || (electrical.action === 'ampacity' && project.electrical.action !== 'ampacity')
      || (project.electrical.solver_policy !== 'auto_fast' && project.electrical.transient_backend === 'gpu')
      || electrical.transient_backend !== 'cpu' || electrical.auto_cudss
      || !['steady', 'pulse'].includes(project.runMode) || project.ecu?.enabled
      || !fixedTreeCoefficients(project)) return false;
  const mode = electrical.thermal_mode ?? 'legacy';
  if (mode === 'legacy') return !project.submodel?.enabled && !electrical.adaptive_mesh?.enabled;
  if (mode === 'board' || mode === 'full_fine') return true;
  return mode === 'smart' && project.hybrid_primary !== false
    && !['amgx', 'cudss'].includes(electrical.mixed_backend || project.mixed_backend)
    && (project.environment?.mode ?? 'bare') === 'bare' && !Object.keys(project.packagePaths || {}).length
    && !project.heatsinkBlocks?.some(block => block.dynamic)
    && !electrical.save_stage_data && !electrical.via_history_indices?.length
    && !(electrical.action === 'coupled' && project.runMode === 'pulse' && electrical.auto_time_step && electrical.reject_over_target);
}

// Apply run-only options after port validation, backend selection, and any
// requested per-via recording. Mesh previews and recommendation probes skip this.
export function configureElectricalRun(project, electrical, native, saveStageData = false) {
  const review = configureMeshReview(project, electrical, native, saveStageData);
  if (project.electrical?.thermal_rom?.enabled === true && electricalRomEligible(project, electrical, native)) {
    electrical.thermal_rom = { enabled: true };
  }
  return review;
}

/**
 * Build solver-ready `electrical` object and validate physical electrode rules.
 */
export function buildElectricalPayload(project, actionOverride = null, portsOverride = null, selectedIndex = 0) {
  const el = normalizeElectrical(project?.electrical);
  const action = actionOverride || el.action || 'coupled';
  const limits = {};
  if (action === 'coupled' || action === 'ampacity') {
    for (const field of Object.keys(electricalLimits)) {
      const value = readElectricalLimit(el[field], field);
      if (value !== null) limits[field] = value;
    }
  }
  const hasGerber = Array.isArray(project?.files) && project.files.length > 0;
  if (action === 'ampacity' && el.additional_networks.length) {
    if (!el.search.fixed_ratio) throw Error('多网络反推请先勾选固定比例联合反推');
    if ([el, ...el.additional_networks].some(n => n.current_A == null))
      throw Error('多网络反推需明确各路标称电流');
    if (el.additional_networks.some(n => el.search.max_A/el.current_A*n.current_A > 1e6))
      throw Error('按固定比例换算后某路超过电流上限，请降低首路搜索上界');
  }
  if (action !== 'pick') validateProfiles(project, el, action);
  const target = action === 'pick' ? activeNetwork(el, selectedIndex) : el;
  const out = {
    enabled: true,
    action,
    ...solverNetwork(project, target, action, portsOverride),
    pixel_mm: Number(el.pixel_mm || 0.1),
    cell_mm: Math.max(Number(el.pixel_mm || 0.1), Number(el.cell_mm || 0.2)),
    maps: el.maps !== false,
    rho_ohm_m: Number(el.rho_ohm_m || 1.724e-8),
    reference_C: Number(el.reference_C ?? 20),
    alpha_per_K: Number(el.alpha_per_K ?? 0.00393),
    event_locator: el.event_mode || 'engineering',
    ...limits,
  };
  if (action !== 'pick' && el.additional_networks.length) {
    out.additional_networks = el.additional_networks.map(net => ({
      name: net.name, ...solverNetwork(project, net, action)
    }));
  }

  if (['coupled', 'ampacity'].includes(action)) {
    out.transient_backend = el.transient_backend;
    const mode = el.thermal_mode;
    const desktop = globalThis.window?.__NATIVE_DESKTOP__;
    const caps = globalThis.window?.__SOLVER_CAPS__;
    // Reverse-current mixed mesh uses a distinct GPU route. Preserve the
    // saved AMGX preference without enabling unsupported legacy-quadtree
    // transient flags, or silently switching it to cuDSS.
    if (desktop && mode === 'smart' && action === 'ampacity'
        && project.hybrid_primary !== false && !project.mixed_backend
        && el.transient_backend === 'gpu' && el.quadtree_gpu === true
        && el.quadtree_gpu_extended === true && el.quadtree_amgx === true) {
      if (caps?.amgx === true) {
        out.mixed_backend = 'amgx';
        out.amgx_reuse = 'resetup';
        if (el.large_board_amgx === true) out.large_board_amgx = true;
      } else {
        out.mixed_backend = 'auto';
        out.transient_backend = 'cpu';
        out.gpu_route_reason = 'ampacity_amgx_not_ready';
      }
    }
    if (desktop && mode === 'smart' && action === 'coupled' && ['pulse', 'steady'].includes(project.runMode)
        && caps?.large_board_cpu === true && el.large_board_cpu && !el.cpu_opt_out?.includes('fast_pulse_cpu')) {
      out.large_board_cpu = true;
      if (el.cpu_opt_out?.includes('cpu_chebyshev')) out.cpu_chebyshev = false;
      if (el.cpu_opt_out?.includes('bordered_amg_cpu')) out.bordered_amg_cpu = false;
    }
    if (mode === 'smart' && action === 'coupled' && project.runMode === 'pulse') {
      if (el.auto_time_step) out.auto_time_step = true;
      if (el.auto_time_step && el.reject_over_target && el.transient_backend === 'cpu')
        out.reject_over_target = true;
      if (desktop && el.auto_time_step && el.fast_auto_step && !el.reject_over_target && el.transient_backend === 'cpu') {
        out.fast_auto_step = true;
        if (el.quick_estimate) out.quick_estimate = true;
      }
      if (globalThis.window?.__NATIVE_DESKTOP__ && el.fast_pulse_cpu && el.transient_backend === 'cpu') {
        out.fast_pulse_cpu = true;
        if (el.variable_copper_amg && variableCopperCandidate(project)) out.variable_copper_amg = true;
        if (el.bordered_amg_cpu && schurBorderForProject(project)) out.bordered_amg_cpu = true;
        if (el.cpu_chebyshev) out.cpu_chebyshev = true;
        if (el.krylov_history && out.bordered_amg_cpu && out.cpu_chebyshev && schurBorderForProject(project) === 3)
          out.krylov_history = true;
        if (el.fast_pulse_reference && !out.variable_copper_amg && !el.additional_networks.length && !project.sources?.length)
          out.fast_pulse_reference = true;
      }
      if (globalThis.window?.__NATIVE_DESKTOP__ && el.quadtree_gpu && el.transient_backend === 'gpu') {
        if (el.quadtree_amgx && globalThis.window.__SOLVER_CAPS__?.amgx !== true) {
          // A saved AMGX choice must not silently invoke the other GPU library.
          // Preserve the preference in the project, downgrade this solve only.
          out.transient_backend = 'cpu';
        } else {
          out.quadtree_gpu = true;
          if (el.quadtree_gpu_extended) out.quadtree_gpu_extended = true;
          if (el.quadtree_amgx) {
            out.quadtree_amgx = true;
            out.amgx_reuse = 'resetup';
            if (el.large_board_amgx) out.large_board_amgx = true;
          }
        }
        if (el.gpu_cpu_fallback && fixedTreeCoefficients(project)) {
          out.fast_pulse_cpu = true;
          if (el.cpu_chebyshev) out.cpu_chebyshev = true;
        }
      }
      if (el.reuse_thermal_pattern && pulseReuseCandidate(project) && (!el.quadtree_amgx || out.quadtree_amgx)) {
        out.reuse_thermal_pattern = true;
        if (out.quadtree_gpu_extended) {
          if (!out.quadtree_amgx) out.cudss_refine_reuse = true;
          out.cache_gpu_symmetry = true;
        }
      }
    }
    if (mode !== 'legacy') out.thermal_mode = mode;
    if (mode === 'smart' || mode === 'region' || (mode === 'legacy' && el.adaptive_mesh.enabled)) {
      out.adaptive_mesh = { ...el.adaptive_mesh, enabled: true };
      if (!highLossCandidate(project, action, el)) delete out.adaptive_mesh.protect_high_loss;
      const steadyFocus = project.runMode === 'steady' && hasGerber && globalThis.window?.__NATIVE_DESKTOP__;
      if (mode !== 'smart' || action !== 'coupled' || (!steadyFocus &&
          (project.runMode !== 'pulse' || (out.transient_backend === 'gpu' && !out.quadtree_gpu_extended))))
        delete out.adaptive_mesh.load_focus;
      if (!out.adaptive_mesh.load_focus || !desktop || !hasGerber || el.transient_backend !== 'cpu')
        delete out.adaptive_mesh.balanced_focus;
      if (!globalThis.window?.__NATIVE_DESKTOP__ || !hasGerber || mode === 'legacy')
        delete out.adaptive_mesh.source_edge_detail;
      if (!sourcePatchCandidate(project, action)) delete out.adaptive_mesh.source_patch_detail;
      if (!netCoarsenCandidate(project, action, el)) delete out.adaptive_mesh.net_coarsen;
      // Native acceleration is available only along the iterative path.
      // Never change the ordinary auto/direct policy for other requests.
      if ((out.fast_pulse_cpu && el.solver_policy === 'manual') || out.quadtree_gpu)
        out.adaptive_mesh.solver = 'cg';
      if (desktop && el.enabled && el.solver_policy === 'auto_fast' && mode === 'smart' && action === 'coupled'
          && ['steady','pulse'].includes(project.runMode) && out.transient_backend === 'cpu'
          && out.adaptive_mesh.solver === 'auto') {
        out.solver_policy = 'auto_fast';
        if (caps?.cudss === true && project.electrical.auto_cudss === true) out.auto_cudss = true;
      }
    }
    if (mode === 'full_fine') {
      if (!Number.isFinite(el.fine_cell_mm) || el.fine_cell_mm < 0.1 || el.fine_cell_mm > 10) throw Error('整板精算步长须为 0.1–10 mm');
      out.fine_cell_mm = el.fine_cell_mm;
    }
    if (mode === 'region') {
      const [x, y, w, h] = el.region_mm || [];
      if (![x, y, w, h].every(Number.isFinite) || w <= 0 || h <= 0 || x < w / 2 || y < h / 2 ||
          x + w / 2 > project.w + 1e-9 || y + h / 2 > project.h + 1e-9) throw Error('请输入板内加密矩形的中心坐标和正宽高（mm）');
      out.region_mm = el.region_mm;
    }
  }
  if (action === 'dc') {
    out.temperature_C = Number(el.temperature_C ?? project.ambient ?? 25);
  }
  if (action === 'ampacity') {
    out.search = {
      ...(el.search?.response_model && { response_model: true }),
      ...(el.additional_networks.length && { fixed_ratio: true }),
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
  const nets = electrical.networks || [];
  if (nets.length) {
    rows.push(['[Networks]', 'name', 'current_A', 'copper_W', 'drop_mV', 'max_drop_mV', 'effective_mOhm']);
    for (const n of nets) rows.push(['network', n.name, n.current_A, n.copper_W, n.drop_mV, n.max_drop_mV, n.effective_mOhm]);
    rows.push([], ['[Ports]', 'network_name', 'name', 'current_A', 'potential_mV', 'drop_mV']);
    for (const n of nets) for (const p of n.ports || []) {
      rows.push(['port', n.name, p.name, p.current_A, p.potential_mV, p.drop_mV]);
    }
    rows.push([]);
  } else if (Array.isArray(electrical.ports) && electrical.ports.length > 0) {
    rows.push(['[Ports]', 'name', 'current_A', 'potential_mV', 'drop_mV']);
    for (const p of electrical.ports) {
      rows.push(['port', p.name, p.current_A, p.potential_mV, p.drop_mV]);
    }
    rows.push([]);
  }
  if (Array.isArray(electrical.vias) && electrical.vias.length > 0) {
    const profiles = ['board_layer_C','barrel_layer_C','barrel_mid_C','barrel_mean_C','barrel_peak_C','barrel_peak_fraction','rim_contact','segment_W'];
    rows.push(['[Vias]', 'via_index', 'x_mm', 'y_mm', 'peak_A', 'peak_A_mm2', 'copper_W', 'segments_A', 'layer_C', 'network_name', 'sample_s', ...profiles]);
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
        (v.layer_C || []).map((x) => Number.isFinite(x) ? x.toFixed(2) : '').join(';'),
        v.network_name, v.sample_s ?? electrical.sample_s, ...profiles.map(key => (v[key] || []).join(';')),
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
  const rails = amp?.fixed_ratio ? amp.networks :
    nets.length ? nets : electrical.current_profile?.length ? [electrical] : [];
  if (rails?.some(n => n.current_profile?.length)) {
    rows.push(['[CurrentProfiles]', 'name', 'rated_A', 'time_s', 'scale', 'sample_s', 'current_A']);
    for (const n of rails) for (const p of n.current_profile?.length ? n.current_profile : [{time_s:0,scale:1}])
      rows.push(['profile', n.name, n.rated_A, p.time_s, p.scale, n.sample_s, n.rated_A * p.scale]);
    rows.push([]);
  }
  if (amp?.fixed_ratio) {
    rows.push(['[FixedRatioAmpacity]', 'name', 'rated_A', 'ratio', 'lower_A', 'upper_A', 'allowable_A']);
    const reportAllowed = !amp.thermal_rom || reportableAmpacity(amp);
    for (const n of rails) rows.push(['network', n.name, n.rated_A, n.ratio, n.lower_A, n.upper_A,
      reportAllowed ? n.allowable_A : null]);
    rows.push([]);
  }
  if (amp && Array.isArray(amp.trials) && amp.trials.length > 0) {
    const hasMethod = amp.trials.some(t => t.method === 'full' || t.method === 'reduced');
    rows.push(['[AmpacityTrials]', 'current_A', 'resolved', 'exceeded', 'peak_C', 'limit_C', 'max_drop_mV', 'status',
      ...(hasMethod ? ['method'] : [])]);
    for (const t of amp.trials) {
      rows.push(['trial', t.current_A, t.resolved, t.exceeded, t.peak_C, t.limit_C, t.max_drop_mV, t.status,
        ...(hasMethod ? [t.method] : [])]);
    }
    rows.push([]);
  }
  const findings = nets.length ? nets.flatMap(n => (n.diagnostics?.findings || []).map(f =>
    ({ ...f, network_name: n.name }))) : electrical.diagnostics?.findings;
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
      'co_causes', 'network_name',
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
        (f.co_causes || []).join(';'), f.network_name,
      ]);
    }
  }
  return '\uFEFF' + rows.map((r) => r.map(csvCell).join(',')).join('\r\n');
}

