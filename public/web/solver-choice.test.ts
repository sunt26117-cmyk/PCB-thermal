import assert from 'node:assert/strict';
import test from 'node:test';
import { migrateProjectV061 } from './physics-utils.js';
import { buildElectricalPayload, createDefaultElectrical, serializeElectricalConfig, setCpuOption, sourceEdgeResultLabel } from './electrical-utils.js';
import { adaptiveFallbackLabel, adaptiveResultSolver, adaptiveSolverLabel, actualAmgRoute, actualAmgSmoother, autoTimeStepLabel,
  completedSolverReport, directBudgetLabel, mixedRoute, picardStepLabel, progressCgLabel,
  actualTransientBackend, amgxHint, desktopHardwareLabel, effectiveSolverProject, gpuEnclosureHint, largeCpuHint,
  formatSolverProbe, isSolverProbe, progressGpuSolverLabel, recommendSolver,
  selectTransientBackend, solverProbeAvailability, solverSettingsSnapshot, updateSolverSettings,
  solverRouteLabel, supportsSolverPolicy, smartMeshDiagnostics,
  enclosureUpgradeHint, largeSchurBorder, variableEnclosureBorder } from './solver-choice.js';

test('actual AMGCL smoothing uses hierarchy results, not the requested option', () => {
  const requested = { calls: 3, chebyshev: true };
  const built = { ...requested, chebyshev_setups: 1 };
  const fallback = { ...requested, chebyshev_fallback: 'older DLL' };
  assert.equal(actualAmgSmoother([requested]), '');
  assert.equal(actualAmgSmoother([built]), '二阶切比雪夫');
  assert.equal(actualAmgSmoother([fallback]), '已回退默认平滑器');
  assert.equal(actualAmgSmoother([{ ...built, calls: 0 }, fallback]), '已回退默认平滑器');
  assert.equal(actualAmgSmoother([{ ...built, chebyshev_fallback: 'hierarchy rejected' }]),
    '二阶切比雪夫，部分建层回退默认平滑器');
  assert.equal(actualAmgSmoother([built, fallback]), '二阶切比雪夫，部分建层回退默认平滑器');
});

const caps = { amgcl: true, cudss: true, cpus: 8 };

test('only a pending quadtree CG solve can report a preconditioner in preparation', () => {
  const initial = { thermal_mesh:'quadtree', adaptive_solver:'cg', phase_id:'pre_steady' };
  assert.match(adaptiveSolverLabel(initial), /准备中/);
  const archived = { ...initial, phase_id:'report', status:'done', cg_iterations:1339,
    cg_residual_W:1e-13, direct_est_mb:5412.8, direct_budget_mb:3465.8 };
  for (const adaptive_solver of ['cg', 'superlu', 'pardiso', 'amgcl', 'unrecognized']) {
    assert.doesNotMatch(adaptiveSolverLabel({...archived, adaptive_solver}), /准备中|SuperLU|PARDISO|AMGCL/);
  }
  assert.equal(directBudgetLabel(archived), '直接法估算 5412.8 MiB / 预算 3465.8 MiB');
  assert.match(progressCgLabel(archived), /末次记录.*1339 次.*最近残差 1.00e-13 W/);
  assert.equal(progressCgLabel({...archived, adaptive_solver:'direct'}), '');
  assert.equal(progressCgLabel({...archived, thermal_mesh:'mixed'}), '');
  assert.equal(directBudgetLabel({...archived, thermal_mesh:'mixed'}), '');
});

test('completed board diagnostics use phase totals and measured threads without adding probes or local reviews', () => {
  const native_amg = { calls:328, steady_calls:28, steady_team_samples:28, steady_min_observed_threads:4,
    main_team_samples:300, main_min_observed_threads:2, main_amg_threads:2, threads:8 };
  const acceleration = { cpu_calls:300, cpu_probe_native_calls:5, cpu_probe_min_threads:8, cpu_probe_team_samples:5 };
  const transient = { native_amg, acceleration, cg_iterations:5892, cg_max_residual_W:2e-12, cpu_linear_s:152.3 };
  const result = {
    electrical:{ thermal_mesh:'quadtree', cg_iterations:808, cg_max_residual_W:3e-11, native_amg,
      performance:{ trials:[{native_amg, acceleration, load_s:31.12, load_calls:350}] } },
    nonlinear_log:{ transient },
    mixed_mesh:{ active:false, reason:'金属化槽壁' },
    auto_hybrid:{ windows:[{ backend:{thermal:{actual:'superlu'}} }] },
  };
  const report = completedSolverReport(result)!;
  assert.match(report.backend, /四叉树.*CPU.*越限探测原生求解 5 次.*最低 8 线程/);
  assert.match(report.detail[0], /稳态参考 AMGCL 28 次.*最低 4 线程.*主瞬态.*最低 2 线程.*AMGCL 2 线程.*300 次/);
  assert.equal(report.detail[1], '稳态参考 CG 累计 808 次，最大残差 3.00e-11 W');
  assert.equal(report.detail[2], '瞬态主步 CG 累计 5892 次，最大残差 2.00e-12 W');
  assert.match(report.detail[3], /31.12 s.*350 次/);
  assert.match(report.detail[4], /主步 CPU 线性求解 152.30 s/);
  assert.match(report.detail[5], /混合网格回退原因 金属化槽壁/);
  assert.doesNotMatch(JSON.stringify(report), /准备中|SuperLU|328 次|183.42 s/);
  assert.equal((report.detail.join().match(/AMGCL 28 次/g) || []).length, 1);
  // No aliasing between a completed report and a subsequent run.
  transient.cg_iterations = 22;
  assert.match(report.detail[2], /5892 次/);
});

test('completed pure thermal fallback uses the reported solver of the accepted mesh', () => {
  const adaptive_mesh = {mode:'quadtree', solver:'direct'};
  const mixed_mesh = {active:false, reason:'混合网格校验失败'};
  const quad = completedSolverReport({adaptive_mesh, mixed_mesh,
    window_decision:{reason:'整板四叉树通过检查'}})!;
  assert.equal(quad.backend, '整板四叉树 · CPU · 直接法');
  assert.deepEqual(quad.detail, ['混合网格回退原因 混合网格校验失败', '整板四叉树通过检查']);
  const fine = completedSolverReport({adaptive_mesh:{mode:'full_fine'}, mixed_mesh,
    window_decision:{reason:'四叉树加密过密'}})!;
  assert.equal(fine.backend, '整板规则细网格 · CPU 稀疏直接法');
  assert.match(fine.detail.join(' · '), /混合网格校验失败.*四叉树加密过密/);
});

test('mixed board diagnostics report heat and electrical methods without a quadtree label', () => {
  const thermal = { actual:'pardiso', calls_by_backend:{amgx:2,pardiso:5} };
  const board = { mixed_mesh:{active:true, backend:{thermal, electric:{actual:'superlu'}}} };
  const report = completedSolverReport(board)!;
  assert.match(report.backend, /整板混合网格.*热 · NVIDIA AMGX FP64 2 次、MKL PARDISO 5 次.*电 · SuperLU/);
  assert.deepEqual(report.detail, []);
  assert.equal(mixedRoute({ mixed_mesh:{...board.mixed_mesh,active:false} }), '');
  assert.equal(completedSolverReport({auto_hybrid:{windows:[board]}}), null);
  const mixed = { thermal_mesh:'mixed', actual_backend:'gpu', adaptive_solver:'amgx' };
  assert.equal(progressGpuSolverLabel(mixed), 'NVIDIA AMGX FP64');
  for (const adaptive_solver of ['superlu', 'pardiso', 'cg', 'pyamg', 'amgcl', 'cudss', 'amgx']) {
    const label = adaptiveSolverLabel({...mixed, adaptive_solver});
    assert.ok(label);
    assert.doesNotMatch(label, /准备中|四叉树/);
  }
});

test('mixed progress separates mesh counts and measured PCG teams from configuration', () => {
  const run = {actual:'amgcl', calls:10, iterations:50, warm_starts:4,
    amgcl:{team_source:'preconditioner', min_observed_threads:2, threads:8, team_samples:7}};
  const report = completedSolverReport({mixed_mesh:{active:true, thermal_xy_tri:380, thermal_xy_quad:162,
    geometry:{plated_slots:3}, backend:{thermal:run, electric:{actual:'superlu',calls:5}}}})!;
  assert.match(report.detail[0], /三角形 380.*四边形 162.*槽壁 3/);
  assert.match(report.detail[1], /CG 累计 50.*热启动 4.*最少 2 线程.*7 次采样/);
  assert.doesNotMatch(report.detail.join(''), /8 线程/);
  assert.doesNotMatch(report.detail[2], /CG|线程/);
});

test('copper defect corrections are separate from accepted heat solves', () => {
  const thermal = { actual:'pardiso', calls:30, factors:5, reuses:25, frozen_reuses:25,
    frozen_corrections:44, frozen_rejections:1 };
  const details = (run: object) => completedSolverReport({mixed_mesh:{active:true,backend:{thermal:run}}})!.detail;
  assert.match(details(thermal)[0], /线性求解共 30 次.*分解 5 次.*复用 25 次/);
  assert.match(details(thermal)[1], /冻结分解复用 25 次.*残差修正 44 次.*放弃复用 1 次/);
  assert.equal(details({...thermal,frozen_reuses:0,frozen_corrections:0,frozen_rejections:0}).length,1);
  assert.equal(details({...thermal,frozen_rejections:undefined}).length,1);
  assert.match(details({...thermal,direct_budget_reason:'预计 2.5 GB，预算 2 GB',pardiso_peak_bytes:440814592})[0],
    /预算 2 GB.*符号分析.*0.441 GB/);
});

test('direct, GPU and older solver snapshots do not acquire unmeasured transient work', () => {
  const electrical = { thermal_mesh:'quadtree', cg_iterations:0, cg_max_residual_W:0 };
  const direct = completedSolverReport({electrical:{ ...electrical, adaptive_mesh:{solver:'direct'} }})!;
  assert.deepEqual(direct.detail, ['直接法']);
  const gpu = completedSolverReport({electrical:{ ...electrical,
    performance:{trials:[{acceleration:{gpu_calls:2,gpu_solver:'amgx'}}]} }})!;
  assert.match(gpu.backend, /GPU.*NVIDIA AMGX/);
  assert.deepEqual(gpu.detail, []);
  assert.deepEqual(completedSolverReport({ electrical,
    nonlinear_log:{transient:{acceleration:{gpu_calls:2,gpu_solver:'amgx'}}} }), gpu);
  assert.equal(completedSolverReport({ electrical:{thermal_mesh:'quadtree'} }), null);
  const old = completedSolverReport({ electrical:{thermal_mesh:'quadtree', cg_preconditioner:{method:'amg'}} })!;
  assert.deepEqual(old.detail, ['CG + AMG（单线程）']);
  assert.equal(completedSolverReport(null), null);
});
const quadtree = {
  mesh: 'quadtree', solver: 'cg', nodes: 655_627, nnz: 4_565_857,
  fixed_boundary: true, bordered: false, copper_variable: false,
  amgcl_budget_ok: true, budget_bytes: 2 ** 32, estimated_cg_bytes: 2 ** 29,
};
const board = { ...quadtree, mesh: 'board', solver: 'auto', nodes: 300_000 };

function project(thermal_mode = 'smart') {
  return {
    runMode: 'pulse', layers: 4, sources: [],
    electrical: { ...createDefaultElectrical(), thermal_mode, enabled: true, current_A: 20 },
  };
}

test('automatic acceleration builds a separate smart-pulse strategy and keeps manual and precision settings', () => {
  const p = { ...project(), environment: { mode: 'metal' } };
  Object.assign(p.electrical, { solver_policy: 'auto_fast', transient_backend: 'gpu', quadtree_gpu: true,
    quadtree_gpu_extended: true, quadtree_amgx: true, large_board_amgx: true,
    auto_time_step: true, fast_auto_step: true, quick_estimate: true, reject_over_target: true, event_mode: 'high',
    fast_pulse_reference: true, krylov_history: true,
    adaptive_mesh: { enabled: true, solver: 'direct', load_focus: true, balanced_focus: true } });
  const original = structuredClone(p);
  const automatic = effectiveSolverProject(p, caps);
  assert.deepEqual(p, original);
  assert.equal(automatic.electrical.transient_backend, 'cpu');
  assert.equal(automatic.electrical.fast_pulse_cpu, true);
  assert.equal(automatic.electrical.bordered_amg_cpu, true);
  for (const flag of ['quadtree_gpu', 'quadtree_gpu_extended', 'quadtree_amgx', 'large_board_amgx',
    'fast_pulse_reference', 'krylov_history', 'fast_auto_step', 'quick_estimate', 'reject_over_target']) {
    assert.equal(automatic.electrical[flag], false);
  }
  for (const key of ['auto_time_step', 'event_mode', 'thermal_mode']) {
    assert.deepEqual(automatic.electrical[key], original.electrical[key]);
  }
  assert.deepEqual(automatic.electrical.adaptive_mesh, { enabled: true, solver: 'auto', load_focus: true });
  const cpu = { ...p, electrical: { ...p.electrical, transient_backend: 'cpu' } };
  assert.equal(effectiveSolverProject(cpu, caps).electrical.reject_over_target, true);
  assert.equal(effectiveSolverProject(cpu, caps).electrical.adaptive_mesh.balanced_focus, true);
  assert.equal(effectiveSolverProject(p, {}).electrical.fast_pulse_cpu, false);
  setCpuOption(p.electrical, 'fast_pulse_cpu', false);
  assert.equal(effectiveSolverProject(p, caps).electrical.fast_pulse_cpu, false);
  assert.equal(effectiveSolverProject(p, caps).electrical.bordered_amg_cpu, false);

  p.electrical.solver_policy = 'manual';
  assert.equal(effectiveSolverProject(p, caps), p);
  assert.equal(p.electrical.quadtree_gpu, true);
  assert.equal(p.electrical.transient_backend, 'gpu');
  const fullBoard = { ...p, electrical: { ...p.electrical, solver_policy:'auto_fast', thermal_mode:'board' } };
  assert.equal(effectiveSolverProject(fullBoard, caps).electrical.transient_backend, 'auto');
});

test('automatic pulse uses the same solver as the probe without activating a saved fast clock', () => {
  const p = { ...project(), files: [{}] };
  Object.assign(p.electrical, { solver_policy: 'auto_fast', transient_backend: 'gpu', quadtree_gpu: true,
    auto_time_step: true, fast_auto_step: true, quick_estimate: true, event_mode: 'high',
    adaptive_mesh: { enabled: true, solver: 'direct', load_focus: true, balanced_focus: true, protect_high_loss: true },
    ports: [{ name: 'A', role: 'in', layer: 1, x_mm: 1, y_mm: 1, w_mm: .2, h_mm: .2 },
      { name: 'B', role: 'out', layer: 1, x_mm: 2, y_mm: 2, w_mm: .2, h_mm: .2 }] });
  const original = Object.getOwnPropertyDescriptor(globalThis, 'window');
  Object.defineProperty(globalThis, 'window', { configurable: true, value: { __NATIVE_DESKTOP__: true, __SOLVER_CAPS__: caps } });
  try {
    const payload = buildElectricalPayload(effectiveSolverProject(p, caps), 'coupled');
    assert.equal(payload.transient_backend, 'cpu');
    assert.equal(payload.fast_pulse_cpu, true);
    assert.equal(payload.adaptive_mesh.solver, 'auto');
    assert.equal(payload.solver_policy, 'auto_fast');
    assert.equal(p.electrical.adaptive_mesh.solver, 'direct');
    assert.equal(payload.auto_cudss, undefined);
    assert.equal(payload.event_locator, 'high');
    assert.equal(payload.auto_time_step, true);
    for (const flag of ['quadtree_gpu', 'fast_auto_step', 'quick_estimate', 'reject_over_target']) {
      assert.equal(payload[flag], undefined);
    }
    assert.equal(payload.adaptive_mesh.load_focus, undefined);
    assert.equal(payload.adaptive_mesh.balanced_focus, undefined);
    assert.equal(payload.adaptive_mesh.protect_high_loss, undefined);
    assert.equal(p.electrical.adaptive_mesh.protect_high_loss, true);
  } finally {
    if (original) Object.defineProperty(globalThis, 'window', original);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('smart auto plan is checked at runtime, keeps CPU-only modes and never requests GPU extensions', () => {
  const p:any = project();
  p.electrical.ports = [1, 2].map((x_mm, i) => ({ name:String(i), layer:1, role:i?'out':'in',
    x_mm, y_mm:2, w_mm:.2, h_mm:.2 }));
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable:true,
      value:{ __NATIVE_DESKTOP__:true, __SOLVER_CAPS__:caps } });
    const solve = () => buildElectricalPayload(effectiveSolverProject(p, caps));
    const payload = solve();
    assert.equal(payload.auto_cudss, true);
    assert.equal(payload.fast_pulse_cpu, true);
    for (const key of ['quadtree_gpu', 'quadtree_gpu_extended', 'quadtree_amgx', 'large_board_amgx',
      'quick_estimate','fast_auto_step','auto_time_step']) assert.equal(payload[key], undefined);
    p.environment = { mode:'metal' };
    assert.equal(solve().auto_cudss, undefined);
    assert.equal(solve().bordered_amg_cpu, true);
    p.environment = { mode:'bare' };
    p.electrical.transient_backend = 'cpu';
    assert.equal(solve().auto_cudss, undefined);
    p.electrical.transient_backend = 'auto';
    p.nonlinear = { enabled:true, copperK:{ enabled:true, level:1 } };
    assert.equal(solve().auto_cudss, undefined);
    assert.equal(solve().variable_copper_amg, true);
    p.nonlinear.copperK.level = 2;
    assert.equal(solve().variable_copper_amg, undefined);
    p.runMode = 'steady';
    assert.equal(supportsSolverPolicy(p), true);
    assert.equal(solve().solver_policy, 'auto_fast');
    assert.equal(solve().auto_cudss, undefined);
    p.files = [{}];
    p.electrical.transient_backend = 'gpu';
    p.electrical.adaptive_mesh.load_focus = true;
    assert.equal(solve().adaptive_mesh.load_focus, true);
    p.electrical.action = 'ampacity';
    assert.equal(supportsSolverPolicy(p), false);
    assert.equal(effectiveSolverProject(p, caps), p);
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'window', descriptor);
    else Reflect.deleteProperty(globalThis, 'window');
  }
  const probe = { ...quadtree, auto_plan:{ routes:['amgcl','cudss','cpu_cg'], threads:8 } };
  assert.equal(recommendSolver(project(), probe, caps).title, '多核 CPU 8 线程 → GPU · cuDSS → 常规 CPU 迭代');
  assert.equal(solverRouteLabel({ routes:['toString', '<br>', 'schur'], threads:99 }), '外壳 Schur');
  assert.equal(solverRouteLabel({ routes:['diagonal_omp', 'cpu_cg'], threads:8 }),
    '前置稳态 Jacobi 8 线程 → 常规 CPU 迭代');
});

test('automatic smart pulse enables opted-in net coarsening on CPU without activating unavailable options', () => {
  const p = { ...project(), files: [{}] };
  Object.assign(p.electrical, { solver_policy:'auto_fast', transient_backend:'gpu', quadtree_gpu:true,
    adaptive_mesh:{ net_coarsen:true, load_focus:true, balanced_focus:true, protect_high_loss:true },
    ports:[{ name:'A', role:'in', layer:1, x_mm:1, y_mm:1, w_mm:.2, h_mm:.2 },
      { name:'B', role:'out', layer:1, x_mm:2, y_mm:2, w_mm:.2, h_mm:.2 }] });
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{ __NATIVE_DESKTOP__:true } });
    const payload = buildElectricalPayload(effectiveSolverProject(p, caps));
    assert.equal(payload.transient_backend, 'cpu');
    assert.equal(payload.adaptive_mesh.net_coarsen, true);
    assert.equal(payload.adaptive_mesh.load_focus, undefined);
    assert.equal(payload.adaptive_mesh.balanced_focus, undefined);
    assert.equal(payload.adaptive_mesh.protect_high_loss, undefined);
    assert.equal(p.electrical.adaptive_mesh.load_focus, true);
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'window', descriptor);
    else Reflect.deleteProperty(globalThis, 'window');
  }
  assert.match(formatSolverProbe({ ...quadtree, net_coarsen:{ active:true, before_leaves:800, after_leaves:500, merged_groups:100 } }),
    /远处铜边网格 已合并 · 平面叶格 800 → 500 · 100 组/);
});

test('load focus is opt-in and steady runs require a desktop Gerber smart coupled solve', () => {
  const p = project();
  const el = p.electrical;
  Object.assign(el, { action:'coupled', ports:[
    { name:'A', layer:1, x_mm:1, y_mm:1, w_mm:.2, h_mm:.2 },
    { name:'B', layer:1, x_mm:2, y_mm:2, w_mm:.2, h_mm:.2 },
  ] });
  const flag = () => buildElectricalPayload(p).adaptive_mesh.load_focus;
  assert.equal(flag(), undefined);
  Object.assign(el.adaptive_mesh, {load_focus:true});
  assert.equal(flag(), true);
  el.transient_backend = 'gpu';
  assert.equal(flag(), undefined);
  el.transient_backend = 'cpu';
  p.runMode = 'steady';
  assert.equal(flag(), undefined);
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{ __NATIVE_DESKTOP__:true } });
    const board = { ...p, files:[{}] };
    assert.equal(buildElectricalPayload(board).adaptive_mesh.load_focus, true);
    assert.equal(buildElectricalPayload(board, 'ampacity').adaptive_mesh.load_focus, undefined);
    assert.equal(buildElectricalPayload(p).adaptive_mesh.load_focus, undefined);
    el.transient_backend = 'gpu'; // persisted pulse setting cannot disable a steady solve
    assert.equal(buildElectricalPayload(board).adaptive_mesh.load_focus, true);
    el.transient_backend = 'cpu';
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'window', descriptor);
    else Reflect.deleteProperty(globalThis, 'window');
  }
  p.runMode = 'pulse';
  assert.equal(flag(), true);
});

test('source edge detail is opt-in for desktop Gerber smart or region solves only', () => {
  const p = { ...project(), files:[{}], w:100, h:100, runMode:'steady' };
  const el = p.electrical;
  Object.assign(el, { action:'coupled', ports:[
    { name:'A', layer:1, x_mm:1, y_mm:1, w_mm:.2, h_mm:.2 },
    { name:'B', layer:1, x_mm:2, y_mm:2, w_mm:.2, h_mm:.2 },
  ] });
  const flag = () => buildElectricalPayload(p).adaptive_mesh?.source_edge_detail;
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{ __NATIVE_DESKTOP__:true } });
    assert.equal(flag(), undefined);
    Object.assign(el.adaptive_mesh, {source_edge_detail:'true'});
    assert.equal(flag(), undefined);
    Object.assign(el.adaptive_mesh, {source_edge_detail:true});
    assert.equal(serializeElectricalConfig(el).adaptive_mesh.source_edge_detail, true);
    assert.equal(flag(), true);
    assert.equal(buildElectricalPayload(p, 'ampacity').adaptive_mesh.source_edge_detail, true);
    assert.equal(buildElectricalPayload(p, 'dc').adaptive_mesh, undefined);
    Object.assign(el, { thermal_mode:'region', region_mm:[30,30,6,6] });
    assert.equal(flag(), true);
    Object.assign(el, { thermal_mode:'legacy' });
    el.adaptive_mesh.enabled = true;
    assert.equal(flag(), undefined);
    Object.assign(el, { thermal_mode:'smart' });
    p.files = [];
    assert.equal(flag(), undefined);
    p.files = [{}];
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{} });
    assert.equal(flag(), undefined);
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'window', descriptor);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('source edge detail reports actual overlap pitch separately from registered native pixels', () => {
  const overlap = {active:true, method:'overlap', pitch_mm:[.0625,.0625], step_mm:.0625,
    mixed_cells:12, selected_cells:36, promoted_cells:29};
  assert.equal(sourceEdgeResultLabel(overlap), '按面积交叠补细 29 个基础格 · 小格 62.5 μm · 原图分辨率不变');
  assert.match(sourceEdgeResultLabel({...overlap, pitch_mm:[.06125,.0625]}), /61.25 × 62.5 μm/);
  assert.match(sourceEdgeResultLabel({...overlap, pitch_mm:undefined}), /62.5 μm/);
  assert.equal(sourceEdgeResultLabel({active:true, native_mm:.1, promoted_cells:4}), '4 个基础格细化至 100 μm');
  assert.equal(sourceEdgeResultLabel({...overlap, active:false, reason:'内存不足'}), '内存不足');
  assert.equal(sourceEdgeResultLabel({active:false}), '沿用原网格');
  for (const invalid of [null, {}, {active:'true'}]) assert.equal(sourceEdgeResultLabel(invalid), '');
});

test('GPU extension and load focus require explicit flags on a native smart pulse', () => {
  const p = project();
  const el = p.electrical;
  Object.assign(el, { action:'coupled', transient_backend:'gpu', ports:[
    { name:'A', layer:1, x_mm:1, y_mm:1, w_mm:.2, h_mm:.2 },
    { name:'B', layer:1, x_mm:2, y_mm:2, w_mm:.2, h_mm:.2 },
  ] });
  Object.assign(el.adaptive_mesh, { load_focus:true });
  const flags = () => {
    const cfg = buildElectricalPayload(p);
    return [cfg.quadtree_gpu, cfg.quadtree_gpu_extended, cfg.adaptive_mesh.load_focus];
  };
  const off = [undefined, undefined, undefined];
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{ __NATIVE_DESKTOP__:true } });
    Object.assign(el, { quadtree_gpu_extended:true });
    assert.deepEqual(flags(), off);
    Object.assign(el, { quadtree_gpu:true, quadtree_gpu_extended:'true' });
    assert.deepEqual(flags(), [true, undefined, undefined]);
    Object.assign(el, { quadtree_gpu_extended:true });
    assert.equal(serializeElectricalConfig(el).quadtree_gpu_extended, true);
    assert.deepEqual(flags(), [true, true, true]);
    Object.assign(el, { gpu_cpu_fallback:true, cpu_chebyshev:true });
    assert.equal(buildElectricalPayload(p).fast_pulse_cpu, true);
    const variable = { ...p, nonlinear:{ enabled:true, copperK:{ enabled:true, level:1 } } };
    const request = buildElectricalPayload(variable);
    assert.equal(request.quadtree_gpu_extended, true);
    assert.equal(request.fast_pulse_cpu, undefined);
    assert.equal(request.cpu_chebyshev, undefined);
    p.runMode = 'steady';
    assert.deepEqual(flags(), off);
    p.runMode = 'pulse';
    selectTransientBackend(p, 'cpu', caps);
    selectTransientBackend(p, 'gpu', caps);
    assert.equal(el.quadtree_gpu_extended, false);
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{} });
    Object.assign(el, { quadtree_gpu:true, quadtree_gpu_extended:true });
    assert.deepEqual(flags(), off);
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'window', descriptor);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('large fixed smart pulse recommends AMGCL and does not mutate its inputs', () => {
  const p = project();
  const original = structuredClone(p);
  const plan = recommendSolver(p, { ...quadtree, solver: 'direct' }, caps);
  assert.match(plan.title, /AMGCL 8 线程/);
  assert.match(plan.reason, /二阶切比雪夫/);
  assert.deepEqual(plan.settings, {
    adaptive_solver: 'cg', transient_backend: 'cpu', fast_pulse_cpu: true,
    cpu_chebyshev: true, quadtree_gpu: false,
  });
  assert.deepEqual(p, original);
});

test('CPU selection links the eligible controls without changing mesh, time step, or unrelated experiments', () => {
  const p = { ...project(), environment: { mode: 'plastic' } };
  const el = p.electrical;
  Object.assign(el, { auto_time_step: true, reject_over_target: true, adaptive_mesh: { solver: 'direct', enabled: true } });
  const prior = structuredClone(el);
  selectTransientBackend(p, 'cpu', caps);
  assert.deepEqual(el, { ...prior, transient_backend: 'cpu', fast_pulse_cpu: true, cpu_chebyshev: true, bordered_amg_cpu: true });
  for (const backend of ['auto', 'gpu']) {
    const other = project();
    selectTransientBackend(other, backend, caps);
    assert.deepEqual(other.electrical, { ...project().electrical, transient_backend: backend });
  }
  const bare = project();
  selectTransientBackend(bare, 'cpu', caps);
  assert.equal(bare.electrical.fast_pulse_cpu, true);
  assert.equal(bare.electrical.cpu_chebyshev, true);
  assert.equal(bare.electrical.bordered_amg_cpu, false);
  const step = { ...project(), ecu: { enabled: true } };
  selectTransientBackend(step, 'cpu', caps);
  assert.equal(step.electrical.bordered_amg_cpu, true);
});

test('CPU selection skips unsupported hardware, variable coefficients, and unrelated runs', () => {
  for (const p of [
    { ...project(), runMode: 'steady' }, project('board'), project('region'),
    { ...project(), electrical: { ...project().electrical, action: 'ampacity' } },
    { ...project(), nonlinear: { enabled: true, copperK: { enabled: true } } },
    { ...project(), nonlinear: { enabled: true, autoNaturalConv: true } },
    { ...project(), environment: { mode: 'metal' }, heatsinkBlocks: [{ dynamic: true, pads: [[1]] }] },
  ]) {
    selectTransientBackend(p, 'cpu', caps);
    assert.equal(p.electrical.fast_pulse_cpu, false);
    assert.equal(p.electrical.cpu_chebyshev, false);
    assert.equal(p.electrical.bordered_amg_cpu, false);
  }
  for (const hardware of [{}, { ...caps, cpus: 7 }, { ...caps, amgcl: false }]) {
    const p = project();
    selectTransientBackend(p, 'cpu', hardware);
    assert.equal(p.electrical.fast_pulse_cpu, false);
  }
});

test('manual opt-outs survive subsequent CPU selections and estimates, GPU settings stay intact', () => {
  const p = { ...project(), environment: { mode: 'metal' } };
  const shell = { ...quadtree, bordered: true, schur_border: 3, schur_budget_ok: true };
  selectTransientBackend(p, 'cpu', caps);
  for (const key of ['cpu_chebyshev', 'bordered_amg_cpu', 'fast_pulse_cpu']) {
    setCpuOption(p.electrical, key, false);
    selectTransientBackend(p, 'auto', caps);
    selectTransientBackend(p, 'cpu', caps);
    const plan = recommendSolver(p, shell, caps);
    updateSolverSettings(p.electrical, plan.settings);
    assert.equal(p.electrical[key], false);
    assert.match(plan.reason, /手动关闭/);
    setCpuOption(p.electrical, key, true);
  }
  selectTransientBackend(p, 'gpu', caps);
  Object.assign(p.electrical, { quadtree_gpu: true, gpu_cpu_fallback: true });
  assert.deepEqual(recommendSolver(p, shell, caps).settings, {});
  assert.deepEqual(recommendSolver(p, quadtree, caps).settings, {});
});

test('variable copper is not auto-enabled, explicit opt-in survives probes, execution reports actual calls only', () => {
  const p = { ...project(), nonlinear:{enabled:true,copperK:{enabled:true,level:1}} };
  const el = p.electrical;
  const probe = { ...quadtree, copper_variable:true };
  selectTransientBackend(p,'cpu',caps);
  assert.equal(el.fast_pulse_cpu,false);
  assert.equal(el.variable_copper_amg,false);
  const plan = recommendSolver(p,probe,caps);
  assert.match(plan.reason,/手动开启/);
  assert.ok(!('variable_copper_amg' in plan.settings));
  assert.notEqual(plan.settings.fast_pulse_cpu,true);
  Object.assign(el,{fast_pulse_cpu:true,variable_copper_amg:true});
  const explicit = recommendSolver(p,probe,caps);
  assert.match(explicit.title,/温变铜多核/);
  assert.match(explicit.reason,/AMGCL 内存不足时尝试 8 线程 Jacobi PCG/);
  updateSolverSettings(el,explicit.settings);
  assert.equal(el.variable_copper_amg,true);
  assert.equal(el.fast_pulse_cpu,true);
  const run = {variable_copper:true,threads:8,calls:0};
  assert.equal(actualAmgRoute([run]),'');
  assert.match(actualAmgRoute([{...run,calls:3,actual_threads:4}]),/温变铜多核/);
  assert.doesNotMatch(actualAmgRoute([{...run,calls:3}]),/温变铜多核/);
  assert.match(actualAmgRoute([{...run,fallback:'reuse budget'}]),/温变铜多核回退常规 CPU.*预算不足/);
});

test('actual time stepping reports the accepted clock or the reason it could not run', () => {
  for (const target_K of [.01, .025]) {
    const clock = { target_K, steps:27, over_target:0 };
    assert.equal(autoTimeStepLabel({ auto_time_step:clock }), `曲率目标 ${target_K} K · 27 步 · 超目标 0 步`);
    assert.match(autoTimeStepLabel({ auto_time_step:{ ...clock, over_target:4 } }), /超目标 4 步/);
  }
  assert.equal(autoTimeStepLabel({ auto_time_step_skipped:'热边界随温度变化' }), '未启用 · 热边界随温度变化');
  for (const log of [undefined, {}, {auto_time_step:true}, {auto_time_step:{target_K:.01}}])
    assert.equal(autoTimeStepLabel(log), '');
});

test('missing thread samples must never imply a parallel solve or the requested team size', () => {
  assert.equal(adaptiveSolverLabel({ adaptive_solver:'direct' }), '直接法');
  for (const method of ['cg+amgcl','cg+amgcl+schur','cg+diagonal_omp']) {
    for (const native_threads of [undefined, null, 0, NaN, '8']) {
      assert.match(adaptiveSolverLabel({adaptive_solver:method,native_threads}), /未报告线程数/);
    }
  }
  const old = actualAmgRoute([{ threads:8, calls:3, short_calls:2, diagonal_calls:1 }]);
  assert.match(old, /AMGCL 未报告线程数.*低内存 Jacobi PCG（未报告线程数）.*短步 Jacobi PCG（未报告线程数）/);
  assert.doesNotMatch(old, /8 线程/);
  assert.equal(adaptiveResultSolver({ cg_preconditioner:{ method:'amgcl+schur', requested_threads:4 } }),
    'CG + AMGCL + Schur 补（未报告线程数）');
});

test('live and archived diagonal PCG labels distinguish the low-memory route from ordinary Jacobi', () => {
  assert.equal(adaptiveSolverLabel({ adaptive_solver: 'cg+diagonal_omp' }), '低内存 Jacobi PCG（未报告线程数）');
  assert.equal(adaptiveFallbackLabel({ adaptive_solver: 'cg+diagonal_omp', adaptive_fallback: 'budget' }), 'AMGCL 内存不足');
  assert.equal(adaptiveFallbackLabel({ adaptive_solver: 'cg+jacobi', adaptive_fallback: 'budget' }), 'AMG 内存预算不足，回退 Jacobi');
  assert.equal(adaptiveResultSolver({ cg_preconditioner: { method: 'diagonal_omp', fallback: 'budget' } }),
    '低内存 Jacobi PCG（未报告线程数） · AMGCL 内存不足');
  assert.equal(adaptiveSolverLabel({ adaptive_solver: 'cg+jacobi' }), 'CG + Jacobi（单线程）');
  assert.equal(adaptiveSolverLabel({ adaptive_solver: 'cg+amg' }), 'CG + AMG（单线程）');
  assert.match(adaptiveSolverLabel({ adaptive_solver: 'cg+amgcl', variable_copper: true }), /温变铜，未报告线程数/);
});

test('live and archived diagonal PCG reports AMGCL hierarchy rejection independently of memory pressure', () => {
  const progress = { adaptive_solver: 'cg+diagonal_omp', adaptive_fallback: 'hierarchy', native_threads: 4 };
  assert.equal(adaptiveSolverLabel(progress), 'Jacobi PCG（4 线程）');
  assert.equal(adaptiveFallbackLabel(progress), 'AMGCL 建层失败');
  assert.equal(adaptiveResultSolver({ cg_preconditioner: { method: 'diagonal_omp', fallback: 'hierarchy', threads: 4 } }),
    'Jacobi PCG（4 线程） · AMGCL 建层失败');
  const run = { calls: 0, diagonal_calls: 2, diagonal_threads: 4, diagonal_active: true };
  assert.equal(actualAmgRoute([{ ...run, fallback_code: 'hierarchy', fallback: 'AMGCL hierarchy rejected' }]),
    'Jacobi PCG（4 线程） 2 次 · AMGCL 建层失败');
  assert.match(actualAmgRoute([{ ...run, calls: 1, amg_threads: 4, hierarchy_retries: 1 }]),
    /AMGCL 4 线程.*Jacobi PCG（4 线程） 2 次.*AMGCL 建层失败/);
});

test('a successful diagonal solve retains its own count and does not imply a CPU fallback', () => {
  const run = { variable_copper: true, calls: 0, threads: 8, diagonal_calls: 5, diagonal_threads: 8,
    diagonal_active: true, fallback: 'AMGCL host budget', memory_pauses: 1 };
  const result = { cg_preconditioner: { method: 'jacobi', fallback: 'budget' },
    performance: { trials: [{ native_amg: run }] } };
  const label = adaptiveResultSolver(result);
  assert.match(label, /低内存 Jacobi PCG（8 线程） 5 次/);
  assert.match(label, /AMGCL 因内存不足暂停 1 次，恢复 0 次/);
  assert.doesNotMatch(label, /回退常规 CPU|单线程|AMGCL 8 线程/);
  const resumed = { ...run, calls: 4, actual_threads:8, diagonal_active: false, diagonal_calls: 2, fallback: null, memory_resumes: 1 };
  const mixed = actualAmgRoute([run, resumed]);
  assert.match(mixed, /AMGCL 8 线程.*4 次.*Jacobi PCG（8 线程） 7 次.*恢复 1 次/);
  assert.doesNotMatch(mixed, /回退常规 CPU/);
});

test('a requested or previously successful diagonal path cannot hide an actual CPU fallback', () => {
  const run = { variable_copper: true, calls: 0, threads: 8, diagonal_calls: 0, diagonal_threads: 8,
    diagonal_active: false, fallback: 'AMGCL reuse budget' };
  const result = adaptiveResultSolver({ cg_preconditioner: { method: 'jacobi' },
    performance: { trials: [{ native_amg: run }] } });
  assert.match(result, /Jacobi（单线程）.*温变铜多核回退常规 CPU.*预算不足/);
  assert.doesNotMatch(result, /Jacobi PCG/);
  const previous = { ...run, diagonal_calls: 6 };
  assert.match(actualAmgRoute([previous]), /Jacobi PCG.*6 次.*部分计算回退常规 CPU/);
  assert.match(actualAmgRoute([{ ...previous, diagonal_active: true }, run]), /部分计算回退常规 CPU/);
  assert.equal(adaptiveResultSolver({ adaptive_mesh: { solver: 'direct' } }), '直接法');
});

test('Schur recommendations opt into the matching CPU path only after the enclosure probe passes', () => {
  const p = { ...project(), environment: { mode: 'metal' } };
  const shell = { ...quadtree, bordered: true, schur_border: 3, schur_budget_ok: true };
  const old = structuredClone(p);
  const plan = recommendSolver(p, shell, caps);
  assert.match(plan.title, /AMGCL 8 线程.*Schur/);
  assert.equal(plan.settings.fast_pulse_cpu, true);
  assert.equal(plan.settings.bordered_amg_cpu, true);
  assert.equal(plan.settings.cpu_chebyshev, true);
  assert.equal(plan.settings.transient_backend, 'cpu');
  const prior = solverSettingsSnapshot(p.electrical, plan.settings);
  updateSolverSettings(p.electrical, plan.settings);
  assert.equal(p.electrical.adaptive_mesh.solver, 'cg');
  updateSolverSettings(p.electrical, prior);
  assert.deepEqual(p, old);
  const step = { ...p, ecu: { enabled: true } };
  assert.match(recommendSolver(step, { ...shell, schur_border: 1 }, caps).reason, /STEP/);
  assert.notEqual(recommendSolver(step, shell, caps).settings.bordered_amg_cpu, true);
  for (const overrides of [{ solver: 'direct' }, { schur_border: 0 }, { schur_border: undefined },
    { nodes: 100_002 }, { nnz: 6_000_001 }, { fixed_boundary: false }, { copper_variable: true },
    { estimated_cg_bytes: 2, budget_bytes: 1 }, { schur_budget_ok: undefined }, { amgcl_budget_ok: false }]) {
    const rejected = recommendSolver(p, { ...shell, ...overrides }, caps);
    assert.notEqual(rejected.settings.bordered_amg_cpu, true);
    assert.notEqual(rejected.settings.fast_pulse_cpu, true);
  }
  assert.notEqual(recommendSolver(p, shell, { ...caps, cpus: 7 }).settings.bordered_amg_cpu, true);
  const tight = recommendSolver(p, { ...shell, schur_budget_ok: false,
    schur_required_bytes: 2 ** 31, budget_bytes: 2 ** 30 }, caps);
  assert.match(tight.reason, /2.00 GiB.*预算 1.00 GiB/);
  assert.notEqual(tight.settings.fast_pulse_cpu, true);
  selectTransientBackend(p, 'cpu', caps);
  updateSolverSettings(p.electrical, recommendSolver(p, { ...shell, schur_budget_ok: false,
    schur_required_bytes: 2 ** 31, budget_bytes: 2 ** 30 }, caps).settings);
  assert.equal(p.electrical.fast_pulse_cpu, true);
  assert.equal(p.electrical.bordered_amg_cpu, true);
});

test('Schur results distinguish successful, partial and failed acceleration from a request', () => {
  const run = { threads: 8, schur_border: 3, calls: 0 };
  assert.equal(actualAmgRoute([run]), '');
  assert.doesNotMatch(actualAmgRoute([{ ...run, calls: 3 }]), /Schur/);
  const accepted = { ...run, calls: 4, actual_threads:8, schur_calls: 4 };
  assert.match(actualAmgRoute([accepted]), /AMGCL 8 线程.*Schur 补 4 次/);
  assert.match(actualAmgRoute([{ ...accepted, memory_pauses: 1, memory_resumes: 1 }]), /降级 1 次，恢复多核 1 次/);
  assert.match(actualAmgRoute([{ ...run, fallback: 'enclosure Schur host budget' }]), /Schur 补回退.*预算不足/);
  assert.match(actualAmgRoute([{ ...accepted, fallback: 'enclosure full residual or balance rejected' }]),
    /部分计算回退.*全矩阵残差/);
});

test('large Schur recommendations use the full enclosure budget and the board admission count', () => {
  const dual = { ...caps, cpus:2, large_board_cpu:true, block_border_cpu:false,
    cpu:{native_threads:0, threads:2, raster_threads:2} };
  const p = { ...project(), environment:{mode:'metal'} };
  selectTransientBackend(p, 'cpu', dual);
  assert.equal(p.electrical.fast_pulse_cpu, false);
  assert.equal(largeSchurBorder(p, dual), 3);
  const probe = { ...quadtree, nodes:869667, board_nodes:869664, nnz:7_000_000, bordered:true,
    schur_border:3, schur_budget_ok:true, schur_required_bytes:2**32, block_border:0 };
  const plan = recommendSolver(p, probe, dual);
  assert.match(plan.title, /大板 AMGCL 2 线程.*Schur/);
  assert.match(plan.reason, /3 个边界节点.*全矩阵残差/);
  assert.equal(plan.settings.bordered_amg_cpu, true);
  assert.equal(plan.settings.fast_pulse_cpu, undefined);
  assert.equal(plan.settings.adaptive_solver, 'cg');
  const step = { ...p, ecu:{enabled:true} };
  assert.match(recommendSolver(step, {...probe,nodes:1_100_000,schur_border:1}, dual).reason, /STEP/);
  assert.match(recommendSolver(p, {...probe,nodes:650003,board_nodes:650000}, dual).title, /大板.*Schur/);
  assert.match(recommendSolver(p, {...probe,schur_budget_ok:false,budget_bytes:2**31}, dual).reason,
    /Schur 补内存不足.*4.00 GiB.*2.00 GiB/);
  for (const override of [{solver:'direct'}, {board_nodes:649999}, {board_nodes:undefined},
    {board_nodes:869665}, {nodes:3_000_001}, {nnz:24_000_001}, {schur_border:1},
    {block_border:3}, {bordered:false}, {fixed_boundary:false}, {copper_variable:true},
    {amgcl_budget_ok:false}, {schur_budget_ok:undefined}, {schur_required_bytes:undefined},
    {schur_required_bytes:0}, {schur_required_bytes:2**32+1}]) {
    const rejected = recommendSolver(p, {...probe,...override}, dual);
    assert.doesNotMatch(rejected.title, /大板 AMGCL/);
    assert.notEqual(rejected.settings.bordered_amg_cpu, true);
  }
  const octa = {...caps,large_board_cpu:true};
  const overlap = {...probe,nodes:660003,board_nodes:660000,nnz:5_000_000};
  assert.match(recommendSolver(p, overlap, octa).title, /大板 AMGCL 8 线程.*Schur/);
  assert.doesNotMatch(recommendSolver(p, {...overlap,schur_required_bytes:2**32+1}, octa).title, /AMGCL/);
  assert.equal(largeSchurBorder({...p,heatsinkBlocks:[{dynamic:true,pads:[[1]]}]}, dual), 0);
  setCpuOption(p.electrical, 'bordered_amg_cpu', false);
  assert.equal(largeSchurBorder(p, dual), 3);
  assert.deepEqual(recommendSolver(p, probe, dual).settings, {});
});

test('fixed large enclosures advertise the transient block option only with an eligible CPU pulse', () => {
  const hw = {...caps, large_board_cpu:true, block_border_cpu:true};
  const p = { ...project(), environment:{mode:'metal'} };
  Object.assign(p.electrical, {transient_backend:'cpu', auto_time_step:true});
  const probe = { ...quadtree, nodes:869667, board_nodes:869664, nnz:7_000_000, bordered:true,
    schur_border:3, schur_budget_ok:true, schur_required_bytes:2**32, block_border:0 };
  const hint = /稳态参考.*Schur 补.*固定外壳可在瞬态切到分块预条件 PCG/;
  const plan = recommendSolver(p, probe, hw);
  assert.match(plan.reason, hint);
  assert.match(recommendSolver({...p, ecu:{enabled:true}}, {...probe, schur_border:1}, hw).reason, hint);
  assert.match(recommendSolver({...p, electrical:{...p.electrical, krylov_history:true}}, probe, hw).reason, hint);
  for (const block_border_cpu of [undefined, false, 'true']) {
    const legacy = recommendSolver(p, probe, {...hw, block_border_cpu});
    assert.doesNotMatch(legacy.reason, /分块/);
    assert.deepEqual(legacy.settings, plan.settings);
  }
  for (const change of [{auto_time_step:false}, {reject_over_target:true}, {fast_pulse_reference:true},
    {transient_backend:'auto'}, {transient_backend:'gpu'}, {quadtree_gpu:true}, {large_board_cpu:false},
    {cpu_opt_out:['bordered_amg_cpu']}, {cpu_opt_out:['fast_pulse_cpu']}]) {
    assert.doesNotMatch(recommendSolver({...p,electrical:{...p.electrical,...change}}, probe, hw).reason, hint);
  }
  for (const change of [{solver:'direct'}, {schur_budget_ok:false}, {board_nodes:649999}, {schur_border:1}]) {
    assert.doesNotMatch(recommendSolver(p, {...probe,...change}, hw).reason, hint);
  }
});

test('smart GPU pulse explains CPU enclosure fallback without changing the requested backend', () => {
  const hw = { ...caps, large_board_cpu: true };
  const bare = project();
  selectTransientBackend(bare, 'gpu', hw);
  assert.equal(gpuEnclosureHint(bare, hw), '');
  const probe = { ...quadtree, bordered: true };
  for (const enclosure of [{ ecu: { enabled: true } }, { environment: { mode: 'metal' } },
    { environment: { mode: 'plastic' } }]) {
    const p = { ...bare, ...enclosure };
    const hint = gpuEnclosureHint(p, hw);
    assert.match(hint, /GPU 求解器不支持外壳热矩阵，瞬态使用 CPU/);
    assert.match(hint, /启用大板多核.*PCB 本体达到 65 万行.*可尝试 Schur 补.*内存及残差检查/);
    const plan = recommendSolver(p, probe, hw);
    assert.equal(plan.reason, hint);
    assert.deepEqual(plan.settings, {});
    assert.doesNotMatch(gpuEnclosureHint(p, caps), /Schur/);
    const variable = { ...p, nonlinear: { enabled: true, copperK: { enabled: true } } };
    assert.doesNotMatch(gpuEnclosureHint(variable, hw), /Schur/);
  }
});

test('variable enclosures use an independent block probe on large CPU pulses only', () => {
  const hw = { ...caps, cpus:2, large_board_cpu:true, block_border_cpu:true,
    cpu:{native_threads:0, threads:2, raster_threads:2} };
  const p = { ...project(), environment:{mode:'metal'}, nonlinear:{enabled:true, autoNaturalConv:true} };
  p.electrical.transient_backend = 'cpu';
  const probe = { ...quadtree, nodes:869667, board_nodes:869664, nnz:6_100_000, bordered:true, fixed_boundary:false,
    block_border:3, block_budget_ok:true, block_required_bytes:2**31 };
  const old = structuredClone(p);
  const block = recommendSolver(p, probe, hw);
  assert.deepEqual(p, old);
  assert.match(block.title, /大板 AMGCL 2 线程.*分块预条件 PCG/);
  assert.match(block.reason, /当前完整热矩阵.*PCB.*AMGCL.*3 个边界节点.*全矩阵残差/);
  assert.doesNotMatch(block.reason + block.title, /Schur/);
  assert.equal(block.settings.bordered_amg_cpu, true);
  assert.equal(block.settings.krylov_history, undefined);
  assert.match(recommendSolver({...p, environment:{mode:'plastic'}}, probe, hw).title, /分块预条件/);
  // Cauer junction nodes and a distributed STEP wall are counted in total nodes.
  assert.match(recommendSolver(p, {...probe, nodes:869672}, hw).title, /分块预条件/);
  const step = { ...p, ecu:{enabled:true}, nonlinear:{enabled:true, copperK:{enabled:true}} };
  assert.equal(variableEnclosureBorder(step, hw), 1);
  const stepProbe = {...probe, nodes:870165, block_border:1, fixed_boundary:true, copper_variable:true};
  assert.match(recommendSolver(step, stepProbe, hw).reason, /STEP 外壳的空气节点/);
  assert.match(recommendSolver(p, {...probe, nodes:650003, board_nodes:650000}, hw).title, /分块预条件/);
  assert.match(recommendSolver(p, {...probe, nodes:650002, board_nodes:649999}, hw).reason, /PCB 本体至少 65 万行/);
  for (const change of [{nodes:650002}, {board_nodes:869665}, {board_nodes:undefined}, {nodes:3000001},
    {nnz:24000001}, {solver:'direct'},
    {block_border:1}, {block_border:undefined}, {block_budget_ok:false}, {block_budget_ok:undefined},
    {amgcl_budget_ok:false}, {block_required_bytes:undefined}, {bordered:false},
    {fixed_boundary:true}, {schur_border:3}]) {
    const rejected = recommendSolver(p, {...probe, ...change}, hw);
    assert.doesNotMatch(rejected.title, /分块预条件/);
    assert.notEqual(rejected.settings.bordered_amg_cpu, true);
  }
  assert.match(recommendSolver(p, {...probe,block_border:undefined}, hw).reason, /候选/);
  assert.match(recommendSolver(p, {...probe,block_budget_ok:false,budget_bytes:2**30}, hw).reason,
    /分块预条件内存不足.*2.00 GiB.*预算 1.00 GiB/);
  const dynamic = { ...p, heatsinkBlocks:[{dynamic:true, pads:[{}]}] };
  for (const other of [dynamic, {...p,runMode:'steady'}, ...[
    {large_board_cpu:false}, {transient_backend:'auto'}, {transient_backend:'gpu'}, {quadtree_gpu:true},
    {thermal_mode:'region'}, {action:'ampacity'}, {cpu_opt_out:['fast_pulse_cpu']},
  ].map(extra => ({...p,electrical:{...p.electrical,...extra}}))]) {
    assert.equal(variableEnclosureBorder(other, hw), 0);
    assert.doesNotMatch(recommendSolver(other, probe, hw).title, /分块预条件/);
  }
  assert.equal(variableEnclosureBorder({...p,heatsinkBlocks:[{dynamic:true,pads:[]}]}, hw), 3);
  assert.equal(variableEnclosureBorder(p, {...hw,large_board_cpu:false}), 0);
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', {
      configurable:true, value:{__NATIVE_DESKTOP__:true, __SOLVER_CAPS__:hw},
    });
    Object.assign(p.electrical, {ports:[
      {name:'A', layer:1, x_mm:1, y_mm:1, w_mm:.2, h_mm:.2},
      {name:'B', layer:1, x_mm:2, y_mm:2, w_mm:.2, h_mm:.2},
    ]});
    assert.equal(buildElectricalPayload(p).large_board_cpu, true);
    assert.notEqual(buildElectricalPayload(p).bordered_amg_cpu, false);
    setCpuOption(p.electrical, 'bordered_amg_cpu', false);
    assert.equal(buildElectricalPayload(p).bordered_amg_cpu, false);
    assert.equal(variableEnclosureBorder(p, hw), 3); // can be re-enabled by the same checkbox
    assert.deepEqual(recommendSolver(p, probe, hw).settings, {});
    setCpuOption(p.electrical, 'bordered_amg_cpu', true);
    assert.notEqual(buildElectricalPayload(p).bordered_amg_cpu, false);
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'window', descriptor);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('a DLL without the block export still supports bare boards and fixed Schur', () => {
  const variable = { ...project(), environment:{mode:'metal'}, nonlinear:{enabled:true, autoNaturalConv:true} };
  variable.electrical.transient_backend = 'cpu';
  const probe = { ...quadtree, nodes:869667, board_nodes:869664, nnz:6_100_000, bordered:true, fixed_boundary:false,
    block_border:3, block_budget_ok:true, block_required_bytes:2**31 };
  const fixed = { ...project(), environment:{mode:'metal'} };
  const schur = { ...quadtree, bordered:true, schur_border:3, schur_budget_ok:true };
  for (const block_border_cpu of [undefined, false, 'true']) {
    const hw = {...caps, large_board_cpu:true, block_border_cpu};
    const plan = recommendSolver(variable, probe, hw);
    assert.equal(variableEnclosureBorder(variable, hw), 0);
    assert.match(plan.reason, /外壳分块求解接口.*最新版/);
    assert.doesNotMatch(plan.title, /分块预条件/);
    assert.notEqual(plan.settings.bordered_amg_cpu, true);
    assert.equal(enclosureUpgradeHint(fixed, hw), '');
    assert.match(recommendSolver(fixed, schur, hw).title, /Schur 补/);
    assert.match(recommendSolver(project(), {...quadtree, nodes:869664, board_nodes:869664, nnz:6_013_702}, hw).title, /大板 AMGCL/);
  }
});

test('block results use accepted calls and independent main-step samples', () => {
  assert.match(adaptiveSolverLabel({adaptive_solver:'cg+amgcl+block',native_threads:4}), /分块预条件 PCG.*4 线程/);
  assert.match(adaptiveResultSolver({cg_preconditioner:{method:'amgcl+block'}}), /分块预条件 PCG.*未报告线程数/);
  const run = {block_border:3, calls:5, block_calls:5, steady_calls:2, threads:8,
    team_source:'preconditioner', steady_team_samples:2, steady_min_observed_threads:4,
    amg_threads:4, main_team_samples:3, main_min_observed_threads:2, main_amg_threads:2};
  const label = actualAmgRoute([run]);
  assert.match(label, /稳态参考 AMGCL 分块预条件 PCG 2 次.*最低 4 线程.*主瞬态.*最低 2 线程.*AMGCL 2 线程.*分块预条件 PCG 3 次/);
  assert.doesNotMatch(label, /Schur/);
  assert.doesNotMatch(actualAmgRoute([{...run, block_calls:2}]), /主瞬态.*分块预条件/);
  assert.doesNotMatch(actualAmgRoute([{...run, block_calls:undefined}]), /分块预条件/);
  assert.match(actualAmgRoute([{...run,main_team_samples:0}]), /主瞬态.*未测到线程样本.*AMGCL 未报告线程数/);
  const failure = {block_border:1, calls:0, fallback:'enclosure block or operator size unsupported'};
  assert.match(actualAmgRoute([failure]), /分块预条件 PCG 回退常规 CPU.*外壳节点数/);
  assert.match(actualAmgRoute([{...run,fallback:'AMGCL solve rejected (-6)'}]), /部分计算回退.*真实残差/);
});

test('fixed enclosures separate steady Schur from transient block counts and sampled threads', () => {
  const run = {fixed_block:true, steady_schur_border:3, block_border:3,
    calls:19, steady_calls:16, schur_calls:16, block_calls:3, threads:8,
    steady_team_samples:16, steady_min_observed_threads:4,
    main_team_samples:3, main_min_observed_threads:2, main_amg_threads:2};
  for (const [border, count] of [[1, 3], [3, 324]]) {
    const native_amg = {...run, block_border:border, steady_schur_border:border, calls:16+count,
      block_calls:count, main_team_samples:count};
    const label = adaptiveResultSolver({performance:{ trials:[{native_amg}] }});
    assert.match(label, /稳态参考 AMGCL Schur 补 16 次.*最低 4 线程.*主瞬态.*最低 2 线程/);
    assert.ok(label.includes(`AMGCL 2 线程 · 分块预条件 PCG ${count} 次`), label);
    assert.doesNotMatch(label, /稳态参考 AMGCL 分块|主瞬态.*Schur|其中/);
  }
  const failed = {...run, calls:16, block_calls:0, main_team_samples:0, fallback:'AMGCL hierarchy rejected'};
  assert.match(actualAmgRoute([failed]), /稳态参考 AMGCL Schur 补 16 次.*主瞬态.*未测到线程样本.*分块预条件 PCG 回退/);
  for (const change of [{fixed_block:false}, {steady_schur_border:1}, {block_border:2}, {schur_border:3},
    {schur_calls:15}, {block_calls:4}, {block_calls:'3'}, {block_calls:undefined}]) {
    assert.doesNotMatch(actualAmgRoute([{...run,...change}]), /Schur 补|分块预条件/);
  }
  const schur = {calls:19, steady_calls:16, schur_calls:19, schur_border:3};
  assert.match(actualAmgRoute([schur]), /稳态参考 AMGCL 16 次.*主瞬态.*Schur 补 3 次/);
});

test('recommender reports hierarchy memory pressure without promising acceleration', () => {
  const plan = recommendSolver(project(), { ...quadtree, amgcl_budget_ok: false,
    amgcl_required_bytes: 2500000000, budget_bytes: 2100000000, estimated_cg_bytes: 1500000000 }, caps);
  assert.match(plan.reason, /Jacobi/);
  assert.match(plan.title, /内存紧张/);
  assert.notEqual(plan.settings.fast_pulse_cpu, true);
  for (const override of [{amgcl_budget_ok: undefined}, {estimated_cg_bytes: undefined}, {nnz: 0}, {budget_bytes: undefined}]) {
    assert.notEqual(recommendSolver(project(), { ...quadtree, ...override }, caps).settings.fast_pulse_cpu, true);
  }
  const direct = recommendSolver(project(), { ...quadtree, solver: 'direct',
    estimated_cg_bytes: 1500000000, budget_bytes: 1400000000 }, caps);
  assert.equal(direct.settings.adaptive_solver, 'direct');
  assert.notEqual(direct.settings.fast_pulse_cpu, true);
});

test('recommendations respect the real mesh, adaptive solver, libraries and matrix limits', () => {
  assert.match(recommendSolver(project(), quadtree, { ...caps, cpus: 7 }).title, /CG/);
  assert.match(recommendSolver(project(), quadtree, { ...caps, amgcl: false }).title, /CG/);
  assert.match(recommendSolver(project(), { ...quadtree, nodes: 700_001 }, caps).title, /CG/);
  assert.match(recommendSolver(project(), { ...quadtree, nnz: 6_000_001 }, caps).title, /CG/);
  assert.match(recommendSolver(project(), { ...quadtree, nodes: 9999, solver: 'direct' }, caps).title, /直接法/);
  assert.match(recommendSolver(project('region'), quadtree, caps).title, /CG/);
  assert.equal(recommendSolver(project(), board, caps).settings.transient_backend, 'auto');
  assert.equal(recommendSolver(project(), { ...board, nodes: 500_001 }, caps).settings.transient_backend, 'cpu');
  assert.equal(recommendSolver(project(), board, { ...caps, cudss: false }).settings.transient_backend, 'cpu');
});

test('dynamic conditions, ECU enclosures, steady state and ampacity select supported paths', () => {
  assert.match(recommendSolver(project(), { ...quadtree, copper_variable: true }, caps).reason, /导热率/);
  assert.match(recommendSolver(project(), { ...board, fixed_boundary: false }, caps).reason, /热边界/);
  assert.match(recommendSolver({ ...project(), ecu: { enabled: true } }, board, caps).reason, /ECU 外壳/);
  assert.match(recommendSolver({ ...project(), environment: { mode: 'metal' } }, quadtree, caps).title, /CG/);
  const disabledNonlinear = { ...project(), nonlinear: {
    enabled: false, autoNaturalConv: true, radiation: { enabled: true }, copperK: { enabled: true },
  } };
  assert.match(recommendSolver(disabledNonlinear, quadtree, caps).title, /AMGCL/);
  const steady = { ...project(), runMode: 'steady' };
  assert.deepEqual(recommendSolver(steady, quadtree, caps).settings, { adaptive_solver: 'cg' });
  const ampacity = project();
  ampacity.electrical.action = 'ampacity';
  assert.match(recommendSolver(ampacity, quadtree, caps).reason, /载流反推/);
  assert.match(solverProbeAvailability(ampacity, false), /桌面版/);
  ampacity.electrical.action = 'dc';
  assert.match(solverProbeAvailability(ampacity, true), /冷态直流/);
});

test('applying and restoring a strategy preserves unrelated settings and solver payload', () => {
  const p = project();
  const el = p.electrical;
  const ports = [
    { name: 'IN', role: 'in', layer: 1, x_mm: 1, y_mm: 1, w_mm: 0.2, h_mm: 0.2 },
    { name: 'OUT', role: 'out', layer: 1, x_mm: 2, y_mm: 2, w_mm: 0.2, h_mm: 0.2 },
  ];
  Object.assign(el, { transient_backend: 'auto', fast_pulse_reference: true,
    auto_time_step: true, adaptive_mesh: { enabled: true, max_level: 3 }, ports });
  const old = structuredClone(el);
  const plan = recommendSolver(p, quadtree, caps);
  const previous = solverSettingsSnapshot(el, plan.settings);
  for (let i = 0; i < 2; i++) {
    updateSolverSettings(el, plan.settings);
    assert.equal(el.auto_time_step, true);
    assert.equal(el.fast_pulse_reference, false);
    assert.equal(el.adaptive_mesh.enabled, true);
    assert.deepEqual(el.ports, ports);
    const windowDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
    Object.defineProperty(globalThis, 'window', { configurable: true, value: { __NATIVE_DESKTOP__: true } });
    try {
      const payload = buildElectricalPayload(p);
      assert.equal(payload.transient_backend, 'cpu');
      assert.equal(payload.adaptive_mesh.solver, 'cg');
      assert.equal(payload.adaptive_mesh.max_level, 3);
      assert.equal(payload.fast_pulse_cpu, true);
      assert.equal(payload.cpu_chebyshev, true);
      assert.equal(payload.auto_time_step, true);
      assert.equal(payload.fast_pulse_reference, undefined);
    } finally {
      if (windowDescriptor) Object.defineProperty(globalThis, 'window', windowDescriptor);
      else Reflect.deleteProperty(globalThis, 'window');
    }
    updateSolverSettings(el, previous);
    assert.deepEqual(el, old);
  }
  el.reject_over_target = true;
  assert.equal(recommendSolver(p, { ...quadtree, fixed_boundary: false }, caps).blocked, true);
  assert.equal(el.reject_over_target, true);
});

test('initial estimates and actual execution use independent reported values', () => {
  const probe = { ...quadtree, estimated_bytes: 1_093_351_628, free_bytes: 2 ** 31, cold_loss_W: 0.27006213, probe_s: 9.238 };
  assert.equal(isSolverProbe(probe), true);
  assert.equal(isSolverProbe({ ...probe, nodes: 0 }), false);
  assert.match(formatSolverProbe(probe), /655,627 节点.*内存 1.02 GiB.*可用 2.00 GiB.*0.2701 W.*9.24 秒/);
  assert.match(formatSolverProbe({...probe,mesh:'quadtree',retained_auto_time_step:true}), /保留自动时间步/);
  assert.match(formatSolverProbe({...probe,mesh:'full_fine',reason:'dense_refinement'}), /分段时间步/);
  const withRuns = (...trials: unknown[]) => ({ performance: { trials: trials.map(acceleration => ({ acceleration })) } });
  assert.equal(actualTransientBackend(withRuns({ requested: 'gpu', actual: 'gpu', gpu_calls: 0, gpu_seconds: 99 })), '');
  assert.equal(actualTransientBackend(withRuns({ cpu_calls: 3, gpu_calls: 0, fallback: 'bordered_matrix' })), 'CPU（带边界扩展矩阵）');
  assert.equal(actualTransientBackend(withRuns({cpu_calls:1,gpu_calls:0,fallback:'no visible CUDA device (CUDA_VISIBLE_DEVICES)'})), 'CPU（系统已隐藏 CUDA 设备）');
  assert.equal(actualTransientBackend(withRuns({ cpu_calls: 3 }, { gpu_calls: 1 })), 'GPU（cuDSS）+ CPU');
  const extended = { experimental_extended:true, variable_copper:true, main:{ refactors:26 } };
  assert.match(actualTransientBackend(withRuns({ ...extended, gpu_calls:28 })), /分层温变铜.*重分解 26 次/);
  assert.equal(actualTransientBackend(withRuns({ ...extended, gpu_calls:0, cpu_calls:2,
    fallback:'quadtree_host_budget' })), 'CPU（四叉树主存预算不足）');
  const rejected = { ...extended, gpu_calls:84, cpu_calls:1, fallback:'quadtree_host_budget',
    host_required_bytes: 3 * 2 ** 30,
    host_rejection: { required_bytes: 2600 * 2 ** 20, budget_bytes: 2400 * 2 ** 20 } };
  assert.match(actualTransientBackend(withRuns(rejected)),
    /主存需求 2,600 MiB，预算 2,400 MiB（四叉树主存预算不足）/);
  assert.equal(actualTransientBackend(withRuns({ cpu_calls: 1, fallback: 'bordered_matrix' }, rejected))
    .includes('主存需求'), false);
});

test('desktop worker CPU limits and selected GPU flow through recommendations and actual routes', () => {
  const restricted = desktopHardwareLabel({...caps, cpu:{threads:3, native_threads:0,
    available_physical:5, efficiency_classes:{0:3, 1:2}, cpu_set_restricted:true, reason:'job_limit'}});
  assert.match(restricted, /3 线程.*5 个物理核.*2 类核心.*CPU 集合受限.*Windows 作业限额.*常规 CPU/);
  for (const [threads, team] of [[2, 0], [4, 4], [6, 4], [8, 8]]) {
    const hw = { ...caps, cpus: 16, cpu: { threads, native_threads: team } };
    const p = project();
    const plan = recommendSolver(p, quadtree, hw);
    assert.ok(desktopHardwareLabel(hw).includes('上限 ' + threads + ' 线程'));
    assert.ok(desktopHardwareLabel(hw).includes(team ? 'AMGCL 可用 ' + team + ' 线程' : '常规 CPU'));
    selectTransientBackend(p, 'cpu', hw);
    assert.equal(p.electrical.fast_pulse_cpu, Boolean(team));
    if (team) assert.match(plan.title, new RegExp('AMGCL ' + team + ' 线程'));
    else assert.doesNotMatch(plan.title, /AMGCL/);
  }
  for (const method of ['cg+amgcl', 'cg+amgcl+schur', 'cg+diagonal_omp']) {
    assert.match(adaptiveSolverLabel({ adaptive_solver: method, native_threads: 4 }), /4 线程/);
  }
  assert.match(actualAmgRoute([{ calls: 0, fallback: 'cpu_thread_limit' }]), /可用线程不足/);
  const card = { device_name: 'Test Card', device_index: 1 };
  const result = (gpu_calls: number) => ({ performance: { trials: [{ acceleration:
    { ...card, gpu_calls, cpu_calls: 1 } }] } });
  assert.match(actualTransientBackend(result(2)), /Test Card \[CUDA 1\]/);
  assert.equal(actualTransientBackend(result(0)), 'CPU');
});

test('event CPU team samples are distinct from main and steady calls, including short probes', () => {
  const describe = (...runs: object[]) => actualTransientBackend({ performance: { trials: runs.map(run => ({
    native_amg:{main_min_observed_threads:8}, acceleration:{cpu_calls:3, ...run},
  })) } });
  const fast = {cpu_probe_native_calls:3, cpu_probe_short_calls:3, cpu_probe_team_samples:2, cpu_probe_min_threads:4};
  const full = {cpu_probe_native_calls:5, cpu_probe_team_samples:5, cpu_probe_min_threads:2};
  assert.equal(describe(fast, full), 'CPU · 越限探测原生求解 8 次（采样 7 次，最低 2 线程）');
  assert.equal(describe({cpu_probe_native_calls:2, threads:8}), 'CPU · 越限探测原生求解 2 次（未记录线程数）');
  assert.doesNotMatch(describe({...fast, cpu_probe_team_samples:4}), /4 线程/);
  assert.match(describe({cpu_probe_fallback:'budget'}), /越限探测.*内存预算不足/);
  assert.match(describe({probe_cache_limited:true}), /限制越限探测缓存/);
  assert.equal(describe({cpu_probe_hits:2}), 'CPU');
});

test('old smart CPU pulse projects use large-board defaults on the first solve and retain opt-outs', () => {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'window');
  const dual = { ...caps, cpus:2, large_board_cpu:true, cpu:{native_threads:0, threads:2, raster_threads:2} };
  const old = { enabled:true, current_A:20, action:'coupled', thermal_mode:'smart', auto_time_step:true,
    adaptive_mesh:{enabled:true, solver:'auto'}, ports:[
      { name:'IN', role:'in', layer:1, x_mm:1, y_mm:1, w_mm:.2, h_mm:.2 },
      { name:'OUT', role:'out', layer:1, x_mm:2, y_mm:2, w_mm:.2, h_mm:.2 },
    ] };
  const restore = (electrical: object) => migrateProjectV061({runMode:'pulse', heat:2, files:[{}], electrical});
  try {
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{
      __NATIVE_DESKTOP__:true, __SOLVER_CAPS__:dual,
    } });
    const first = buildElectricalPayload(restore(old));
    assert.equal(first.transient_backend, 'cpu');
    assert.equal(first.auto_time_step, true);
    assert.equal(first.large_board_cpu, true);
    assert.equal(first.fast_pulse_cpu, undefined);
    assert.equal(first.fast_auto_step, undefined);
    assert.equal(first.adaptive_mesh.solver, 'auto');
    for (const options of [{large_board_cpu:false}, {cpu_opt_out:['fast_pulse_cpu']}]) {
      const p = restore({...old, ...options});
      selectTransientBackend(p, 'cpu', dual);
      const reloaded = restore(serializeElectricalConfig(p.electrical));
      const off = buildElectricalPayload(reloaded);
      assert.equal(off.large_board_cpu, undefined);
      assert.equal(off.transient_backend, 'cpu');
      assert.equal(off.fast_pulse_cpu, undefined);
      assert.doesNotMatch(recommendSolver(reloaded, quadtree, dual).title, /大板 AMGCL/);
    }
    dual.large_board_cpu = false;
    assert.equal(buildElectricalPayload(restore(old)).large_board_cpu, undefined);
  } finally {
    if (original) Object.defineProperty(globalThis, 'window', original);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('large-board explanations begin at 650k and retain legacy acceleration in the overlap', () => {
  const p = project();
  selectTransientBackend(p, 'cpu', caps);
  const dual = { ...caps, cpus:2, large_board_cpu:true, cpu:{native_threads:0, threads:2, raster_threads:2} };
  const old = { ...caps, large_board_cpu:false, amgcl_status:'legacy' };
  assert.doesNotMatch(recommendSolver(p, {...quadtree,nodes:649999}, dual).title, /大板/);
  for (const nodes of [650000, 700000, 700001, 1100000, 1500000, 3000000]) {
    const probe = { ...quadtree, nodes, board_nodes:nodes, nnz:nodes * 7 };
    assert.match(recommendSolver(p, probe, dual).title, /大板 AMGCL 2 线程/);
    assert.match(recommendSolver(p, {...probe, amgcl_budget_ok:false}, dual).reason, /内存不足/);
    assert.match(recommendSolver(p, {...probe, solver:'direct'}, dual).reason, /需要 CG/);
    assert.match(recommendSolver(p, {...probe, nnz:6_000_001}, old).reason, /最新完整版/);
    if (nodes <= 700000) assert.match(recommendSolver(p, probe, old).title, /AMGCL 8 线程/);
  }
  assert.match(recommendSolver(p, {...quadtree,nodes:3000001}, dual).reason, /超出大板/);
  // Three Cauer stages are part of the final sparse operator but cannot
  // satisfy the board-only 650k admission test.
  const cauer = {...quadtree,nodes:650001,board_nodes:649998};
  assert.match(recommendSolver(p, cauer, dual).reason, /PCB 本体至少 65 万行/);
  assert.match(recommendSolver(p, {...cauer,board_nodes:650000}, dual).title, /大板 AMGCL 2 线程/);
  for (const board_nodes of [649998,650002,650000.5,undefined]) {
    assert.doesNotMatch(recommendSolver(p, {...cauer,board_nodes}, dual).title, /AMGCL/);
  }
  assert.match(recommendSolver(p, cauer, {...caps,large_board_cpu:true}).title, /AMGCL 8 线程.*初值复用/);
  const dense = recommendSolver(p, {...board,mesh:'full_fine',reason:'dense_refinement'}, caps);
  assert.equal(dense.settings.transient_backend, 'cpu');
  assert.match(dense.reason, /保留「仅 CPU」/);
});

test('pulse results distinguish steady reference samples from actual main-step kernels', () => {
  const reference = { large_board:true, threads:8, team_source:'preconditioner', calls:16, steady_calls:16,
    team_samples:16, steady_team_samples:16, main_team_samples:0,
    min_observed_threads:4, steady_min_observed_threads:4, amg_threads:4 };
  const label = (native_amg: object) => adaptiveResultSolver({performance:{ trials:[{native_amg}] }});
  const only = label(reference);
  assert.match(only, /稳态参考 AMGCL 16 次.*线程采样 16 次，请求 8 线程，最低 4 线程.*主瞬态.*未测到/);
  assert.doesNotMatch(only, /主瞬态.*AMGCL 4 线程/);
  const pulse = { ...reference, calls:19, team_samples:22, main_team_samples:6, short_calls:2, diagonal_calls:1,
    main_min_observed_threads:2, main_amg_threads:8, main_short_threads:2, main_diagonal_threads:4 };
  assert.match(label(pulse), /主瞬态.*线程采样 6 次，请求 8 线程，最低 2 线程.*AMGCL 8 线程.*3 次.*低内存 Jacobi PCG（4 线程）.*短步 Jacobi PCG（2 线程）/);
  const old = label({...reference, calls:17, team_samples:17, main_team_samples:1});
  assert.match(old, /主瞬态.*线程采样 1 次.*AMGCL 未报告线程数/);
  assert.doesNotMatch(old, /主瞬态.*4 线程/);
  assert.match(label({...reference, fallback:'cpu_thread_limit'}), /主瞬态.*回退常规 CPU.*线程不足/);
  assert.match(label({...pulse,main_min_observed_threads:1,main_amg_threads:1}), /主瞬态.*最低 1 线程.*AMGCL 1 线程/);
});

test('low-memory pulse reference and main step report their own verified solves and teams', () => {
  const native_amg = { threads:8, calls:0, steady_calls:0, schur_border:3, memory_pauses:1,
    fallback:'enclosure Schur host budget', fallback_code:'memory_budget',
    pre_steady_diagonal_calls:5, pre_steady_diagonal_samples:4, pre_steady_diagonal_threads:4,
    steady_team_samples:4, steady_min_observed_threads:4, diagonal_calls:7, diagonal_active:true,
    main_team_samples:7, main_min_observed_threads:2, main_diagonal_threads:2 };
  const acceleration = { requested:'gpu', actual:'cpu', cpu_calls:12, fallback:'bordered_matrix' };
  const transient = { native_amg, acceleration };
  const result = { electrical:{ thermal_mesh:'quadtree', performance:{trials:[transient]},
    cg_preconditioner:{method:'diagonal_omp', threads:4, fallback:'budget'} }, nonlinear_log:{transient} };
  const report = completedSolverReport(result)!;
  assert.match(report.backend, /CPU.*带边界扩展矩阵/);
  assert.match(report.detail[0], /稳态参考 低内存 Jacobi PCG 5 次（线程采样 4 次，请求 8 线程，最低 4 线程）/);
  assert.match(report.detail[0], /主瞬态.*最低 2 线程.*低内存 Jacobi PCG（2 线程） 7 次/);
  assert.doesNotMatch(report.detail[0], /12 次|回退常规 CPU|主瞬态.*4 线程/);

  const only = {...native_amg, diagonal_calls:0, diagonal_active:false, main_team_samples:0};
  assert.equal(adaptiveResultSolver(result.electrical, transient), report.detail[0]);
  const noMain = adaptiveResultSolver({cg_preconditioner:result.electrical.cg_preconditioner}, {native_amg:only});
  assert.match(noMain, /稳态参考 低内存 Jacobi PCG 5 次.*主瞬态.*未测到线程样本.*回退常规 CPU/);
  assert.equal(noMain.match(/Jacobi PCG/g)?.length, 1);
  assert.doesNotMatch(noMain, /主瞬态.*4 线程/);
});

test('a recovered reference cannot lend its AMGCL threads to low-memory PCG', () => {
  const run = { threads:8, calls:7, steady_calls:2, steady_team_samples:5, steady_min_observed_threads:2,
    pre_steady_diagonal_calls:4, pre_steady_diagonal_samples:3, pre_steady_diagonal_threads:4,
    main_team_samples:5, main_min_observed_threads:8, main_amg_threads:8 };
  const label = actualAmgRoute([run]);
  assert.match(label, /稳态参考.*线程采样 5 次.*最低 2 线程.*AMGCL 2 次.*低内存 Jacobi PCG 4 次（线程采样 3 次.*最低 4 线程/);
  assert.match(label, /主瞬态.*AMGCL 8 线程.*5 次/);
  for (const pre_steady_diagonal_samples of [0, undefined, -1, 5]) {
    const output = actualAmgRoute([{...run, pre_steady_diagonal_samples}]);
    assert.match(output, /Jacobi PCG 4 次（未/);
    assert.doesNotMatch(output, /Jacobi PCG.*4 线程/);
  }
  for (const pre_steady_diagonal_calls of [undefined, 0, -1, 0.5, '3']) {
    assert.doesNotMatch(actualAmgRoute([{...run, pre_steady_diagonal_calls}]), /Jacobi PCG/);
  }
});

test('automatic direct and native thread limits report known causes without echoing project text', () => {
  const hw = {...caps, large_board_cpu:true};
  const probe = { ...quadtree, nodes:869664, nnz:6013702, solver:'direct',
    auto_cpu_skip:'cpu_thread_limit', auto_cpu_limit:'OMP_NUM_THREADS' };
  const describe = (auto_cpu_limit: string) => {
    const adaptive_mesh = {...probe, auto_cpu_limit};
    return [
      recommendSolver(project(), adaptive_mesh, hw).reason,
      adaptiveResultSolver({adaptive_mesh}),
      actualAmgRoute([{large_board:true, fallback:'cpu_thread_limit', cpu:{reason:auto_cpu_limit}}]),
    ];
  };
  for (const reason of describe('OMP_NUM_THREADS')) assert.match(reason, /可用原生线程不足 2 个.*OMP_NUM_THREADS/);
  for (const reason of describe('job_limit')) assert.match(reason, /Windows 作业限额/);
  for (const reason of describe('<img src=x>')) assert.doesNotMatch(reason, /<img/);
  assert.match(adaptiveResultSolver({adaptive_mesh:{...probe, auto_cpu_skip:'memory_budget'}}), /自动选择直接法.*内存超过预算/);
  assert.equal(adaptiveResultSolver({adaptive_mesh:{...probe, auto_cpu_skip:'<img src=x>'}}), '直接法');
  assert.equal(adaptiveResultSolver({adaptive_mesh:{solver:'direct'}}), '直接法');
});

test('native failures retain their true cause without exposing archived exception text', () => {
  const pulse = { threads:8, large_board:true, calls:16, steady_calls:16, steady_team_samples:16,
    steady_min_observed_threads:8, main_team_samples:0 };
  for (const [fallback, pattern] of [
    ['AMGCL solve rejected (-6)', /真实残差.*重算当前步/],
    ['AMGCL solve rejected (-2)', /迭代上限.*非有限数值/],
    ['AMGCL hierarchy rejected', /建层失败/],
  ] as const) {
    const label = actualAmgRoute([{...pulse, fallback}]);
    assert.match(label, /稳态参考 AMGCL.*最低 8 线程.*主瞬态.*未测到线程样本.*回退常规 CPU/);
    assert.match(label, pattern);
  }
  const failure = { ...pulse, fallback:'C:/Users/private/amg_cpu.dll', fallback_code:'native_library' };
  const label = actualAmgRoute([failure]);
  assert.match(label, /原生库.*VC\+\+ 运行库/);
  assert.doesNotMatch(label, /private/);
  assert.doesNotMatch(actualAmgRoute([{...failure, fallback_code:'__proto__'}]), /private|object Object/);
});

test('a reduced live CPU cap is distinct from the initial request and measured team', () => {
  const run = {threads:8, large_board:true, calls:2, actual_threads:8, cpu:{threads:8, reason:'desktop_limit'},
    fallback:'cpu_thread_limit', fallback_code:'thread_limit_changed',
    thread_limit:{requested:8, available:4, reason:'affinity'}};
  const label = adaptiveResultSolver({native_amg:run});
  assert.match(label, /AMGCL 8 线程.*回退常规 CPU.*请求 8 线程.*当前上限 4 线程.*进程亲和性.*重新计算/);
  assert.doesNotMatch(label, /不足 2 个|桌面版线程上限|AMGCL 4 线程/);
  const malformed = { ...run, thread_limit:{requested:'<script>', available:1, reason:'C:/private'} };
  assert.doesNotMatch(actualAmgRoute([malformed]), /script|private|不足 2 个/);
});

test('variable thermal coefficients and an enclosure explain ordinary CPU selection', () => {
  const native_amg = {large_board:true, calls:0, steady_calls:0, fallback:'schur_variable_operator'};
  const label = adaptiveResultSolver({cg_preconditioner:{method:'amg'}, performance:{trials:[{native_amg}]}});
  assert.match(label, /单线程.*Schur 补.*固定热边界和铜热导率/);
  assert.doesNotMatch(label, /未勾选/);
});

test('869664 rows and 6013702 nonzeros can use the new guarded CPU route only', () => {
  const probe = { ...quadtree, nodes:869664, board_nodes:869664, nnz:6013702 };
  const project = { runMode:'pulse', electrical:{
    ...createDefaultElectrical(), enabled:true, action:'coupled', thermal_mode:'smart',
    transient_backend:'cpu', auto_time_step:true
  }};
  const hw = { ...caps, large_board_cpu:true };
  assert.match(recommendSolver(project, probe, hw).title, /大板 AMGCL 8 线程/);
  const dual = {...hw, cpus:2, cpu:{native_threads:0, threads:2, raster_threads:2}};
  assert.match(recommendSolver(project, probe, dual).title, /大板 AMGCL 2 线程/);
  assert.match(desktopHardwareLabel(dual), /大板 AMGCL 可用 2 线程/);
  assert.match(largeCpuHint({amgcl_status:'openmp_missing'}), /VCOMP140/);
  assert.match(largeCpuHint({amgcl_status:'legacy'}), /最新完整版/);
  assert.match(largeCpuHint({amgcl_status:'ready',cpu:{limits:{OMP_NUM_THREADS:1}}}), /OMP_NUM_THREADS/);
  assert.doesNotMatch(recommendSolver(project, probe, {...dual, cpus:1}).title, /大板 AMGCL/);
  assert.doesNotMatch(recommendSolver(project, probe, {...dual, amgcl:false}).title, /大板 AMGCL/);
  assert.doesNotMatch(recommendSolver(project, probe, caps).title, /大板 AMGCL/);
  assert.doesNotMatch(recommendSolver(project, {...probe, amgcl_budget_ok:false}, hw).title, /大板 AMGCL/);
  const tight = recommendSolver(project, {...probe, amgcl_budget_ok:false, amgcl_required_bytes: 5 * 2**30}, hw);
  assert.match(tight.reason, /内存不足.*5.00 GiB.*4.00 GiB/);
  assert.match(recommendSolver(project, probe, {...hw, large_board_cpu:false, amgcl_status:'legacy'}).reason, /最新完整版/);
  assert.match(recommendSolver(project, {...probe, nnz:24_000_001}, hw).reason, /超出大板/);
  assert.match(recommendSolver(project, {...probe, solver:'direct'}, hw).reason, /需要 CG/);
  project.electrical.large_board_cpu = false;
  assert.doesNotMatch(recommendSolver(project, probe, hw).title, /大板 AMGCL/);
  assert.match(recommendSolver(project, probe, hw).reason, /已关闭大板多核/);
  const actual = adaptiveResultSolver({native_amg:{threads:4, actual_threads:4, calls:12, short_calls:2, reused_time_steps:3}});
  assert.match(actual, /AMGCL 4 线程/);
  assert.match(actual, /短步 Jacobi PCG/);
  assert.match(actual, /变步长复用 3 次/);
  assert.match(actual, /短步 Jacobi PCG（未报告线程数）/);
  const sampled = actualAmgRoute([{threads:8, team_source:'preconditioner', calls:5, short_calls:2,
    amg_threads:4, short_threads:2, actual_threads:2, team_samples:7, min_observed_threads:2}]);
  assert.match(sampled, /AMGCL 4 线程/);
  assert.match(sampled, /短步 Jacobi PCG（2 线程）/);
  assert.equal(adaptiveSolverLabel({adaptive_solver:'cg+short_omp', native_threads:4}), '短步 Jacobi PCG（4 线程）');
  const limited = actualAmgRoute([{threads:8, calls:4, actual_threads:2, min_observed_threads:1, team_samples:4}]);
  assert.match(limited, /AMGCL 2 线程/);
  assert.match(limited, /请求 8 线程，实际最低 1 线程/);
});

test('GPU labels report the accepted solver and preserve CPU fallback', () => {
  const project = { electrical: { ...createDefaultElectrical(), transient_backend:'gpu',
    quadtree_gpu:true, quadtree_gpu_extended:true, quadtree_amgx:true } };
  selectTransientBackend(project, 'auto', {amgx:true});
  selectTransientBackend(project, 'gpu', {amgx:true});
  assert.equal(project.electrical.quadtree_amgx, false);
  assert.match(amgxHint({amgx_status:'unconfigured'}, true), /使用 CPU/);
  assert.match(amgxHint({amgx_status:'pending'}, false), /检测/);
  assert.match(amgxHint({amgx_status:'timeout'}, false), /超时/);
  assert.match(amgxHint({amgx:true}, true), /CPU 重算/);
  const amgx = { gpu_solver:'amgx', adaptive_solver:'gpu' };
  assert.equal(progressGpuSolverLabel({ gpu_solver:'amgx' }), '');
  assert.equal(progressGpuSolverLabel({ ...amgx, actual_backend:'cpu' }), '');
  assert.equal(adaptiveSolverLabel({ ...amgx, actual_backend:'cpu' }), '');
  assert.equal(adaptiveSolverLabel({ ...amgx, actual_backend:'gpu' }), 'NVIDIA AMGX FP64');
  assert.equal(progressGpuSolverLabel({ ...amgx, actual_backend:'mixed' }), 'NVIDIA AMGX FP64');
  assert.equal(progressGpuSolverLabel({ actual_backend:'gpu' }), 'cuDSS FP64');

  const result = (...runs: unknown[]) => actualTransientBackend({performance:{
    trials:runs.map(acceleration => ({acceleration})),
  }});
  assert.equal(result({ gpu_solver:'amgx', gpu_calls:0 }), '');
  assert.equal(result({ gpu_solver:'amgx', cpu_calls:3, gpu_calls:0,
    fallback:'RuntimeError: extended GPU residual rejected' }), 'CPU（扩展求解残差未通过校验）');
  assert.equal(result({ gpu_solver:'amgx', gpu_calls:2, device_name:'Card' }), 'GPU · NVIDIA AMGX FP64 · Card');
  const resetup = result({gpu_solver:'amgx', gpu_calls:3, experimental_extended:true,
    main:{refactors:2, resetups:2}});
  assert.match(resetup, /AMGX 层级复用 2 次/);
  assert.doesNotMatch(resetup, /数值重分解/);
  assert.equal(result({ gpu_solver:'amgx', gpu_calls:1 }, { cpu_calls:1 }), 'GPU（NVIDIA AMGX FP64）+ CPU');
  assert.equal(result({ gpu_solver:'amgx', cpu_calls:1 }, { gpu_calls:1 }), 'GPU（cuDSS）+ CPU');
  assert.equal(result({ gpu_solver:'amgx', gpu_calls:1 }, { gpu_calls:1 }), 'GPU · NVIDIA AMGX FP64、cuDSS');
});

test('standalone cold diagnostics label actual electric cells without a thermal solve', () => {
  const result = {mixed_mesh:{active:true,physics:'dc',electric_tri:226,electric_quad:144,
    backend:{electric:{actual:'superlu',calls:1},thermal:{calls:0}}}};
  const report = completedSolverReport(result);
  assert.match(report.backend,/电 · SuperLU/i);
  assert.doesNotMatch(report.backend,/热 ·/);
  assert.match(report.detail.join(' '),/三角形 226.*四边形 144/);
});

test('Picard counts refer to accepted steps, never imputed from old totals', () => {
  const old = { steps:109, iterations:300, max_iterations:3 };
  assert.equal(picardStepLabel(old), '');
  assert.equal(picardStepLabel({...old, picard_step_counts:{2:2,3:5}}), '');
  assert.equal(picardStepLabel({steps:9, picard_step_counts:{2:2, 3:5, 4:1, 6:1}}),
    '2 轮 2 步 · 3 轮 5 步 · 4 轮及以上 2 步');
  const mixed = completedSolverReport({mixed_mesh:{active:true, backend:{
    thermal:{actual:'superlu', factors:4, reuses:26, calls:30}}}});
  assert.match(mixed.detail[0],/分解 4 次、复用 26 次/);
});

test('mixed GPU diagnostics preserve requested device, reason and measured budget', () => {
  const r = smartMeshDiagnostics({mixed_mesh:{active:true, backend:{requested:'cudss',
    thermal:{actual:'pardiso', calls_by_backend:{pardiso:1}, fallbacks:['cudss: cuDSS residual rejected'],
      gpu:{start_free_mib:4610,budget_mib:1538}}}}},'coupled');
  assert.ok(r.detail.some(x => x.includes('cudss')));
  assert.ok(r.detail.some(x => x.includes('FP64')));
  assert.ok(r.detail.some(x => x.includes('4610') && x.includes('1538')));
  const u = smartMeshDiagnostics({mixed_mesh:{active:true, backend:{requested:'cudss',
    thermal:{actual:'pardiso',fallbacks:['untrusted arbitrary saved exception path']}}}},'coupled');
  assert.ok(!u.detail.join(' ').includes('untrusted arbitrary'));
});

test('fixed window fallback names the actual local mesh and preserves the reason', () => {
  const result = smartMeshDiagnostics({submodel:{}, mixed_mesh:{active:false,reason:'不支持的宏图元'}}, 'thermal');
  assert.match(result.route,/整板粗网格.*局部细网格/);
  assert.match(result.detail.join(' '),/混合网格回退原因.*不支持的宏图元/);
});
