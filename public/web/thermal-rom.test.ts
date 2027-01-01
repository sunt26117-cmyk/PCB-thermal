import assert from 'node:assert/strict';
import test from 'node:test';
import { buildElectricalCsv, buildElectricalPayload, configureElectricalRun, reportableAmpacity } from './electrical-utils.js';
import { automaticHybridRequest } from './hybrid-patch.js';
import { effectiveSolverProject } from './solver-choice.js';
import { projectSummary } from './project-library.js';
import { StateStore } from './state.js';
import { thermalRomDiagnostics, thermalRomEligible, thermalRomRequest } from './thermal-rom.js';

test('new and older projects keep reduction off; desktop opt-in survives reload', () => {
  const store = new StateStore();
  assert.deepEqual(thermalRomRequest(store.state.project, true), {});
  for (const thermal_rom of [undefined, { enabled: 'true' }, { enabled: false }]) {
    store.loadProject({ thermal_rom });
    assert.equal(store.state.project.thermal_rom.enabled, false);
  }
  store.loadProject({ thermal_rom: { enabled: true } });
  const p = store.state.project;
  for (const runMode of ['steady', 'pulse']) {
    for (const mode of ['unit', 'load']) {
      assert.deepEqual(thermalRomRequest({ ...p, runMode, mode }, true), { thermal_rom: { enabled: true } });
    }
  }
  assert.deepEqual(thermalRomRequest(p, false), {});
});

test('request gating follows the active physics and whole-board mixed mesh', () => {
  const store = new StateStore();
  store.loadProject({ thermal_rom: { enabled: true } });
  const p = store.state.project;
  const mixed = { ...p, submodel: { enabled: true, smart_mesh: true } };
  assert.equal(thermalRomEligible(mixed, true), true);
  for (const project of [
    { ...p, runMode: 'multistage' }, { ...p, runMode: 'periodic' },
    { ...p, electrical: { enabled: true, action: 'ampacity' } },
    { ...p, electrical: { enabled: true, action: 'coupled' } },
    { ...p, electrical: { enabled: true, action: 'dc' } },
    { ...p, nonlinear: { enabled: true, copperK: { enabled: true } } },
    { ...p, nonlinear: { enabled: true, powerModels: { Q1: { kind: 'power_table' } } } },
    { ...p, focus: 5 }, { ...p, ecu: { enabled: true } },
    { ...mixed, submodel: { enabled: true, smart_mesh: false } }, { ...mixed, hybrid_primary: false },
    { ...mixed, environment: { mode: 'metal' } }, { ...mixed, heatsinkBlocks: [{ dynamic: true }] },
    { ...mixed, mode: 'unit' }, { ...mixed, packagePaths: { Q1: {} } },
  ]) {
    assert.deepEqual(thermalRomRequest(project, true), {});
    assert.equal(project.thermal_rom.enabled, true);
  }
});

test('diagnostics display model reuse and the full-order fallback including its reason', () => {
  const report = { active: true, status: 'hit', reason: '', rank: 9, new_ports: 0,
    operator_nodes: 330, build_s: 0, solve_s: .01, cache: 'disk', validation_error_pct: 0 };
  assert.deepEqual(thermalRomDiagnostics(), []);
  assert.deepEqual(thermalRomDiagnostics({ active: false, status: 'fallback', reason: '局部窗口' }),
    ['已回退至全阶求解', '局部窗口']);
  const summary = thermalRomDiagnostics(report).join(' ');
  for (const term of ['已复用', '降阶维数 9', '原系统节点 330', '新增端口 0', '缓存 磁盘', '建模 0 s',
    '求解 0.01 s', '验证样本误差 0%']) assert.ok(summary.includes(term));
  const fallback = thermalRomDiagnostics({ ...report, active: false, status: 'fallback',
    reason: '超出内存预算', validation_error_pct: null });
  assert.equal(fallback[0], '已回退至全阶求解');
  assert.ok(fallback.includes('超出内存预算'));
  assert.ok(fallback.includes('验证样本误差未评估'));
});

test('coupled opt-in survives a saved project and only reaches the submitted CPU thermal request', t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'window', previous);
    else Reflect.deleteProperty(globalThis, 'window');
  });
  Object.defineProperty(globalThis, 'window', { configurable: true, value: { __NATIVE_DESKTOP__: true } });
  const store = new StateStore();
  const p = store.state.project;
  Object.assign(p.electrical, { enabled: true, action: 'coupled', current_A: 12, solver_policy: 'manual',
    transient_backend: 'cpu', ports: [5, 25].map((x, i) =>
      ({ role: i ? 'out' : 'in', layer: 1, x_mm: x, y_mm: 5, w_mm: 2, h_mm: 2 })) });
  const submit = (project, { action = 'coupled', native = true, archive = false, runtime = {}, caps = {} } = {}) => {
    const effective = effectiveSolverProject(project, caps);
    const electrical = { ...buildElectricalPayload(effective, action), ...runtime };
    assert.ok(!Object.hasOwn(electrical, 'thermal_rom')); // Preview/probe stage
    configureElectricalRun(project, electrical, native, archive);
    return { electrical, ...automaticHybridRequest(project, electrical, native) };
  };
  assert.equal(submit(p).electrical.thermal_rom, undefined);
  p.thermal_rom.enabled = true;
  assert.equal(submit(p).electrical.thermal_rom, undefined);
  p.thermal_rom.enabled = false;
  p.electrical.thermal_rom.enabled = true;
  store.loadProject(JSON.parse(store.serializeProject()));
  const saved = store.state.project;
  assert.equal(saved.thermal_rom.enabled, false);
  const run = (opts = {}, el = {}, runtime = {}) => submit({
    ...saved, ...opts, electrical: { ...saved.electrical, ...el },
  }, runtime);
  for (const thermal_mode of ['legacy', 'board', 'full_fine', 'smart']) {
    for (const runMode of ['pulse', 'steady']) {
      const body = run({ runMode }, { thermal_mode, auto_time_step: true, alpha_per_K: .004 });
      assert.deepEqual(body.electrical.thermal_rom, { enabled: true });
      assert.equal(body.electrical.alpha_per_K, .004);
      assert.ok(!Object.hasOwn(body, 'thermal_rom'));
      if (thermal_mode === 'smart') {
        assert.equal(body.hybrid_primary, true);
        if (runMode === 'pulse') assert.equal(body.electrical.auto_time_step, true);
      }
    }
  }
  const nonlinear = { enabled: true, powerModels: { Q1: { enabled: true, kind: 'power_table' } },
    convectionInputMode: 'combined', radiation: { enabled: true } };
  assert.deepEqual(run({ nonlinear }).electrical.thermal_rom, { enabled: true });
  for (const changes of [{ copperK: { enabled: true } }, { autoNaturalConv: true },
    { convectionInputMode: 'conv_only' }]) {
    assert.equal(run({ nonlinear: { ...nonlinear, ...changes } }).electrical.thermal_rom, undefined);
  }
  for (const body of [
    run({}, {}, { native: false }), run({}, {}, { action: 'dc' }), run({}, {}, { action: 'ampacity' }),
    run({ ecu: { enabled: true } }), run({ runMode: 'periodic' }),
    run({}, { transient_backend: 'gpu' }), run({}, { transient_backend: 'auto' }),
    run({}, { thermal_mode: 'smart', transient_backend: 'gpu', quadtree_gpu: true,
      quadtree_gpu_extended: true, quadtree_amgx: true }), // A GPU downgrade must not activate a hidden option.
    run({}, { thermal_rom: { enabled: 'true' } }),
    run({ submodel: { enabled: true } }, { thermal_mode: 'legacy' }),
    run({}, { thermal_mode: 'region', region_mm: [5, 5, 2, 2] }),
    run({ hybrid_primary: false }, { thermal_mode: 'smart' }),
    run({ mixed_backend: 'amgx' }, { thermal_mode: 'smart' }),
    run({}, { thermal_mode: 'smart' }, { runtime: { via_history_indices: [0] } }),
    run({}, { thermal_mode: 'smart' }, { archive: true }),
    run({}, { thermal_mode: 'smart', auto_time_step: true, reject_over_target: true }),
  ]) assert.ok(!Object.hasOwn(body.electrical, 'thermal_rom'));
});

test('coupled diagnostics distinguish first full-order training, cached solves and fallback', () => {
  const trained = { kind: 'coupled', active: false, status: 'built', rank: 5, operator_nodes: 200,
    cache: 'miss', reduced_solves: 0, full_solves: 12, build_s: .02, solve_s: .5, max_relative_residual: null };
  assert.equal(thermalRomDiagnostics(trained)[0], '已用全阶结果训练');
  const hit = thermalRomDiagnostics({ ...trained, active: true, status: 'hit', cache: 'disk',
    reduced_solves: 9, full_solves: 1, max_relative_residual: 1.23e-8 }).join(' ');
  for (const text of ['已复用', '降阶求解 9 次', '全阶求解 1 次', '降阶维数 5', '缓存 磁盘', '最大相对残差 1.23e-8'])
    assert.ok(hit.includes(text));
  const reused = thermalRomDiagnostics({ ...trained, status: 'extended', setup_reused: true, rejected: 3 });
  assert.ok(reused.includes('已复用电网络拓扑和规则热网格'));
  assert.ok(reused.some(text => text.includes('预测未通过校验 3 次')));
  const reason = '热矩阵建模超出内存预算，已继续全阶计算';
  const fallback = thermalRomDiagnostics({ ...trained, status: 'fallback', reason });
  assert.equal(fallback[0], '已回退至全阶求解');
  assert.ok(fallback.includes(reason));
});

test('ampacity uses the shared saved CPU ROM independently of the existing response model', () => {
  const store = new StateStore();
  const p = store.state.project;
  Object.assign(p.electrical, { enabled: true, action: 'ampacity', current_A: 12, transient_backend: 'cpu',
    solver_policy: 'manual', ports: [5, 25].map((x, i) =>
      ({ role: i ? 'out' : 'in', layer: 1, x_mm: x, y_mm: 5, w_mm: 2, h_mm: 2 })) });
  const submit = (project, native = true) => {
    const electrical = buildElectricalPayload(project, 'ampacity');
    assert.ok(!Object.hasOwn(electrical, 'thermal_rom'));
    configureElectricalRun(project, electrical, native);
    return { electrical, ...automaticHybridRequest(project, electrical, native) };
  };
  assert.equal(submit(p).electrical.thermal_rom, undefined);
  p.electrical.thermal_rom.enabled = true;
  store.loadProject(JSON.parse(store.serializeProject()));
  const saved = store.state.project;
  assert.equal(saved.thermal_rom.enabled, false);
  function run(el = {}, project = {}) {
    return submit({ ...saved, ...project, electrical: { ...saved.electrical, ...el } });
  }
  for (const runMode of ['pulse', 'steady']) {
    for (const thermal_mode of ['legacy', 'board', 'full_fine', 'smart']) {
      for (const response_model of [true, false]) {
        const body = run({ thermal_mode, search: { response_model } }, { runMode });
        assert.ok(!Object.hasOwn(body, 'thermal_rom'));
        assert.deepEqual(body.electrical.thermal_rom, { enabled: true });
        assert.equal(body.electrical.search.response_model === true, response_model);
        assert.equal(body.hybrid_primary === true, thermal_mode === 'smart');
      }
    }
  }
  assert.equal(submit(saved, false).electrical.thermal_rom, undefined);
  for (const body of [
    run({ transient_backend: 'gpu' }), run({ transient_backend: 'auto' }),
    run({ thermal_mode: 'smart' }, { hybrid_primary: false }),
    run({ thermal_mode: 'smart' }, { mixed_backend: 'amgx' }),
    run({ thermal_mode: 'legacy' }, { submodel: { enabled: true } }),
    run({ thermal_mode: 'region', region_mm: [5, 5, 2, 2] }),
    run({}, { nonlinear: { enabled: true, copperK: { enabled: true } } }),
    run({}, { nonlinear: { enabled: true, autoNaturalConv: true } }),
    run({}, { nonlinear: { enabled: true, convectionInputMode: 'conv_only', radiation: { enabled: true } } }),
  ]) assert.equal(body.electrical.thermal_rom, undefined);
});

test('ROM ampacity only publishes an allowable current after full checks of both bounds', () => {
  const amp = { status: 'bracketed', allowable_A: 11, lower_A: 11, upper_A: 11.1, fixed_ratio: true,
    networks: [{ name: 'VIN', rated_A: 20, ratio: 2, lower_A: 22, upper_A: 22.2, allowable_A: 22 }],
    trials: [{ current_A: 11, method: 'full' }, { current_A: 11.05, method: 'reduced' }] };
  const report = { kind: 'ampacity', active: true, status: 'hit', rank: 4, operator_nodes: 200,
    full_trials: 3, reduced_trials: 8, full_solves: 10, reduced_solves: 80, max_relative_residual: 3e-7,
    rejected: 2, build_s: .1, solve_s: .5, cache: 'memory', verified_bounds: true };
  assert.equal(reportableAmpacity(amp), true); // Saved full-order result.
  for (const verified_bounds of [false, true]) {
    const bounds = { ...amp, thermal_rom: { ...report, verified_bounds } };
    const data = { ampacity: bounds };
    assert.equal(reportableAmpacity(bounds), verified_bounds);
    assert.equal(projectSummary({ savedElectrical: { data } }).allowableA, verified_bounds ? 11 : undefined);
    const csv = buildElectricalCsv(data);
    const networkRow = csv.split('\r\n').find(row => row.startsWith('"network","VIN"'));
    assert.equal(networkRow?.split(',').at(-1), verified_bounds ? '22' : '');
    assert.match(csv, /"max_drop_mV","status","method"/);
    const details = thermalRomDiagnostics(bounds.thermal_rom).join(' ');
    assert.ok(details.includes(verified_bounds ? '下界通过，上界越限' : '尚无全阶复核通过的双侧区间'));
    for (const term of ['已复用', '全阶试算 3 次', '降阶试算 8 次', '预测未通过校验 2 次', '最大相对残差 3e-7'])
      assert.ok(details.includes(term));
  }
  assert.equal(reportableAmpacity({ ...amp, status: 'undetermined', thermal_rom: report }), false);
  const fallback = { ...report, active: false, status: 'fallback', reason: '残差过大', reduced_solves: 0 };
  assert.equal(reportableAmpacity({ ...amp, thermal_rom: fallback }), true);
  assert.ok(thermalRomDiagnostics(fallback).includes('残差过大'));
});
