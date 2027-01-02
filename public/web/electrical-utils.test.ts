import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createDefaultElectrical, standaloneElectricalView,
  refinementRegion,
  normalizeElectrical,
  serializeElectricalConfig,
  setCpuOption,
  revalidateElectricalPorts,
  buildElectricalPayload,
  configureMeshReview,
  sourcePatchCandidate,
  sourcePatchResultLabel,
  highLossCandidate,
  highLossResultLabel,
  netCoarsenResultLabel,
  variableCopperCandidate,
  bindStageArchiveOption,
  renderStageArchive,
  decodeElectricalMaps,
  sampleElectricalAtMM,
  buildElectricalCsv,
} from './electrical-utils.js';
import { createDefaultProject, migrateProjectV061 } from './physics-utils.js';
import { StateStore } from './state.js';

test('New projects may choose acceleration automatically. Legacy preferences and matrix choices survive reload', () => {
  assert.equal(createDefaultElectrical().solver_policy, 'auto_fast');
  for (const saved of [undefined, {}, {solver_policy:'unknown'}, {transient_backend:'gpu'}])
    assert.equal(normalizeElectrical(saved).solver_policy, 'manual');
  const p = createDefaultProject();
  p.runMode = 'pulse';
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', {configurable:true, value:{__NATIVE_DESKTOP__:true}});
    for (const solver of ['auto', 'direct', 'cg']) {
      const el = serializeElectricalConfig({...p.electrical, current_A:20, thermal_mode:'smart', transient_backend:'cpu',
        fast_pulse_cpu:true, adaptive_mesh:{solver}, ports:[5,25].map((x,i) =>
          ({role:i?'out':'in',layer:1,x_mm:x,y_mm:5,w_mm:2,h_mm:2}))});
      assert.equal(el.solver_policy, 'auto_fast');
      const request = buildElectricalPayload({...p,electrical:el}, 'coupled');
      assert.equal(request.adaptive_mesh.solver, solver);
      assert.ok(!('solver_policy' in request));
    }
  } finally {
    if (previous) Object.defineProperty(globalThis,'window',previous);
    else delete globalThis.window;
  }
});

test('refinement rectangle clips in mm, keeps odd edges and reverses without changing contacts', () => {
  const store = new StateStore();
  const el = store.state.project.electrical;
  const r = refinementRegion(101, 9.27, 4.03, -2, 100, 60);
  assert.deepEqual(r, [52.015, 4.635, 95.97, 9.27]);
  assert.deepEqual(refinementRegion(4.03, -2, 101, 9.27, 100, 60), r);
  assert.equal(refinementRegion(-15, 0, -10, 23, 100, 60), null);
  assert.equal(refinementRegion(0, NaN, 10, 23, 100, 60), null);
  el.region_mm = [5, 5, 10, 10];
  store.pushUndo('region');
  el.region_mm = r;
  const contacts = el.ports;
  assert.ok(store.undo());
  assert.deepEqual(el.region_mm, [5, 5, 10, 10]);
  assert.ok(store.redo());
  assert.deepEqual(el.region_mm, r);
  assert.equal(el.ports, contacts);
  assert.deepEqual(serializeElectricalConfig(el).region_mm, r);
});

test('smart desktop large CPU route, explicit opt-out and optional fast 2 s stepping', t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'window', previous);
    else Reflect.deleteProperty(globalThis, 'window');
  });
  const caps = { large_board_cpu:true };
  Object.defineProperty(globalThis, 'window', {
    configurable:true, value:{__NATIVE_DESKTOP__:true, __SOLVER_CAPS__:caps}
  });
  const p = new StateStore().state.project;
  Object.assign(p, {runMode:'pulse', heat:2});
  Object.assign(p.electrical, { current_A: 20, action:'coupled', thermal_mode:'smart', transient_backend:'cpu', auto_time_step:true,
    ports:[5, 25].map((x, i) => ({ role:i ? 'out' : 'in', layer:1, x_mm:x, y_mm:5, w_mm:2, h_mm:2 })) });
  const solve = (settings = {}, action = 'coupled') => buildElectricalPayload({
    ...p, electrical:{...p.electrical, ...settings}
  }, action);
  assert.equal(solve().large_board_cpu, true);
  assert.equal(solve().quadtree_gpu, undefined);
  assert.equal(solve().fast_auto_step, undefined);
  assert.equal(solve({fast_auto_step:true}).fast_auto_step, true);
  const preview = {fast_auto_step:true, quick_estimate:true};
  assert.equal(solve(preview).quick_estimate, true);
  assert.equal(solve({quick_estimate:true}).quick_estimate, undefined);
  assert.equal(solve({fast_auto_step:true}).quick_estimate, undefined);
  assert.equal(solve({...preview, reject_over_target:true}).quick_estimate, undefined);
  assert.equal(solve({...preview, auto_time_step:false}).quick_estimate, undefined);
  assert.equal(solve({...preview, transient_backend:'gpu'}).quick_estimate, undefined);
  assert.equal(solve(preview, 'ampacity').quick_estimate, undefined);
  assert.equal(normalizeElectrical(serializeElectricalConfig({...p.electrical,...preview})).quick_estimate, true);
  assert.equal(normalizeElectrical({fast_auto_step:true}).quick_estimate, false);
  assert.equal(solve({fast_auto_step:true, reject_over_target:true}).fast_auto_step, undefined);
  assert.equal(solve({fast_auto_step:true, transient_backend:'gpu'}).fast_auto_step, undefined);
  assert.equal(solve({fast_auto_step:true, auto_time_step:false}).fast_auto_step, undefined);
  for (const off of [{large_board_cpu:false}, {large_board_cpu:'true'}, {cpu_opt_out:['fast_pulse_cpu']},
    {thermal_mode:'board'}]) assert.equal(solve(off).large_board_cpu, undefined);
  const old = serializeElectricalConfig({ ...p.electrical, large_board_cpu:false });
  assert.equal(normalizeElectrical(old).large_board_cpu, false);
  assert.equal(solve({},'ampacity').large_board_cpu, undefined);
  const adaptive_mesh = { load_focus:true, balanced_focus:true };
  assert.equal(solve({adaptive_mesh}).adaptive_mesh.balanced_focus, undefined);
  const gerber = { ...p, files:[{ name:'top.gtl', text:'M02*' }] };
  const focus = (settings = {}, mode = 'coupled') => buildElectricalPayload({
    ...gerber, electrical:{ ...p.electrical, adaptive_mesh, ...settings }
  }, mode).adaptive_mesh?.balanced_focus;
  assert.equal(focus(), true);
  assert.equal(focus({},'ampacity'), undefined);
  assert.equal(focus({transient_backend:'auto'}), undefined);
  assert.equal(focus({transient_backend:'gpu',quadtree_gpu:true,quadtree_gpu_extended:true}), undefined);
  for (const choice of [{ load_focus:true }, { load_focus:true, balanced_focus:'true' }, {balanced_focus:true}])
    assert.equal(focus({ adaptive_mesh:choice }), undefined);
  const saved = serializeElectricalConfig({ ...p.electrical, adaptive_mesh });
  assert.equal(normalizeElectrical(saved).adaptive_mesh.balanced_focus, true);
  p.runMode = 'steady';
  assert.equal(solve().large_board_cpu, true);
  assert.equal(solve({fast_auto_step:true}).fast_auto_step, undefined);
  caps.large_board_cpu = false;
  assert.equal(solve().large_board_cpu, undefined);
});

test('AMGX opt-in is portable, cannot leak DLL paths, and never promotes a cuDSS or CPU project', t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'window', previous);
    else Reflect.deleteProperty(globalThis, 'window');
  });
  const caps = { amgx:false, cudss:true };
  const desktop = { __NATIVE_DESKTOP__:true, __SOLVER_CAPS__:caps };
  Object.defineProperty(globalThis, 'window', { configurable:true, value:desktop });
  const store = new StateStore();
  const p = store.state.project;
  p.runMode = 'pulse';
  Object.assign(p.electrical, { current_A: 20, action:'coupled', thermal_mode:'smart', transient_backend:'gpu',
    quadtree_gpu:true, quadtree_gpu_extended:true, amgx_root:'never persist this',
    ports:[5, 25].map((x, i) => ({ role:i ? 'out' : 'in', layer:1, x_mm:x, y_mm:5, w_mm:2, h_mm:2 })) });
  for (const flag of [undefined, false, 'true', 1]) {
    const saved = serializeElectricalConfig({ ...p.electrical, quadtree_amgx:flag });
    assert.ok(!('quadtree_amgx' in saved) && !('amgx_root' in saved));
  }
  const old = buildElectricalPayload(p);
  assert.equal(old.transient_backend, 'gpu');
  assert.equal(old.quadtree_amgx, undefined);
  p.electrical.quadtree_amgx = true;
  const saved = store.serializeProject();
  assert.ok(!saved.includes('never persist this'));
  const project = migrateProjectV061(JSON.parse(saved));
  assert.equal(project.electrical.quadtree_amgx, true);
  const solve = (el = {}, action = 'coupled') =>
    buildElectricalPayload({...project, electrical:{...project.electrical, ...el}}, action);
  assert.equal(solve().transient_backend, 'cpu');
  assert.equal(solve().quadtree_gpu, undefined);
  assert.equal(solve().quadtree_amgx, undefined);
  assert.equal(project.electrical.quadtree_amgx, true);
  caps.amgx = true;
  assert.equal(solve().quadtree_amgx, true);
  assert.equal(solve().amgx_reuse, 'resetup');
  assert.equal(solve().large_board_amgx, undefined);
  assert.equal(solve({large_board_amgx:true}).large_board_amgx, true);
  assert.equal(solve({large_board_amgx:1}).large_board_amgx, undefined);
  assert.equal(solve({large_board_amgx:true, quadtree_amgx:false}).large_board_amgx, undefined);
  assert.equal(solve().cudss_refine_reuse, undefined);
  assert.equal(solve({}, 'ampacity').quadtree_amgx, undefined);
  assert.equal(solve({}, 'ampacity').mixed_backend, 'amgx');
  assert.equal(solve({large_board_amgx:true}, 'ampacity').large_board_amgx, true);
  assert.equal(solve({large_board_amgx:true}, 'ampacity').quadtree_gpu, undefined);
  caps.amgx=false;
  assert.equal(solve({}, 'ampacity').transient_backend, 'cpu');
  assert.equal(solve({}, 'ampacity').mixed_backend, 'auto');
  assert.equal(solve({}, 'ampacity').gpu_route_reason, 'ampacity_amgx_not_ready');
  caps.amgx=true;
  for (const opt of [{transient_backend:'auto'}, {transient_backend:'cpu'}, {quadtree_gpu:false},
    {quadtree_gpu_extended:false}, {thermal_mode:'board'}, {quadtree_amgx:'true'}]) {
    assert.equal(solve(opt).quadtree_amgx, undefined);
  }
  desktop.__NATIVE_DESKTOP__ = false;
  assert.equal(solve().quadtree_amgx, undefined);
});

test('smart coupled pulse experiments require explicit boolean flags and native GPU selection', () => {
  const store = new StateStore();
  const p = store.state.project;
  p.runMode = 'pulse';
  Object.assign(p.electrical, { current_A: 20, thermal_mode: 'smart', transient_backend: 'gpu',
    ports: [5, 25].map((x, i) => ({ role: i ? 'out' : 'in', layer: 1, x_mm: x, y_mm: 5, w_mm: 2, h_mm: 2 })) });
  for (const flag of [undefined, false, 'true', 'false', 1]) {
    const saved = serializeElectricalConfig({ ...p.electrical, auto_time_step: flag, quadtree_gpu: flag });
    assert.ok(!('auto_time_step' in saved) && !('quadtree_gpu' in saved));
  }
  Object.assign(p.electrical, { auto_time_step: true, quadtree_gpu: true });
  const project = migrateProjectV061(JSON.parse(store.serializeProject()));
  const solve = (action = 'coupled') => buildElectricalPayload(project, action);
  assert.equal(solve().auto_time_step, true);
  assert.equal(solve().quadtree_gpu, undefined);
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable: true, value: { __NATIVE_DESKTOP__: true } });
    assert.equal(solve().quadtree_gpu, true);
    assert.equal(solve('ampacity').quadtree_gpu, undefined);
    assert.equal(solve('ampacity').auto_time_step, undefined);
    project.electrical.transient_backend = 'auto';
    assert.equal(solve().quadtree_gpu, undefined);
    project.electrical.transient_backend = 'gpu';
    project.runMode = 'periodic';
    assert.equal(solve().auto_time_step, undefined);
    assert.equal(solve().quadtree_gpu, undefined);
    project.runMode = 'pulse';
    project.electrical.thermal_mode = 'board';
    assert.equal(solve().auto_time_step, undefined);
    assert.equal(solve().quadtree_gpu, undefined);
  } finally {
    if (previous) Object.defineProperty(globalThis, 'window', previous);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('Opt-in polynomial solver, GPU size fallback, rejection and sweep are scoped to the chosen action', () => {
  const store = new StateStore();
  const p = store.state.project;
  p.electrical.current_A = 20;
  p.runMode = 'pulse';
  Object.assign(p.electrical, {
    solver_policy:'manual', thermal_mode:'smart', transient_backend:'cpu',
    auto_time_step:true, fast_pulse_cpu:true, cpu_chebyshev:true,
    reject_over_target:true, gpu_cpu_fallback:true,
    adaptive_mesh:{enabled:true, solver:'auto', max_extra_level:1},
    ports:[5,25].map((x,i) => ({role:i?'out':'in',layer:1,x_mm:x,y_mm:5,w_mm:2,h_mm:2})),
  });
  p.electrical.search.response_model = true;
  const project = migrateProjectV061(JSON.parse(store.serializeProject()));
  const previous = Object.getOwnPropertyDescriptor(globalThis,'window');
  try {
    Object.defineProperty(globalThis,'window',{configurable:true,value:{__NATIVE_DESKTOP__:true}});
    const solve = (mode='coupled') => buildElectricalPayload(project,mode);
    assert.equal(solve().cpu_chebyshev,true);
    assert.equal(solve().reject_over_target,true);
    assert.equal(solve().adaptive_mesh.solver,'cg');
    assert.equal(solve().adaptive_mesh.max_extra_level,1);
    assert.equal(solve('ampacity').search.response_model,true);
    assert.equal(solve('ampacity').adaptive_mesh.solver,'auto');
    assert.equal(solve('ampacity').reject_over_target,undefined);
    assert.equal(solve('ampacity').cpu_chebyshev,undefined);
    project.electrical.auto_time_step = false;
    assert.equal(solve().reject_over_target,undefined);
    Object.assign(project.electrical,{transient_backend:'gpu', quadtree_gpu:true, fast_pulse_cpu:false});
    assert.equal(solve().fast_pulse_cpu,true);
    assert.equal(solve().cpu_chebyshev,true);
    project.electrical.gpu_cpu_fallback = false;
    assert.equal(solve().fast_pulse_cpu,undefined);
    assert.equal(solve().cpu_chebyshev,undefined);
    const defaults = serializeElectricalConfig({cpu_chebyshev:'true',gpu_cpu_fallback:1,reject_over_target:'false'});
    assert.ok(!('cpu_chebyshev' in defaults || 'gpu_cpu_fallback' in defaults || 'reject_over_target' in defaults));
  } finally {
    if (previous) Object.defineProperty(globalThis,'window',previous);
    else Reflect.deleteProperty(globalThis,'window');
  }
});

test('enclosure Schur acceleration requires explicit native CPU opt-in and a supported fixed boundary', () => {
  const store = new StateStore();
  const p = store.state.project;
  p.electrical.current_A = 20;
  assert.equal(p.electrical.bordered_amg_cpu, false);
  assert.equal(p.electrical.krylov_history, false);
  p.runMode = 'pulse';
  p.environment.mode = 'metal';
  Object.assign(p.electrical, {
    solver_policy: 'manual', thermal_mode: 'smart', transient_backend: 'cpu', fast_pulse_cpu: true, bordered_amg_cpu: true,
    cpu_chebyshev: true, krylov_history: true,
    ports: [5, 25].map((x, i) => ({ role: i ? 'out' : 'in', layer: 1, x_mm: x, y_mm: 5, w_mm: 2, h_mm: 2 })),
  });
  const project = migrateProjectV061(JSON.parse(store.serializeProject()));
  const el = project.electrical;
  const solve = (overrides = {}, action = 'coupled') => buildElectricalPayload({ ...project, ...overrides }, action);
  assert.equal(el.bordered_amg_cpu, true);
  assert.equal(el.krylov_history, true);
  assert.equal(solve().krylov_history, undefined);
  assert.equal(solve().bordered_amg_cpu, undefined);
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable: true, value: { __NATIVE_DESKTOP__: true } });
    assert.equal(solve().bordered_amg_cpu, true);
    assert.equal(solve().krylov_history, true);
    assert.equal(solve({ environment: {mode:'plastic'} }).krylov_history, true);
    assert.equal(solve({ ecu: {enabled:true} }).krylov_history, undefined);
    assert.equal(solve({ environment:{mode:'bare'} }).krylov_history, undefined);
    assert.equal(solve({}, 'ampacity').krylov_history, undefined);
    for (const change of [{cpu_chebyshev:false}, {bordered_amg_cpu:false}, {fast_pulse_cpu:false},
      {transient_backend:'gpu', quadtree_gpu:true, gpu_cpu_fallback:true}, {krylov_history:1}]) {
      assert.equal(solve({electrical:{...el,...change}}).krylov_history, undefined);
    }
    assert.equal(serializeElectricalConfig({krylov_history:'true'}).krylov_history, undefined);
    assert.equal(solve().adaptive_mesh.solver, 'cg');
    assert.equal(solve({ environment: { mode: 'plastic' } }).bordered_amg_cpu, true);
    assert.equal(solve({ environment: { mode: 'bare' } }).bordered_amg_cpu, undefined);
    const heatsinkBlocks = [{ dynamic: true, pads: [[1, 5, 5, 1, 1, 2]] }];
    assert.equal(solve({ heatsinkBlocks }).bordered_amg_cpu, undefined);
    assert.equal(solve({ heatsinkBlocks, ecu: { enabled: true } }).bordered_amg_cpu, true);
    for (const nonlinear of [{ autoNaturalConv: true }, { copperK: { enabled: true } },
      { convectionInputMode: 'conv_only', radiation: { enabled: true } }]) {
      assert.equal(solve({ nonlinear: { ...nonlinear, enabled: true } }).bordered_amg_cpu, undefined);
      assert.equal(solve({ nonlinear: { ...nonlinear, enabled: false } }).bordered_amg_cpu, true);
    }
    assert.equal(solve({}, 'ampacity').bordered_amg_cpu, undefined);
    assert.equal(solve({ runMode: 'steady' }).bordered_amg_cpu, undefined);
    for (const change of [{ thermal_mode: 'board' }, { fast_pulse_cpu: false }, { transient_backend: 'auto' },
      { transient_backend: 'gpu', quadtree_gpu: true, gpu_cpu_fallback: true }]) {
      assert.equal(solve({ electrical: { ...el, ...change } }).bordered_amg_cpu, undefined);
    }
    for (const flag of [undefined, false, 'true', 'false', 1]) {
      const electrical = { ...el, bordered_amg_cpu: flag };
      assert.ok(!('bordered_amg_cpu' in serializeElectricalConfig(electrical)));
      assert.equal(solve({ electrical }).bordered_amg_cpu, undefined);
    }
  } finally {
    if (previous) Object.defineProperty(globalThis, 'window', previous);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('only submitted native smart and regional coupled solves can pause, including restored projects', () => {
  assert.equal(normalizeElectrical({}).pause_after_mesh, false);
  assert.equal(normalizeElectrical({pause_after_mesh: 'true'}).pause_after_mesh, false);
  const store = new StateStore();
  const p = store.state.project;
  p.runMode = 'pulse';
  Object.assign(p.electrical, { current_A: 20, enabled: true, thermal_mode: 'smart', action: 'coupled',
    ports: [5, 25].map((x, i) => ({ role: i ? 'out' : 'in', layer: 1, x_mm: x, y_mm: 5, w_mm: 2, h_mm: 2 })) });
  const legacy = buildElectricalPayload(p);
  assert.equal(configureMeshReview(p, legacy, true), true);
  assert.ok(!('pause_after_mesh' in legacy));
  assert.ok(!('pause_after_mesh' in serializeElectricalConfig(p.electrical)));
  p.electrical.pause_after_mesh = true;
  const project = migrateProjectV061(JSON.parse(store.serializeProject()));
  assert.equal(project.electrical.pause_after_mesh, true);
  const probe = buildElectricalPayload(project);
  assert.ok(!('pause_after_mesh' in probe));
  for (const runMode of ['pulse', 'steady']) {
    for (const thermal_mode of ['smart', 'region']) {
      const formal = { ...probe, thermal_mode };
      assert.equal(configureMeshReview({ ...project, runMode }, formal, true), true);
      assert.equal(formal.pause_after_mesh, true);
    }
  }
  for (const patch of [{ action:'ampacity' }, { action:'dc' }, { thermal_mode:'full_fine' }, { thermal_mode:'board' }]) {
    const request = { ...probe, ...patch };
    assert.equal(configureMeshReview(project, request, true), false);
    assert.ok(!('pause_after_mesh' in request));
  }
  assert.equal(configureMeshReview(project, probe, false), false);
  assert.equal(configureMeshReview({ ...project, runMode:'periodic' }, probe, true), false);
  assert.ok(!('pause_after_mesh' in probe));
});

test('archive checkbox controls one submission and cannot migrate to another project or board', () => {
  const checkbox = Object.assign(new EventTarget(), { checked:true });
  let project = createDefaultProject();
  const option = bindStageArchiveOption(checkbox, () => project);
  const submit = () => {
    const request = { action:'coupled', thermal_mode:'smart' };
    configureMeshReview(project, request, true, option.selected());
    return request;
  };
  const enable = () => { checkbox.checked = true; checkbox.dispatchEvent(new Event('change')); };
  assert.equal(checkbox.checked, false);
  assert.ok(!('save_stage_data' in submit()));
  enable();
  assert.deepEqual(submit(), {action:'coupled',thermal_mode:'smart',save_stage_data:true});
  option.clear();
  assert.ok(!('save_stage_data' in submit()));
  enable();
  project = createDefaultProject();
  assert.ok(!('save_stage_data' in submit()));
  enable();
  project.files = [];
  assert.ok(!('save_stage_data' in submit()));
  assert.equal(checkbox.checked, false);
});

test('stage archive path and partial-save messages are plain text and clear with the result', () => {
  const target = { hidden:true, textContent:'', set innerHTML(_value: string) { assert.fail('untrusted markup'); } };
  const path = String.raw`C:\测试\<img src=x>\run`;
  renderStageArchive(target, {path, stages:['input','mesh'],warnings:['<b>没有可用空间</b>']});
  assert.equal(target.hidden,false);
  assert.ok(target.textContent.includes(path));
  assert.match(target.textContent, /已保存 2 个阶段.*\n测试数据未完整保存.*<b>没有可用空间<\/b>/);
  renderStageArchive(target, {path,stages:['input'],warnings:[]});
  assert.doesNotMatch(target.textContent, /未完整/);
  renderStageArchive(target, null);
  assert.equal(target.hidden,true);
  assert.equal(target.textContent,'');
});

test('stage archives require fresh explicit consent for a native coupled run, even after import', () => {
  const store = new StateStore();
  const raw = JSON.parse(store.serializeProject());
  raw.runMode = 'pulse';
  Object.assign(raw.electrical, { current_A: 20, enabled: true, action: 'coupled', thermal_mode: 'smart', save_stage_data: true,
    ports: [5, 25].map((x, i) => ({ role: i ? 'out' : 'in', layer: 1, x_mm: x, y_mm: 5, w_mm: 2, h_mm: 2 })) });
  store.loadProject(raw);
  const p = store.state.project;
  assert.ok(!('save_stage_data' in p.electrical));
  assert.ok(!('save_stage_data' in JSON.parse(store.serializeProject()).electrical));
  for (const action of ['coupled', 'dc', 'ampacity']) {
    const request = buildElectricalPayload(p, action);
    assert.ok(!('save_stage_data' in request));
    configureMeshReview(p, request, true);
    assert.ok(!('save_stage_data' in request));
    configureMeshReview(p, request, false, true);
    assert.ok(!('save_stage_data' in request));
    configureMeshReview(p, request, true, true);
    assert.equal(request.save_stage_data, action === 'coupled' ? true : undefined);
  }
  for (const thermal_mode of ['smart', 'region', 'board', 'legacy', 'full_fine']) {
    const request = { ...buildElectricalPayload(p), thermal_mode };
    configureMeshReview(p, request, true, 'true');
    assert.ok(!('save_stage_data' in request));
    configureMeshReview(p, request, true, true);
    assert.equal(request.save_stage_data, ['smart', 'region'].includes(thermal_mode) ? true : undefined);
    assert.ok(!('pause_after_mesh' in request));
  }
});

test('high copper loss protection is a separate CPU opt-in and preserves saved preferences', t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'window', previous);
    else Reflect.deleteProperty(globalThis, 'window');
  });
  Object.defineProperty(globalThis, 'window', { configurable:true, value:{ __NATIVE_DESKTOP__:true } });
  const store = new StateStore();
  const raw = JSON.parse(store.serializeProject());
  raw.files = [{ name:'top.gtl', text:'M02*' }];
  raw.runMode = 'pulse';
  Object.assign(raw.electrical, { current_A: 20, enabled:true, action:'coupled', thermal_mode:'smart', transient_backend:'cpu',
    ports:[5,25].map((x, i) => ({ role:i ? 'out' : 'in', layer:1, x_mm:x, y_mm:5, w_mm:2, h_mm:2 })) });
  const flag = (p, action = 'coupled') => buildElectricalPayload(p, action).adaptive_mesh?.protect_high_loss;
  assert.equal(flag(raw), undefined);
  for (const value of [false, 'true', 1, {active:true}]) {
    raw.electrical.adaptive_mesh.protect_high_loss = value;
    assert.equal(flag(raw), undefined);
    assert.ok(!('protect_high_loss' in serializeElectricalConfig(raw.electrical).adaptive_mesh));
  }
  raw.electrical.adaptive_mesh.protect_high_loss = true;
  store.loadProject(raw);
  const p = store.state.project, el = p.electrical, mesh = el.adaptive_mesh;
  assert.equal(flag(p), true);
  assert.equal(buildElectricalPayload(p).adaptive_mesh.load_focus, undefined);
  assert.equal(flag({...p, files:[]}), undefined);
  for (const action of ['ampacity','dc']) assert.equal(flag(p, action), undefined);
  for (const runMode of ['pulse','steady']) {
    p.runMode = runMode;
    assert.equal(highLossCandidate(p), true);
    assert.equal(flag(p), true);
    for (const option of [
      {transient_backend:'auto'}, {transient_backend:'gpu'}, {thermal_mode:'board'},
      {thermal_mode:'region', region_mm:[10,10,2,2]}, {adaptive_mesh:{...mesh,max_level:0}},
    ]) assert.equal(flag({...p,electrical:{...el,...option}}), undefined);
  }
  Object.assign(mesh, {load_focus:true, balanced_focus:true});
  assert.equal(flag(p), true);
  assert.equal(buildElectricalPayload(p).adaptive_mesh.balanced_focus, true);
  mesh.source_patch_detail = true;
  assert.equal(highLossCandidate(p), false);
  assert.equal(flag(p), undefined);
  assert.equal(JSON.parse(store.serializeProject()).electrical.adaptive_mesh.protect_high_loss, true);
  mesh.source_patch_detail = false;
  assert.equal(flag(p), true);
});

test('high copper loss labels distinguish actual protection from budget fallback', () => {
  for (const invalid of [null, false, {}, {active:'true'}]) assert.equal(highLossResultLabel(invalid), '');
  assert.equal(highLossResultLabel({active:false, reason:'内存不足'}), '未启用 · 内存不足');
  assert.equal(highLossResultLabel({active:true, networks:2, power_pixels:17, protected_cells:23}),
    '已启用 · 2 路电网 · 17 个高铜耗像素 · 保护 23 个基础格');
});

test('net coarsening only opts in for standard desktop CPU Gerber coupling', () => {
  const store = new StateStore();
  const raw = JSON.parse(store.serializeProject());
  raw.runMode = 'steady';
  raw.files = [{ name:'top.gtl', text:'M02*' }];
  Object.assign(raw.electrical, { current_A: 20, enabled:true, action:'coupled', thermal_mode:'smart', transient_backend:'cpu',
    ports: [5, 25].map((x, i) => ({ role:i ? 'out' : 'in', layer:1, x_mm:x, y_mm:5, w_mm:2, h_mm:2 })) });
  const flag = (p, action = 'coupled') => buildElectricalPayload(p, action).adaptive_mesh?.net_coarsen;
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{ __NATIVE_DESKTOP__:true } });
    assert.equal(flag(raw), undefined);
    raw.electrical.adaptive_mesh.net_coarsen = 'true';
    assert.equal(flag(raw), undefined);
    Object.assign(raw.electrical.adaptive_mesh, { net_coarsen:true, source_edge_detail:true });
    store.loadProject(raw);
    const p = store.state.project;
    const el = p.electrical;
    const mesh = el.adaptive_mesh;
    assert.equal(JSON.parse(store.serializeProject()).electrical.adaptive_mesh.net_coarsen, true);
    assert.equal(flag(p), true);
    assert.equal(flag({ ...p, runMode:'pulse' }), true);
    assert.equal(buildElectricalPayload(p).adaptive_mesh.source_edge_detail, true);
    assert.equal(flag({ ...p, files:[] }), undefined);
    assert.equal(flag(p, 'ampacity'), undefined);
    for (const option of [{ transient_backend:'gpu' }, { transient_backend:'auto' }, { thermal_mode:'board' }]) {
      assert.equal(flag({ ...p, electrical:{ ...el, ...option } }), undefined);
    }
    for (const option of [{ max_level:1 }, { max_extra_level:1 }, { via_refine_indices:[0] },
      { load_focus:true }, { load_focus:true, balanced_focus:true }, { source_patch_detail:true }]) {
      assert.equal(flag({ ...p, electrical:{ ...el, adaptive_mesh:{ ...mesh, ...option } } }), undefined);
    }
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{} });
    assert.equal(flag(p), undefined);
    assert.equal(JSON.parse(store.serializeProject()).electrical.adaptive_mesh.net_coarsen, true);
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'window', descriptor);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('net coarsening labels show actual merged groups or fallback details', () => {
  assert.equal(netCoarsenResultLabel({active:'true'}), '');
  assert.equal(netCoarsenResultLabel({active:false, reason:'已复核'}), '沿用原网格 · 已复核');
  assert.equal(netCoarsenResultLabel({active:true, before_leaves:1500, after_leaves:1200, merged_groups:100}),
    '已合并 · 平面叶格 1,500 → 1,200 · 100 组');
});

test('source patches round-trip as an opt-in for eligible desktop Gerber steady solves', () => {
  const store = new StateStore();
  const raw = JSON.parse(store.serializeProject());
  raw.runMode = 'steady';
  raw.files = [{ name:'top.gtl', text:'M02*' }];
  Object.assign(raw.electrical, { current_A: 20, enabled:true, action:'coupled', thermal_mode:'smart',
    ports: [5, 25].map((x, i) => ({ role:i ? 'out' : 'in', layer:1, x_mm:x, y_mm:5, w_mm:2, h_mm:2 })) });
  const flag = (p, action = 'coupled') => buildElectricalPayload(p, action).adaptive_mesh?.source_patch_detail;
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{ __NATIVE_DESKTOP__:true } });
    assert.equal(sourcePatchCandidate(raw), true);
    assert.equal(flag(raw), undefined);
    raw.electrical.adaptive_mesh.source_patch_detail = 'true';
    assert.equal(flag(raw), undefined);
    Object.assign(raw.electrical.adaptive_mesh, {source_patch_detail:true, source_patch_dense:true, load_focus:true});
    store.loadProject(raw);
    const p = store.state.project;
    const saved = JSON.parse(store.serializeProject());
    assert.equal(saved.electrical.adaptive_mesh.source_patch_detail, true);
    assert.ok(!('source_patch_dense' in saved.electrical.adaptive_mesh));
    assert.equal(flag(p), true);
    assert.equal(flag(p, 'ampacity'), true);
    assert.equal(flag(p, 'dc'), undefined);
    assert.equal(buildElectricalPayload(p).adaptive_mesh.load_focus, true);
    assert.ok(!('source_patch_dense' in buildElectricalPayload(p).adaptive_mesh));

    const archive = buildElectricalPayload(p);
    assert.ok(configureMeshReview(p, archive, true, true));
    assert.equal(archive.save_stage_data, true);
    assert.ok(!('source_patch_detail' in archive.adaptive_mesh));
    assert.equal(archive.adaptive_mesh.load_focus, true);
    assert.equal(flag(p), true);

    for (const disallowed of [{runMode:'pulse'}, {files:[]}, {environment:{mode:'metal'}},
      {ecu:{enabled:true}}, {heatsinkBlocks:[{}]}]) {
      assert.equal(flag({...p, ...disallowed}), undefined);
    }
    for (const electrical of [{...p.electrical, thermal_mode:'board'},
      {...p.electrical, thermal_mode:'region', region_mm:[30,30,6,6]},
      {...p.electrical, additional_networks:[{name:'other', current_A:2, ports:p.electrical.ports}]}]) {
      assert.equal(flag({...p, electrical}), undefined);
    }
    Object.defineProperty(globalThis, 'window', { configurable:true, value:{} });
    assert.equal(flag(p), undefined);
    store.setElectricalRuntime('ampacity', { adaptive_mesh:{ source_patch_detail:{ active:true } } });
    const revision = store.state.projectRevision;
    p.electrical.adaptive_mesh.source_patch_detail = false;
    store.markProjectDirty();
    assert.equal(store.state.projectRevision, revision+1);
    assert.equal(store.state.electricalRuntime.stale, true);
    assert.ok(!('source_patch_detail' in JSON.parse(store.serializeProject()).electrical.adaptive_mesh));
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'window', descriptor);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('source patch result labels report the effective mesh and fallback reason', () => {
  assert.equal(sourcePatchResultLabel(null), '');
  assert.equal(sourcePatchResultLabel({active:false}), '沿用原网格');
  assert.equal(sourcePatchResultLabel({active:false, reason:'铜图边界未对齐'}), '已回退 · 铜图边界未对齐');
  assert.equal(sourcePatchResultLabel({active:false, reason:'候选过密', scale:2, sampled_mm2:6}),
    '已回退 · 候选过密 · 候选网格 2× · 6 mm²');
  assert.equal(sourcePatchResultLabel({active:true, native_mm:.03125, scale:4,
    sampled_mm2:14.109375, leaves:4762, halo:1}), '已启用 · 31.25 μm（4×） · 14.109 mm² · 4,762 个叶元 · 1 圈缓冲');
});

test('CPU opt-outs round-trip only as UI preferences, defaults and old projects stay off', () => {
  const legacy = normalizeElectrical({ transient_backend: 'cpu', thermal_mode: 'smart' });
  assert.equal(legacy.fast_pulse_cpu, false);
  assert.equal(legacy.cpu_chebyshev, false);
  assert.equal(legacy.bordered_amg_cpu, false);
  assert.ok(!('cpu_opt_out' in serializeElectricalConfig(legacy)));
  const store = new StateStore();
  const p = store.state.project;
  p.runMode = 'pulse';
  Object.assign(p.electrical, { current_A: 20, thermal_mode: 'smart', transient_backend: 'cpu', fast_pulse_cpu: true,
    ports: [5, 25].map((x, i) => ({ role: i ? 'out' : 'in', layer: 1, x_mm: x, y_mm: 5, w_mm: 2, h_mm: 2 })) });
  setCpuOption(p.electrical, 'cpu_chebyshev', false);
  setCpuOption(p.electrical, 'bordered_amg_cpu', false);
  const project = migrateProjectV061(JSON.parse(store.serializeProject()));
  const el = project.electrical;
  assert.deepEqual(el.cpu_opt_out, ['cpu_chebyshev', 'bordered_amg_cpu']);
  assert.ok(!('cpu_opt_out' in buildElectricalPayload(project)));
  setCpuOption(el, 'bordered_amg_cpu', true);
  assert.deepEqual(el.cpu_opt_out, ['cpu_chebyshev']);
  setCpuOption(el, 'cpu_chebyshev', true);
  assert.ok(!('cpu_opt_out' in serializeElectricalConfig(el)));
  assert.ok(!('cpu_opt_out' in normalizeElectrical({ cpu_opt_out: ['auto_time_step', 1] })));
});

test('temperature-dependent copper acceleration needs explicit native CPU opt-in and all solver gates', t => {
  const p = createDefaultProject();
  p.runMode = 'pulse';
  p.sources = [];
  p.heatsinkBlocks = [];
  p.environment.mode = 'bare';
  p.nonlinear.enabled = true;
  p.nonlinear.copperK.enabled = true;
  p.nonlinear.copperK.level = 1;
  Object.assign(p.electrical, { current_A: 20, enabled:true, action:'coupled', thermal_mode:'smart',
    solver_policy:'manual', transient_backend:'cpu', fast_pulse_cpu:true, fast_pulse_reference:true,
    ports:[5,25].map((x,i) => ({role:i ? 'out' : 'in', layer:1, x_mm:x, y_mm:5, w_mm:2, h_mm:2})) });
  const el = p.electrical;
  assert.equal(el.variable_copper_amg, false);
  assert.ok(!('variable_copper_amg' in serializeElectricalConfig(el)));
  assert.equal(variableCopperCandidate(p), true);
  el.variable_copper_amg = true;
  assert.equal(buildElectricalPayload(p).variable_copper_amg, undefined);
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  t.after(() => {
    if (previous) Object.defineProperty(globalThis,'window',previous);
    else Reflect.deleteProperty(globalThis,'window');
  });
  Object.defineProperty(globalThis, 'window', {configurable:true,value:{__NATIVE_DESKTOP__:true}});
  const payload = buildElectricalPayload(p);
  assert.equal(payload.variable_copper_amg, true);
  assert.equal(payload.fast_pulse_cpu, true);
  assert.equal(payload.fast_pulse_reference, undefined);
  assert.equal(payload.adaptive_mesh.solver,'cg');
  assert.equal(normalizeElectrical(serializeElectricalConfig(el)).variable_copper_amg,true);
  assert.equal(payload.reuse_thermal_pattern, undefined);
  const reuse = {...el, reuse_thermal_pattern:true};
  assert.equal(normalizeElectrical(serializeElectricalConfig(reuse)).reuse_thermal_pattern, true);
  const withReuse = electrical => buildElectricalPayload({...p, electrical});
  assert.equal(withReuse(reuse).reuse_thermal_pattern, true);
  assert.equal(withReuse(reuse).cudss_refine_reuse, undefined);
  const gpu = {...reuse, transient_backend:'gpu', fast_pulse_cpu:false, variable_copper_amg:false,
    quadtree_gpu:true, quadtree_gpu_extended:true};
  const opted = withReuse(gpu);
  assert.equal(opted.reuse_thermal_pattern, true);
  assert.equal(opted.cudss_refine_reuse, true);
  assert.equal(opted.cache_gpu_symmetry, true);
  const amgx = {...gpu, quadtree_amgx:true};
  assert.equal(withReuse(amgx).transient_backend, 'cpu');
  assert.equal(withReuse(amgx).reuse_thermal_pattern, undefined);
  Object.assign(globalThis.window, { __SOLVER_CAPS__:{ amgx:true } });
  const amgxReuse = withReuse(amgx);
  assert.equal(amgxReuse.quadtree_amgx, true);
  assert.equal(amgxReuse.reuse_thermal_pattern, true);
  assert.equal(amgxReuse.cache_gpu_symmetry, true);
  assert.equal(amgxReuse.cudss_refine_reuse, undefined);
  for (const off of [{quadtree_gpu_extended:false}, {auto_time_step:true}, {transient_backend:'auto'},
    {reuse_thermal_pattern:'true'}, {quadtree_gpu:false}]) {
    const result = withReuse({...gpu, ...off});
    assert.equal(result.reuse_thermal_pattern, undefined);
    assert.equal(result.cudss_refine_reuse, undefined);
    assert.equal(result.cache_gpu_symmetry, undefined);
  }
  for (const value of [false,undefined,'true',1]) {
    assert.equal(buildElectricalPayload({...p,electrical:{...el,variable_copper_amg:value}}).variable_copper_amg,undefined);
  }
  for (const change of [{fast_pulse_cpu:false}, {transient_backend:'auto'}, {transient_backend:'gpu',quadtree_gpu:true,gpu_cpu_fallback:true},
    {quadtree_gpu:true}, {auto_time_step:true}, {thermal_mode:'board'}, {action:'dc'}, {action:'ampacity'},
    {additional_networks:[{name:'W',current_A:2,ports:el.ports}]}]) {
    const other = {...p,electrical:{...el,...change}};
    assert.equal(variableCopperCandidate(other),false);
    assert.equal(buildElectricalPayload(other).variable_copper_amg,undefined);
  }
  const nl = p.nonlinear;
  for (const change of [{runMode:'steady'}, {environment:{mode:'plastic'}}, {ecu:{enabled:true}}, {sources:[['P']]},
    {heatsinkBlocks:[{dynamic:false}]}, {nonlinear:{...nl,enabled:false}}, {nonlinear:{...nl,copperK:{enabled:false}}},
    {nonlinear:{...nl,copperK:{enabled:true,level:2}}}, {nonlinear:{...nl,autoNaturalConv:true}},
    {nonlinear:{...nl,convectionInputMode:'conv_only',radiation:{enabled:true}}}]) {
    const other = {...p,...change};
    assert.equal(variableCopperCandidate(other),false);
    assert.equal(buildElectricalPayload(other).variable_copper_amg,undefined);
  }
});

test('CPU initial guess reuse only applies to native CPU smart coupled pulses', () => {
  const store = new StateStore();
  const p = store.state.project;
  assert.equal(p.electrical.fast_pulse_cpu, false);
  assert.equal(p.electrical.fast_pulse_reference, false);
  p.sources = [];
  p.electrical.fast_pulse_reference = true;
  p.runMode = 'pulse';
  Object.assign(p.electrical, { current_A: 20, thermal_mode: 'smart', transient_backend: 'cpu', fast_pulse_cpu: true,
    ports: [5, 25].map((x, i) => ({ role: i ? 'out' : 'in', layer: 1, x_mm: x, y_mm: 5, w_mm: 2, h_mm: 2 })) });
  const project = migrateProjectV061(JSON.parse(store.serializeProject()));
  const solve = (action = 'coupled') => buildElectricalPayload(project, action);
  assert.equal(project.electrical.fast_pulse_cpu, true);
  assert.equal(project.electrical.fast_pulse_reference, true);
  assert.equal(solve().fast_pulse_reference, undefined);
  assert.equal(solve().fast_pulse_cpu, undefined);
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  try {
    Object.defineProperty(globalThis, 'window', { configurable: true, value: { __NATIVE_DESKTOP__: true } });
    assert.equal(solve().fast_pulse_cpu, true);
    assert.equal(solve().fast_pulse_reference, true);
    assert.equal(solve('ampacity').fast_pulse_reference, undefined);
    project.sources = [['Q',1,20,5,1,1,1]];
    assert.equal(solve().fast_pulse_reference, undefined);
    project.sources = [];
    project.electrical.additional_networks = [{name:'B',current_A:1,ports:project.electrical.ports}];
    assert.equal(solve().fast_pulse_reference, undefined);
    project.electrical.additional_networks = [];
    assert.equal(solve('ampacity').fast_pulse_cpu, undefined);
    for (const backend of ['auto', 'gpu']) {
      project.electrical.transient_backend = backend;
      assert.equal(solve().fast_pulse_cpu, undefined);
    }
    project.electrical.transient_backend = 'cpu';
    project.electrical.auto_time_step = true;
    assert.equal(solve().fast_pulse_cpu, true);
    assert.equal(solve().auto_time_step, true);
    project.electrical.auto_time_step = false;
    project.runMode = 'periodic';
    assert.equal(solve().fast_pulse_cpu, undefined);
    project.runMode = 'pulse';
    project.electrical.thermal_mode = 'board';
    assert.equal(solve().fast_pulse_cpu, undefined);
    project.electrical.thermal_mode = 'smart';
    for (const flag of [undefined, false, 'true', 'false', 1]) {
      project.electrical.fast_pulse_cpu = flag;
      assert.ok(!('fast_pulse_cpu' in serializeElectricalConfig(project.electrical)));
      assert.equal(solve().fast_pulse_reference, undefined);
      assert.equal(solve().fast_pulse_cpu, undefined);
    }
  } finally {
    if (previous) Object.defineProperty(globalThis, 'window', previous);
    else Reflect.deleteProperty(globalThis, 'window');
  }
});

test('electrical mesh policy survives project round trips and matches both solve actions', () => {
  const store = new StateStore();
  const p = store.state.project;
  p.electrical.current_A = 20;
  assert.equal(p.electrical.thermal_mode, 'board');
  assert.equal(p.electrical.transient_backend, 'auto');
  assert.equal(normalizeElectrical({ enabled: true }).transient_backend, 'cpu');
  p.electrical.transient_backend = 'gpu';
  p.electrical.ports = [5, 25].map((x, i) => ({ name: `P${i}`, role: i ? 'out' : 'in',
    layer: 1, x_mm: x, y_mm: 5, w_mm: 2, h_mm: 2 }));
  for (const mode of ['board', 'smart', 'region', 'full_fine', 'legacy']) {
    Object.assign(p.electrical, { thermal_mode: mode, region_mm: [10, 8, 4, 3], fine_cell_mm: 0.625 });
    const project = migrateProjectV061(JSON.parse(store.serializeProject()));
    assert.equal(project.electrical.thermal_mode, mode);
    for (const action of ['ampacity', 'coupled']) {
      const payload = buildElectricalPayload(project, action);
      assert.equal(payload.transient_backend, 'gpu');
      assert.equal(payload.thermal_mode, mode === 'legacy' ? undefined : mode);
      assert.equal(Boolean(payload.adaptive_mesh?.enabled), ['region', 'smart'].includes(mode));
      assert.deepEqual(payload.region_mm, mode === 'region' ? [10, 8, 4, 3] : undefined);
      assert.equal(payload.fine_cell_mm, mode === 'full_fine' ? 0.625 : undefined);
    }
  }
  assert.equal(normalizeElectrical({ adaptive_mesh: { enabled: true } }).thermal_mode, 'legacy');
  Object.assign(p.electrical, { thermal_mode: 'region', region_mm: [0, 0, 5, 5] });
  assert.throws(() => buildElectricalPayload(p, 'coupled'), /矩形/);
  assert.equal(buildElectricalPayload(p, 'dc').thermal_mode, undefined);
});

test('legacy project migration defaults electrical.enabled to false and preserves config cleanly', () => {
  const legacy = { version: '0.6.1', w: 80, h: 60, layers: 4, sources: [] };
  const migrated = migrateProjectV061(legacy);
  assert.equal(migrated.electrical.enabled, false);
  assert.equal(migrated.electrical.action, 'coupled');
  assert.deepEqual(migrated.electrical.ports, []);

  const def = createDefaultProject();
  assert.equal(def.electrical.enabled, false);
  assert.equal(def.electrical.event_mode, 'engineering');
});

test('serializeProject strips derived electrical masks and fields from saved JSON', () => {
  const store = new StateStore();
  store.state.project.electrical.enabled = true;
  store.state.project.electrical.ports = [
    { name: 'IN', role: 'in', mode: 'rect', layer: 1, x_mm: 5, y_mm: 10, w_mm: 2, h_mm: 4, via_index: null, share: null },
    { name: 'OUT', role: 'out', mode: 'rect', layer: 1, x_mm: 45, y_mm: 10, w_mm: 2, h_mm: 4, via_index: null, share: null },
  ];
  // Attach fake derived payload inside result
  store.state.result.data = {
    t: [0, 1],
    electrical: {
      summary: { copper_W: 1.2 },
      network: { shape: [1, 2, 2], mask_bits_le: 'Dw==' },
      fields: { J_A_mm2: 'AAAA', drop_mV: 'AAAA' },
    },
  };
  const json = JSON.parse(store.serializeProject({ includeSimulation: true }));
  assert.equal(json.electrical.enabled, true);
  assert.equal(json.electrical.ports.length, 2);
  assert.equal(json.electrical.network, undefined);
  assert.equal(json.savedSimulation.data.electrical.summary.copper_W, 1.2);
  assert.equal(json.savedSimulation.data.electrical.network, undefined);
  assert.equal(json.savedSimulation.data.electrical.fields, undefined);

  const cfg = serializeElectricalConfig({ ...store.state.project.electrical, fields: { J_A_mm2: 'bad' } });
  assert.equal(cfg.fields, undefined);
});

test('revalidateElectricalPorts prunes out-of-bounds, invalid-layer, or invalidated via ports', () => {
  const el = normalizeElectrical({
    enabled: true,
    ports: [
      { name: 'IN', role: 'in', layer: 1, x_mm: 10, y_mm: 10, w_mm: 2, h_mm: 2 },
      { name: 'OUT_VIA', role: 'out', layer: 1, via_index: 3 },
      { name: 'OUT_OOB', role: 'out', layer: 1, x_mm: 95, y_mm: 10, w_mm: 4, h_mm: 4 },
      { name: 'OUT_L4', role: 'out', layer: 4, x_mm: 20, y_mm: 10, w_mm: 2, h_mm: 2 },
    ],
  });
  const res = revalidateElectricalPorts(el, { layers: 2, w: 60, h: 40, viasChanged: true });
  assert.equal(res.cleared, true);
  assert.equal(res.removedCount, 3);
  assert.equal(el.ports.length, 1);
  assert.equal(el.ports[0].name, 'IN');
});

test('buildElectricalPayload enforces physical contact areas for solve and split share sum = 1', () => {
  const proj = createDefaultProject();
  Object.assign(proj.electrical, { enabled: true, current_A: 20 });
  proj.electrical.ports = [
    { name: 'IN', role: 'in', mode: 'point', layer: 1, x_mm: 5, y_mm: 5, w_mm: 0, h_mm: 0, via_index: null, share: null },
    { name: 'OUT', role: 'out', mode: 'rect', layer: 1, x_mm: 30, y_mm: 5, w_mm: 2, h_mm: 4, via_index: null, share: null },
  ];
  // pick allows point port
  const pickPayload = buildElectricalPayload(proj, 'pick', [proj.electrical.ports[0]]);
  assert.equal(pickPayload.action, 'pick');
  assert.equal(pickPayload.ports[0].w_mm, undefined);

  // dc rejects point-only port
  assert.throws(() => buildElectricalPayload(proj, 'dc'), /点选预览/);

  // split share validation
  proj.electrical.ports = [
    { name: 'IN', role: 'in', mode: 'rect', layer: 1, x_mm: 5, y_mm: 5, w_mm: 2, h_mm: 4, via_index: null, share: null },
    { name: 'OUT1', role: 'out', mode: 'rect', layer: 1, x_mm: 30, y_mm: 5, w_mm: 2, h_mm: 4, via_index: null, share: 0.3 },
    { name: 'OUT2', role: 'out', mode: 'rect', layer: 1, x_mm: 40, y_mm: 5, w_mm: 2, h_mm: 4, via_index: null, share: 0.3 },
  ];
  proj.electrical.return_mode = 'split';
  assert.throws(() => buildElectricalPayload(proj, 'dc'), /份额之和必须为 1/);

  proj.electrical.ports[2].share = 0.7;
  const dcPayload = buildElectricalPayload(proj, 'dc');
  assert.equal(dcPayload.ports.length, 3);
  assert.equal(dcPayload.ports[1].share, 0.3);
  assert.equal(dcPayload.ports[2].share, 0.7);
});

test('picked copper survives IN/OUT edits and view changes without reviving solver fields', () => {
  const store = new StateStore();
  const st = store.state;
  const solved = { network: { shape: [2, 1, 2], mask_bits_le: 'Dw==' }, fields: { J_A_mm2: 'AACAPw==' } };
  const pick = { network: { shape: [2, 1, 2], mask_bits_le: 'BQ==', via_indices: [2] } };
  const guide = decodeElectricalMaps(pick);
  store.setResult({ electrical: solved }, null, {}, {});
  store.setElectricalRuntime('coupled', solved, decodeElectricalMaps(solved));
  store.setElectricalRuntime('pick', pick, guide);
  assert.ok(st.electricalRuntime.decodedMaps.J_A_mm2);
  assert.equal(st.electricalRuntime.stale, false);
  store.updateView({ fieldOverlayMode: 'J_A_mm2' });

  const changes = [];
  store.subscribe((_, channel) => { if (channel === 'project') changes.push(channel); });
  for (const port of [
    { role: 'in', layer: 1, x_mm: 1, y_mm: 1, w_mm: 2, h_mm: 2 },
    { role: 'out', layer: 2, via_index: 2 },
    { role: 'out', layer: 1, x_mm: 5, y_mm: 5, w_mm: 0, h_mm: 0 },
  ]) {
    store.updateView({ tool2d: 'el_' + port.role, activeLayer: port.layer - 1 });
    store.pushUndo('ports');
    st.project.electrical.ports.push(port);
    store.updateView({ tool2d: 'select', zoom2d: 2, pan2d: [4, 8] });
    store.markProjectDirty('ports');
    assert.equal(st.electricalRuntime.networkHighlight, guide);
    assert.equal(st.electricalRuntime.data, solved);
    assert.ok(st.electricalRuntime.stale && st.result.stale);
    assert.equal(st.electricalRuntime.decodedMaps, null);
    assert.equal(st.view.fieldOverlayMode, 'temperature');
  }
  assert.equal(changes.length, 3);
  assert.equal(st.projectRevision, 3);
  store.undo();
  assert.equal(st.project.electrical.ports.length, 2);
  assert.equal(st.electricalRuntime.networkHighlight, guide);
  store.redo();
  assert.equal(st.project.electrical.ports.length, 3);
  assert.equal(st.electricalRuntime.networkHighlight, guide);
  assert.doesNotMatch(store.serializeProject(), /networkHighlight|mask_bits_le/);
});

test('a copper pick is replaced, cleared or invalidated without leaking across networks or boards', () => {
  const store = new StateStore();
  const st = store.state;
  st.project.electrical.additional_networks = [{ name: 'B', current_A: 2, ports: [] }];
  const mask = (bits) => decodeElectricalMaps({ network: { shape: [1, 1, 2], mask_bits_le: bits } });
  const a = mask('AQ=='), b = mask('Ag==');
  store.setElectricalRuntime('pick', {}, a);
  store.setElectricalRuntime('pick', {}, b);
  assert.equal(st.electricalRuntime.networkHighlight, b);
  store.updateView({ networkIndex: 1 });
  assert.equal(st.electricalRuntime.networkHighlight, null);
  store.setElectricalRuntime('pick', {}, a);
  store.markProjectDirty('ports');
  assert.equal(st.electricalRuntime.networkHighlight, a);
  store.markProjectDirty('excitation');
  assert.equal(st.electricalRuntime.networkHighlight, a);
  store.clearNetworkHighlight();
  assert.equal(st.electricalRuntime.networkHighlight, null);
  store.setElectricalRuntime('pick', {}, b);
  store.markProjectDirty('geometry');
  assert.equal(st.electricalRuntime.networkHighlight, null);
  store.setElectricalRuntime('pick', {}, a);
  store.clearElectricalRuntime();
  assert.equal(st.electricalRuntime.networkHighlight, null);
  store.setElectricalRuntime('pick', {}, b);
  store.clearResult({ clearBoard: true });
  assert.equal(st.electricalRuntime.networkHighlight, null);
  store.setElectricalRuntime('dc', {}, a);
  store.markProjectDirty('ports');
  assert.equal(st.electricalRuntime.networkHighlight, null, 'a solved network is not an explicit pick');
});

test('decodeElectricalMaps unpacks little-endian bitmask and sparse Float32 fields with NaN outside net', () => {
  // 1 layer, ny=2, nx=2 -> 4 pixels. Bits 0 and 3 set => 0b00001001 = 0x09
  const maskB64 = Buffer.from([0x09]).toString('base64');
  const fBuf = Buffer.alloc(8);
  fBuf.writeFloatLE(12.5, 0);
  fBuf.writeFloatLE(42.25, 4);
  const jB64 = fBuf.toString('base64');

  const decoded = decodeElectricalMaps({
    network: {
      shape: [1, 2, 2],
      pitch_mm: 1.0,
      origin_mm: [0, 0],
      via_indices: [2],
      mask_bits_le: maskB64,
    },
    fields: {
      J_A_mm2: jB64,
    },
  });
  assert.equal(decoded.pixel_count, 2);
  assert.equal(decoded.J_A_mm2.data[0], 12.5);
  assert.ok(Number.isNaN(decoded.J_A_mm2.data[1]));
  assert.ok(Number.isNaN(decoded.J_A_mm2.data[2]));
  assert.equal(decoded.J_A_mm2.data[3], 42.25);

  const s0 = sampleElectricalAtMM(decoded, 0, 0.5, 0.5);
  assert.equal(s0.inNet, true);
  assert.equal(s0.J, 12.5);
  const s1 = sampleElectricalAtMM(decoded, 0, 1.5, 0.5);
  assert.equal(s1.inNet, false);
  const s3 = sampleElectricalAtMM(decoded, 0, 1.5, 1.5);
  assert.equal(s3.inNet, true);
  assert.equal(s3.J, 42.25);
});

test('buildElectricalCsv exports ports, vias, history, ampacity trials, and diagnostics safely', () => {
  const csv = buildElectricalCsv({
    ports: [{ name: '=IN', current_A: 20, potential_mV: 0, drop_mV: 0 }],
    vias: [{ via_index: 0, x_mm: 10, y_mm: 5, peak_A: 4.5, peak_A_mm2: 32.1, copper_W: 0.04, segments_A: [4.5], layer_C: [65.2, 63.1] }],
    history: [[0, 1.0, 20.0], [1.0, 1.12, 22.4]],
    ampacity: { trials: [{ current_A: 25, resolved: true, exceeded: false, peak_C: 90, limit_C: 105, max_drop_mV: 40, status: 'ok' }] },
    diagnostics: {
      findings: [
        {
          id: 'D1',
          category: 'copper_necking',
          category_label: '铜线缩颈',
          severity: 'critical',
          score: 82.5,
          layer: 1,
          x_mm: 16.0,
          y_mm: 8.0,
          title: 'L1 铜皮缩颈',
          reason: '有效宽缩窄',
          suggestion: '加宽至 3.2 mm',
          estimated_gain: '铜损降低 50%',
          co_causes: ['电流拥挤'],
        },
      ],
    },
  });
  assert.match(csv, /^\uFEFF/);
  assert.match(csv, /"'=IN"/);
  assert.match(csv, /\[Vias\]/);
  assert.match(csv, /\[AmpacityTrials\]/);
  assert.match(csv, /\[Diagnostics\]/);
  assert.match(csv, /"D1","铜线缩颈","critical"/);
});


test('standalone electrical analyses cannot sample the previous thermal raster', () => {
  for (const action of ['dc','ampacity','coupled']) {
    const state = { project: { electrical: { enabled:true, action } },
      electricalRuntime:{action, data:{}}, result:{fieldData:new Float32Array([40])} };
    assert.equal(standaloneElectricalView(state), action !== 'coupled');
    state.project.electrical.enabled = false;
    assert.equal(standaloneElectricalView(state), false);
  }
});

