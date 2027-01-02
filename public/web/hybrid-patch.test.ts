import test from 'node:test';
import assert from 'node:assert/strict';
import { moveHybridView, automaticHybridRequest, automaticHybridSummary, cutProfile, drawHybridMesh, hybridPatchReport, initAutomaticHybrid, patchConfig } from './hybrid-patch.js';
import { StateStore } from './state.js';

test('hybrid patch only sends the load-driven option when checked and preserves independent pitches', () => {
  const n = (valueAsNumber: number) => ({ valueAsNumber });
  const fields = {
    xmin: n(1), ymin: n(2), xmax: n(5), ymax: n(6),
    pitch: n(.125), cut: n(25), h: n(10),
    net: { value: '' }, source: { value: 'Q1_3' }, sink: { value: 'Q2_4' },
    amps: n(8), diameter: n(.8), ep: n(.25),
    heater: { checked: true }, layer: { value: '0' },
    heatxmin: n(2), heatymin: n(3), heatxmax: n(3), heatymax: n(4), watts: n(2),
    transient: { checked: false }, loadAdaptive: { checked: false }, minEdge: n(NaN),
  };
  const thermal = {
    bounds_mm: [1,2,5,6], pitch_mm: .125, h: 10, cut_C: 25, view: true,
    heaters: [{ layer: 0, bounds_mm: [2,3,3,4], power_W: 2 }],
  };
  assert.deepEqual(patchConfig(fields), thermal);
  const project = {topH:8, botH:5, pads:[[1,2,3,1,1,500]], nonlinear:{deductTimOcclusion:true}};
  const inherited = {...fields, projectSurface:{checked:true}};
  const cfg = patchConfig(inherited, project);
  assert.equal(cfg.h, undefined);
  assert.deepEqual(cfg.project_surface, {top:8, bottom:5, pads:project.pads, heatsinkBlocks:[], deductTimOcclusion:true});
  for (const extra of [{ecu:{enabled:true}}, {environment:{mode:'metal'}},
    {nonlinear:{enabled:true, convectionInputMode:'conv_only', radiation:{enabled:true}}}]) {
    assert.throws(() => patchConfig(inherited, {...project, ...extra}), /不支持/);
  }
  fields.loadAdaptive.checked = true;
  assert.deepEqual(patchConfig(fields), { ...thermal, load_adaptive: true });
  fields.minEdge.valueAsNumber = 0;
  assert.deepEqual(patchConfig(fields), { ...thermal, load_adaptive: true });
  fields.net.value = ' U ';
  const electric = { net: 'U', source: 'Q1_3', sink: 'Q2_4', current_A: 8, contact_mm: .8, electric_pitch_mm: .25 };
  assert.deepEqual(patchConfig(fields), { ...thermal, ...electric, load_adaptive: true });
  fields.minEdge.valueAsNumber = .01;
  assert.deepEqual(patchConfig(fields), { ...thermal, ...electric, load_adaptive: true, min_edge_mm: .01 });
  fields.loadAdaptive.checked = false;
  assert.deepEqual(patchConfig(fields), { ...thermal, ...electric });
});

test('hybrid patch maps each layer of the selected global case and frame, y upwards', () => {
  const fieldData = new Float32Array(2*2*2*4*3);
  const fields_meta = {layers: 2, moments: 2, cases: 2, nx: 4, ny: 3};
  fieldData.set(Array.from({length:24},(_,i) => i%4 + 2*Math.floor((i%12)/4) + 20*Math.floor(i/12)), 72);
  const state = {project:{w:8,h:6,layers:2}, view:{caseIdx:1,momentIdx:1},
    result:{data:{fields_meta},fieldData,snapshotAmbient:25,stale:false}};
  const bounds = [2,1,6,4];
  const edges = cutProfile(state, bounds);
  assert.deepEqual(edges.x, [2,3,5,6]);
  assert.deepEqual(edges.y, [1,3,4]);
  assert.deepEqual(edges.bottom[0], [25.5,26,27,27.5]);
  assert.deepEqual(edges.top[1], [48.5,49,50,50.5]);
  assert.deepEqual(edges.right[1], [47.5,49.5,50.5]);
  state.result.stale = true;
  assert.throws(()=>cutProfile(state,bounds));
  state.result.stale = false;
  fieldData.fill(NaN);
  assert.throws(()=>cutProfile(state,bounds));
});

test('automatic hybrid uses the existing desktop smart settings and leaves saved selections intact', () => {
  const store = new StateStore();
  store.loadProject({ submodel: { enabled: true, smart_mesh: true, target_source: 'Q1' },
    electrical: { enabled: true, action: 'coupled', thermal_mode: 'smart' } });
  const project = store.state.project;
  const automatic = { auto_hybrid: true, hybrid_primary: true, hybrid_quality: 'balanced' };
  assert.deepEqual(automaticHybridRequest(project, null, true), automatic);
  assert.deepEqual(automaticHybridRequest(project, null, false), {});
  assert.deepEqual(automaticHybridRequest(project, project.electrical, true), automatic);
  assert.deepEqual(automaticHybridRequest(project, project.electrical, false), {});
  for (const action of ['dc', 'ampacity']) {
    assert.deepEqual(automaticHybridRequest(project, {action, thermal_mode: 'smart'}, true), automatic);
    assert.deepEqual(automaticHybridRequest(project, {action, thermal_mode: 'board'}, true), {});
    assert.deepEqual(automaticHybridRequest(project, {action, thermal_mode: 'smart'}, false), {});
  }
  assert.deepEqual(automaticHybridRequest(project, {action: 'dc'}, true), automatic);
  for (const electrical of [{action: 'pick', thermal_mode: 'smart'},
    {action: 'coupled', thermal_mode: 'region'}, {action: 'coupled', thermal_mode: 'board'}]) {
    assert.deepEqual(automaticHybridRequest(project, electrical, true), {});
  }
  assert.deepEqual(automaticHybridRequest({ ...project, submodel: { ...project.submodel, enabled: false } }, null, true), {});
  assert.deepEqual(automaticHybridRequest({ ...project, ecu: { enabled: true } }, null, true), {});
  assert.deepEqual(automaticHybridRequest({ ...project, hybrid_quality: 'fine' }, project.electrical, true),
    { auto_hybrid: true, hybrid_primary: true, hybrid_quality: 'fine' });
  assert.equal(project.submodel.target_source, 'Q1');
  assert.equal(project.electrical.thermal_mode, 'smart');
});

test('automatic hybrid results remain separate from the primary thermal field and hide when stale or busy', () => {
  const store = new StateStore();
  const state = store.state;
  const banner = { hidden: true }, summary = { textContent: '' }, button = { hidden: true };
  const sync = initAutomaticHybrid({ banner, summary, button, state });
  store.subscribe(sync);
  const windows = [42.1, 65.81].map((peak_C, i) => ({
    label: `Q${i+1}`, bounds_mm: [i, 2, i+4, 6], thermal: { temperature_C: [[peak_C]] }, peak_C,
  }));
  store.setResult({ auto_hybrid: { active: true, windows } }, Float32Array.of(60), { maxBoardC: 60 }, {});
  assert.equal(summary.textContent, '本次已计算 2 个窗口 · 窗内最高 65.81 °C');
  assert.equal(banner.hidden, false);
  assert.equal(button.hidden, false);
  assert.equal(state.result.snapshotSummary.maxBoardC, 60);
  state.busy = true;
  sync();
  assert.equal(banner.hidden, true);
  state.busy = false;
  sync();
  assert.equal(banner.hidden, false);
  const exported = store.serializeProject({ includeSimulation: true });
  store.loadProject(JSON.parse(exported));
  assert.deepEqual(automaticHybridSummary(state.result)?.windows, windows);
  assert.deepEqual(state.result.fieldData, Float32Array.of(60));
  store.markProjectDirty();
  assert.equal(automaticHybridSummary(state.result), null);
  assert.equal(banner.hidden, true);
  assert.equal(button.hidden, true);
  store.setResult({ auto_hybrid: { active: false, reason: '此工况缺少 Gerber 铜层' } }, null, {}, {});
  assert.equal(summary.textContent, '本次未生成局部混合网格 · 此工况缺少 Gerber 铜层');
  assert.equal(banner.hidden, false);
  assert.equal(button.hidden, true);
  store.setResult({}, null, {}, {});
  assert.equal(banner.hidden, true);
});

test('automatic report labels local and board values and states when local heat uses projected copper loss', () => {
  const report = hybridPatchReport({ peak_C: 42.5, peak_layer: 0, peak_xy_mm: [1, 1], time_s: .2,
    electrical_load: { mode: 'projected', global_W: .5, projected_W: .06, sample_A: [2, 3], reason: '跨层铜网' },
    mapped_cut: true, cut_source: 'submodel', junction_C: { Q1: 45.1, Q2: 41.12 },
    direct_factors: { pardiso: 1, superlu: 2 },
    quality: { preset: 'fine', pitch_mm: .125, triangle_mm: .02, electric_pitch_mm: .125 },
    import_s: .01, build_s: .12, solve_s: .09, thermal_xy_tri: 10, thermal_xy_quad: 20,
    thermal_nodes: 35, vias: 2, heater_W: 1, cut_W: .56, convection_W: .5, storage_W: 0, balance_W: 0 }, true);
  assert.match(report, /0\.2 s 工况的窗内峰温 42\.500 °C/);
  assert.match(report, /沿用热子模型逐层切边温度/);
  const manual = hybridPatchReport({ peak_C: 32, peak_layer:0, peak_xy_mm:[1,1], history:[],
    mapped_cut:true, import_s:0, build_s:0, solve_s:0, heater_W:0, cut_W:0, convection_W:0,
    storage_W:0, balance_W:0, surface_boundary:{mode:'manual', top:10, bottom:10, ambient_C:25} });
  assert.match(manual, /独立局部复核.*未耦合外壳/);
  assert.match(manual, /仅约束切边/);
  assert.match(manual, /上表面 10.*下表面 10/);
  assert.match(report, /MKL PARDISO × 1  \/  SuperLU × 2/);
  assert.match(report, /窗内热源功率 1\.000 W/);
  assert.match(report, /窗内封装结温  Q1 45\.100 °C  ·  Q2 41\.120 °C/);
  assert.match(report, /混合网格 · 精细  ·  热网格步长 0\.125 mm  ·  三角短边目标 0\.02 mm/);
  assert.match(report, /0\.50000 W（整板） · 末态投影铜耗 0\.060000 W（窗内）/);
  assert.match(report, /整板铜耗采样电流 2 \/ 3 A\n跨层铜网/);
});

test('pure mesh review and independent STEP shell are opt-in and survive load', () => {
  const store = new StateStore();
  store.loadProject({ submodel: { enabled: true, smart_mesh: true, pause_after_mesh:true, ecu_smart_board:true } });
  const p = store.state.project;
  assert.equal(automaticHybridRequest(p, null, true).pause_after_mesh, true);
  assert.equal(automaticHybridRequest(p, {action:'coupled',thermal_mode:'smart'}, true).pause_after_mesh, undefined);
  const shell = {...p, ecu:{enabled:true, pitch_mm:5}};
  assert.deepEqual(automaticHybridRequest(shell, null, true), {
    thermal_smart_board:true, pause_after_mesh:true, auto_hybrid:true, hybrid_primary:true, hybrid_quality:'balanced',
  });
  assert.deepEqual(automaticHybridRequest({...shell, hybrid_primary:false}, null, true),
    {thermal_smart_board:true, pause_after_mesh:true});
  assert.deepEqual(automaticHybridRequest({...shell, submodel: {...shell.submodel, ecu_smart_board:false}}, null, true), {});
  assert.deepEqual(automaticHybridRequest(shell, null, false), {});
  const data = {adaptive_mesh:{mode:'quadtree', xy_leaves:764, ecu_pitch_mm:5}, window_decision:{reason:'通过检查'}};
  assert.match(automaticHybridSummary({data}).text, /整板四叉树.*764.*5 mm.*通过检查/);
  assert.equal(automaticHybridSummary({data, stale:true}), null);
});

test('reports the STEP shell nodes and pitch for a completed mixed PCB solve', () => {
  const mixed_mesh = {active:true, enclosure:{model:'distributed', mode:'ecu', pitch_mm:4, nodes:193}};
  const auto_hybrid = {active:true, scope:'board', windows:[{scope:'board', bounds_mm:[0,0,2,2],
    thermal:{temperature_C:[[45]], tri:[[0,1,2]], quad:[]}, thermal_nodes:250, backend:{thermal:{actual:'superlu'}}}]};
  const summary = automaticHybridSummary({data:{mixed_mesh, auto_hybrid}});
  assert.match(summary.text, /STEP 外壳独立网格 4 mm.*193 个节点/);
  const noFields = automaticHybridSummary({data:{mixed_mesh:{...mixed_mesh, backend:{thermal:{actual:'superlu'}}}}});
  assert.match(noFields!.text, /整板混合网格.*STEP 外壳独立网格 4 mm.*193 个节点.*SuperLU/);
  assert.equal(noFields!.windows.length, 0);
});

test('STEP smart fallback reports the accepted PCB mesh, solver and both mesh decisions', () => {
  const mixed_mesh = {active:false, reason:'STEP 接触投影未通过检查'};
  const adaptive_mesh = {mode:'quadtree', solver:'cg', xy_leaves:612, ecu_pitch_mm:4};
  const quad = { mixed_mesh, adaptive_mesh, cg_iterations:18, cg_preconditioner:{method:'jacobi'},
    window_decision:{reason:'整板四叉树通过检查'} };
  assert.match(automaticHybridSummary({data:quad})!.text,
    /整板四叉树.*612 个平面格.*STEP 外壳独立网格 4 mm.*CPU.*CG \+ Jacobi.*STEP 接触投影未通过检查.*整板四叉树通过检查/);
  const fine = { mixed_mesh, adaptive_mesh:{mode:'full_fine', grid_shape:[30,40], ecu_pitch_mm:4},
    window_decision:{reason:'四叉树建网超过内存预算，采用整板规则细网格'} };
  assert.match(automaticHybridSummary({data:fine})!.text,
    /整板规则细网格.*1,200 个平面格.*STEP 外壳独立网格 4 mm.*CPU 稀疏直接法.*STEP 接触投影未通过检查.*四叉树建网超过内存预算/);
  assert.doesNotMatch(automaticHybridSummary({data:{mixed_mesh}})!.text, /实际网格|实际求解|原网格/);
});

test('cold DC fallback reports the raster circuit and its own mesh failure', () => {
  const electrical = {nodes:301, mixed_mesh:{active:false, reason:'端口拓扑不适用'}};
  const fallback = automaticHybridSummary({data:{mixed_mesh:electrical.mixed_mesh}}, 'dc', electrical);
  assert.match(fallback!.text, /栅格电网.*301 个电节点.*CPU.*端口拓扑不适用/);
  assert.doesNotMatch(fallback!.text, /热网格|四叉树/);
});

test('mixed backend and local comparison choice follow the project and expose a fallback', () => {
  const store = new StateStore();
  store.loadProject({ submodel: { enabled: true, smart_mesh: true }, hybrid_primary: false, mixed_backend: 'amgcl' });
  const project = store.state.project;
  assert.deepEqual(automaticHybridRequest(project, null, true), {
    auto_hybrid: true, hybrid_primary: false, mixed_backend: 'amgcl', hybrid_quality: 'balanced',
  });
  const data = { mixed_mesh: { active: false, reason: '不支持的几何' } };
  assert.match(automaticHybridSummary({data}).text, /回退.*不支持的几何/);
});

test('whole-board report distinguishes pilot refinement, measured barrel flow and heater allocation', () => {
  const text = hybridPatchReport({
    scope: 'board', peak_xy_mm: [1, 2], peak_C: 50, peak_layer: 0, time_s: .2,
    quality: { preset: 'balanced', pitch_mm: .2, triangle_mm: .032 },
    thermal_nodes: 123, thermal_xy_tri: 20, thermal_xy_quad: 35, vias: 3, backend: {},
    current_sections: { checked: 12, candidates: [{ reason: 'neck', decision: 'resolved',
      x_mm: 1, y_mm: 1, layer: 2, width_mm: .3, effective_width_mm: .21 }] },
    section_grade: { accepted: 1, limited: true }, geometry: { heated_trace_pairs: 2 },
    heat_flow: { phase: 'heat_end', sample_s: .2, pad_W: .3, top_vias: [
      { x_mm: 2, y_mm: 3, upper_layer: 2, max_absolute_W: .003 }] },
    heated_sources: [{ name: 'Q1', copper_W: .85, resin_W: .15 }],
    build_s: .4, solve_s: .1, warnings: [],
  });
  assert.match(text, /复核 12 个截面 · 初算追加细化 1 处 · 受网格预算限制/);
  assert.match(text, /缩颈 · L2 .*铜宽 0.300 mm · 有效载流宽度 0.210 mm/);
  assert.match(text, /Q1 设定注热 · 铜 0.8500 W · 基材 0.1500 W/);
  assert.match(text, /加热结束 0.2 s · 导热垫散热 0.3000 W/);
  assert.match(text, /L2 \/ L3 截面绝对换热 3.000 mW/);
});

test('board mesh audit reports the actual triangles, fitted rims and area units', () => {
  const q = { min_angle_deg: 3.72, min_area_mm2: .00000125, min_angle_xy_mm:[1, 2],
    acute_triangles: 3, tiny_triangles: 1, target_angle_deg: 5, target_area_ratio: .0001 };
  const text = hybridPatchReport({scope:'board', peak_xy_mm:[2, 3], peak_C:52, peak_layer:0,
    quality:{preset:'balanced', pitch_mm:.16, triangle_mm:.0256}, thermal_nodes:20,
    thermal_xy_tri:12, thermal_xy_quad:10, vias:1, backend:{}, build_s:.5, solve_s:.2, warnings:[],
    geometry:{...q, fitted_drills:1, max_rim_shift_mm:.0004, integration_quality:q,
      loaded_fits:2, foil_arc_edges:9, shared_fits:1, shared_removed_vertices:90,
      shared_arc_sides:7, shared_integrated:4,
      curved_vias:1, curved_segments:{8:1}, via_capacity_J_K:.00016255857}});
  assert.match(text, /通电铜边 · 简化 2 处 · 双侧圆弧积分 5 条共边/);
  assert.match(text, /跨层轮廓共用 · 1 处 · 减少 90 个轮廓点 · 双侧圆弧积分 4\/7 条候选边/);
  assert.match(text, /重采样镀孔 1 个 · 边界偏差上限 0.4 µm/);
  assert.match(text, /圆弧积分 · 1 个镀孔 · 8 段 × 1 孔/);
  assert.match(text, /镀铜孔壁总热容 · 0.16256 mJ\/K/);
  assert.match(text, /最小角 3.72°（1.000, 2.000 mm） · 最小面积 1.25 µm²/);
  assert.match(text, /积分网格 · 最小角/);
  assert.match(text, /小于 5° 的三角形 3 个 · 小于局部步长平方 0.01% 的三角形 1 个/);
});

test('mesh zoom preserves the cursor point, pans in screen pixels and resets exactly', () => {
  const bounds = [10, 20, 20, 25], fit = { zoom: 1, x: 0, y: 0 };
  const move = (c, change) => moveHybridView(c, bounds, 1024, 552, change);
  // 100 px/mm, plot centre (512,262) excludes the legend.
  const zoom = move(fit, {x:712, y:162, factor:2});
  assert.deepEqual(zoom, {zoom:2, x:-1, y:.5});
  assert.equal(512 + (2+zoom.x)*200, 712);
  assert.equal(262 + (-1+zoom.y)*200, 162);
  assert.deepEqual(move(zoom, {dx:100, dy:-100}), { zoom:2, x:-.5, y:0 });
  const edge = move(zoom, {factor:1e6, dx:1e9, dy:-1e9});
  assert.deepEqual(edge, {zoom:128, x:5, y:-2.5});
  assert.deepEqual(move(edge, {factor:.001}), fit);
});

test('hybrid window fills and strokes the same clockwise via arc at high zoom', t => {
  const oldWindow = Object.getOwnPropertyDescriptor(globalThis, 'window');
  Object.defineProperty(globalThis, 'window', { value: { devicePixelRatio: 2 }, configurable: true });
  t.after(() => oldWindow ? Object.defineProperty(globalThis, 'window', oldWindow)
    : Reflect.deleteProperty(globalThis, 'window'));
  let path: unknown[][] = [];
  const draws: unknown[][][] = [];
  const scales: number[][] = [];
  const ctx = {
    scale: (...args: number[]) => scales.push(args),
    save() {}, restore() {}, translate() {}, rect() {}, clip() {}, fillText() {},
    beginPath() { path = []; }, closePath() { path.push(['close']); },
    moveTo(...args: number[]) { path.push(['move', ...args]); },
    lineTo(...args: number[]) { path.push(['line', ...args]); },
    arc(...args: unknown[]) { path.push(['arc', ...args]); },
    fill() { draws.push(path); }, stroke() { draws.push(path); },
  };
  const canvas = { getBoundingClientRect: () => ({ width: 200, height: 200 }), getContext: () => ctx };
  const thermal = { xy: [[3,2],[2.8,3],[3,4]], tri: [[0,1,2]], quad: [], curved_edges: [[0,2,2,3]] };
  const result = { bounds_mm: [0,0,6,6], thermal };
  drawHybridMesh(canvas, result, '0', true, false, 0, { zoom: 30, x: -.4, y: 0 });
  assert.deepEqual(scales, [[2,2],[740,-740]]);
  assert.equal(draws.length, 2);
  assert.equal(draws[0], draws[1]);
  assert.deepEqual(draws[0], [['move',3,2],['line',2.8,3],['line',3,4],
    ['arc',2,3,Math.SQRT2,Math.PI/4,-Math.PI/4,true],['close']]);
  draws.length = 0;
  drawHybridMesh(canvas, { ...result, thermal: { ...thermal, curved_edges: undefined } },
    '0', true, false, 0, { zoom: 30, x: -.4, y: 0 });
  assert.deepEqual(draws, []);
});

test('restored standalone summaries cannot open the previous thermal windows', () => {
  const store = new StateStore();
  const banner = {hidden:true}, summary = {textContent:''}, button = {hidden:true};
  const sync = initAutomaticHybrid({banner, summary, button, state:store.state});
  const savedSimulation = {data:{auto_hybrid:{active:true,windows:[
    {bounds_mm:[0,0,1,1], thermal:{temperature_C:[[32]]}, peak_C:32},
  ]}}};
  for (const action of ['dc', 'ampacity']) {
    const savedElectrical = {action, data:{mixed_mesh:{active:true}}};
    store.loadProject({savedSimulation, savedElectrical});
    sync();
    assert.equal(banner.hidden, true);
    assert.equal(button.hidden, true);
    const data = {mixed_mesh:{active:false,reason:'本次回退'}};
    store.loadProject({savedSimulation, savedElectrical:{action, data}});
    sync();
    assert.match(summary.textContent, /本次回退/);
    assert.equal(button.hidden, true);
    store.loadProject({savedSimulation, savedElectrical:{action, data, stale:true}});
    sync();
    assert.equal(banner.hidden,true);
  }
});

test('DC preview uses electric cells only. Picks retain it and stale solves hide it', () => {
  const store = new StateStore();
  const banner = {hidden:true}, summary = {textContent:''}, button = {hidden:true};
  const sync = initAutomaticHybrid({banner, summary, button, state:store.state});
  store.subscribe(sync);
  const row = {scope:'board', bounds_mm:[0,0,1,1], networks:1, vias:0,
    quality:{preset:'balanced',pitch_mm:.1}, backend:{electric:{actual:'superlu'}},
    electric:{xy:[[0,0],[1,0],[0,1]], layer:[1,1,1], voltage_V:[1,0,0], tri:[[0,1,2]], quad:[]}};
  const auto = {scope:'board',active:true,windows:[row]};
  store.setElectricalRuntime('dc',{mixed_mesh:{active:true}},null,auto);
  assert.match(summary.textContent,/冷态直流.*三角形 1.*superlu/);
  assert.match(hybridPatchReport(row,true),/电节点/);
  assert.equal(button.hidden,false);
  store.setElectricalRuntime('pick',{});
  assert.equal(button.hidden,false);
  store.setElectricalRuntime('ampacity',{mixed_mesh:{active:false,reason:'测试'}});
  assert.match(summary.textContent,/回退.*测试/);
  assert.equal(button.hidden,true);
  store.setElectricalRuntime('ampacity',{mixed_mesh:{active:true}},null,{...auto,windows:[
    {...row,thermal:{temperature_C:[[25]]},thermal_nodes:1,backend:{thermal:{actual:'cg'}},sample_current_A:4.25}]});
  assert.match(summary.textContent,/试算 4.25 A/);
  store.markProjectDirty();
  assert.equal(banner.hidden,true);
});

test('pure regular GPU is explicit and scoped, with truthful final diagnostics', async () => {
  const {pureRegularGpuRequest, automaticHybridSummary} = await import('./hybrid-patch.js');
  const base = {submodel:{enabled:false}, electrical:{enabled:false}};
  assert.deepEqual(pureRegularGpuRequest(base,null,true),{});
  const selected={...base,pure_thermal_backend:'cudss'};
  assert.deepEqual(pureRegularGpuRequest(selected,null,true),{pure_thermal_backend:'cudss'});
  for(const p of [{...selected,submodel:{enabled:true}},{...selected,ecu:{enabled:true}},
                  {...selected,electrical:{enabled:true}}])
    assert.deepEqual(pureRegularGpuRequest(p,null,true),{});
  assert.deepEqual(pureRegularGpuRequest(selected,{enabled:true},true),{});
  assert.deepEqual(pureRegularGpuRequest(selected,null,false),{});
  const smart={...selected,submodel:{enabled:true,smart_mesh:true}};
  assert.deepEqual(pureRegularGpuRequest({...smart,hybrid_primary:false},null,true),{pure_thermal_backend:'cudss_tree'});
  assert.deepEqual(pureRegularGpuRequest({...smart,hybrid_primary:true},null,true),{});
  const tree=automaticHybridSummary({data:{pure_thermal_backend:{mesh:'quadtree',eligible:true,
    tree_backend:{actual:'cpu',fallback:'outside_validated_size_range'}}}});
  assert.match(tree.text,/四叉树.*实际 CPU.*超出已验证矩阵规模/);
  const card=automaticHybridSummary({data:{pure_thermal_backend:{eligible:true,requested:'cudss',
    backend:{thermal:{actual:'cudss',fallbacks:[]}}}}});
  assert.match(card.text,/实际 GPU.*cuDSS/);
  const rejected=automaticHybridSummary({data:{pure_thermal_backend:{eligible:false,requested:'cudss',
    reason:'variable_thermal_operator'}}});
  assert.match(rejected.text,/未尝试.*温度相关/);
  const fallback=automaticHybridSummary({data:{pure_thermal_backend:{eligible:true,requested:'cudss',
    backend:{thermal:{actual:'pardiso',fallbacks:['cudss: insufficient VRAM headroom']}}}}});
  assert.match(fallback.text,/CPU.*Pardiso/);
  assert.match(fallback.text,/回退.*显存预算/);
});

test('pure regular GPU preference round trips without changing legacy projects', async () => {
  const {migrateProjectV061} = await import('./physics-utils.js');
  const store = new StateStore();
  assert.equal(store.state.project.pure_thermal_backend,'');
  store.state.project.pure_thermal_backend='cudss';
  const saved=migrateProjectV061(JSON.parse(store.serializeProject()));
  assert.equal(saved.pure_thermal_backend,'cudss');
  assert.equal(migrateProjectV061({...saved,pure_thermal_backend:'bad'}).pure_thermal_backend,'');
});
