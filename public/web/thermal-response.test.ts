import test from 'node:test';
import assert from 'node:assert/strict';
import { isUnitResponse, mixProbeTemperatures, temperatureSeries, solvedVerdict } from './thermal-response.js';
import { resultCsv, calculationReport } from './result-export.js';
import { renderCouplingMatrix } from './charts.js';
import { StateStore } from './state.js';

const thermalCase = (mode = 'load', power = 2, value = 6) => ({
  snapshotAmbient: 25, snapshotProbes: ['P1'],
  snapshotInputs: { mode, sources: [['Q1',1,2,2,1,1,power]], probes: [['P1',1,2,2,1,1]] },
  data: { nonlinearMode: false, steady: [[value]] },
});

test('changing ambient or adding a probe cannot relabel a solved curve, even after reload', () => {
  const store = new StateStore();
  const s = thermalCase();
  const input = {...s.snapshotInputs, ambient:25};
  const data = {...s.data, t:[0,1], z:[[[0]],[[10]]], aux_names:['Tj_Q1','Air'], aux:[[[0,0]],[[12,2]]]};
  const project = store.state.project;
  Object.assign(project, structuredClone(input));
  store.setResult(data, null, {}, input);
  project.ambient = 60;
  project.probes[0][0] = 'moved';
  project.probes.push(['P2',1,2,2,1,1]);
  store.markProjectDirty();
  const check = () => assert.deepEqual(temperatureSeries(store.state.result).map(s => [s.name, s.values]),
    [['P1',[25,35]], ['Tj_Q1',[25,37]], ['Air',[25,27]]]);
  check();
  store.restoreSavedSimulation({data, stale:true, snapshotInputs:input});
  check();
});

test('missing samples never draw a fake ambient curve, including auxiliary and multi-case data', () => {
  const s = {...thermalCase(), snapshotAmbient:0, snapshotProbes:['P1','P2','P3'],
    data:{t:[0,1], z:[[[0,1],[0,1]],[[3,2],[-4,null]]], aux_names:['Air']}};
  assert.deepEqual(temperatureSeries(s,1).map(c => [c.name,c.values]), [['P1',[0,-4]]]);
  assert.equal(temperatureSeries(s,0).length, 2);
});

test('steady values have no invented times in new or previously saved curves, CSV or reports', () => {
  const snapshot = {...thermalCase(), snapshotCases:['load'], snapshotInputs:{runMode:'steady'},
    data:{t:[0,1],z:[[[0]],[[20]]],steady:[[20]],aux_names:['Tj_Q1'],aux_steady:[[26]],aux:[[[0]],[[26]]]}};
  for (const data of [snapshot.data, {...snapshot.data,time_kind:'steady', t:[], z:[], aux:[]}]) {
    const s = {...snapshot,data};
    assert.equal(temperatureSeries(s).length, 0);
    assert.equal(resultCsv(s), '\uFEFF"kind","case","P1_C","Tj_Q1_C"\r\n"steady","load",45,51');
    const report = calculationReport(s);
    assert.equal(report.time_kind,'steady');
    assert.deepEqual([report.time_s,report.probeRise_K,report.auxiliaryRise_K],[[],[],[]]);
    assert.deepEqual(report.auxiliarySteadyRise_K,[[26]]);
  }
  const pulse = {...snapshot,snapshotInputs:{runMode:'pulse'}};
  assert.deepEqual(temperatureSeries(pulse).map(c => c.name), ['P1', 'Tj_Q1']);
  assert.match(resultCsv(pulse), /time_s/);
});

test('cooling frame, steady reference and voltage constraints cannot replace the whole-run verdict', () => {
  const snapshot = {data:{t_limit_C:150, peak_ref_C:160, steady:[[200]],z:[[[135]],[[75]]]},
    snapshotSummary:{maxBoardC:100},snapshotInputs:{electrical:{drop_limit_mV:30}}};
  assert.equal(solvedVerdict(snapshot).verdict, 'exceeded');
  assert.equal(solvedVerdict(snapshot).marginK, -10);
  const drop = {...snapshot, data:{...snapshot.data, peak_ref_C:80, verdict:'exceeded',
    design_margin_K:70, electrical:{resolved:true, exceeded:true, max_drop_mV:50, drop_mV:0}}};
  const v = solvedVerdict(drop);
  assert.equal(v.verdict, 'exceeded');
  assert.equal(v.dropMargin, -20);
  assert.equal(v.marginK, 70);
  assert.equal(calculationReport(drop).dropMargin_mV, -20);
  assert.equal(solvedVerdict({data:{}}).verdict,'undetermined');
  assert.equal(solvedVerdict({data:{...drop.data,electrical:{resolved:false}}}).verdict,'undetermined');
  assert.equal(solvedVerdict({data:{peak_ref_C:80, t_limit_C:150, steady:[[200]]}}).verdict,'pass');
});

test('single MOS load is already a rise at the actual watts, including a 1 W load', () => {
  for (const power of [1, 2, 4]) {
    const s = thermalCase('load', power);
    assert.equal(isUnitResponse(s), false);
    assert.equal(mixProbeTemperatures(s, s.snapshotInputs), null);
    assert.equal(mixProbeTemperatures(s, {...s.snapshotInputs, mode:'unit'}), null);
    const host = {innerHTML:''};
    renderCouplingMatrix(host, s);
    assert.match(host.innerHTML, /ΔT K/);
    assert.doesNotMatch(host.innerHTML, /K\/W|Q1 \(1 W\)/);
    assert.equal(s.snapshotAmbient+s.data.steady[0][0], 31);
  }
});

test('explicit single and multiple unit responses support power changes and preserve solved labels', () => {
  const s = thermalCase('unit', 2, 3);
  const host = {innerHTML:''};
  renderCouplingMatrix(host, s);
  assert.match(host.innerHTML, /K\/W/);
  assert.match(host.innerHTML, /Q1 \(1 W\)/);
  assert.deepEqual(mixProbeTemperatures(s, s.snapshotInputs), [{name:'P1', rise:6, temp:31}]);
  const current = structuredClone(s.snapshotInputs);
  current.sources[0][6] = 4;
  assert.equal(mixProbeTemperatures(s, current)?.[0].temp, 37);
  current.sources[0][2] = 9;
  assert.equal(mixProbeTemperatures(s, current), null);
  s.snapshotInputs.sources.push(['Q2',1,8,3,1,1,3]);
  s.data.steady.push([1]);
  assert.equal(mixProbeTemperatures(s, s.snapshotInputs)?.[0].temp, 34);
  assert.equal(mixProbeTemperatures(s, {...s.snapshotInputs,mode:'load'}), null);
});

test('unknown, truncated, coupled or nonlinear saved results cannot enable linear superposition', () => {
  const s = thermalCase('unit', 2, 3);
  assert.equal(isUnitResponse({...s, snapshotInputs:null}), false);
  for (const invalid of [{steady:[]},{steady:[[NaN]]},{nonlinearMode:true},{electrical:{}},{submodel:{}}]) {
    assert.equal(isUnitResponse({...s, data:{...s.data,...invalid}}), false);
  }
});

test('edits to the thermal circuit invalidate mixing even after a later power edit', () => {
  const store = new StateStore();
  const s = thermalCase('unit',2,3);
  const p = store.state.project;
  Object.assign(p, structuredClone(s.snapshotInputs), {ambient:25, nonlinear:{enabled:false}, electrical:{enabled:false}});
  store.setResult(s.data, null, {}, s.snapshotInputs);
  p.sources[0][6] = 4;
  store.markProjectDirty('source-power');
  assert.equal(mixProbeTemperatures(store.state.result, p)?.[0].temp, 37);
  p.ambient = 36;
  store.markProjectDirty();
  store.markProjectDirty('source-power');
  assert.equal(mixProbeTemperatures(store.state.result, p), null);
});
