import test from 'node:test';
import assert from 'node:assert/strict';
import { StateStore } from './state.js';
import { temperatureSeries } from './thermal-response.js';
import { buildCauerSolverDict, independentThermalRequest, createDefaultProject, migrateProjectV061 } from './physics-utils.js';
import { solvedMesh } from './result-export.js';
import { completedSolverReport } from './solver-choice.js';

test('P3 is explicit and survives a project round trip without changing old projects', () => {
  assert.equal(independentThermalRequest(createDefaultProject(), true), null);
  const p = { independent_pitch_mm: .6, files: [{},{}], mode: 'load', runMode: 'pulse', cool: 0 };
  assert.equal(migrateProjectV061(p).independent_pitch_mm, .6);
  assert.deepEqual(independentThermalRequest(p, true), {independent_thermal:{pitch_mm:.6}});
  assert.throws(() => independentThermalRequest(p, false));
  for (const x of [{cool:1},{mode:'unit'},{runMode:'periodic'},{electrical:{enabled:true}},
    {ecu:{enabled:true}},{thermal_rom:{enabled:true}},{independent_pitch_mm:.01}])
    assert.throws(() => independentThermalRequest({...p,...x},true));
});

test('P3 reports the actual direct backend and interpolation', () => {
  const data = {independent_thermal:{active:true,pitch_mm:.6,backend:['pardiso'],
    layer_vertices:[41,35],max_residual:1e-10,peak_energy_error_J:2e-12}};
  assert.match(solvedMesh(data).meshLabel,/插值/);
  assert.match(completedSolverReport(data,'thermal').backend,/pardiso/);
});

const p3Project = () => ({
  independent_pitch_mm:.6, files:[{name:'top',text:'a'},{name:'bottom',text:'b'}],
  mode:'load', runMode:'steady', copperOnly:true, focus:0,
  sources:[['U1',1,5,6,2,2,1],['U2',2,7,5,1,1,0]],
  packages:[{name:'U1',stages:[[1,.2],[3,.4]]}, ['U2',5,6,.7,.8]],
});

test('P3 preserves modern and legacy Cauer stages through project save, open and request', () => {
  const store = new StateStore();
  store.loadProject(p3Project());
  const other = new StateStore();
  other.loadProject(JSON.parse(store.serializeProject()));
  const p = other.state.project;
  assert.deepEqual(independentThermalRequest(p,true), {independent_thermal:{pitch_mm:.6}});
  assert.deepEqual(buildCauerSolverDict(p.sources,p.packages), {
    U1:[[1,.2],[3,.4]], U2:[[5,.7],[6,.8]],
  });
  assert.deepEqual(migrateProjectV061({...p3Project(),packages:undefined}).packages, []);
});

test('P3 rejects malformed, ambiguous and unsupported Cauer input before normalization', () => {
  const p = p3Project();
  const [pkg] = p.packages;
  for (const change of [
    {packages:[pkg,pkg]}, {packages:[{...pkg,name:'missing'}]}, {sources:[...p.sources,p.sources[0]]},
    {packages:[{...pkg,type:'Foster'}]}, {packages:[['U1',1,2,-1,.2]]}, {packages:{U1:pkg.stages}},
    ...[[], [[1,.1],[0,.2]], [[-1,.1]], [[1,NaN]], [[1,Infinity]], [[1,0]], [[1,.1,.2]],
      Array(13).fill([1,.1])].map(stages => ({packages:[{name:'U1',stages}]})),
  ]) {
    assert.throws(() => independentThermalRequest({...p,...change},true), /P3/);
    assert.throws(() => migrateProjectV061({...p,...change}), /P3/);
  }
  for (const change of [{files:[{},{},{},{}]},{copperOnly:false},{packagePaths:{U1:{}}},{sourcePads:{U1:[{}]}}])
    assert.throws(() => independentThermalRequest({...p,...change},true), /P3/);
  assert.equal(independentThermalRequest({...p,independent_pitch_mm:null,copperOnly:false},true), null);
});

test('P3 junction and probe rises remain distinct even for identical labels', () => {
  const data = {runMode:'pulse',t:[0,1],aux_names:['Tj_U1'],z:[[[0]],[[1]]],aux:[[[0]],[[4]]]};
  const [probe,junction] = temperatureSeries({snapshotAmbient:25,snapshotProbes:['Tj_U1'],data});
  assert.deepEqual(probe.values,[25,26]);
  assert.deepEqual(junction.values,[25,29]);
  assert.notEqual(probe.label,junction.label);
});

test('P3 exposes lumped air and both shell faces but rejects nonlinear and STEP cases', () => {
  const p = {...p3Project(),environment:{mode:'metal'}};
  assert.ok(independentThermalRequest(p,true));
  assert.throws(() => independentThermalRequest({...p,environment:{mode:'ecu'}},true));
  assert.throws(() => independentThermalRequest({...p,nonlinear:{autoNaturalConv:true}},true));
  const data = {runMode:'pulse',independent_thermal:{active:true},t:[0,1],
    aux_names:['HS_A','Air','Shell_in','Shell_out'],z:[[],[]],aux:[[[0,0,0,0]],[[4,3,2,1]]]};
  const curves = temperatureSeries({snapshotAmbient:25,snapshotProbes:[],data});
  assert.deepEqual(curves.map(x => x.values[1]),[29,28,27,26]);
});
