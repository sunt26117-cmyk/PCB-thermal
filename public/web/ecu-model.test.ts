import test from 'node:test';
import assert from 'node:assert/strict';
import { Vector3 } from 'three';
import { StateStore } from './state.js';
import { assemblyMesh, placeAssembly } from './ecu-view.js';
import { centerEcu, rotateEcu, setAngles, flipEcu, placedPoint, translate, plateClearances, createEcu, copyEcu, ecuSummary, validateEcu, useEcuSettings, ecuBoundary, makeTim, checkTim } from './ecu-model.js';
import { ecuResults } from './ecu-ui.js';
import { calculationReport } from './result-export.js';

const part = (id, z, width = 120) => ({
  name: id, id, volume_mm3: width * 80, area_mm2: width * 160 + 2 * (width + 80),
  bounds: [10, 20, z, 10 + width, 100, z + 1],
  vertices: [10, 20, z, 10 + width, 20, z, 10, 100, z], indices: [0, 1, 2],
});
function fixture() {
  const store = new StateStore();
  const p = store.state.project;
  p.ecu = createEcu({ parts: [part('P1', 18), part('P2', 0), part('P3', 20, 5)],
    bounds: [10,20,0,130,100,21], sha256: 'ab'.repeat(32) }, 'box.step', p);
  return { store, p, ecu: p.ecu };
}

test('ECU drafts preserve CAD arrays and PCBA; projection suggests two covers only', () => {
  const { p, ecu } = fixture();
  const draft = copyEcu(ecu);
  assert.deepEqual(draft.parts.map(a => a.role), ['top', 'bottom', 'reference']);
  assert.equal(draft.parts[0].vertices, ecu.parts[0].vertices);
  draft.parts[0].role = 'side';
  draft.offset_mm[2] = -2;
  assert.equal(ecu.parts[0].role, 'top');
  assert.ok(plateClearances(ecu, p).every(plate => plate.valid));
  draft.offset_mm[0] = 100;
  assert.ok(plateClearances(draft, p).every(plate => !plate.valid));
  assert.equal(ecu.offset_mm[2], -10.5);
  assert.throws(() => validateEcu(draft), /上盖/);
  draft.enabled = false;
  validateEcu(draft);
  draft.pitch_mm = 0.02;
  assert.throws(() => validateEcu(draft), /步长/);
  assert.deepEqual(ecuBoundary({ ...p, ecu:draft }, {mode:'metal'}), {environment:{mode:'metal'}});
  assert.equal(ecuBoundary(p, {mode:'metal'}).ecu, ecu);
  assert.equal(ecuBoundary(p, {mode:'metal'}).environment.mode, 'ecu');
});

test('Three.js aligns rotated Z-up CAD to PCB center while preserving true thickness', () => {
  const { p, ecu } = fixture();
  const mesh = assemblyMesh(ecu, p.w, p.h);
  for (const [i, xy] of [[0,[-60,40]],[90,[40,60]],[180,[60,-40]],[270,[-40,-60]]]) {
    ecu.rotation_deg = i;
    centerEcu(ecu, p, 'xy');
    placeAssembly(mesh, ecu, p.w, p.h);
    const vertex = mesh.localToWorld(new Vector3(10,20,18));
    assert.ok(vertex.distanceTo(new Vector3(xy[0],7.5,xy[1])) < 1e-9);
    const middle = mesh.localToWorld(new Vector3(70,60,10.5));
    assert.ok(middle.length() < 1e-9);
  }
});

test('ECU quarter turns keep a translated assembly center fixed through render and save', () => {
  const { p, ecu, store } = fixture();
  ecu.offset_mm[0] += 2.125;
  ecu.offset_mm[1] -= 1.25;
  const start = [...ecu.offset_mm];
  const mesh = assemblyMesh(ecu, p.w, p.h);
  for (const angle of [90, 180, 270, 0]) {
    rotateEcu(ecu, angle);
    placeAssembly(mesh, ecu, p.w, p.h);
    const middle = mesh.localToWorld(new Vector3(70,60,10.5));
    assert.ok(middle.distanceTo(new Vector3(2.125, 0, 1.25)) < 1e-9);
  }
  assert.deepEqual(ecu.offset_mm, start);
  assert.throws(() => rotateEcu(ecu, NaN), /旋转/);
  rotateEcu(ecu, 180);
  store.loadProject(JSON.parse(store.serializeProject()));
  assert.equal(store.state.project.ecu.rotation_deg, 180);
  assert.deepEqual(store.state.project.ecu.offset_mm, ecu.offset_mm);
});

test('ECU settings, assets, TIM and steady report survive project roundtrip without duplicating meshes', () => {
  const { store, p, ecu } = fixture();
  p.mode = 'unit';
  p.environment.mode = 'plastic';
  p.focus = 10;
  p.submodel.enabled = true;
  p.runMode = 'periodic';
  p.pads = [makeTim(p, p.layers, 20, 20, 10, 10, 1, 2)];
  assert.equal(1 / (p.pads[0][5]*100e-6), 5);
  assert.throws(() => checkTim(p, [...p.pads, ...p.pads]), /重叠/);
  checkTim(p, [...p.pads, [1,20,20,10,10,1000]]);
  assert.throws(() => checkTim(p, [[2,20,20,10,10,1000]]), /外层/);
  assert.throws(() => makeTim(p, 1, 0,0,10,10,1,2), /板框/);
  useEcuSettings(p);
  assert.deepEqual([p.mode,p.environment.mode,p.focus,p.submodel.enabled,p.runMode], ['load','bare',0,false,'steady']);
  const snapshot = { parts:[{ id:'P1',name:'<img>',role:'top', peak_C:54.9 }], air_C:30, balance_W:0, nodes:10 };
  store.setResult({ ecu:snapshot }, null, {}, { ecu:ecuSummary(ecu) });
  const raw = JSON.parse(store.serializeProject({includeSimulation:true}));
  assert.equal(raw.savedSimulation.snapshotInputs.ecu.parts[0].vertices, undefined);
  store.loadProject(raw);
  assert.deepEqual(store.state.project.ecu, ecu);
  assert.deepEqual(store.state.project.pads, p.pads);
  assert.deepEqual(calculationReport(store.state.result).ecu, snapshot);
  assert.match(ecuResults(store.state.result), /54.90/);
  const transient = { ...snapshot, end_time_s: 0.003, end: snapshot };
  assert.match(ecuResults({ data:{ecu:transient} }), /瞬态结束 · 0.0030000 s/);
  assert.doesNotMatch(ecuResults(store.state.result), /<img>/);
  store.markProjectDirty('geometry');
  assert.match(ecuResults(store.state.result), /过期/);
  const bad = structuredClone(raw);
  bad.ecu.parts[0].indices[2] = 999;
  assert.throws(() => store.loadProject(bad), /网格/);
  assert.deepEqual(store.state.project.ecu, ecu);
});

test('STEP viewer, solver payload and project round trip share the placed part frame', () => {
  const { p, ecu, store } = fixture();
  const center = [70,60,10.5], point = [10,20,18];
  const before = placedPoint(ecu,null,center);
  setAngles(ecu,[12.25,21,-34]);
  assert.ok(placedPoint(ecu,null,center).every((v,i) => Math.abs(v-before[i])<1e-8));
  assert.throws(() => validateEcu(ecu),/平行/);
  ecu.enabled = false;
  ecu.show_model = true;
  const top = ecu.parts[0], delta = [3,-2.5,0.125];
  const origin = placedPoint(ecu,top,point);
  translate(ecu,top,delta);
  const [x,y,z] = placedPoint(ecu,top,point);
  assert.ok([x,y,z].every((v,i) => Math.abs(v-origin[i]-delta[i])<1e-8));
  const group = assemblyMesh(ecu,p.w,p.h);
  const world = group.children[0].localToWorld(new Vector3().fromBufferAttribute(group.children[0].geometry.attributes.position,0));
  assert.ok(world.distanceTo(new Vector3(x-p.w/2,z,p.h/2-y))<1e-8);
  const copy = copyEcu(ecu);
  copy.parts[0].shift_mm[0] = 212;
  assert.notEqual(top.shift_mm[0],212);
  store.loadProject(JSON.parse(store.serializeProject()));
  assert.deepEqual(store.state.project.ecu,ecu);
  assert.throws(() => validateEcu({...ecu,tilt_y_deg:null}),/旋转/);
  copy.parts[0].shift_mm = null;
  assert.throws(() => validateEcu(copy),/平移/);
});

test('STEP flips exchange covers twice and tilted projections test corners, not AABBs', () => {
  const { p,ecu } = fixture();
  rotateEcu(ecu,45);
  const c = placedPoint(ecu,null,[70,60,10.5]);
  const point = () => placedPoint(ecu,ecu.parts[0],[21,29,18]);
  const start = point();
  assert.ok(plateClearances(ecu,p).every(r => !r.valid && r.margin<0));
  for (const axis of ['x','y']) {
    flipEcu(ecu,axis);
    const sign = axis==='x' ? [1,-1,-1] : [-1,1,-1];
    assert.ok(point().every((v,i) => Math.abs(v-c[i]-sign[i]*(start[i]-c[i]))<1e-8));
    assert.equal(ecu.parts[0].role,'bottom');
    flipEcu(ecu,axis);
    assert.ok(point().every((v,i) => Math.abs(v-start[i])<1e-8));
    assert.equal(ecu.parts[0].role,'top');
  }
  rotateEcu(ecu,0);
  translate(ecu,ecu.parts[0],[0,0,-12]);
  const [top,bottom] = plateClearances(ecu,p);
  assert.ok(!top.valid && bottom.valid);
});
