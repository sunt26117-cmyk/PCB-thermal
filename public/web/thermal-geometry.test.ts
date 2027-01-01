import assert from 'node:assert/strict';
import test from 'node:test';
import { PCBEditor2D } from './canvas2d.js';
import { PCBViewer3D } from './viewer3d.js';
import { StateStore } from './state.js';
import { boardHotspots, boardPointCurve, thermalGeometry } from './thermal-geometry.js';

test('enclosure placement retains explicit zero top and bottom clearances', () => {
  for (const [topGap, botGap] of [[0, 4], [4, 0], [0, 0]]) {
    const positions: number[] = [];
    const enclosureGroup = { add(...parts: {position: {y: number}}[]) {
      positions.push(...parts.map(p => p.position.y));
    } };
    PCBViewer3D.prototype._buildEnclosure.call({enclosureGroup},
      {environment: {mode: 'metal', topGap, botGap}}, 20, 10, 1.6);
    const y = (topGap - botGap) / 2;
    assert.deepEqual(positions, [y, y]);
  }
});

function preview(store: StateStore) {
  const { w, h, layers } = store.state.project;
  store.setBoardPreview({ w, h, layers, nx: 2, ny: 2 });
}

function solve() {
  const store = new StateStore();
  Object.assign(store.state.project, { w: 20, h: 10, layers: 2, cu: [70, 70], gaps: [1.46] });
  preview(store);
  const frame = [0, 100, 0, 100, 10, 200, 10, 200];
  store.setResult({
    fields_meta: { moments: 2, cases: 1, layers: 2, nx: 2, ny: 2 },
    w: 20, h: 10, moment_times_s: [0, 1],
  }, Float32Array.of(...frame.map(() => 0), ...frame), {}, {
    width: 20, height: 10, layers: 2, cu: [70, 70], gaps: [1.46], ambient: 25,
  });
  return store;
}

function pick2D(store: StateStore, xMm: number, yMm = 5) {
  let tempC = null;
  const editor = Object.assign(Object.create(PCBEditor2D.prototype), {
    stateRef: store.state, onPickTemp: (sample: any) => { tempC = sample.tempC; },
  });
  editor._emitPick(xMm, yMm);
  return tempC;
}

// Exercise the real shader upload and pick handlers without a GPU or a browser.
function view3D(store: StateStore, xMm: number) {
  const { board, project, view, result } = store.state;
  let tempC = null;
  const uniforms = Object.fromEntries(['uHasField', 'uMinRise', 'uMaxRise', 'uLocalCount', 'uTempTex']
    .map(key => [key, { value: null }]));
  const mesh = { visible: true, userData: { layerIdx: view.activeLayer } };
  const marker = { position: { set() {} } };
  const viewer = Object.assign(Object.create(PCBViewer3D.prototype), {
    boardMeta: board, projectRef: project, stackInfo: board, currentColormap: view.colormap,
    layerEntries: [{ layerIdx: view.activeLayer, shaderMat: { uniforms }, mesh }],
    renderer: { capabilities: {}, domElement: { getBoundingClientRect: () => ({ width: 20, height: 10, left: 0, top: 0 }) } },
    raycaster: { setFromCamera() {}, intersectObjects: () => [
      { object: mesh, point: { x: xMm - board.w / 2, y: 0, z: 0 } },
    ] },
    pickMarker: marker, pickRing: marker, pickGroup: {}, applyViewOptions() {}, requestRender() {}, _buildBoundaries() {},
    onPick: (sample: any) => { tempC = sample.tempC; },
  });
  viewer.setThermalField(result, view);
  viewer._handlePick({ clientX: 0, clientY: 0 });
  return { shader: uniforms.uHasField.value, tempC };
}

test('UI-01 board edits disable temperature at the fixed point, displaced point and unsolved layer', () => {
  const store = solve();
  assert.equal(pick2D(store, 15), 125);
  assert.deepEqual(view3D(store, 15), { shader: 1, tempC: 125 });
  store.updateView({ lastPick: { layer: 1, xMm: 15, yMm: 5, tempC: 125 } });
  Object.assign(store.state.project, { w: 40, layers: 4 });
  store.markProjectDirty();
  const pending = pick2D(store, 15);
  assert.deepEqual(boardHotspots(store.state), []);
  assert.equal(boardPointCurve(store.state, { layer: 1, xMm: 15, yMm: 5 }), null);
  preview(store);
  const fixed = pick2D(store, 15);
  const displaced = pick2D(store, 30);
  const in3D = view3D(store, 30);
  store.updateView({ activeLayer: 2 });
  assert.deepEqual({ pending, fixed, displaced, in3D, layer3: pick2D(store, 30), layer3D: view3D(store, 30),
    lastPick: store.state.view.lastPick }, {
    pending: null, fixed: null, displaced: null, in3D: { shader: 0, tempC: null }, layer3: null,
    layer3D: { shader: 0, tempC: null }, lastPick: null,
  });
});

for (const change of [{ w: 40 }, { h: 20 }, { layers: 4 }, { cu: [35, 70] }, { gaps: [1.5] }]) {
  test('UI-01 stale geometry stays disabled after archive load ' + JSON.stringify(change), async () => {
    const original = solve();
    Object.assign(original.state.project, change);
    original.markProjectDirty();
    preview(original);
    const store = new StateStore();
    await store.loadArchive(JSON.parse(JSON.stringify(await original.archiveProject())));
    preview(store);
    assert.deepEqual(store.state.result.fieldData, original.state.result.fieldData);
    assert.equal(thermalGeometry(store.state), null);
    assert.deepEqual(boardHotspots(store.state), []);
    assert.equal(boardPointCurve(store.state, { layer: 1, xMm: 15, yMm: 5 }), null);
    assert.equal(pick2D(store, 15), null);
    assert.deepEqual(view3D(store, 15), { shader: 0, tempC: null });
  });
}

test('UI-01 reject out-of-range layers and coordinates even for a compatible solve', () => {
  const store = solve();
  assert.equal(pick2D(store, 21), null);
  assert.equal(pick2D(store, NaN), null);
  assert.equal(view3D(store, 21).tempC, null);
  assert.equal(boardPointCurve(store.state, { layer: 1, xMm: 21, yMm: 5 }), null);
  assert.equal(boardPointCurve(store.state, { layer: 0, xMm: 15, yMm: 5 }), null);
  assert.equal(boardPointCurve(store.state, { layer: 3, xMm: 15, yMm: 5 }), null);
  store.updateView({ activeLayer: 2 });
  assert.equal(pick2D(store, 15), null);
  assert.deepEqual(view3D(store, 15), { shader: 0, tempC: null });
});

test('UI-01 compatible stale results retain the original geometry and ambient across both save formats', async () => {
  const original = solve();
  original.state.project.ambient = 60;
  original.markProjectDirty();
  const archive = new StateStore();
  await archive.loadArchive(JSON.parse(JSON.stringify(await original.archiveProject())));
  const legacy = new StateStore();
  const raw = JSON.parse(original.serializeProject({ includeSimulation: true }));
  delete raw.savedSimulation.snapshotMask;
  legacy.loadProject(raw);
  for (const store of [original, archive, legacy]) {
    preview(store);
    assert.equal(pick2D(store, 15), 125);
    assert.deepEqual(view3D(store, 15), { shader: 1, tempC: 125 });
    const [peak] = boardHotspots(store.state);
    assert.equal(peak.xMm, 15);
    assert.equal(peak.layer, 1);
    assert.equal(peak.tempC, 125);
    assert.deepEqual(boardPointCurve(store.state, peak)?.tempsC, [25, 125]);
    store.updateView({ activeLayer: 1 });
    assert.equal(pick2D(store, 15), 225);
    assert.equal(boardHotspots(store.state)[0].layer, 2);
    assert.deepEqual(view3D(store, 15), { shader: 1, tempC: 225 });
  }
});

test('UI-01 the solved board mask survives archive load and rejects shifted cutouts', async () => {
  const original = solve();
  const { board, result } = original.state;
  const fill = Array.from({ length: 2 }, () => [[-1, 255], [255, 255]]);
  original.setBoardPreview({ ...board, fill });
  original.setResult(result.data, result.fieldData, {}, result.snapshotInputs);
  const saved = await original.archiveProject();
  const store = new StateStore();
  await store.loadArchive(JSON.parse(JSON.stringify(saved)));
  store.setBoardPreview({ ...board, fill: structuredClone(fill) });
  assert.equal(pick2D(store, 15), 125);
  assert.equal(pick2D(store, 5, 2.5), null);
  assert.equal(boardPointCurve(store.state, { layer: 1, xMm: 5, yMm: 2.5 }), null);
  store.setBoardPreview({ ...board, fill: fill.map(() => [[255, -1], [255, 255]]) });
  assert.equal(pick2D(store, 15), null);
  assert.equal(boardPointCurve(store.state, { layer: 1, xMm: 15, yMm: 5 }), null);
  assert.deepEqual(boardHotspots(store.state), []);
  assert.deepEqual(view3D(store, 15), { shader: 0, tempC: null });
});

test('UI-01 a fine solve may have more cells than its preview', () => {
  const store = solve();
  const { board, result } = store.state;
  store.setBoardPreview({ ...board, nx: 1, fill: [[[-1], [255]], [[-1], [255]]] });
  store.setResult(result.data, result.fieldData, {}, result.snapshotInputs);
  assert.equal(pick2D(store, 15, 7.5), 125);
  assert.equal(pick2D(store, 15, 2.5), null);
  assert.equal(boardHotspots(store.state)[0].yMm, 7.5);
  assert.deepEqual(boardPointCurve(store.state, { layer: 1, xMm: 15, yMm: 7.5 })?.tempsC, [25, 125]);
});

test('UI-01 legacy geometry is checked on reload regardless of the stored stale flag', () => {
  const saved = JSON.parse(solve().serializeProject({ includeSimulation: true }));
  delete saved.savedSimulation.snapshotMask;
  saved.w = 40;
  const store = new StateStore();
  store.loadProject(saved);
  preview(store);
  assert.equal(pick2D(store, 15), null);
  assert.equal(pick2D(store, 30), null);
  assert.deepEqual(view3D(store, 30), { shader: 0, tempC: null });
  assert.deepEqual(boardHotspots(store.state), []);
  assert.equal(boardPointCurve(store.state, { layer: 1, xMm: 30, yMm: 5 }), null);
  store.state.project.w = 20;
  preview(store);
  assert.equal(pick2D(store, 15), 125);
});
