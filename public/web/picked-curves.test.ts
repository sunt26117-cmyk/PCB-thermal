import assert from 'node:assert/strict';
import test from 'node:test';
import { renderTransientChart } from './charts.js';
import { extractPointTimeSeries, findActiveTopHotspots } from './physics-utils.js';
import { StateStore } from './state.js';

const layout = { moments: 3, cases: 2, layers: 1, nx: 2, ny: 2 };
const result = {
  t: [0, 1],
  moment_times_s: [null, 0, 1],
  fields_meta: layout,
  window_fields_meta: [{
    ...layout, offset_floats: 24,
    x0_mm: 10, y0_mm: 5, w_mm: 0.052, h_mm: 0.052,
  }],
};
const fields = new Float32Array(48);
fields.set([24, 10, 1, 2, 40, 12, 3, 4], 40);
const point = { layer: 1, xMm: 10.013, yMm: 5.013 };
const adjacent = { ...point, xMm: 10.039 };
const inputs = { mode: 'unit', probes: [], sources: [['Q1'], ['Q2']] };

function pick(target: typeof point, caseIdx: number, label = '') {
  const curve = extractPointTimeSeries(fields, result, target, {
    wMm: 20, hMm: 10, caseIdx, caseLabel: inputs.sources[caseIdx][0], label,
  });
  assert.ok(curve);
  return curve;
}

test('adjacent fine-grid picks and separate excitations retain their sampled curve and legend', () => {
  const first = pick(point, 0);
  const next = pick(adjacent, 0);
  const otherCase = pick(point, 1);
  assert.equal(new Set([first.id, next.id, otherCase.id]).size, 3);
  assert.equal(first.source, 'submodel');
  assert.equal(first.xMm, point.xMm);
  assert.equal(next.xMm, adjacent.xMm);
  assert.deepEqual(first.tempsC, [25, 49]);
  assert.deepEqual(next.tempsC, [25, 35]);
  assert.deepEqual(otherCase.tempsC, [25, 65]);
  assert.match(first.label, /10\.013,5\.013.*1W #1 Q1/);
  assert.match(next.label, /10\.039,5\.013.*1W #1 Q1/);
  assert.match(otherCase.label, /10\.013,5\.013.*1W #2 Q2/);

  const [hotspot] = findActiveTopHotspots(fields, result, 2, 0, 0, 20, 10);
  assert.equal(hotspot.xMm, point.xMm);
  assert.equal(hotspot.yMm, point.yMm);
  const custom = pick(hotspot, 0, '热点#1');
  assert.equal(custom.id, first.id);
  assert.match(custom.label, /^热点#1 L1/);

  const store = new StateStore();
  store.setResult(result, fields, {}, inputs);
  let changes = 0;
  store.subscribe(() => changes++);
  for (const curve of [first, next, otherCase, custom]) store.addPickedCurve(curve);
  assert.deepEqual(store.state.view.pickedCurves, [first, next, otherCase]);
  assert.equal(changes, 3);

  const reloaded = new StateStore();
  reloaded.loadProject(JSON.parse(store.serializeProject({ includeSimulation: true })));
  assert.deepEqual(reloaded.state.view.pickedCurves, [first, next, otherCase]);
  reloaded.removePickedCurve(otherCase.id);
  assert.deepEqual(reloaded.state.view.pickedCurves, [first, next]);
});

test('older multi-case projects preserve previously sampled curves with unknown excitation', () => {
  const store = new StateStore();
  store.setResult(result, fields, {}, inputs);
  const first = pick(point, 0);
  const legacy = {
    id: 'L1_10.0_5.0', label: '点 L1(10.0,5.0)', layer: 1, xMm: 10.01, yMm: 5.01,
    times: [0, 1], tempsC: [25, 65],
  };
  const saved = store.projectSnapshot({ includeSimulation: true });
  saved.savedSimulation.pickedCurves = [legacy];

  const reloaded = new StateStore();
  reloaded.loadProject(saved);
  reloaded.addPickedCurve(first);
  assert.deepEqual(reloaded.state.view.pickedCurves, [legacy, first]);

  const host = { innerHTML: '', querySelector: () => null, querySelectorAll: () => [] };
  renderTransientChart(host, reloaded.state.result, reloaded.state.view);
  assert.match(host.innerHTML, /点 L1\(10\.0,5\.0\) · 原激励未记录/);
  assert.match(host.innerHTML, /点 L1\(10\.013,5\.013\) · 1W #1 Q1/);
  reloaded.removePickedCurve(legacy.id);
  assert.deepEqual(reloaded.state.view.pickedCurves, [first]);
});
