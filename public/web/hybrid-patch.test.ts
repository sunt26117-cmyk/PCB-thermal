import test from 'node:test';
import assert from 'node:assert/strict';
import { cutProfile, patchConfig } from './hybrid-patch.js';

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
