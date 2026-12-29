import assert from 'node:assert/strict';
import test from 'node:test';
import { StateStore } from './state.js';
import { filterVias, importedViaSummary, nearbyVias, parseViaHistoryIndices, pickViaChartStep, platedSlotTable, sectionHTML,
  viaFrame, viaHistory, viaHistoryMoment, viaHistoryStep, viaPeaks } from './via-inspector.js';

test('Gerber summary uses solver diameters, excludes manual additions, arrays and NPTH', () => {
  const project = { files: [{}], drill: {}, viaD: 1.9, electrical: { via_arrays: [{ diameter_mm: 1.2 }] },
    vias: [[10, 1, 1.5], {x_mm: 11, y_mm: 2, diameter_mm: 0.45}] };
  const board = { vias: [[3, 2, 0.9], [4, 2, 0.18], [5, 2, 0.18000000000000002],
    [6, 1, 0.084], [10, 1, 1.5], [11, 2, 0.45]], non_plated: [[1, 1, 2.1]] };
  const expected = { label: '4 个 · 3 种孔径', note: '按钻孔文件逐孔取值，Ø0.084 mm × 1、Ø0.18 mm × 2、Ø0.9 mm × 1。' };
  assert.deepEqual(importedViaSummary(project, board), expected);
  assert.deepEqual(importedViaSummary({...project, viaD: 0.55}, board), expected);
  assert.equal(importedViaSummary(project, {vias: [...board.vias].reverse()})?.label, '暂无统计');
});

test('Gerber summary distinguishes missing drills, pending preview, empty PTH and manual boards', () => {
  const project = { files: [{}], drill: {} };
  assert.equal(importedViaSummary({...project, files: []}, {vias: [[1, 2, 0.3]]}), null);
  assert.equal(importedViaSummary({...project, drill: null}, null)?.label, '未识别钻孔文件');
  assert.equal(importedViaSummary(project, null)?.label, '暂无统计');
  assert.equal(importedViaSummary(project, {vias: [[1, 2, NaN]]})?.label, '暂无统计');
  assert.equal(importedViaSummary(project, {vias: [], non_plated: [[1, 2, 0.9]]})?.label, '0 个');
});

const via = { via_index: 14, x_mm: 10, y_mm: 15, sample_s: 5,
  board_layer_C: [31,32], layer_C: [81,82], barrel_layer_C: [41,42], rim_contact: [1,0],
  barrel_mid_C: [43], barrel_peak_C: [44], barrel_peak_fraction: [0.68],
  segments_A: [-2.3], segment_W: [0.00123] };

test('plated slots stay outside round via tables and retain signed gap currents and pulse timing', () => {
  assert.equal(platedSlotTable({ vias: [via] }), null);
  assert.equal(platedSlotTable({ plated_slots: [] }), null);
  const slot = { slot_index: 0, perimeter_mm: 6.513274, axial_A: [4, -2.5],
    copper_W: .0031, axial_W: .0027, tangential_W: .0003, contact_W: .0001 };
  const result = platedSlotTable({ vias: [via], sample_s: .02, plated_slots: [
    { ...slot, network_name: '主网络' }, { ...slot, slot_index: 4, network_name: 'B', axial_A: [0] },
  ] })!;
  assert.equal(result.title, '金属化槽孔 · 2 个 · 0.02 s 脉冲快照');
  assert.deepEqual(result.rows[0], ['槽 1', '主网络', '6.513', 'L1→L2 4.0000 / L2→L3 -2.5000',
    '3.1000', '2.7000 / 0.3000 / 0.1000']);
  assert.deepEqual(result.rows[1].slice(0, 4), ['槽 5', 'B', '6.513', 'L1→L2 0.0000']);
  assert.ok(result.rows.every(row => row.length === result.columns.length));
});

test('single-layer slots show no axial current, missing losses remain unknown', () => {
  const result = platedSlotTable({ plated_slots: [{ slot_index: 1, axial_A: [], tangential_W: .001 }] })!;
  assert.doesNotMatch(result.title, /脉冲/);
  assert.ok(!result.columns.includes('网络'));
  assert.deepEqual(result.rows[0], ['槽 2', '—', '单层，无层间电流', '—', '— / 1.0000 / —']);
});

function setup() {
  const store = new StateStore();
  const { state } = store;
  state.project.layers = 2;
  const electrical = { vias: [via] };
  const data = { electrical, fields_meta: { moments: 4, cases: 1, layers: 2, ny: 1, nx: 1 },
    moment_times_s: [null, 1, 5, 6] };
  store.setResult(data, new Float32Array([1,2,3,4,5,6,7,8]), {}, {});
  store.setElectricalRuntime('coupled', electrical);
  state.result.snapshotAmbient = 20;
  store.updateView({ momentIdx: 2 });
  return store;
}

test('all returned IDs are searchable and pixel snapping ranks dense holes without touching ports', () => {
  const vias = Array.from({length: 21}, (_, via_index) => ({ via_index, x_mm: via_index, y_mm: 0 }));
  assert.equal(filterVias(vias,'#14')[0].via_index,14);
  assert.equal(filterVias(vias,'1')[0].via_index,1);
  assert.equal(filterVias(vias,'999').length,0);
  const rt = {data:{vias}};
  assert.deepEqual(nearbyVias(rt,14.1,0,10).map(v=>v.via_index),[14,15,13]);
  assert.deepEqual(nearbyVias(rt,14.1,0,40),[vias[14]]);
  assert.deepEqual(nearbyVias(rt,14.4,0,40),[]);
  assert.equal(nearbyVias(rt,0,0,40)[0].via_index,0);
});

test('board, wall, absent contact, signed current and segment data stay separate across layer changes', () => {
  const store = setup();
  store.updateView({ activeLayer: 1 });
  const html = sectionHTML(store.state,via);
  for (const value of ['31.0000','42.0000','无接触','-2.3000 A','1.2300 mW','43.0000','44.0000','68.0%',
    '26.0000','data-via-layer="1" aria-pressed="true"']) assert.ok(html.includes(value), value);
  assert.doesNotMatch(html,/81\.0000|82\.0000/);
});

test('powered sample is hidden on steady, early and cooling frames, current map is retained', () => {
  const store = setup();
  for (const idx of [0,1,3]) {
    store.updateView({ momentIdx: idx });
    const html = sectionHTML(store.state,via);
    assert.match(html,/data-via-time="2"/);
    assert.doesNotMatch(html,/31\.0000|42\.0000|43\.0000|2\.3000|1\.2300|68\.0%/);
    assert.ok(html.includes((21 + idx*2).toFixed(4)));
  }
  store.state.result.fieldData = null;
  assert.match(sectionHTML(store.state,via),/无配套云图[\s\S]*42\.0000/);
});

test('legacy rows do not fabricate wall or contact readings, steady snapshot is valid', () => {
  const {state} = setup();
  state.view.momentIdx = 0;
  const old = {layer_C:[21.34, null], x_mm:10,y_mm:15,via_index:0};
  assert.equal(viaFrame(state,{...old,sample_s:null}).available,true);
  const html = sectionHTML(state,old);
  assert.equal(html.match(/21\.3400/g)?.length,1);
  assert.doesNotMatch(html,/无接触|NaN|>0\.0000</);
});

test('network preview after editing cannot revive stale electrical measurements', () => {
  const store = setup();
  store.markProjectDirty();
  store.setElectricalRuntime('pick', {});
  assert.equal(store.state.electricalRuntime.stale,true);
  assert.deepEqual(nearbyVias(store.state.electricalRuntime,10,15,10),[]);
  assert.equal(sectionHTML(store.state,via),'');
});

test('history requests are opt-in and bounded, and current and density peaks identify separate vias', () => {
  assert.deepEqual(parseViaHistoryIndices(''), []);
  assert.deepEqual(parseViaHistoryIndices('#0，14、#5 2, 14'), [0, 14, 5, 2]);
  for (const query of ['-1', '3.0', '0x4', '9007199254740993', '1, 2, 3, 4, 5']) {
    assert.throws(() => parseViaHistoryIndices(query), /过孔历史/);
  }
  assert.deepEqual(viaPeaks([]), { current: null, density: null });
  const wide = { via_index: 0, peak_A: 4, peak_A_mm2: 24 };
  const narrow = { via_index: 1, peak_A: 2, peak_A_mm2: 55 };
  assert.deepEqual(viaPeaks([wide, narrow]), { current: wide, density: narrow });
});

test('history follows exact frame time, refuses unrelated cloud data, and keeps 0 A distinct from missing', () => {
  const store = setup();
  const st = store.state;
  const el = st.electricalRuntime.data;
  el.via_history = { via_indices: [14], samples: [
    { time_s: 0, phase: 'heat', vias: [{ via_index: 14, barrel_layer_C: [20, 21], segments_A: [null] }] },
    { time_s: 1, phase: 'heat', vias: [{ via_index: 14, board_layer_C: [23, 24], segments_A: [-2.5] }] },
    { time_s: 5.5, phase: 'cool', vias: [{ via_index: 14, barrel_layer_C: [30, 31], segments_A: [0] }] },
    { time_s: 6, phase: 'cool', vias: [{ via_index: 14, board_layer_C: [24, 25], segments_A: [0] }] },
  ] };
  const steps = viaHistory(st, via);
  assert.equal(steps.length, 4);
  assert.deepEqual(viaHistory(st, { via_index: 0 }), []);
  assert.equal(viaHistoryMoment(st, 1.0000001), 1);
  assert.equal(viaHistoryMoment(st, 5.5), -1);
  const chart = { width: 860, getBoundingClientRect: () => ({ width: 860, left: 20 }) };
  assert.equal(pickViaChartStep(chart, steps, 20 + 846), 3);
  assert.equal(viaHistoryStep(st, via), -1);
  assert.match(sectionHTML(st, via), /通电末 5 s[\s\S]*-2\.3000 A/);
  assert.match(sectionHTML(st, via, 0), /加热 · 0 s · 该步无同刻云图[\s\S]*— A/);
  const cooling = sectionHTML(st, via, 2);
  assert.match(cooling, /冷却 · 5\.5 s · 该步无同刻云图[\s\S]*30\.0000[\s\S]*0\.0000 A/);
  assert.doesNotMatch(cooling, /43\.0000|25\.0000|26\.0000/);
  store.updateView({ momentIdx: 3 });
  assert.equal(viaHistoryStep(st, via), 3);
  assert.match(sectionHTML(st, via), /冷却 · 6 s · 当前帧 6 s[\s\S]*28\.0000/);
  store.updateView({ momentIdx: 0 });
  assert.match(sectionHTML(st, via), /当前帧无对应的过孔记录/);
  assert.doesNotMatch(sectionHTML(st, via), /30\.0000|0\.0000 A/);
  store.markProjectDirty();
  assert.deepEqual(viaHistory(st, via), []);
  assert.equal(sectionHTML(st, via), '');
});
