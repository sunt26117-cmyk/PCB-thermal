import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createDefaultElectrical,
  normalizeElectrical,
  serializeElectricalConfig,
  revalidateElectricalPorts,
  buildElectricalPayload,
  decodeElectricalMaps,
  sampleElectricalAtMM,
  buildElectricalCsv,
} from './electrical-utils.js';
import { createDefaultProject, migrateProjectV061 } from './physics-utils.js';
import { StateStore } from './state.js';

test('smart coupled pulse experiments require explicit boolean flags and native GPU selection', () => {
  const store = new StateStore();
  const p = store.state.project;
  p.runMode = 'pulse';
  Object.assign(p.electrical, { thermal_mode: 'smart', transient_backend: 'gpu',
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

test('electrical mesh policy survives project round trips and matches both solve actions', () => {
  const store = new StateStore();
  const p = store.state.project;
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
  proj.electrical.enabled = true;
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
