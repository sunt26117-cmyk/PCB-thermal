import assert from 'node:assert/strict';
import test from 'node:test';
import { createMeshReview, decodeThermalMesh, drawThermalMesh, preparedMeshOverlay, selectThermalMesh } from './thermal-mesh.js';

function overlay(cells: number[][], pitch = [.5, .25]) {
  const bytes = Buffer.alloc(cells.length * 6);
  cells.flat().forEach((value, i) => bytes.writeUInt16LE(value, i * 2));
  return { encoding: 'u16le_xy_size', pitch_mm: pitch, count: cells.length, data: bytes.toString('base64') };
}

test('little-endian origins and pitch follow the actual fine lattice, including high uint16 coordinates', () => {
  const cells = [[512, 256, 128], [0, 0, 1], [65534, 65534, 1]];
  const data = overlay(cells, [100 / 65535, 88 / 65535]);
  const mesh = decodeThermalMesh(data, 100, 88);
  assert.deepEqual(Array.from(mesh.leaves), cells.flat());
  assert.deepEqual(mesh.pitch_mm, data.pitch_mm);
  assert.equal(mesh.count, 3);
  assert.equal(decodeThermalMesh(data, 100, 88), mesh);
  assert.equal(decodeThermalMesh(data, 100, 40), null);
});

test('reject invalid dimensions, headers and malformed or oversized records before painting', () => {
  const good = overlay([[0, 0, 2]]);
  for (const invalid of [undefined, null, {}, { ...good, encoding: 'u32' }, { ...good, count: 0 },
    { ...good, count: 1.5 }, { ...good, count: 1_000_001, data: 'A'.repeat(1_000_001 * 8) },
    { ...good, data: null }, { ...good, data: '!!!!!!!!' }, { ...good, data: 'AAAAAAAAA' },
    { ...good, data: 'AAAAAA==' }, { ...good, data: 'AA AA AA' },
    ...[[1], [1, 1, 1], [NaN, .25], [0, 1], [1, -1], [.5, Infinity], ['0.5', .25], [.49, .25]]
      .map(pitch_mm => ({ ...good, pitch_mm }))]) {
    assert.equal(decodeThermalMesh(invalid, 2, 1), null);
  }
  for (const width of [NaN, Infinity, 0, -1, .4, 65536 * .5]) {
    assert.equal(decodeThermalMesh(good, width, 1), null);
  }
});

test('reject non-dyadic, misaligned, duplicate, nested or out-of-board leaves in any order', () => {
  for (const cells of [
    [[0, 0, 0]], [[0, 0, 3]], [[1, 0, 2]], [[0, 1, 2]], [[4, 0, 1]], [[0, 4, 1]],
    [[0, 0, 1], [0, 0, 1]], [[0, 0, 4], [3, 3, 1]], [[1, 1, 1], [0, 0, 2]],
    [[0, 0, 2], [0, 0, 1]],
  ]) {
    assert.equal(decodeThermalMesh(overlay(cells), 2, 1), null);
  }
});

// Record geometry in CSS pixels. Canvas2D itself supplies the device pixel ratio.
class Trace {
  segments: number[][] = [];
  moveTo(x: number, y: number) { this.segments.push([x, y]); }
  lineTo(x: number, y: number) { this.segments.at(-1)!.push(x, y); }
}

function canvas(t: test.TestContext) {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'Path2D');
  Object.defineProperty(globalThis, 'Path2D', { value: Trace, configurable: true });
  const drawn: Trace[] = [];
  let saves = 0;
  t.after(() => {
    if (descriptor) Object.defineProperty(globalThis, 'Path2D', descriptor);
    else Reflect.deleteProperty(globalThis, 'Path2D');
    assert.equal(saves, 0);
  });
  const ctx = {
    save() { saves++; },
    stroke(path: Trace) { drawn.push(path); },
    restore() { saves--; },
  };
  return { ctx, drawn };
}

const view = { scale: 40, ox: 10, oy: 10, cssW: 100, cssH: 60, w: 2, h: 1 };

test('prepared regular fallback draws exactly the reported XY lattice within the display budget', t => {
  const { ctx, drawn } = canvas(t);
  const mesh = preparedMeshOverlay({mesh:'full_fine', grid_shape:[2,1]});
  assert.equal(mesh.count, 2);
  drawThermalMesh(ctx, {showThermalMesh:true, thermalMeshOverlay:mesh}, view);
  assert.deepEqual(drawn[0].segments, [
    [10,50,10,10], [50,50,50,10], [90,50,90,10], [10,50,90,50], [10,10,90,10],
  ]);
  const big = preparedMeshOverlay({mesh:'board', grid_shape:[1000, 800]});
  const lines = decodeThermalMesh(big, 100, 80);
  assert.equal(lines.vertical.length + lines.horizontal.length, 1802);
  for (const grid_shape of [[0,1], [3.2,4], [65536,1], [-2,3], [1], null]) {
    assert.equal(preparedMeshOverlay({mesh:'board',grid_shape}),null);
  }
  assert.equal(preparedMeshOverlay({mesh:'quadtree',grid_shape:[2,1]}),null);
});

test('thermal preview and restored results use the solver grid and invalidate old settings', () => {
  const state = {
    project: {cell: 1, electrical: {enabled: false}},
    board: {nx: 40, ny: 30, grid_cell_mm: 1}, electricalRuntime: {},
    result: {stale: true, data: {nx: 80, ny: 60, fields_meta: {nx: 10, ny: 10}}},
  };
  assert.equal(selectThermalMesh(state, null).raw.count, 1200);
  state.project.cell = .5;
  assert.equal(selectThermalMesh(state, null).raw, null);
  state.result.stale = false;
  const grid = selectThermalMesh(state, null).raw;
  assert.equal(grid.count, 4800);
  assert.equal(selectThermalMesh({...state, thermalMeshOverlay: grid}, null).raw, grid);
});

test('coupled and ampacity grids survive missing progress events, without treating imagery as leaves', () => {
  const probe = {mesh:'board', grid_shape:[5,2]};
  const state = {
    project: {electrical: {enabled:true, action:'coupled'}},
    result: {stale:false, data:{nx:40, ny:20}},
  };
  const pick = (data: object, action='coupled', stale=false) =>
    selectThermalMesh({...state, electricalRuntime:{action, data, stale}}, probe).raw;
  assert.equal(pick({thermal_mesh:'board'}, 'coupled', true).count, 10);
  assert.equal(pick({thermal_mesh:'full_fine'}).count, 800);
  assert.equal(pick({thermal_mesh:'board', grid_shape:[80,40]}, 'ampacity').count, 3200);
  assert.equal(pick({thermal_mesh:'quadtree'}), null);
  const leaves = overlay([[0,0,1]]);
  assert.equal(pick({thermal_mesh:'quadtree', adaptive_mesh:{overlay:leaves}}, 'ampacity'), leaves);
  state.project.electrical.action = 'dc';
  assert.equal(pick({thermal_mesh:'board'}), null);
});

const paused = { job_id:'job', mesh_id:'one', mesh_ready:true, mesh_paused:true };

test('single-use reads and resumes are scoped to the active job and mesh, including replacement meshes', async () => {
  const calls: string[] = [];
  const changes: string[] = [];
  let resolveFirst: (data: unknown) => void;
  const pending = new Promise(resolve => {resolveFirst = resolve});
  const bridge = {
    readDesktopMesh(job_id: string, mesh_id: string) {
      calls.push('read-' + mesh_id);
      return mesh_id === 'one' ? pending : {job_id,mesh_id,paused:true,payload:{mesh:'quadtree'}};
    },
    resumeDesktopMesh(job_id: string, mesh_id: string) {
      assert.equal(job_id, 'job');
      calls.push('resume-' + mesh_id);
      return {resumed:true};
    }
  };
  const review = createMeshReview('job', bridge, () => true, v => changes.push(v.id + '-' + v.paused));
  await review.update({...paused, job_id:'other'});
  const first = review.update(paused);
  await review.update(paused);
  await review.resume();
  const second = {...paused, mesh_id:'two'};
  await review.update(second);
  resolveFirst!({...paused,paused:true,payload:{mesh:'full_fine'}});
  await first;
  assert.equal(changes.at(-1), 'two-true');
  await Promise.all([review.resume(), review.resume()]);
  await review.update(second);
  await review.update(paused);
  await review.resume();
  assert.equal(changes.at(-1), 'two-false');
  assert.deepEqual(calls, ['read-one','read-two','resume-two']);
});

test('auto-continue never pauses, missing previews can continue, invalidated inputs cannot', async () => {
  let valid = true, resumes = 0, changed = 0;
  const review = createMeshReview('job', {
    readDesktopMesh() { throw Error('preview lost'); },
    resumeDesktopMesh() { resumes++; return {resumed:true}; },
  }, () => valid, () => changed++);
  await review.update({...paused, mesh_paused:false});
  await review.resume();
  assert.equal(resumes, 0);
  await review.update({...paused, mesh_id:'two'});
  await review.resume();
  assert.equal(resumes, 1);
  await review.update({...paused, mesh_id:'three',mesh_ready:false});
  valid = false;
  const previous = changed;
  await review.resume();
  await review.update({...paused, mesh_id:'four'});
  assert.equal(changed, previous);
  assert.equal(resumes, 1);
});

test('2:1 shared edges draw once, lower left remains the origin, and holes stay open', (t) => {
  const { ctx, drawn } = canvas(t);
  const data = overlay([[0, 0, 2], [2, 0, 1], [2, 1, 1], [0, 3, 1]]);
  const state = { showThermalMesh: true, thermalMeshOverlay: data };
  drawThermalMesh(ctx, state, view);
  assert.deepEqual(drawn[0].segments, [
    [10, 50, 10, 30], [10, 20, 10, 10], [30, 20, 30, 10],
    [50, 50, 50, 30], [70, 50, 70, 30],
    [10, 50, 70, 50], [50, 40, 70, 40], [10, 30, 70, 30],
    [10, 20, 30, 20], [10, 10, 30, 10],
  ]);
  drawThermalMesh(ctx, state, { ...view });
  assert.equal(drawn.at(-1), drawn[0]);
  drawThermalMesh(ctx, state, { ...view, scale: 80, ox: -50, oy: -10, cssW: 50, cssH: 50 });
  assert.notEqual(drawn.at(-1), drawn[0]);
  assert.deepEqual(drawn.at(-1)!.segments, [
    [30, 51, 30, 30], [30, 50, 51, 50], [-1, 30, 51, 30],
  ]);
  const count = drawn.length;
  drawThermalMesh(ctx, state, { ...view, ox: -200 });
  assert.equal(drawn.length, count);
});

test('a preview requires an explicit toggle and current overlay, never a stale runtime fallback', (t) => {
  const { ctx, drawn } = canvas(t);
  const data = overlay([[0, 0, 1]]);
  const state = { thermalMeshOverlay: data, electricalRuntime: { stale: true, data: { adaptive_mesh: { overlay: data } } } };
  drawThermalMesh(ctx, state, view);
  assert.equal(drawn.length, 0);
  const enabled = { ...state, showThermalMesh: true };
  drawThermalMesh(ctx, enabled, view);
  assert.ok(drawn.length);
  const first = drawn.length;
  drawThermalMesh(ctx, { ...enabled, showThermalMesh: false }, view);
  drawThermalMesh(ctx, { ...enabled, thermalMeshOverlay: null }, view);
  drawThermalMesh(ctx, enabled, { ...view, scale: NaN });
  data.data = '!!!!!!!!';
  drawThermalMesh(ctx, enabled, view);
  assert.equal(drawn.length, first);
  drawThermalMesh(ctx, { ...enabled, thermalMeshOverlay: overlay([[1, 1, 1]]) }, view);
  assert.notDeepEqual(drawn[0].segments, drawn.at(-1)!.segments);
});

test('whole-board mixed results overlay the exact FEM cells, not the field raster', () => {
  const geometry = { xy: [[0,0],[1,0],[1,1],[0,1],[2,0]], tri: [[1,4,2]], quad: [[0,1,2,3]] };
  const data = { mixed_mesh: { active: true, pitch_mm: .25 }, nx: 200, ny: 100,
    auto_hybrid: { windows: [{ thermal: geometry }] } };
  const state = { result: { data, stale: false }, project: {}, board: {} };
  const {raw} = selectThermalMesh(state, null);
  assert.equal(raw.encoding, 'mixed_xy');
  assert.equal(decodeThermalMesh(raw, 2, 1).count, 2);
  assert.equal(decodeThermalMesh(raw, 1, 1), null);
  assert.equal(decodeThermalMesh({...raw,geometry: {...geometry,tri:[[0,1,5]]}}, 2, 1), null);
  assert.equal(selectThermalMesh({...state, thermalMeshOverlay: raw}, null).raw, raw);
  assert.equal(preparedMeshOverlay({mesh:'mixed',overlay:raw}), raw);
  state.result.stale = true;
  assert.equal(selectThermalMesh(state, null).raw, null);
});
