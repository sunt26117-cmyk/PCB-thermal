import assert from 'node:assert/strict';
import test from 'node:test';
import { createHash } from 'node:crypto';
import { calculationReport } from './result-export.js';
import { StateStore } from './state.js';
import { drawHybridMesh } from './hybrid-patch.js';
import { cancelledMixedReview, matchesCancelledReview, createMeshReview, curvedMeshTriangles, decodeThermalMesh, drawThermalMesh, mixedOverlayTooLarge, preparedMeshOverlay, selectThermalMesh } from './thermal-mesh.js';

test('only a completed matching pure thermal mesh survives explicit stop, never a result or cache', () => {
  const state = new StateStore().state;
  const raw = {encoding:'mixed_xy',pitch:1,count:1,geometry:{xy:[[0,0],[0,1],[1,0]],tri:[[0,1,2]],quad:[]}};
  const v = {jobId:'a',id:'final',payload:{mesh:'mixed',overlay:raw,nodes:3}};
  const wp = {reviewAction:'thermal',userStopped:true,cancelAccepted:true,reviewKey:'board',jobId:'a',
    reviewSource:state.result,reviewProject:state.project,revision:state.projectRevision,
    liveOverlay:raw, meshVersion:v, showMesh:true};
  const saved = cancelledMixedReview(wp,state,'board');
  assert.equal(saved.raw,raw);
  assert.ok(saved.visible && saved.active && saved.label.includes('仅供网格检查'));
  assert.ok(matchesCancelledReview(saved,state));
  assert.equal(cancelledMixedReview(wp,state,'other'),null);
  for (const change of [{project:{...state.project}},{result:{...state.result}},
                         {projectRevision:state.projectRevision+1}]) {
    assert.ok(!matchesCancelledReview(saved,{...state,...change}));
    assert.equal(cancelledMixedReview(wp,{...state,...change},'board'),null);
  }
  for (const change of [{jobId:'b'},{solvedMixed:true},{userStopped:false},{cancelAccepted:false},
                         {reviewAction:'coupled'},{reviewAction:'dc'},{liveOverlay:null},{liveOverlay:{...raw}}])
    assert.equal(cancelledMixedReview({...wp,...change},state,'board'),null);
  for (const change of [{reading:true},{expired:true},{error:'timeout'},{payload:null},{jobId:'late'},
                         {payload:{...v.payload,physics:'dc'}},{payload:{...v.payload,mesh:'fallback'}}])
    assert.equal(cancelledMixedReview({...wp,meshVersion:{...v,...change}},state,'board'),null);
  for (const invalid of [{...raw,count:1000001},{...raw,geometry:{...raw.geometry,tri:[[1,2,3]]}},
                         {...raw,geometry:{...raw.geometry,xy:[[0,0],[-1,1],[1,0]]}}])
    assert.equal(cancelledMixedReview({...wp,liveOverlay:invalid,
      meshVersion:{...v,payload:{...v.payload,overlay:invalid}}},state,'board'),null);
});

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
  arcs: { args: [number, number, number, number, number, boolean], transform?: unknown }[] = [];
  moveTo(x: number, y: number) { this.segments.push([x, y]); }
  lineTo(x: number, y: number) { this.segments.at(-1)!.push(x, y); }
  arc(...args: [number, number, number, number, number, boolean]) { this.arcs.push({ args }); }
  closePath() {
    const last = this.segments.at(-1)!;
    this.lineTo(last[0], last[1]);
  }
  addPath(source: Trace, { a, d, e, f }: {a: number, d: number, e: number, f: number}) {
    for (const points of source.segments)
      this.segments.push(points.map((v, i) => i % 2 ? d*v+f : a*v+e));
    for (const { args } of source.arcs) this.arcs.push({ args, transform: { a, d, e, f } });
  }
}

function canvas(t: test.TestContext) {
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'Path2D');
  Object.defineProperty(globalThis, 'Path2D', { value: Trace, configurable: true });
  const drawn: Trace[] = [];
  const saves: number[] = [], opacity: number[] = [];
  t.after(() => {
    if (descriptor) Object.defineProperty(globalThis, 'Path2D', descriptor);
    else Reflect.deleteProperty(globalThis, 'Path2D');
    assert.equal(saves.length, 0);
  });
  const ctx = {
    globalAlpha: 1,
    save() { saves.push(this.globalAlpha); },
    stroke(path: Trace) { drawn.push(path); opacity.push(this.globalAlpha); },
    restore() { this.globalAlpha = saves.pop()!; },
  };
  return { ctx, drawn, opacity };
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

test('pure heat uses actual quadtree or full-board fallback, never its temperature raster', () => {
  const leaves = overlay([[0,0,1]]);
  const select = (adaptive_mesh: object) => selectThermalMesh({
    project: { electrical: {enabled:false} }, result: {stale:false, data:{nx:41, ny:17, adaptive_mesh}},
  }, null);
  assert.equal(select({mode:'quadtree', overlay:leaves}).raw, leaves);
  assert.equal(select({mode:'quadtree'}).raw, null);
  assert.equal(select({mode:'full_fine', grid_shape:[10,12]}).raw.count, 120);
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

test('mixed preview bounds total nodes and total cells independently, leaving regular grids alone', () => {
  const geometry = {xy:{length:1e6}, tri:{length:9e5}, quad:{length:1e5}};
  const mesh = {encoding:'mixed_xy', geometry, count:1e6};
  assert.equal(mixedOverlayTooLarge(mesh), false);
  assert.equal(mixedOverlayTooLarge({...mesh,count:1e6+1}), true);
  assert.equal(mixedOverlayTooLarge({...mesh,geometry:{...geometry,xy:{length:1e6+1}}}), true);
  assert.equal(mixedOverlayTooLarge({...mesh,geometry:{...geometry,tri:{length:9e5+1}}}), true);
  assert.equal(mixedOverlayTooLarge({encoding:'regular_xy',count:1e6+1}), false);
});

test('whole-board mesh keeps a via arc crossing the viewport while all vertices are clipped', t => {
  const { ctx, drawn } = canvas(t);
  const geometry = { xy: [[3,2],[2.8,3],[3,4]], tri: [[0,1,2]], quad: [],
    curved_edges: [[0,2,2,3]] };
  const overlay = { encoding: 'mixed_xy', pitch: .1, count: 1, geometry };
  const state = { showThermalMesh: true, thermalMeshOverlay: overlay };
  const clipped = { w: 6, h: 6, scale: 100, ox: -320, oy: -250, cssW: 100, cssH: 100 };
  drawThermalMesh(ctx, state, clipped);
  assert.deepEqual(drawn[0].arcs, [{ args: [2,3,Math.SQRT2,Math.PI/4,-Math.PI/4,true],
    transform: { a: 100, d: -100, e: -320, f: 350 } }]);
  assert.ok(geometry.xy.every(([x]) => clipped.ox + clipped.scale*x < 0));
  drawThermalMesh(ctx, state, { ...clipped, ox: -350 });
  assert.deepEqual(drawn.at(-1)!.arcs, []);
});

test('clockwise arc across the negative-angle seam retains its true leftmost point', () => {
  const offset = .2;
  const x = 2-Math.cos(offset), y = Math.sin(offset);
  const geometry = { xy: [[x,2-y],[x,2+y],[0,2]], tri: [[0,1,2]], quad: [],
    curved_edges: [[0,0,2,2]] };
  const arcs = curvedMeshTriangles(geometry)!;
  const arc = arcs.get(0)!;
  const [, , radius, start, end, counterclockwise] = arc.sides[0];
  assert.ok(Math.abs(radius-1) < 1e-14);
  assert.ok(Math.abs(start-end-2*offset) < 1e-14);
  assert.equal(arc.x0, 1);
  assert.equal(counterclockwise, true);
  assert.equal(curvedMeshTriangles(geometry), arcs);
});

test('both sides of a foil interface cover one minor arc in opposite directions', t => {
  const { ctx, drawn } = canvas(t);
  const geometry = { xy: [[3,2],[3,4],[2,3],[4.5,3]], tri: [[0,1,2],[1,0,3]], quad: [],
    foil_arcs: [[1,0,2,3],[0,0,2,3]] };
  const overlay = { encoding: 'mixed_xy', pitch: .1, count: 2, geometry };
  drawThermalMesh(ctx, { showThermalMesh: true, thermalMeshOverlay: overlay },
    { w: 6, h: 6, scale: 10, ox: 0, oy: 0, cssW: 60, cssH: 60 });
  const q = Math.PI/4;
  assert.deepEqual(drawn[0].arcs.map(row => row.args), [
    [2,3,Math.SQRT2,-q,q,false], [2,3,Math.SQRT2,q,-q,true],
  ]);
  const arcs = curvedMeshTriangles(geometry)!;
  for (const index of [0,1]) assert.equal(arcs.get(index)!.x1, 2+Math.SQRT2);
  // A one-sided voltage mesh can retain just the outward-curving side.
  const single = { ...geometry, xy: geometry.xy.slice(0,3), tri: [[0,1,2]], foil_arcs: [[0,0,2,3]] };
  const state = { showThermalMesh: true, thermalMeshOverlay: { ...overlay, geometry: single, count: 1 } };
  const clipped = { w: 6, h: 6, scale: 100, ox: -320, oy: -250, cssW: 100, cssH: 100 };
  drawThermalMesh(ctx, state, clipped);
  assert.deepEqual(drawn.at(-1)!.arcs[0].args, drawn[0].arcs[0].args);
  drawThermalMesh(ctx, state, { ...clipped, ox: -350 });
  assert.deepEqual(drawn.at(-1)!.arcs, []);
});

test('hybrid electric view fills and strokes an isolated foil arc past the clipped chord', t => {
  const old = Object.getOwnPropertyDescriptor(globalThis, 'window');
  Object.defineProperty(globalThis, 'window', { value: { devicePixelRatio: 1 }, configurable: true });
  t.after(() => old ? Object.defineProperty(globalThis, 'window', old) : Reflect.deleteProperty(globalThis, 'window'));
  const paths: Trace[] = [];
  const ctx = Object.assign(new Trace(), {
    save() {}, restore() {}, scale() {}, translate() {}, rect() {}, clip() {}, fillText() {}, beginPath() {},
    fill() { paths.push(this); }, stroke() { paths.push(this); },
  });
  const panel = { getBoundingClientRect: () => ({ width: 200, height: 200 }), getContext: () => ctx };
  const electric = { xy: [[3,2],[3,4],[2,3]], tri: [[0,1,2]], quad: [], layer: [1,1,1],
    foil_arcs: [[0,0,2,3]] };
  const result = { bounds_mm: [0,0,6,6], electric };
  drawHybridMesh(panel, result, 'electric', true, false, 1, { zoom: 30, x: -.4, y: 0 });
  assert.equal(paths.length, 2);
  assert.deepEqual(ctx.arcs, [{ args: [2,3,Math.SQRT2,-Math.PI/4,Math.PI/4,false] }]);
  drawHybridMesh(panel, result, 'electric', true, false, 1, { zoom: 30, x: -.8, y: 0 });
  assert.equal(paths.length, 2);
});

test('reversed foil arcs retain all four extrema and a common radius across the angle seam', () => {
  for (const [index,key] of ['x1','y1','x0','y0'].entries()) {
    const angle = index*Math.PI/2;
    const point = (a: number, r: number) => [2+r*Math.cos(a), 2+r*Math.sin(a)];
    const geometry = { xy: [point(angle-.2,1),point(angle+.2,1+1e-9),[2,2],point(angle,2)],
      tri: [[0,1,2],[1,0,3]], quad: [], foil_arcs: [[0,0,2,2],[1,0,2,2]] };
    const arcs = curvedMeshTriangles(geometry)!;
    const a = arcs.get(0)!, b = arcs.get(1)!;
    assert.equal(a.sides[0][2], b.sides[0][2]);
    assert.equal(a[key], b[key]);
    assert.ok(Math.abs(a[key] - (index < 2 ? 3 : 1)) < 1e-8);
    for (const [arc,turn] of [[a,.4],[b,-.4]]) {
      const [, , , start, end, reverse] = arc.sides[0];
      assert.ok(Math.abs(end-start-turn) < 1e-14);
      assert.equal(reverse, turn < 0);
    }
  }
});

test('invalid foil rows leave bore metadata and straight sides intact', () => {
  const base = { xy: [[3,2],[2.8,3],[3,4]], tri: [[0,1,2]], quad: [] };
  const bore = { ...base, curved_edges: [[0,2,2,3]] };
  for (const foil_arcs of [null, {}, [[0,0]], [[0,2,3,3]], [[0,2,3,4]], [[0,2,Infinity,3]],
    [[0,2,2,2]], [[0,3,2,3]], [[2,2,2,3]], Array(4).fill([0,2,2,3])]) {
    assert.equal(curvedMeshTriangles({ ...base, foil_arcs }), null);
    assert.deepEqual(curvedMeshTriangles({ ...bore, foil_arcs }), curvedMeshTriangles(bore));
  }
});

test('missing or malformed optional arc records leave the original triangle edges', t => {
  const { ctx, drawn } = canvas(t);
  const triangle = { xy: [[1,.2],[1,.8],[.8,.5]], tri: [[0,1,2]], quad: [] };
  const invalid = [undefined, null, {}, [[0]], [[1,0,.5,.5]], [[0,3,.5,.5]],
    [[0,0,Infinity,0]], [[0,0,1,.2]], [[0,0,.5,.3]], [[0,0,.5,.5]],
    Array(4).fill([0,0,.5,.5])];
  for (const curved_edges of invalid) {
    const geometry = { ...triangle, curved_edges };
    assert.equal(curvedMeshTriangles(geometry), null);
    drawThermalMesh(ctx, { showThermalMesh: true,
      thermalMeshOverlay: { encoding:'mixed_xy', pitch:.1, count:1, geometry } }, view);
    const path = drawn.at(-1)!;
    assert.equal(path.arcs.length, 0);
    assert.deepEqual(path.segments, [[50,42,50,18,42,30,50,42]]);
  }
});

test('zoom skips distant mixed cells but retains long slivers and restores grid contrast', t => {
  const { ctx, drawn, opacity } = canvas(t);
  const n = 96, stride = n+1, count = n*n+1;
  const xy = Array.from({length:stride*stride}, (_,i) => [i%stride, Math.floor(i/stride)]);
  const quad = Array.from({length:n*n}, (_,i) => {
    const p = Math.floor(i/n)*stride + i%n;
    return [p,p+1,p+stride+1,p+stride];
  });
  // All vertices lie offscreen, but one edge intersects the centre of the viewport.
  const geometry = {xy, quad, tri:[[0,n,n*stride]]};
  const state = {showThermalMesh:true, thermalMeshOverlay:{encoding:'mixed_xy', pitch:1, count, geometry}};
  const board = {...view, w:n, h:n};
  drawThermalMesh(ctx, state, {...board, scale:.5, ox:0, oy:0});
  assert.equal(drawn[0].segments.length, count);
  assert.equal(opacity[0], .25);
  assert.equal(ctx.globalAlpha, 1);
  drawThermalMesh(ctx, state, {...board, ox:50-48*40, oy:30-48*40});
  const cells = drawn.at(-1)!.segments;
  assert.ok(cells.length < count/3);
  assert.deepEqual(cells.find(p => p.length===8), [-1870,1950,1970,1950,-1870,-1890,-1870,1950]);
  assert.deepEqual(cells.find(p => p[0]===50 && p[1]===30), [50,30,90,30,90,-10,50,-10,50,30]);
  assert.equal(opacity.at(-1), 1);
});

const copper = {
  // The upper and lower rails touch at (1,0) in projection only. L2 is empty.
  xy: [[0,0],[1,0],[1,1],[0,1], [1,0],[2,0],[2,1]],
  quad: [[0,1,2,3]], tri: [[4,5,6]], layer: [0,0,0,0,2,2,2],
};
const dcPreview = { physics:'dc', mesh:'mixed',
  overlay:{ encoding:'mixed_xy', pitch:.2, count:2, geometry:copper } };

function standalone(action: 'dc' | 'ampacity') {
  const mixed_mesh = {active:true, pitch_mm:.2};
  const thermal = {xy:copper.xy.slice(0,4), quad:copper.quad, tri:[]};
  const cells = action === 'dc' ? {electric:copper} : {thermal};
  const auto_hybrid = {active:true, scope:'board', windows:[{scope:'board', ...cells}]};
  return {
    project: {electrical:{enabled:true, action}},
    result: {stale:false, data:{mixed_mesh, auto_hybrid:{windows:[{thermal:copper}]}}},
    electricalRuntime: {action, stale:false, data:{mixed_mesh}, meshView:{data:{mixed_mesh, auto_hybrid}}},
  };
}

test('live and completed DC mesh paths follow layer switches without reusing a prior foil', t => {
  const { ctx, drawn } = canvas(t);
  const job = standalone('dc');
  const {raw} = selectThermalMesh(job, null);
  assert.equal(raw.geometry, copper);
  assert.equal(selectThermalMesh({...job, thermalMeshOverlay:raw}, null).raw, raw);
  for (const thermalMeshOverlay of [preparedMeshOverlay(dcPreview), raw]) {
    const state = {...job, thermalMeshOverlay, showThermalMesh:true, view:{activeLayer:0}};
    drawThermalMesh(ctx, state, view);
    assert.deepEqual(drawn.at(-1)!.segments, [[10,50,50,50,50,10,10,10,10,50]]);
    const count = drawn.length;
    state.view.activeLayer = 1;
    drawThermalMesh(ctx, state, view);
    assert.equal(drawn.length, count);
    state.view.activeLayer = 2;
    drawThermalMesh(ctx, state, view);
    assert.deepEqual(drawn.at(-1)!.segments, [[50,50,90,50,90,10,50,50]]);
    state.view.activeLayer = 0;
    drawThermalMesh(ctx, state, {...view, ox:0});
    assert.deepEqual(drawn.at(-1)!.segments, [[0,50,40,50,40,10,0,10,0,50]]);
  }
});

test('DC rejects missing, out-of-range and crossing layer assignments', () => {
  const {overlay} = dcPreview;
  const missing = {...copper, layer:undefined};
  assert.equal(preparedMeshOverlay({...dcPreview,overlay:{...overlay,geometry:missing}}), null);
  for (const layer of [null, [], [0], [0,0,0,0,2,2,3], ...[-1, .5, 12, NaN].map(i => Array(7).fill(i))])
    assert.equal(decodeThermalMesh({...overlay,geometry:{...copper,layer}}, 2, 1), null);
});

test('ampacity uses only the trial geometry across all thermal layers', t => {
  const { ctx, drawn } = canvas(t);
  const state = standalone('ampacity');
  state.result.stale = true;
  const {raw} = selectThermalMesh(state, null);
  assert.equal(raw.count, 1);
  for (const activeLayer of [0,2])
    drawThermalMesh(ctx, {...state,thermalMeshOverlay:raw,showThermalMesh:true,view:{activeLayer}}, view);
  assert.equal(drawn.length, 4);
  assert.equal(drawn[0], drawn[2]);
  assert.deepEqual(drawn[0].segments, [[10,50,50,50,50,10,10,10,10,50]]);
});

test('stale, missing, local or fallback standalone meshes never borrow the previous thermal solve', () => {
  for (const action of ['dc', 'ampacity'] as const) {
    const state = standalone(action);
    const rt = state.electricalRuntime;
    const {raw} = selectThermalMesh(state, null);
    const pick = (overrides: object) => selectThermalMesh({...state,thermalMeshOverlay:raw,
      electricalRuntime:{...rt,...overrides}}, null).raw;
    assert.equal(pick({stale:true}), null);
    assert.equal(pick({action:'coupled'}), null);
    assert.equal(pick({meshView:null}), null);
    assert.equal(pick({meshView:{data:{auto_hybrid:{active:true,windows:[{electric:copper,thermal:copper}]}}}}), null);
    assert.equal(pick({data:{mixed_mesh:{active:false}}}), null);
    const fallback = {mixed_mesh:{active:false},thermal_mesh:'quadtree',adaptive_mesh:{overlay:overlay([[0,0,1]])}};
    assert.equal(pick({data:fallback}), action === 'dc' ? null : fallback.adaptive_mesh.overlay);
  }
});

function layerPacket(layer: number, triangles: number[][], quads: number[][]) {
  const xy = [[0,0],[2,0],[2,1],[0,1]];
  const fields = [xy,triangles,quads,xy].map((rows,k) => {
    const real = k===0 || k===3;
    const values = rows.flat();
    const buf = Buffer.alloc(values.length*(real ? 8 : 4));
    values.forEach((x,i) => real ? buf.writeDoubleLE(x,8*i) : buf.writeUInt32LE(x,4*i));
    return buf;
  });
  const [coords,tri,quad,control_xy] = fields.map(buf => buf.toString('base64'));
  return {layer,vertices:4,controls:4,triangles:triangles.length,quads:quads.length,
    xy:coords,tri,quad,control_xy,sha256:createHash('sha256').update(Buffer.concat(fields)).digest('hex')};
}

function p3State() {
  const layers = [layerPacket(1,[[0,1,2],[0,2,3]],[]), layerPacket(2,[],[[0,1,2,3]])];
  const independent_thermal = {active:true,pitch_mm:.6,layer_vertices:[4,4],layer_controls:[4,4],
    backend:['superlu'], display_mesh:{version:1,encoding:'base64-le',units:'mm',available:true,layers}};
  return {project:{independent_pitch_mm:.6,cell:1,layers:2}, board:{w:2,h:1,layers:2,grid_cell_mm:1,nx:2,ny:1},
    result:{stale:false,data:{w:2,h:1,layers:2,nx:100,ny:50,refinement_status:'independent',independent_thermal}},
    showThermalMesh:true,view:{activeLayer:0,zoom2d:3,pan2d:[10,15]}};
}

test('P3 draws the selected physical triangles or quads, preserving the camera and all thermal inputs', t => {
  const {ctx,drawn} = canvas(t);
  const st = p3State();
  const original = JSON.stringify(st);
  const top = selectThermalMesh(st,null);
  assert.match(top.label,/P3 · L1 · 节点 4 · 三角形 2 · 四边形 0 · 控制量 4/);
  assert.equal(top.raw.encoding,'mixed_xy');
  assert.equal(top.raw.count,2);
  assert.equal(top.raw,selectThermalMesh(st,null).raw);
  assert.deepEqual(top.raw.geometry.control_xy,[[0,0],[2,0],[2,1],[0,1]]);
  drawThermalMesh(ctx,{...st,thermalMeshOverlay:top.raw},view);
  assert.deepEqual(drawn[0].segments,[[10,50,90,50,90,10,10,50],[10,50,90,10,10,10,10,50]]);
  st.view.activeLayer = 1;
  drawThermalMesh(ctx,{...st,thermalMeshOverlay:top.raw},view);
  assert.equal(drawn.length,2); // A delayed render must not paint L1 onto L2.
  const bottom = selectThermalMesh(st,null);
  assert.match(bottom.label,/L2 · 节点 4 · 三角形 0 · 四边形 1/);
  assert.notEqual(top.raw.sha256,bottom.raw.sha256);
  drawThermalMesh(ctx,{...st,thermalMeshOverlay:bottom.raw},view);
  assert.deepEqual(drawn[2].segments,[[10,50,90,50,90,10,10,10,10,50]]);
  st.view.activeLayer = 0;
  assert.deepEqual(selectThermalMesh(st,null).raw.geometry,top.raw.geometry);
  assert.equal(JSON.stringify(st),original);
});

test('P3 refuses stale, omitted, incompatible or malformed meshes even with a regular board preview', () => {
  const fail = (st:unknown) => {
    const selected = selectThermalMesh(st,{mesh:'board',grid_shape:[100,50]});
    assert.equal(selected.raw,null);
    assert.ok(selected.reason);
  };
  const st = p3State();
  fail({...st,result:{stale:true,data:st.result.data}});
  fail({...st,result:{stale:false,data:null}});
  fail({...st,board:{...st.board,w:3}});
  fail({...st,view:{activeLayer:2}});
  const p3 = st.result.data.independent_thermal;
  const header = p3.display_mesh;
  for (const display_mesh of [undefined, {available:false,reason:'超过预算'}, {...header,version:3},
    {...header,encoding:'unknown'}, {...header,units:'m'}, {...header,layers:[]}]) {
    fail({...st,result:{...st.result,data:{...st.result.data,independent_thermal:{...p3,display_mesh}}}});
  }
  const nonfinite = Buffer.from(header.layers[0].xy,'base64');
  nonfinite.writeDoubleLE(NaN);
  for (const patch of [{layer:2}, {vertices:5}, {controls:0}, {triangles:1_000_001},
    {xy:nonfinite.toString('base64')}, {control_xy:'bad'}, {tri:'!'.repeat(32)},
    layerPacket(1,[[0,0,1]],[]),layerPacket(1,[[0,2,4]],[])]) {
    const malformed = p3State();
    Object.assign(malformed.result.data.independent_thermal.display_mesh.layers[0],patch);
    fail(malformed);
  }
});

test('P3 project archives retain geometry while reports retain only counts and checksums', async () => {
  const st = p3State();
  const store = new StateStore();
  Object.assign(store.state.project,st.project,{w:2,h:1,packages:[]});
  Object.assign(store.state.result,st.result);
  const report = calculationReport(st.result);
  assert.equal(report.meshSource,'independent');
  const layer = report.meshDetails.display_mesh.layers[0];
  assert.equal(layer.triangles,2);
  assert.equal(layer.sha256,st.result.data.independent_thermal.display_mesh.layers[0].sha256);
  for (const key of ['xy','tri','quad','control_xy']) assert.equal(key in layer,false);
  const copy = new StateStore();
  await copy.loadArchive(JSON.parse(JSON.stringify(await store.archiveProject())));
  assert.deepEqual(selectThermalMesh(copy.state,null).raw,selectThermalMesh(st,null).raw);
});

function solvedStore(kind: 'mixed'|'p3'|'quadtree' = 'mixed') {
  const store = new StateStore();
  const st = store.state;
  Object.assign(st.project,{w:2,h:1,layers:2,cu:[35,35],gaps:[1.53],cell:1,
    files:[{name:'top.gtl',text:'top'},{name:'bot.gbl',text:'bottom'}],
    edge:{name:'edge.gko',text:'edge'}, drill:{name:'plated.drl',text:'pth'},
    sources:[['Q',1,1,.5,.6,.6,1]], probes:[['P',1,1,.5,.1,.1]],packages:[],
    independent_pitch_mm:kind==='p3' ? .6 : null});
  st.project.submodel.enabled = kind!=='p3';
  st.project.submodel.smart_mesh = kind!=='p3';
  const {board,result} = p3State();
  store.setBoardPreview(board);
  const mesh = kind==='mixed'
    ? {mixed_mesh:{active:true,pitch_mm:.5},auto_hybrid:{active:true,scope:'board',windows:[
      {scope:'board',thermal:{xy:copper.xy.slice(0,4),quad:copper.quad,tri:[]}}]}}
    : {adaptive_mesh:{mode:'quadtree',overlay:overlay([[0,0,2]])}};
  store.setResult(kind==='p3' ? result.data : {w:2,h:1,nx:100,ny:50,layers:2,...mesh},
    null, {}, {mode:'load',ambient:25,sources:structuredClone(st.project.sources)});
  return store;
}

test('changed conditions keep exact historical P3, mixed and quadtree topology through project reload', async t => {
  const {ctx,drawn} = canvas(t);
  for (const mode of ['mixed','p3','quadtree'] as const) {
    const store = solvedStore(mode);
    const st = store.state;
    const raw = selectThermalMesh(st,null).raw;
    st.thermalMeshOverlay = raw;
    st.showThermalMesh = true;
    for (const key of ['power','ambient','topH','botH','sideH','heat','cool','steps','runMode','reuse_cache']) {
      if (key==='power') st.project.sources[0][6] = 2;
      else if (key==='runMode') st.project.runMode = 'steady';
      else if (key==='reuse_cache') st.project.submodel.reuse_cache = false;
      else st.project[key]++;
      store.markProjectDirty(key==='power' ? 'source-power':'project');
      const selection = selectThermalMesh(st,null);
      assert.equal(selection.historical,true);
      assert.match(selection.label,/上次实际网格 · 工况已修改，尚未重算/);
      assert.equal(selection.raw,raw);
      assert.equal(st.result.stale,true);
      assert.equal(st.result.snapshotInputs.sources[0][6],1);
    }
    const before = drawn.length;
    drawThermalMesh(ctx,st,view);
    assert.equal(drawn.length,before+2);
    const saved = JSON.parse(JSON.stringify(await store.archiveProject()));
    const restored = new StateStore();
    await restored.loadArchive(saved);
    assert.equal(restored.state.result.stale,true);
    assert.equal(selectThermalMesh(restored.state,null).historical,true);
    assert.deepEqual(selectThermalMesh(restored.state,null).raw,raw);
    if (mode==='p3') {
      restored.updateView({activeLayer:1});
      assert.match(selectThermalMesh(restored.state,null).label,/上次实际网格.*L2/);
    }
    delete saved.savedSimulation.meshInputKey;
    const legacy = new StateStore();
    await legacy.loadArchive(saved);
    assert.equal(selectThermalMesh(legacy.state,null).raw,null);
  }
});

test('changed artwork, thermal geometry and route invalidate historical topology without raster substitution', () => {
  const store = solvedStore();
  const st = store.state;
  for (const edit of [
    p=>p.files[0].text='TOP', p=>p.edge.text='EDGE', p=>p.drill.text='PTH', p=>p.vias.push([1,.5,.3]),
    p=>p.cu[1]++, p=>p.gaps[0]+=.1, p=>p.thick+=.1, p=>p.layers++, p=>p.cell+=.1,
    p=>p.sources[0][2]+=.1, p=>p.sources[0][1]=2, p=>p.sources[0][5]+=.1,
    p=>p.submodel.fine_cell_mm+=.1, p=>p.hybrid_primary=false, p=>p.hybrid_quality='fast',
    p=>p.independent_pitch_mm=.6, p=>p.environment.mode='metal', p=>p.newMeshOption=true,
  ]) {
    const original = structuredClone(st.project);
    edit(st.project);
    store.markProjectDirty('source-power');
    const selected = selectThermalMesh(st,{mesh:'board',grid_shape:[2,1]});
    assert.equal(selected.raw,null);
    assert.match(selected.reason,/失效.*过期/);
    st.project = original;
    store.markProjectDirty();
    assert.equal(selectThermalMesh(st,null).historical,true);
  }
  const saved = JSON.parse(store.serializeProject({includeSimulation:true}));
  saved.files[0].text = 'different artwork';
  saved.savedSimulation.stale = false;
  const restored = new StateStore();
  restored.loadProject(saved);
  assert.equal(selectThermalMesh(restored.state,null).raw,null);
  store.setResult(st.result.data,null,{},st.result.snapshotInputs);
  assert.equal(selectThermalMesh(st,null).historical,undefined);
});

test('standalone and coupled meshes keep only their own previous topology for a changed load', () => {
  for (const action of ['dc','ampacity','coupled'] as const) {
    const store = solvedStore();
    const st = store.state;
    const el = st.project.electrical;
    Object.assign(el,{enabled:true,action,current_A:1});
    const {data} = st.result;
    const {data:standaloneData,meshView} = standalone(action==='dc'?'dc':'ampacity').electricalRuntime;
    if (action==='coupled') store.setResult(data,null,{},st.result.snapshotInputs);
    store.setElectricalRuntime(action,standaloneData,null,meshView.data.auto_hybrid);
    el.current_A = 2;
    store.markProjectDirty('excitation');
    const selected = selectThermalMesh(st,null);
    assert.equal(selected.historical,true);
    assert.equal(Boolean(selected.raw.geometry.layer),action==='dc');
    assert.equal(st.electricalRuntime.stale,true);
    assert.equal(st.electricalRuntime.decodedMaps,null);
    el.ports.push({layer:1,x_mm:1,y_mm:.5,w_mm:.1,h_mm:.1});
    store.markProjectDirty('ports');
    assert.equal(selectThermalMesh(st,null).raw,null);
  }
});
