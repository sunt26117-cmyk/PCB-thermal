import assert from 'node:assert/strict';
import test from 'node:test';
import { meshDensity } from './mesh-density.js';
import { drawHybridMesh } from './hybrid-patch.js';
import { drawThermalMesh, preparedMeshOverlay } from './thermal-mesh.js';

const width = 20, height = 12;
const board = [0,0,width,height];

function mixedGrid(patches: (number | null)[], offset = [0,0]) {
  const xy: number[][] = [], layer: number[] = [], tri: number[][] = [], quad: number[][] = [];
  for (const [plane, start] of patches.entries()) {
    const nodes = new Map<string, number>();
    const node = (x: number, y: number) => {
      const key = `${x},${y}`;
      if (!nodes.has(key)) {
        nodes.set(key, xy.length);
        xy.push([x+offset[0],y+offset[1]]);
        layer.push(plane);
      }
      return nodes.get(key)!;
    };
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (start === null || x < start || x >= start+2 || y < 4 || y >= 6) {
          quad.push([node(x,y),node(x+1,y),node(x+1,y+1),node(x,y+1)]);
          continue;
        }
        for (let j = 0; j < 8; j++) {
          for (let i = 0; i < 8; i++) {
            const a = node(x+i/8, y+j/8), b = node(x+(i+1)/8, y+j/8);
            const c = node(x+(i+1)/8, y+(j+1)/8), d = node(x+i/8, y+(j+1)/8);
            tri.push([a,b,c],[a,c,d]);
          }
        }
      }
    }
  }
  return { xy, layer, tri, quad };
}

function canvasTrace(t: test.TestContext) {
  class Trace {
    moveTo() {}
    lineTo() {}
    closePath() {}
    addPath() {}
  }
  const oldPath = Object.getOwnPropertyDescriptor(globalThis, 'Path2D');
  const oldWindow = Object.getOwnPropertyDescriptor(globalThis, 'window');
  Object.defineProperty(globalThis, 'Path2D', { value: Trace, configurable: true });
  Object.defineProperty(globalThis, 'window', { value: { devicePixelRatio: 1 }, configurable: true });
  t.after(() => {
    for (const [key, before] of [['Path2D', oldPath], ['window', oldWindow]] as const) {
      if (before) Object.defineProperty(globalThis, key, before);
      else Reflect.deleteProperty(globalThis, key);
    }
  });
  const fills: unknown[] = [], labels: string[] = [];
  const ctx = {
    globalAlpha: 1,
    save() {}, restore() {}, scale() {}, translate() {}, rect() {}, clip() {}, fillRect() {},
    beginPath() {}, lineTo() {}, closePath() {}, stroke() {},
    fill(path: unknown) { if (path) fills.push(path); },
    fillText(label: string) { labels.push(label); },
    createLinearGradient: () => ({ addColorStop() {} }),
  };
  const canvas = { getBoundingClientRect: () => ({ width: 250, height: 200 }), getContext: () => ctx };
  return { ctx, canvas, fills, labels };
}

test('mixed density uses real cells and ignores a uniform lattice with a tiny isolated defect', () => {
  const { layer, ...mesh } = mixedGrid([null]);
  assert.equal(meshDensity(mesh, board, 1), null);
  const xy = [...mesh.xy, [5.001,5], [5,5.001], [5.001,5.001]];
  const tiny = { ...mesh, xy, tri: [[xy.length-3, xy.length-2, xy.length-1]] };
  assert.equal(meshDensity(tiny, board, 1), null);
  const duplicate = { xy: xy.slice(-3), quad: [], tri: Array(400).fill([0,1,2]) };
  assert.equal(meshDensity(duplicate, board, 1), null);
});

test('local window with nonzero board coordinates detects an area without a pitch field', () => {
  const { layer, ...mesh } = mixedGrid([4], [10,20]);
  const bounds = [10,20,30,32];
  const density = meshDensity(mesh, bounds, undefined);
  assert.ok(density);
  assert.equal(density.outlines.length, 1);
  assert.ok(density.outlines[0].every(([x,y]: number[]) => x > 12 && x < 18 && y > 22 && y < 28));
  assert.equal(meshDensity(mesh, [...bounds], undefined), density);
});

test('quadtree density responds to fine leaves and disappears with its overlay toggle', t => {
  const pitch = .125, leaves: number[][] = [], uniform: number[][] = [];
  for (let y = 0; y < 128; y += 16) {
    for (let x = 0; x < 128; x += 16) {
      uniform.push([x,y,16]);
      if (x !== 32 || y !== 48) leaves.push([x,y,16]);
      else for (let dy = 0; dy < 16; dy++) for (let dx = 0; dx < 16; dx++) leaves.push([x+dx,y+dy,1]);
    }
  }
  const overlay = (rows: number[][]) => {
    const data = Buffer.alloc(rows.length*6);
    rows.flat().forEach((value,i) => data.writeUInt16LE(value,i*2));
    return { encoding: 'u16le_xy_size', pitch_mm: [pitch,pitch], count: rows.length, data: data.toString('base64') };
  };
  const { ctx, fills } = canvasTrace(t);
  const view = { scale: 10, ox: 0, oy: 0, cssW: 160, cssH: 160, w: 16, h: 16 };
  drawThermalMesh(ctx, { showThermalMesh: true, thermalMeshOverlay: overlay(uniform) }, view);
  assert.equal(fills.length, 0);
  const state = { showThermalMesh: true, thermalMeshOverlay: overlay(leaves) };
  drawThermalMesh(ctx, state, view);
  assert.equal(fills.length, 1);
  drawThermalMesh(ctx, { ...state, showThermalMesh: false }, view);
  assert.equal(fills.length, 1);
});

test('DC preview and hybrid panel reuse camera-independent density for the active layer', t => {
  const electric = { ...mixedGrid([4,14,null]), voltage_V: [] as number[] };
  electric.voltage_V = electric.xy.map((_, i) => i/1000);
  const { canvas, ctx, fills, labels } = canvasTrace(t);
  const thermalMeshOverlay = preparedMeshOverlay({ physics: 'dc', mesh: 'mixed', overlay: {
    encoding: 'mixed_xy', pitch: 1, count: electric.tri.length+electric.quad.length, geometry: electric,
  } });
  const view = { scale: 10, ox: 0, oy: 0, cssW: 200, cssH: 120, w: width, h: height };
  const state = { showThermalMesh: true, thermalMeshOverlay, view: { activeLayer: 0 } };
  drawThermalMesh(ctx, state, view);
  assert.equal(fills.length, 1);
  const front = meshDensity(electric, board, 1, 0)!;
  assert.equal(front.path, fills[0]);
  assert.ok(front.outlines.flat().every(([x]: number[]) => x < 10));
  drawThermalMesh(ctx, state, { ...view, ox: -60, scale: 20 });
  assert.equal(fills[0], fills[1]);
  state.view.activeLayer = 1;
  drawThermalMesh(ctx, state, view);
  const back = meshDensity(electric, board, 1, 1)!;
  assert.equal(back.path, fills[2]);
  assert.ok(back.outlines.flat().every(([x]: number[]) => x > 10));
  state.view.activeLayer = 2;
  drawThermalMesh(ctx, state, view);
  assert.equal(fills.length, 3);

  const result = { bounds_mm: board, quality: { pitch_mm: 1 }, electric };
  drawHybridMesh(canvas, result, 'electric', true, true, 1);
  assert.equal(fills[3], back.path);
  assert.match(labels.at(-1)!, /紫红框为密集网格/);
  drawHybridMesh(canvas, result, 'electric', false, true, 1);
  assert.equal(fills.length, 4);
  assert.doesNotMatch(labels.at(-1)!, /密集网格/);
});
