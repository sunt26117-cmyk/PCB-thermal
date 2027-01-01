import assert from 'node:assert/strict';
import test from 'node:test';
import { PCBEditor2D } from './canvas2d.js';

test('selected networks outline drawn temperatures and keep their fill on the bare board', t => {
  class TestPath {
    points: Array<[number, number]> = [];
    moveTo(x: number, y: number) { this.points.push([x, y]); }
    lineTo(x: number, y: number) { this.points.push([x, y]); }
  }
  const images: string[] = [];
  const strokes: TestPath[] = [];
  const surface = (name: string) => ({ name, getContext: () => ({
    createImageData: (w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4) }),
    putImageData() {},
  }) });
  const ctx = new Proxy({
    drawImage: (image: { name: string }) => images.push(image.name),
    stroke: (path?: TestPath) => { if (path) strokes.push(path); },
  }, { get: (target, key) => Reflect.get(target, key) ?? (() => {}) });
  for (const [key, value] of Object.entries({ Path2D: TestPath, window: { devicePixelRatio: 1 },
    document: { documentElement: { dataset: {} }, getElementById: () => null },
    getComputedStyle: () => ({ getPropertyValue: () => '' }) })) {
    const original = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => original ? Object.defineProperty(globalThis, key, original) : Reflect.deleteProperty(globalThis, key));
  }
  const editor = Object.assign(Object.create(PCBEditor2D.prototype), {
    canvas: {}, ctx, _drawSelection() {}, elMaskOffscreen: surface('fill'),
    heatOffscreen: surface('temperature'), elFieldOffscreen: surface('electrical'),
    _getLUT: () => new Uint8Array(1024),
  });
  const highlight = { nx: 3, ny: 2, layers: 2, pitch_mm: .25, origin_mm: [1, 1],
    mask: Uint8Array.of(1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0) };
  const fieldData = new Float32Array(12).fill(5);
  const state = {
    project: { w: 4, h: 4, layers: 2, ambient: 20 },
    view: { fieldOverlayMode: 'temperature', showThermalOverlay: true, activeLayer: 0,
      scaleMode: 'locked', lockMinC: 20, lockMaxC: 40, tool2d: 'select', zoom2d: 1 },
    result: { fieldData, data: { fields_meta: { nx: 3, ny: 2, layers: 2, moments: 1, cases: 1 } } },
    electricalRuntime: { networkHighlight: highlight, decodedMaps: {} },
  };

  editor.render(state);
  assert.deepEqual(images.splice(0), ['temperature']);
  const [outline] = strokes.splice(0);
  assert.deepEqual(outline.points, [[0, 2], [2, 2], [0, 0], [2, 0], [0, 2], [0, 0], [2, 2], [2, 0]]);
  state.view.zoom2d = 2;
  editor.render(state);
  assert.deepEqual(images.splice(0), ['temperature']);
  assert.equal(strokes.pop(), outline, 'zoom and redraw reuse the same boundary');

  state.view.activeLayer = 1;
  editor.render(state);
  assert.deepEqual(images.splice(0), ['temperature']);
  assert.deepEqual(strokes.pop()?.points, [[2, 2], [3, 2], [2, 1], [3, 1], [2, 2], [2, 1], [3, 2], [3, 1]]);

  state.view.showThermalOverlay = false;
  editor.render(state);
  assert.deepEqual(images.splice(0), ['fill']);
  state.view.showThermalOverlay = true;
  state.result.fieldData = new Float32Array(0);
  editor.render(state);
  assert.deepEqual(images.splice(0), ['fill']);
  assert.equal(strokes.length, 0);

  state.result.fieldData = fieldData;
  for (const mode of ['J_A_mm2', 'drop_mV']) {
    state.view.fieldOverlayMode = mode;
    state.electricalRuntime.decodedMaps = { ...highlight, [mode]: { data: fieldData, min: 0, max: 10 } };
    editor.render(state);
    assert.deepEqual(images.splice(0), ['electrical']);
    assert.equal(strokes.length, 0);
  }
  assert.equal(state.electricalRuntime.networkHighlight, highlight);
});

test('UI-01 render removes the old temperature image before and after a resized preview arrives', t => {
  const images: string[] = [];
  const ctx = new Proxy({
    drawImage: (image: { name: string }) => images.push(image.name),
  }, { get: (target, key) => Reflect.get(target, key) ?? (() => {}) });
  for (const [key, value] of Object.entries({ window: { devicePixelRatio: 1 },
    document: { documentElement: { dataset: {} }, getElementById: () => null },
    getComputedStyle: () => ({ getPropertyValue: () => '' }) })) {
    const original = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => original ? Object.defineProperty(globalThis, key, original) : Reflect.deleteProperty(globalThis, key));
  }
  const editor = Object.assign(Object.create(PCBEditor2D.prototype), {
    canvas: {}, ctx, _drawSelection() {}, _getLUT: () => new Uint8Array(1024),
    heatOffscreen: { name: 'temperature', getContext: () => ({
      createImageData: () => ({ data: new Uint8ClampedArray(16) }), putImageData() {},
    }) },
  });
  const state = {
    project: { w: 20, h: 10, layers: 2, ambient: 25 }, board: { w: 20, h: 10, layers: 2 },
    view: { fieldOverlayMode: 'temperature', showThermalOverlay: true, activeLayer: 0,
      scaleMode: 'locked', lockMinC: 20, lockMaxC: 40, tool2d: 'select', zoom2d: 1 },
    result: { fieldData: Float32Array.of(0,100,0,100,10,200,10,200), data: { w: 20, h: 10,
      fields_meta: { nx: 2, ny: 2, layers: 2, moments: 1, cases: 1 } } },
    electricalRuntime: {},
  };
  editor.render(state);
  assert.deepEqual(images.splice(0), ['temperature']);
  state.project.w = 40;
  editor.render(state);
  assert.deepEqual(images.splice(0), []);
  state.board.w = 40;
  editor.render(state);
  assert.deepEqual(images.splice(0), []);
});
