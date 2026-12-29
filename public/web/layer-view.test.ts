import assert from 'node:assert/strict';
import test from 'node:test';
import { renderColorbar } from './charts.js';
import { StateStore } from './state.js';

test('3D solo follows the selected copper layer without modifying the solved frame or project', () => {
  const store = new StateStore();
  const { view, project, projectRevision } = store.state;
  store.setBoardPreview({ layers: 4 });
  store.setResult({ moment_labels: ['t0', 't1'] }, new Float32Array([1, 2]), {}, {});
  const result = store.state.result;
  store.updateView({ viewportTab: '3d', momentIdx: 1 });
  store.updateView3D({ soloLayer: 3, explode: 2 });
  assert.equal(view.activeLayer, 3);
  store.updateView({ viewportTab: '2d', activeLayer: 1 });
  assert.equal(view.view3d.soloLayer, 1);
  store.updateView({ viewportTab: '3d' });
  store.updateView3D({ soloLayer: -1 });
  assert.equal(view.activeLayer, 1);
  store.updateView({ activeLayer: 0 });
  assert.equal(view.view3d.soloLayer, -1);
  assert.equal(view.view3d.explode, 2);
  assert.equal(view.momentIdx, 1);
  assert.equal(result.stale, false);
  assert.equal(store.state.result, result);
  assert.equal(store.state.project, project);
  assert.equal(store.state.projectRevision, projectRevision);
});

test('a shorter stack cannot leave a stale 3D solo selection hiding the board', () => {
  const store = new StateStore();
  store.setBoardPreview({ layers: 4 });
  store.updateView3D({ soloLayer: 3 });
  store.setBoardPreview({ layers: 6 });
  assert.equal(store.state.view.view3d.soloLayer, 3);
  store.setBoardPreview({ layers: 2 });
  assert.equal(store.state.view.activeLayer, 0);
  assert.equal(store.state.view.view3d.soloLayer, -1);
});

test('layer scale keeps five distinct labels for tiny gradients and the usual one decimal for larger spans', () => {
  const canvas = { getContext: () => ({
    createImageData: (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) }),
    putImageData() {},
  }) };
  const ticks = { innerHTML: '' };
  for (const span of [0.0001, 0.003, 0.04, 0.2, 0.4, 10]) {
    renderColorbar(canvas, ticks, 'turbo', 25, 25 + span);
    const labels = [...ticks.innerHTML.matchAll(/<span>([^<]*)<\/span>/g)].map(match => match[1]);
    assert.equal(new Set(labels).size, 5);
    assert.equal(Number(labels[0]), 25 + span);
    assert.equal(Number(labels[4]), 25);
    if (span >= 0.4) assert.equal(labels[4], '25.0');
  }
});
