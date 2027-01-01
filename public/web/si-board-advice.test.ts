import assert from 'node:assert/strict';
import { test } from 'node:test';
import { dielectricAdvice, dielectricLabel, nearDistanceAdvice, returnGeometryAdvice } from './si-board-advice.js';
import { readPeec } from './si-peec-settings.js';
import { returnGrid } from './si-peec-results.js';

test('stackup dielectric suggestions distinguish explicit values, material estimates, and mixed stacks', () => {
  const stackup = { dielectrics: [{ material: 'FR-4', dk: 4.35 }, { material: 'RO4350' }] };
  assert.deepEqual(dielectricAdvice({ stackup }, 0), { material: 'FR-4', value: 4.35, estimated: false });
  assert.match(dielectricLabel(dielectricAdvice({ stackup }, 1)), /3.48（估算，缺板厂数据）/);
  assert.equal(dielectricAdvice({ stackup }), null);
  assert.equal(dielectricAdvice({ material: 'fr4_standard' })?.value, 4.2);
});

test('near-distance recommendation follows common-layer dielectric gaps', () => {
  const project = { gaps: [.2, 1, .15] };
  const board = { layers: ['TOP', 'L2', 'L3', 'BOT'] };
  assert.equal(nearDistanceAdvice(project, board, [0]).value, .6);
  assert.equal(nearDistanceAdvice(project, board, [1]).value, 3);
  assert.equal(nearDistanceAdvice({ gaps: [.3] }, board).value, 1.5);
});

test('reference gap evidence distinguishes physical slots and only locates adjacent spanning vias', () => {
  const coverage = { gap_mm2: 2, covered_mm2: 5, reference_layer: 1,
    gap_rings: [[[0, 0], [4, 0], [4, 1], [0, 1], [0, 0]]] };
  const slots = [{ rings: [[[1, .5], [1.1, .5], [1.1, 2], [1, 2], [1, .5]]], plated: false },
    { rings: [[[1, 2], [2, 2], [2, 3], [1, 2]]], plated: true }];
  const vias = [{ x: 2, y: 1.1, layers: [1, 3] }, { x: 2, y: 1.05, layers: [0, 3] },
    { x: 3, y: 1.1, layers: [1] }, { x: 2, y: 8, layers: [1, 3] }];
  const advice = returnGeometryAdvice(coverage, { slots }, { vias }, .4);
  assert.equal(advice?.slots.length, 1);
  assert.deepEqual(advice?.vias.map(via => via.layers), [[1, 3]]);
  assert.equal(returnGeometryAdvice({ ...coverage, gap_mm2: 0 }, { slots }, { vias }, .4), null);
  assert.equal(returnGeometryAdvice({ ...coverage, gap_rings: [], covered_mm2: 0 }, { slots }, { vias }, .4)?.geometry, false);
});

test('PEEC request omits the default and validates separately connected reference branches', () => {
  const board = { layers: ['TOP'], nets: ['GND', 'PGND', 'PWM'].map(name => ({ name, pins: [{ id: name + '1', layer: 0 }] })) };
  const setup = { sources: [{ name: 'PWM' }], receivers: [] };
  assert.equal(readPeec(setup, board), undefined);
  const link = { net: 'GND', pad: 'GND1', other_net: 'PGND', other_pad: 'PGND1',
    resistance_mOhm: '4', inductance_nH: '1.2', capacitance_nF: '100' };
  const peec = { mesh_mm: '.6', mode: 'replace', branches: [link] };
  assert.equal(readPeec({ ...setup, peec }, board)?.branches[0].capacitance_nF, 100);
  assert.throws(() => readPeec({ ...setup, peec, reference_link: link }, board), /重复/);
  assert.throws(() => readPeec({ ...setup, peec: { ...peec, branches: [{ ...link, other_net: 'PWM', other_pad: 'PWM1' }] } }, board), /参考铜网/);
});

test('only measured PEEC data at the selected layer can produce a return cloud', () => {
  const result = { status: 'estimated', mesh_mm: .6, box_mm: [0, 0, 1.2, 1.2], nx: 2, ny: 2 };
  const layers = [{ index: 0, sheet_A_m: [1, 0, 4, 0], share_pct: 100 },
    { index: 1, sheet_A_m: [0, 0, 0, 0], share_pct: 0 }];
  assert.equal(returnGrid(result, { frequency_Hz: 20000, layers }, 0)?.max, 4);
  assert.equal(returnGrid(result, { frequency_Hz: 20000, layers }, 1), null);
  assert.equal(returnGrid({ ...result, status: 'fallback' }, { frequency_Hz: 20000, layers }, 0), null);
  assert.equal(returnGrid(result, { frequency_Hz: 20000, layers: [{ index: 0, sheet_A_m: [4] }] }, 0), null);
});
