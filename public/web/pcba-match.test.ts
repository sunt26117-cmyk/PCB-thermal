import assert from 'node:assert/strict';
import test from 'node:test';
import { matchPcbaParts } from './pcba-match.js';

const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
const project = {layers: 4, thick: 1.6};

function component(ref: string, x: number, y: number, layer = 1, w = 2, h = 2) {
  return {ref, x, y, layer, w, h, source: 'x3'};
}

function solid(id: string, x: number, y: number, z: number, w = 0.8, h = 0.8) {
  return {id, name: '', ref: '', bounds: [x - w / 2, y - h / 2, z - 0.4, x + w / 2, y + h / 2, z + 0.4]};
}

test('uses Gerber-local coordinates and handles top and bottom components at the same XY', () => {
  const board = {layers: 4, origin: [125, -15], components: [
    component('R1', 10, 5), component('R2', 10, 5, 4),
  ]};
  const assembly = {
    board_id: 'pcb', matrix: [0, -1, 0, 20, 1, 0, 0, 0, 0, 0, 1, -2],
    parts: [solid('pcb', 5, 10, 2), solid('top', 5.2, 10, 3.2), solid('bottom', 5, 10, 0.8)],
  };
  assert.deepEqual(matchPcbaParts(assembly, board, project), {
    top: {ref: 'R1', method: 'position', side: 'top', distance_mm: 0.2},
    bottom: {ref: 'R2', method: 'position', side: 'bottom', distance_mm: 0},
  });
});

test('accepts consistent references on multiple solids and flags XY and side conflicts', () => {
  const board = {layers: 4, components: [component('Q1', 10, 10), component('Q2', 15, 10)]};
  const assembly = {matrix: identity, parts: [
    {...solid('body', 10, 10, 1.2), ref: ' q1 '},
    {...solid('leads', 10.8, 10, 1.2), name: 'TO-220 (Q1)'},
    {...solid('wrongLocation', 15, 10, 1.2), ref: 'Q1'},
    {...solid('wrongSide', 10, 10, -1.2), ref: 'Q1'},
    {...solid('differentRef', 10, 10, 1.2), ref: 'Q9'},
    {...solid('multipleRefs', 10, 10, 1.2), name: 'Q1/Q2'},
  ]};
  const matches = matchPcbaParts(assembly, board, project);
  assert.deepEqual(matches.body, {ref: 'Q1', method: 'reference', side: 'top', distance_mm: 0});
  assert.deepEqual(matches.leads, {ref: 'Q1', method: 'reference', side: 'top', distance_mm: 0.8});
  assert.deepEqual(matches.wrongLocation, {ref: 'Q1', method: 'conflict', side: 'top', distance_mm: 5});
  assert.deepEqual(matches.wrongSide, {ref: 'Q1', method: 'conflict', side: 'bottom', distance_mm: 0});
  assert.deepEqual(matches.differentRef, {ref: 'Q9', method: 'unmatched', side: 'top'});
  assert.equal(matches.multipleRefs.method, 'conflict');
});

test('avoids ambiguous neighbors, distant and oversized solids, and uncertain sides', () => {
  const board = {layers: 4, components: [component('C1', 5, 5), component('C2', 5.6, 5)]};
  const assembly = {matrix: identity, parts: [
    solid('tie', 5.3, 5, 1.2), solid('distant', 7, 5, 1.2), solid('large', 5, 5, 1.2, 6, 6),
    solid('floating', 5, 5, 4), solid('inside', 5, 5, 0), solid('isolated', 5, 5, 1.2),
  ]};
  const matches = matchPcbaParts(assembly, board, project);
  for (const id of ['tie', 'distant', 'large', 'floating', 'inside']) {
    assert.equal(matches[id].method, 'unmatched', id);
  }
  assert.equal(matches.inside.side, 'unknown');
  assert.equal(matches.isolated.method, 'position');
});

test('uses registered vertex extents for rotated models and supports reference-only input', () => {
  const a = Math.SQRT1_2;
  const board = {layers: 4, components: [component('R1', 10, 5, 1, 4, 0.8)]};
  const transformed = [a, a, 0, 10, -a, a, 0, 5, 0, 0, 1, 0];
  const resistor = {...solid('resistor', 0, 0, 1.2, 4 * a, 4 * a),
    vertices: [-2 * a, -2 * a, 0.8, 2 * a, 2 * a, 1.6]};
  assert.deepEqual(matchPcbaParts({matrix: transformed, parts: [resistor]}, board, project).resistor,
    {ref: 'R1', method: 'position', side: 'top', distance_mm: 0});
  const unregistered = matchPcbaParts({parts: [{...resistor, ref: 'R1'}, {...resistor, id: 'unnamed'}]}, board, project);
  assert.deepEqual(unregistered.resistor, {ref: 'R1', method: 'reference', side: 'top'});
  assert.deepEqual(unregistered.unnamed, {ref: 'unnamed', method: 'unmatched', side: 'unknown'});
});

test('preserves STEP names without Gerber references and bounds returned labels', () => {
  const board = {layers: 4, components: [{...component('PAD_T1', 5, 5), source: 'pad'}]};
  const modelName = 'Vendor model ' + 'A'.repeat(150);
  const part = {...solid('__proto__', 5, 5, 1.2), name: modelName};
  const registered = matchPcbaParts({matrix: identity, parts: [part]}, board, project);
  assert.ok(Object.hasOwn(registered, '__proto__'));
  assert.deepEqual(registered['__proto__'], {ref: modelName.slice(0, 128), method: 'step', side: 'top'});
  assert.deepEqual(matchPcbaParts({parts: [part]}, null, project)['__proto__'],
    {ref: modelName.slice(0, 128), method: 'unmatched', side: 'unknown'});
  assert.deepEqual(matchPcbaParts({parts: [{...part, id: 'ref', ref: 'D1'}]}, null, project).ref,
    {ref: 'D1', method: 'step', side: 'unknown'});
});

test('duplicate Gerber designators cannot yield a reference or position match', () => {
  const board = {layers: 4, components: [component('D1', 10, 10), component('d1', 20, 20)]};
  const assembly = {matrix: identity, parts: [
    {...solid('named', 10, 10, 1.2), ref: 'D1'}, solid('unnamed', 20, 20, 1.2),
  ]};
  const matches = matchPcbaParts(assembly, board, project);
  assert.equal(matches.named.method, 'conflict');
  assert.equal(matches.unnamed.method, 'unmatched');
});
