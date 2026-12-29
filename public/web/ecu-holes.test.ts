import test from 'node:test';
import assert from 'node:assert/strict';
import { pcbHoles, stepHoles, matchHoles, fitHoles } from './ecu-holes.js';

const point = (x, y, d = 3.2) => ({ x, y, d });
const bore = (center, diameter_mm = 2.5, axis = [0,0,1]) => ({ center, axis, diameter_mm });

test('PCB mounting candidates use board-local drill coordinates and respect a concave outline', () => {
  const board = {
    w: 100, h: 80, origin: [-17, 35],
    outline: [[0,0], [100,0], [100,30], [30,30], [30,80], [0,80]],
    non_plated: [[10,10,3.2], [10.015,10,3.2], [50,50,3.2], [10,60,2]],
    vias: [[10,10,3.2], [40,10,0.5], [70,10,2.5], [NaN,20,2], [-3,3,2]],
  };
  assert.deepEqual(pcbHoles(board, {}), [
    { ...point(10,10), kind:'NPTH' }, { ...point(10,60,2), kind:'NPTH' },
    { ...point(70,10,2.5), kind:'PTH' },
  ]);
  assert.deepEqual(pcbHoles(null, { vias: [{x_mm:5,y_mm:6,diameter_mm:2.2}] }),
    [{ ...point(5,6,2.2), kind:'PTH' }]);
});

test('STEP candidates follow each transformed axis, skip side bores and merge coaxial seats', () => {
  const parts = [
    { id:'old' },
    { id:'lid', y: 4, holes: [bore([3,8,1],5), bore([3,8,3],3.2), bore([7,8,2],2,[1,0,0])] },
    { id:'base', y: 3, holes: [bore([4,8,-3]), bore([10,8,-1],2,[0,0,-1]), null] },
  ];
  const before = structuredClone(parts);
  const holes = stepHoles(parts, (part, [x,y,z]) => [50-y, x+part.y, z+1]);
  assert.deepEqual(holes, [
    { ...point(42,7,2.5), z:-2, kind:'STEP', partId:'base' },
    { ...point(42,13,2), z:0, kind:'STEP', partId:'base' },
  ]);
  assert.deepEqual(parts, before);
  const turned = stepHoles([parts[1]], (_, [x,y,z]) => [-z,y,x]);
  assert.equal(turned.length, 1);
  assert.equal(turned[0].z, 7);
});

test('automatic translation selects the unique strongest support without changing input', () => {
  const pcb = [point(10,10), point(60,10), point(10,37)];
  const step = [point(0,17), point(0,-10), point(50.15,-10), point(75,-10), point(125,-10)];
  const before = structuredClone(step);
  const fit = matchHoles(pcb, step);
  assert.ok(fit.ok);
  assert.equal(fit.pairs.length, 3);
  assert.ok(Math.abs(fit.dx - 9.95) < 1e-9 && fit.dy === 20);
  assert.ok(Math.abs(fit.maxError - 0.1) < 1e-9);
  assert.deepEqual(step, before);
  assert.ok(matchHoles(pcb.slice(0,2), step.slice(1,3)).ok);
});

test('equal support, mismatched direction, duplicates and size outliers cannot fix XY', () => {
  const a = point(0,0), b = point(5,0), c = point(10,0);
  assert.match(matchHoles([a,b],[a,b,c]).reason, /多组/);
  assert.equal(matchHoles([a,b], [a,point(0,5)]).ok, false);
  assert.equal(matchHoles([a,b], [a,point(5,0,8)]).ok, false);
  assert.equal(matchHoles([a,b], [a]).ok, false);
  assert.equal(matchHoles([a,a], [b,b]).ok, false);
  assert.equal(matchHoles([a,b], Array(513).fill(a)).ok, false);
});

test('manual pairing permits one anchor but rejects duplicate or inconsistent pairs', () => {
  const a = {pcb:point(10,15), step:point(-2,17)};
  const aligned = fitHoles([a]);
  assert.deepEqual([aligned.dx, aligned.dy, aligned.maxError], [12,-2,0]);
  assert.equal(fitHoles([]).ok, false);
  assert.equal(fitHoles([a,a]).ok, false);
  assert.equal(fitHoles([a,{pcb:point(11,21), step:point(-1,24)}]).ok, false);
});
