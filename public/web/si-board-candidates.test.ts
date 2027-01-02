import assert from 'node:assert/strict';
import test from 'node:test';
import { portPairs, shortlist } from './si-board-candidates.js';
import { comparableBaseline, commonBins } from './si-board-results.js';
import { newSetup } from './si-board-setup.js';

const pin = (id: string, x: number, layer = 0) => ({ id, x, y: 0, layer });
const signal = { name: 'Sense', pins: [pin('J1_1', 0), pin('U5_2', 4)] };
const ground = { name: 'GND', pins: [pin('J1_2', 1), pin('C1_1', .5), pin('U5_1', 4.5), pin('U5_3', 4.1, 1)] };

test('same component and same layer pairs support both directions, never replace manual pads', () => {
  const r = newSetup().receivers[0];
  const options = portPairs(r, signal, ground, 2);
  assert.equal(options.length, 2);
  assert.deepEqual(options[0].port, { start: 'J1_1', end: 'U5_2', ref_start: 'J1_2', ref_end: 'U5_1' });
  assert.equal(options[1].port.ref_end, 'J1_2');
  Object.assign(r.port, { start: 'U5_2', ref_start: 'U5_1' });
  assert.deepEqual(portPairs(r, signal, ground, 2), [options[1]]);
  assert.deepEqual(portPairs(r, signal, { ...ground, pins: [pin('G', 1)] }, 2), []);
  assert.deepEqual(portPairs(r, signal, null, 2), []);
});

test('equal-distance ambiguity, shared pads and missing topology return to manual selection', () => {
  const r = newSetup().receivers[0];
  for (const pins of [[pin('A', 1), pin('B', -1), pin('C', 5)], [pin('A', 2)], []])
    assert.deepEqual(portPairs(r, signal, { pins }, 2), []);
  assert.deepEqual(portPairs(r, { pins: [] }, ground, 2), []);
});

test('distinct reference candidates and occupied paths stay out of the bounded victim set', () => {
  const setup = newSetup();
  const names = ['PGND', 'AGND', 'GND', 'S', 'B', ...Array.from({ length: 40 }, (_, i) => 'Net' + i)];
  const board = { nets: names.map(name => ({ name, pins: signal.pins })),
    suggestions: { reference: names.slice(0, 3).map(net => ({ net })), victims: [{ net: 'Net39' }] } };
  setup.receivers[0].name = 'B';
  const selected = shortlist(board, setup, 'S');
  assert.equal(selected.length, 24);
  assert.equal(selected[0], 'Net39');
  assert.ok(names.slice(0, 5).every(n => !selected.includes(n)));
});

test('comparison rejects changed engine, source, receiver or ngspice axis', () => {
  const wave = { engine: 'ngspice', sources: [{ name: 'W' }], receivers: [{ name: 'B', time_ns: [0, 1] }] };
  assert.ok(comparableBaseline(wave, structuredClone(wave)));
  for (const change of [{ engine: 'other' }, { sources: [] }, { receivers: [{ name: 'C', time_ns: [0, 1] }] },
    { receivers: [{ name: 'B', time_ns: [0, 2] }] }])
    assert.ok(!comparableBaseline(wave, { ...wave, ...change }));
});

test('different spectral bins, missing data or incompatible windows never pair by index', () => {
  const s = { available: true, window: 'Hann', frequency_kHz: [1, 2], amplitude_mV: [2, 1],
    resolution_kHz: 1, bandwidth_kHz: 2 };
  assert.ok(commonBins(s, s));
  for (const mismatch of [{ frequency_kHz: [1, 3] }, { window: 'rect' }, { available: false }, { amplitude_mV: [2] }])
    assert.ok(!commonBins(s, { ...s, ...mismatch }));
});
