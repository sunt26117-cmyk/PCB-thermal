import test from 'node:test';
import assert from 'node:assert/strict';
import { reading, frequency, frequencyLabels, measurement } from './si-display.js';

test('SI readings preserve signs and very small residuals without insignificant zeroes', () => {
  assert.equal(measurement(13.4348832779, 'mV'), '13.43 mV');
  assert.equal(measurement(86.0248572, 'mV'), '86.02 mV');
  assert.equal(measurement(-0, 'Ω'), '0 Ω');
  assert.equal(reading(-1e-12), '-1e-12');
  assert.equal(reading(.0009309826), '9.31e-4');
  assert.equal(reading(Number.MIN_VALUE), '5e-324');
  assert.equal(measurement(NaN, 'mV'), '—');
});

test('engineering frequency units follow the actual Hz value', () => {
  assert.deepEqual([0, 999.99, 1000, 20000, 115123000, 175e6, 1e9, -2500].map(hz => frequency(hz)),
    ['0 Hz', '999.99 Hz', '1 kHz', '20 kHz', '115.123 MHz', '175 MHz', '1 GHz', '-2.5 kHz']);
  assert.equal(measurement(115000, 'kHz'), '115 MHz');
  assert.equal(frequency(999.99999), '999.99999 Hz');
});

test('close frequency labels retain distinct bins without changing order or inputs', () => {
  const bins = Object.freeze([115000001, 115000000, 115000001, 175e6]);
  assert.deepEqual(frequencyLabels(bins), ['115.000001 MHz', '115 MHz', '115.000001 MHz', '175 MHz']);
  const close = [115e6, 115e6 + 1.5e-8];
  assert.equal(new Set(frequencyLabels(close)).size, 2);
});
