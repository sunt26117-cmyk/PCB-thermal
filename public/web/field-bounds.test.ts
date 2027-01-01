import test from 'node:test';
import assert from 'node:assert/strict';
import { computeFieldBounds, computeFieldColorRange, evaluateThermalVerdict } from './physics-utils.js';

const meta = { moments: 1, cases: 1, layers: 1, nx: 2, ny: 1 };
const empty = { minC: null, maxC: null, minRise: null, maxRise: null };

test('uniform readings stay exact at the temperature limit, only the color scale expands', () => {
  const field = Float32Array.of(10, 10);
  const b = computeFieldBounds(field, meta, 0, 0, 'all', 25);
  assert.deepEqual(b, { minC: 35, maxC: 35, minRise: 10, maxRise: 10 });
  assert.equal(evaluateThermalVerdict({ peakC: b.maxC, tLimitC: 35 }).verdict, 'pass');
  assert.deepEqual(computeFieldColorRange(field, meta, 0, 0, 'all', 25),
    { minC: 35, maxC: 35.1, minRise: 10, maxRise: 10.1 });
});

test('missing, truncated, nonfinite and masked fields give no reading or verdict', () => {
  for (const compute of [computeFieldBounds, computeFieldColorRange]) {
    for (const field of [null, Float32Array.of(1), Float32Array.of(NaN, Infinity)]) {
      assert.deepEqual(compute(field, meta, 0, 0, 'all', 25), empty);
    }
    assert.deepEqual(compute(Float32Array.of(10, 20), meta, 0, 0, 'all', 25, [[[-1, -1]]]), empty);
  }
  assert.equal(evaluateThermalVerdict({ peakC: empty.maxC }).verdict, 'undetermined');
});

test('tiny changes remain measurable and finite local values contribute to physical extrema', () => {
  const field = Float32Array.of(0, NaN, -Infinity, 0.00001);
  const local = { ...meta, offset_floats: 2 };
  const b = computeFieldBounds(field, meta, 0, 0, 'all', 25, null, local);
  assert.equal(b.minRise, 0);
  assert.equal(b.maxRise, field[3]);
  assert.equal(b.maxC, 25 + field[3]);
  assert.equal(computeFieldColorRange(field, meta, 0, 0, 'all', 25, null, local).maxC, 25.1);
});
