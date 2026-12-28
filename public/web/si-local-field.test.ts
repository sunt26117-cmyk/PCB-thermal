import assert from 'node:assert/strict';
import test from 'node:test';
import { receiverSensitivity } from './si-local-field.js';

test('one ramp with victim Maxwell diagonal and additional input capacitance', () => {
  const row = receiverSensitivity({ cm_pF: .2, victim_pF: 2 }, .5, 10, 1000, 18, 20);
  assert.equal(row.ramp_ns, 20);
  assert.equal(row.before.tau_ns, 20);
  assert.equal(row.after.tau_ns, 40);
  assert.ok(Math.abs(row.before.peak_mV - 100 * (1 - Math.exp(-1))) < 1e-12);
  assert.ok(Math.abs(row.after.peak_mV - 100 * (1 - Math.exp(-.5))) < 1e-12);
});

test('charge sharing, slow ramp, unchanged parallel branch and invalid input', () => {
  const caps = { cm_pF: .25, victim_pF: 1 };
  const fast = receiverSensitivity(caps, 1e6, 1, 1e9, 999, 0);
  assert.ok(Math.abs(fast.before.peak_mV - .25) < 1e-14);
  assert.deepEqual(fast.before, fast.after);
  const slow = receiverSensitivity(caps, .001, 10, 1, 0, 10);
  assert.equal(slow.before.peak_mV, .00025);
  assert.equal(slow.after.peak_mV, .00025);
  for (const args of [[0,1,1,1,0], [1,0,1,1,0], [1,1,0,1,0], [1,1,1,-1,0],
    [1,1,1,0,-1], [NaN,1,1,0,0], [1,1,Infinity,0,0], [1,1,1,null,0]]) {
    assert.equal(receiverSensitivity(caps, ...args), null);
  }
  assert.equal(receiverSensitivity({ ...caps, victim_pF: .1 }, 1,1,1,1,1), null);
});
