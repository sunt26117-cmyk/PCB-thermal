import assert from 'node:assert/strict';
import test from 'node:test';
import { waveformCsv } from './si-export.js';

const trace = {
  time_ns: [0, 1], drive_V: [0, 24], drive_A: [0, 5],
  capacitive_mV: [0, 3], inductive_mV: [0, -1], common_mV: [0, 1], total_mV: [0, 3],
};

test('SI single-source CSV preserves signs, units, and unfiltered comparison', () => {
  assert.equal(waveformCsv({ ...trace, baseline_mV: [0, 10] }),
    'time_ns,drive_V,drive_A,capacitive_mV,inductive_mV,common_mV,total_mV,baseline_mV\r\n' +
    '0,0,0,0,0,0,0,0\r\n1,24,5,3,-1,1,3,10\r\n');
});

test('SI CSV uses numbered source columns and rejects corrupt traces', () => {
  const contributions = [{ name: '=1+1', signal_mV: [0, 5] }, { name: 'U,V', signal_mV: [0, -2] }];
  assert.equal(waveformCsv({ ...trace, contributions }),
    'time_ns,source_1_mV,source_2_mV,capacitive_mV,inductive_mV,common_mV,total_mV\r\n' +
    '0,0,0,0,0,0,0\r\n1,5,-2,3,-1,1,3\r\n');
  for (const values of [[0], [0, NaN], [0, Infinity]]) {
    assert.throws(() => waveformCsv({ ...trace, total_mV: values }), /波形/);
    assert.throws(() => waveformCsv({ ...trace, contributions: [{ signal_mV: values }] }), /波形/);
  }
});
