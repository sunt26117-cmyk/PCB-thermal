import assert from 'node:assert/strict';
import test from 'node:test';
import { readStimulus, validateStimulus } from './si-board-stimulus.js';

const dc = { kind: 'dc', value: '0' };
const csv = { kind: 'pwl', text: '', timeUnit: 'ns', valueUnit: 'V', timeColumn: 1, valueColumn: 2,
  relative: false, skipLines: 0 };
const read = (voltage: object, current = dc) => readStimulus({ voltage, current });

test('reads independent voltage and current columns in scope CSV with explicit units and origin', () => {
  const text = 'Rigol export\r\n"Time (us)",Ch1[mV],Ch2[mA]\r\n-0.5,2e3,-200\r\n0,0,400\r\n1,500,0';
  const v = { ...csv, text, timeUnit: 'µs', valueUnit: 'mV', skipLines: 1 };
  const i = { ...v, valueColumn: '3', valueUnit: 'mA', relative: true };
  const output = readStimulus({ voltage: v, current: i });
  assert.deepEqual(output.voltage, { kind: 'pwl', points: [[-500, 2], [0, 0], [1000, .5]] });
  assert.deepEqual(output.current, { kind: 'pwl', points: [[0, -.2], [500, .4], [1500, 0]] });
  assert.deepEqual(output, readStimulus(output));
  assert.equal(v.text, text);
});

test('reads two-column tab, semicolon and whitespace recordings and accepts editable drafts', () => {
  for (const separator of ['\t', ';', ' ']) {
    const text = [[0, 1], [10, -2.3]].map(p => p.join(separator)).join('\n');
    assert.deepEqual(read({ ...csv, text }).voltage.points, [[0, 1], [10, -2.3]]);
  }
  validateStimulus({ voltage: csv, current: dc });
  validateStimulus({ voltage: { ...dc, value: '' }, current: dc });
  assert.throws(() => read(csv));
  assert.throws(() => read({ ...dc, value: '' }));
});

test('rejects malformed scientific notation in the first data row instead of treating it as a header', () => {
  for (const first of ['0e+,2e-', '"-1E","3e+"', '.e3,4e', 'e+3,e-4', 'e.3,e2']) {
    for (const relative of [false, true]) {
      const text = `${first}\n10,1\n20,0`;
      assert.throws(() => read({ ...csv, text, relative }), /第 1 行/);
    }
  }
  assert.throws(() => read({ ...csv, text: '0e+,2e-' }), /第 1 行/);
  assert.throws(() => read({ ...csv, text: '0,100001' }), /第 1 行/);
  const text = '+0e+0,+1e-2\n1.E+1,-.5e+1\n2e+1,0';
  assert.deepEqual(read({ ...csv, text }).voltage.points, [[0, .01], [10, -5], [20, 0]]);
});

test('reports source line numbers after skipped metadata, comments, blank lines and a header', () => {
  const text = '\uFEFFInstrument export\r\n\r\n# acquisition\r\n"Time (ns)",Probe[V]\r\n0,0\r\n\r\n';
  for (const bad of ['1e+,2', '1,2e+999', '0,2', '1,', '1,0x2']) {
    assert.throws(() => read({ ...csv, text: `${text}${bad}\r\n2,1`, skipLines: 1 }), /第 7 行/);
  }
  assert.throws(() => read({ ...csv, text: text.replace('Time (ns)', 'Time (s)'), skipLines: 1 }), /第 4 行.*单位/);
  assert.throws(() => read({ ...csv, text: 'Time\tVoltage\n0\t1\n\t\n2\t1' }), /第 3 行/);
});

test('recognizes time headings and requires an explicit skip for other text rows', () => {
  for (const header of ['t_ns', 'Timestamp', 'Absolute Time', '采样时间（ns）', '时刻', '横轴 [ns]', 'X-axis', 'ns']) {
    const text = `${header},E-field[V]\n0,1\n2,3`;
    assert.deepEqual(read({ ...csv, text }).voltage.points, [[0, 1], [2, 3]]);
  }
  const text = 'oops,bad\n12,5\n32,0';
  assert.throws(() => read({ ...csv, text }), /第 1 行/);
  assert.deepEqual(read({ ...csv, text, skipLines: 1 }).voltage.points, [[12, 5], [32, 0]]);
});

test('reads numeric generator settings and rejects invalid or out-of-range values', () => {
  const sine = { kind: 'sine', amplitude: '2.4', offset: '-1e-2', frequency_kHz: '60', phase_deg: '-90' };
  for (const kind of ['sine', 'triangle', 'sawtooth']) {
    const s = kind === 'sawtooth' ? { ...sine, kind, reset_pct: '4' } : { ...sine, kind };
    assert.deepEqual(read(s).voltage, { kind, amplitude: 2.4, offset: -.01, frequency_kHz: 60, phase_deg: -90,
      ...(kind === 'sawtooth' ? { reset_pct: 4 } : {}) });
  }
  const noise = { kind: 'noise', seed: 42, interval_ns: 25, amplitude: .4, offset: -.1 };
  assert.deepEqual(read(noise).voltage, noise);
  for (const bad of [{ ...noise, seed: .1 }, { ...noise, interval_ns: 0 }, { ...sine, amplitude: -1 },
    { ...sine, offset: 1e5 }, { ...sine, kind: 'arbitrary_code' }, { ...dc, value: true },
    { ...dc, value: '0xa' }, { ...dc, value: '1e999' }]) assert.throws(() => read(bad));
});

test('reports invalid records, repeated times, unit mismatches and oversized captures', () => {
  for (const props of [
    { text: '0,1\n0,4' }, { text: '0,1\n-1,2' }, { text: '0,1\n1,' }, { text: '0,Inf\n2,4' },
    { text: 'nan,nan\n0,0\n1,1' }, { text: 't (s),y (A)\n0,0\n1,2' },
    { text: '0,1\n2,4', valueColumn: 1 }, { text: '0,1\n2,4', valueColumn: 3 },
    { text: 'x'.repeat(256 * 1024 + 1) }, { text: Array.from({length: 8193}, (_, i) => i + ',0').join('\n') },
    { text: '0,1\n2,.4', timeUnit: 'constructor' },
    { points: [[0, 1], [1, Infinity]] },
  ]) assert.throws(() => read({ ...csv, ...props }));
});

test('LTspice time and V/I traces keep the same trigger and require seconds and matching units', () => {
  const text = 'time\tV(out)\tI(L1)\n0\t-2\t1\n1e-6\t2\t-1';
  const v = { ...csv, text, timeUnit: 's' };
  const i = { ...v, valueUnit: 'A', valueColumn: 3 };
  assert.deepEqual(read(v, i).current.points, [[0, 1], [1000, -1]]);
  assert.throws(() => read(v, { ...i, valueColumn: 2 }), /LTspice/);
  assert.throws(() => read({ ...v, timeUnit: 'ns' }), /LTspice/);
  assert.deepEqual(read({ ...csv, text: 'time,V(mV)\n0,2\n1,3', valueUnit: 'mV' }).voltage.points,
    [[0, .002], [1, .003]]);
});

test('independent PWM accepts signed levels and rejects overlapping ramps', () => {
  const pwm = { kind: 'pwm', frequency_kHz: 1000, duty_pct: 30, low: -2, high: 3, rise_ns: 20, fall_ns: 50, phase_deg: -90 };
  assert.deepEqual(read(pwm).voltage, pwm);
  assert.throws(() => read({ ...pwm, rise_ns: 301 }), /边沿/);
  assert.throws(() => read({ ...pwm, fall_ns: 701 }), /边沿/);
});
