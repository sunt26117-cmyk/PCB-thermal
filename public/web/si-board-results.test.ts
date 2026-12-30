import assert from 'node:assert/strict';
import test from 'node:test';
import { boardFilterNotes, boardPairTerms, boardReceiverChart } from './si-board-results.js';

const receiver = {
  time_ns: [0, 2, 4], total_mV: [0, -8, 0],
  contributions: [
    { name: 'PWM1', signal_mV: [0, -10, 0] },
    { name: 'PWM2', signal_mV: [0, 2, 0] },
  ],
};

test('board comparison preserves both solver time grids, signed peaks, and the source sum', () => {
  const baseline = { time_ns: [0, 1, 4], total_mV: [0, 12, 0] };
  const { chart, extra } = boardReceiverChart(receiver, baseline);
  assert.deepEqual(chart.time_ns, [0, 1, 2, 4]);
  assert.deepEqual(chart.total_mV, [0, -4, -8, 0]);
  assert.deepEqual(chart.baseline_mV, [0, 12, 8, 0]);
  assert.deepEqual(extra.map(([key, label]) => [key, label]), [['source_0', '源 PWM1'], ['source_1', '源 PWM2']]);
  const channels = chart as typeof chart & { source_0: number[], source_1: number[] };
  assert.deepEqual(channels.source_0.map((value, index) => value + channels.source_1[index]), chart.total_mV);
  assert.deepEqual(receiver.time_ns, [0, 2, 4]);
  assert.deepEqual(baseline.time_ns, [0, 1, 4]);
});

test('board chart uses original samples and omits baseline series without a comparison', () => {
  const { chart, series } = boardReceiverChart(receiver, null);
  assert.equal(chart.time_ns, receiver.time_ns);
  assert.equal(chart.total_mV, receiver.total_mV);
  assert.equal(chart.baseline_mV, undefined);
  assert.deepEqual(series.map(([key]) => key), ['total_mV', 'source_0', 'source_1']);
});

test('board matrix displays independently available capacitances for a series path', () => {
  const pair = { cm_pF: null, cm_source_pF: 0, cm_input_pF: null, mutual_nH: -.2, transfer_mOhm: 1.5 };
  assert.deepEqual(boardPairTerms(pair, true), [
    { text: 'Cm 源侧 0 pF', missing: false },
    { text: 'Cm 接收侧 未取得', missing: true },
    { text: 'M -0.2 nH', missing: false },
    { text: 'Rt 1.5 mΩ', missing: false },
  ]);
  assert.deepEqual(boardPairTerms({ ...pair, cm_pF: .5 }, false).map(term => term.text),
    ['Cm 0.5 pF', 'M -0.2 nH', 'Rt 1.5 mΩ']);
});

test('board filter details identify both pad pairs and the shorted-resistor baseline', () => {
  const series = { kind: 'R', ref: 'R3', pad: 'R3_1', other_net: 'ADC', other_pad: 'R3_2', value_ohm: 47 };
  const component = { kind: 'C', ref: 'C6', pad: 'C6_2', ground_pad: 'C6_1', value_pF: 470, side: 'source' };
  assert.deepEqual(boardFilterNotes({ name: 'H_A', series, component }, true), [
    '串联电阻 R3 47 Ω · H_A 源侧 R3_1 → ADC 接收侧 R3_2',
    '源侧并联电容 C6 470 pF · 信号焊盘 C6_2 → 参考焊盘 C6_1',
    '未滤波基线短接串联电阻，无附加并联电容。',
  ]);
  assert.match(boardFilterNotes({ name: 'H_A', series, component: { ...component, side: 'input' } }, false)[1], /^接收侧/);
  assert.deepEqual(boardFilterNotes({ name: 'H_A', component }, true), [
    '受扰网并联电容 C6 470 pF · 信号焊盘 C6_2 → 参考焊盘 C6_1',
    '未滤波基线无附加并联电容。',
  ]);
});

test('only complete receivers expose channel breakdown alongside source contributions', () => {
  const detail = { ...receiver, capacitive_mV: [0, -9, 0], inductive_mV: [0, 1, 0], common_mV: [0, 0, 0] };
  const baseline = { time_ns: [0, 1, 4], total_mV: [0, 12, 0] };
  const { chart, series } = boardReceiverChart(detail, baseline);
  assert.deepEqual(chart.capacitive_mV, [0, -4.5, -9, 0]);
  assert.ok(series.some(([key]) => key === 'common_mV'));
  assert.equal(boardReceiverChart(detail, baseline, true).chart.capacitive_mV, undefined);
});

test('a routed coupling cell shows direct closure, signed change, and unresolved comparison', () => {
  const pair = { cm_pF: 0, mutual_nH: -1, transfer_mOhm: 0,
    harness_sensitivity: { direct_mutual_nH: 2, delta_nH: -3, sign_change: true } };
  assert.deepEqual(boardPairTerms(pair, false).slice(-2), [
    { missing: false, text: '直连 M 2 nH' }, { missing: false, text: '线束 ΔM -3 nH · 变号' },
  ]);
  assert.equal(boardPairTerms({ ...pair, harness_sensitivity: {
    direct_mutual_nH: null, delta_nH: null, sign_change: false } }, false).at(-1).missing, true);
});
