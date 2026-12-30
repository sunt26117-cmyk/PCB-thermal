import assert from 'node:assert/strict';
import test from 'node:test';
import { boardSpiceDeck } from './si-board-spice.js';

function extraction() {
  const s = { name: 'PWM中文\n.end', swing_V: 12, current_A: 2, rise_ns: 10, fall_ns: 11,
    current_rise_ns: 20, current_fall_ns: 21, duty_pct: 25, phase_deg: -90, delay_ns: 300 };
  const r = { name: 'A', series: { value_ohm: 47 }, component: { side: 'source', value_pF: 100 },
    input_pF: 12, receiver_ohm: 200, sample_ns: 17 };
  const pair = { source: s.name, receiver: 'A', cm_source_pF: .2, cm_input_pF: .1,
    mutual_nH: -.5, transfer_mOhm: 2 };
  return {
    known_terms_only: false, omitted: [] as unknown[],
    provenance: { conditions: { sources: [s], receivers: [r] } },
    waveform: { period_ns: 1000, sources: [{ name: s.name, period_ns: 1000 }],
      receivers: [{ name: 'A', tau_ns: 24 }] },
    baseline: { receivers: [{ tau_ns: 3 }] }, matrix: [[pair]],
  };
}

test('ngspice exports signed induced voltage, PWM timing, and both RC nodes without net identifiers', () => {
  const d = extraction();
  const deck = boardSpiceDeck(d, 0);
  assert.doesNotMatch(deck, /PWM中文/);
  assert.equal(deck.split('.end').length, 2);
  const pulses = [...deck.matchAll(/PULSE\(([^)]+)\)/g)].map(m => m[1].split(' ').map(Number));
  assert.deepEqual(pulses, [[0, 12, 750e-9, 10e-9, 11e-9, 240e-9, 1e-6],
    [0, 2, 50e-9, 20e-9, 21e-9, 230e-9, 1e-6]]);
  assert.match(deck, /Ert1 r1 0 i1 d1 0\.002\r\nEm1 e1 r1 d1 0 -0\.5/);
  assert.match(deck, /Ca1 drive1 pre /);
  assert.match(deck, /Cb1 drive1 out /);
  assert.match(deck, /Cfilter pre 0 /);
  assert.match(deck, /Craw1 drive1 raw 3\.0+e-13/);
  assert.match(deck, /Rseries pre out 47/);
  assert.match(deck, /AT=2\.0170+e-6/);
  d.provenance.conditions.receivers[0].component.side = 'input';
  assert.match(boardSpiceDeck(d, 0), /Cfilter out 0 /);
  d.provenance.conditions.receivers[0].series.value_ohm = 0;
  const merged = boardSpiceDeck(d, 0);
  assert.doesNotMatch(merged, /Rseries/);
  assert.match(merged, /Ca1 drive1 out /);
});

test('ngspice keeps all sources and omits comparison when none was computed', () => {
  const d = extraction();
  const src = { ...d.provenance.conditions.sources[0], name: 'S2' };
  d.provenance.conditions.sources.push(src);
  d.waveform.sources.push({ name: src.name, period_ns: 500 });
  d.matrix[0].push({ ...d.matrix[0][0], source: src.name });
  const deck = boardSpiceDeck({ ...d, baseline: null }, 0);
  assert.match(deck, /Ert2 r2 e1 i2 d2/);
  assert.match(deck, /Rsource e2 pre/);
  assert.doesNotMatch(deck, /Rbase|Craw|raw_peak_mv/);
});

test('ngspice rejects missing terms, invalid data, unsupported PWM and excessive runtime', () => {
  const d = extraction();
  assert.throws(() => boardSpiceDeck({ ...d, known_terms_only: true }, 0), /缺少耦合项/);
  assert.throws(() => boardSpiceDeck({ ...d, omitted: [{}] }, 0), /缺少耦合项/);
  assert.throws(() => boardSpiceDeck(d, 1), /不匹配/);
  d.matrix[0][0].mutual_nH = NaN;
  assert.throws(() => boardSpiceDeck(d, 0), /有效数值/);
  const other = extraction();
  other.provenance.conditions.sources[0].rise_ns = 250;
  assert.throws(() => boardSpiceDeck(other, 0), /平顶/);
  other.provenance.conditions.sources[0].rise_ns = .001;
  assert.throws(() => boardSpiceDeck(other, 0), /150 万/);
});

test('PCB π filter exports both shunts once, on the proper sides, with a clean baseline', () => {
  const d = extraction();
  const rx = d.provenance.conditions.receivers[0];
  const extra = { side: 'input', value_pF: 220 };
  Object.assign(rx, { extra_component: extra });
  for (const reversed of [false, true]) {
    if (reversed) [rx.component.side, extra.side] = [extra.side, rx.component.side];
    const deck = boardSpiceDeck(d, 0);
    const caps = Array.from(deck.matchAll(/^Cfilter2? (\S+) 0 (\S+)/gm), m => [m[1], Number(m[2])]);
    assert.deepEqual(caps, [[reversed ? 'out' : 'pre', 1e-10], [reversed ? 'pre' : 'out', 2.2e-10]]);
    assert.doesNotMatch(deck, /Cfilter2? raw/);
  }
  extra.side = rx.component.side;
  assert.throws(() => boardSpiceDeck(d, 0), /另一侧/);
});
