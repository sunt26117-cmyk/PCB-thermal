import assert from 'node:assert/strict';
import test from 'node:test';
import { bindSetup, newPath, newSetup, receiverShunts, resistors, reversePath, shunts, transientConfig, validateSetup } from './si-board-setup.js';

function net(name: string, ...ids: string[]) {
  return { name, pins: ids.map(id => ({ id, layer: 0 })) };
}

function path(name: string, start: string, end: string, ref_start = 'J1_1', ref_end = 'J1_2') {
  return { name, port: { start, end, ref_start, ref_end } };
}

function fixture() {
  const board = {
    nets: [
      net('PWMUH', 'H4_1', 'U10_1'),
      net('PWMV', 'J2_1', 'J2_2'),
      net('H_A', 'P1_1', 'R3_1', 'C6_2'),
      net('ADC_SENSE', 'J3_1', 'J3_2'),
      net('GND', 'J1_1', 'J1_2', 'C6_1'),
      net('AGND', 'J4_1', 'J4_2'),
    ],
  };
  const setup = {
    ...newSetup(), reference: 'GND', frequency_kHz: '24', er: '4.2', closure_mm: '0.5',
    sources: [
      { ...newPath(true), ...path('PWMUH', 'H4_1', 'U10_1'), swing_V: '12', current_A: '0.08', delay_ns: '-2' },
      { ...newPath(true), ...path('PWMV', 'J2_1', 'J2_2'), phase_deg: '90' },
    ],
    receivers: [
      { ...newPath(false), ...path('H_A', 'P1_1', 'R3_1'), receiver_ohm: '200', sample_ns: '0' },
      { ...newPath(false), ...path('ADC_SENSE', 'J3_1', 'J3_2', 'J1_2', 'J1_1'), limit_mV: '30' },
    ],
  };
  return { board, setup };
}

test('board setup builds a numeric periodic request in selected source and receiver order', () => {
  const { board, setup } = fixture();
  const draft = { ...setup, matrix: [[99]], known_terms_only: true, confirmed: true };
  const cfg = transientConfig(draft, board, true);
  assert.deepEqual(cfg, {
    action: 'board_transient', periodic: true, confirmed: true, known_terms_only: false,
    reference: 'GND', frequency_kHz: 24, er: 4.2, closure_mm: .5,
    pitch_mm: .16, mesh_mm: 1, temperature_C: 20, contact_mm: .35,
    sources: [
      { ...path('PWMUH', 'H4_1', 'U10_1'), swing_V: 12, current_A: .08, duty_pct: 50, phase_deg: 0,
        rise_ns: 50, fall_ns: 50, current_rise_ns: 50, current_fall_ns: 50, delay_ns: -2 },
      { ...path('PWMV', 'J2_1', 'J2_2'), swing_V: 24, current_A: 5, duty_pct: 50, phase_deg: 90,
        rise_ns: 50, fall_ns: 50, current_rise_ns: 50, current_fall_ns: 50, delay_ns: 0 },
    ],
    receivers: [
      { ...path('H_A', 'P1_1', 'R3_1'), receiver_ohm: 200, input_pF: 20, limit_mV: 50, sample_ns: 0 },
      { ...path('ADC_SENSE', 'J3_1', 'J3_2', 'J1_2', 'J1_1'), receiver_ohm: 1000, input_pF: 20, limit_mV: 30, sample_ns: 50 },
    ],
  });
  assert.throws(() => transientConfig(draft, board, false, true), /确认/);
  assert.equal(transientConfig(draft, board, true, true).known_terms_only, true);
  assert.equal(transientConfig(draft, board, true, 'true').known_terms_only, false);
});

test('board setup validates malformed drafts and rejects incomplete operating conditions', () => {
  const { board, setup } = fixture();
  const source = setup.sources[0];
  const receiver = setup.receivers[0];
  validateSetup(undefined);
  validateSetup(newSetup());
  validateSetup(setup);
  for (const invalid of [
    [],
    { ...setup, reference: 1 },
    { ...setup, sources: [] },
    { ...setup, sources: new Array(7).fill(source) },
    { ...setup, sources: [{ ...source, port: { start: source.port.start } }] },
    { ...setup, sources: [{ ...source, current_A: Infinity }] },
    { ...setup, sources: [{ ...source, component: { kind: 'C' } }] },
    { ...setup, receivers: [{ ...receiver, component: { kind: 'R', ref: 'R3', pad: 'R3_1', ground_pad: 'J1_2', value_pF: 10 } }] },
  ]) {
    assert.throws(() => validateSetup(invalid), /配置不完整/);
  }
  assert.throws(() => transientConfig({ ...setup, er: ' ' }, board, true), /介电常数/);
  assert.throws(() => transientConfig({ ...setup, frequency_kHz: '0' }, board, true), /频率/);
  assert.throws(() => transientConfig({ ...setup, sources: [source, source] }, board, true), /不同的网络/);
  for (const [port, message] of [
    [{ ...source.port, ref_start: '' }, /选齐/],
    [{ ...source.port, end: source.port.start }, /不能是同一脚/],
    [{ ...source.port, end: 'R3_1' }, /已失效/],
  ] as const) {
    assert.throws(() => transientConfig({ ...setup, sources: [{ ...source, port }] }, board, true), message);
  }
});

test('board setup adds only the selected parallel capacitor and confirms its operating value', () => {
  const { board, setup } = fixture();
  const [receiver, second] = setup.receivers;
  const [candidate] = shunts(board, receiver.name, setup.reference);
  assert.deepEqual(candidate, { kind: 'C', ref: 'C6', pad: 'C6_2', ground_pad: 'C6_1', value_pF: '' });
  assert.deepEqual(shunts(board, receiver.name, 'AGND'), []);
  assert.equal(transientConfig(setup, board, true).receivers[0].component, undefined);
  const withCap = (value_pF: string) => ({
    ...setup, receivers: [{ ...receiver, component: { ...candidate, value_pF } }, second],
  });
  assert.throws(() => transientConfig(withCap(''), board, true), /并联电容/);
  assert.throws(() => transientConfig(withCap('0'), board, true), /并联电容/);
  const cfg = transientConfig(withCap('470'), board, true);
  assert.deepEqual(cfg.receivers[0].component, { ...candidate, value_pF: 470, virtual: false });
  assert.equal(cfg.receivers[0].input_pF, 20);
  assert.equal(cfg.receivers[1].component, undefined);
});

test('board setup rebinds by net and pad identity and clears only lost selections', () => {
  const { board, setup } = fixture();
  const cap = { ...shunts(board, 'H_A', 'GND')[0], value_pF: '470' };
  const saved = {
    ...setup, confirmed: true, known_terms_only: true,
    receivers: [{ ...setup.receivers[0], component: cap }, setup.receivers[1]],
  };
  const reordered = { nets: board.nets.toReversed().map(n => ({ ...n, pins: n.pins.toReversed() })) };
  const restored = bindSetup(saved, reordered);
  assert.equal(restored.lost, false);
  assert.deepEqual(restored.setup.sources, setup.sources);
  assert.deepEqual(restored.setup.receivers[0].component, { ...cap, virtual: false });
  assert.ok(!('confirmed' in restored.setup || 'known_terms_only' in restored.setup));

  const edited = {
    nets: reordered.nets.filter(n => n.name !== 'ADC_SENSE').map(n => ({
      ...n, pins: n.pins.filter(p => p.id !== 'U10_1' && p.id !== 'C6_1'),
    })),
  };
  const rebound = bindSetup(saved, edited);
  assert.equal(rebound.lost, true);
  assert.deepEqual(rebound.setup.sources[0].port, { ...setup.sources[0].port, end: '' });
  assert.deepEqual(rebound.setup.sources[1], setup.sources[1]);
  assert.deepEqual(rebound.setup.receivers[0].port, setup.receivers[0].port);
  assert.equal(rebound.setup.receivers[0].component, undefined);
  assert.equal(rebound.setup.receivers[1].name, '');
  assert.deepEqual(rebound.setup.receivers[1].port, { start: '', end: '', ref_start: 'J1_2', ref_end: 'J1_1' });
  const changedReference = bindSetup({ ...saved, reference: 'AGND' }, board);
  assert.equal(changedReference.lost, true);
  assert.equal(changedReference.setup.reference, 'AGND');
  assert.deepEqual(changedReference.setup.receivers[0].port, { ...setup.receivers[0].port, ref_start: '', ref_end: '' });
  assert.equal(changedReference.setup.receivers[0].component, undefined);
  assert.deepEqual(saved.receivers[0].component, cap);
});

test('reversing a port swaps both endpoint pairs without changing prior requests', () => {
  const { board, setup } = fixture();
  const [source] = setup.sources;
  const receiver = {
    ...setup.receivers[0],
    component: { ...shunts(board, 'H_A', 'GND')[0], value_pF: '470' },
  };
  const draft = { ...setup, receivers: [receiver, setup.receivers[1]] };
  const before = structuredClone(draft);
  const pending = transientConfig(draft, board, true);
  const snapshot = structuredClone(pending);
  assert.deepEqual(draft, before);

  reversePath(source);
  assert.deepEqual(source.port, path('PWMUH', 'U10_1', 'H4_1', 'J1_2', 'J1_1').port);
  assert.deepEqual(transientConfig(draft, board, true).sources[0], { ...pending.sources[0], port: source.port });
  reversePath(source);
  assert.deepEqual(draft, before);

  source.port.end = 'J2_1';
  receiver.component.value_pF = '220';
  assert.throws(() => transientConfig(draft, board, true), /已失效/);
  assert.deepEqual(pending, snapshot);
});

test('an actual series bridge connects opposite pad nets, reverses both sides and keeps the cap on its copper', () => {
  const { board, setup } = fixture();
  board.nets.push(net('OUT', 'R3_2', 'ADC_1', 'C9_1'));
  board.nets.find(n => n.name === 'GND')!.pins.push({ id: 'C9_2', layer: 0 });
  const path = { ...structuredClone(setup.receivers[0]), series: { ...resistors(board, 'H_A', 'GND')[0], value_ohm: '100' } };
  path.port.end = 'ADC_1';
  const caps = receiverShunts(board, path, 'GND');
  assert.deepEqual(caps.map(c => [c.ref, c.side]), [['C6', 'source'], ['C9', 'input']]);
  const row = { ...path, component: { ...caps[0], value_pF: '220' } };
  const draft = { ...setup, receivers: [row] };
  const make = () => transientConfig(draft, board, true).receivers[0];
  const before = make();
  assert.equal(before.series.value_ohm, 100);
  assert.equal(before.series.other_net, 'OUT');
  assert.equal(before.component.side, 'source');
  reversePath(row);
  const after = make();
  assert.equal(after.name, 'OUT');
  assert.equal(after.port.start, 'ADC_1');
  assert.equal(after.series.pad, 'R3_2');
  assert.equal(after.component.side, 'input');
  assert.equal(after.component.pad, before.component.pad);
  reversePath(row);
  assert.deepEqual(make(), before);
  row.series.pad = row.port.start;
  row.series.virtual = true;
  assert.throws(make, /入口与测量点/);
  row.series.pad = 'R3_1';
  row.series.other_net = row.name;
  row.series.other_pad = 'C6_2';
  row.port.end = 'DUMMY';
  assert.throws(make, /失效/);
  row.port.end = 'C6_2';
  assert.throws(make, /独立铜网/);
  assert.throws(() => transientConfig({ ...setup, closure_mm: 7 }, board, true), /闭合高度/);
});

test('board custom drive and external circuit survive draft restore and switch to a finite transient', () => {
  const { board, setup } = fixture();
  const stimulus = {
    voltage: { kind: 'pwl', points: [[0, 0], [10, 5], [45, 5], [60, 0]] },
    current: { kind: 'sine', frequency_kHz: '500', amplitude: '0.1', offset: '0', phase_deg: '10' },
  };
  const ladder = [{ kind: 'R', connection: 'series', ohm: '50' },
    { kind: 'C', connection: 'shunt', pF: '100', esr_ohm: '.02', esl_nH: '1' }];
  Object.assign(setup.sources[0], { stimulus });
  Object.assign(setup.receivers[0], { ladder });
  const saved = { ...setup, duration_ns: '4000', step_ns: '1' };
  const { setup: bound, lost } = bindSetup(JSON.parse(JSON.stringify(saved)), board);
  assert.equal(lost, false);
  const cfg = transientConfig(bound, board, true);
  assert.equal(cfg.periodic, false);
  assert.equal(cfg.engine, 'ngspice');
  assert.equal(cfg.duration_ns, 4000);
  assert.equal(cfg.step_ns, 1);
  assert.equal(cfg.sources[0].stimulus.current.frequency_kHz, 500);
  assert.equal(cfg.sources[0].swing_V, undefined);
  const independent = transientConfig({ ...bound, sources: bound.sources.slice(0, 1), frequency_kHz: '' }, board, true);
  assert.equal(independent.frequency_kHz, undefined);
  assert.equal(cfg.sources[1].phase_deg, 90);
  assert.equal(cfg.receivers[0].ladder[1].esr_ohm, .02);
  assert.throws(() => transientConfig(bound, board, false), /确认/);
  assert.throws(() => transientConfig({ ...bound, step_ns: '.001' }, board, true), /50 万/);
  assert.throws(() => transientConfig({ ...bound, step_ns: '5000' }, board, true), /最大步长/);
});

test('board engine selection and external component validation do not affect legacy PWM jobs', () => {
  const { board, setup } = fixture();
  assert.equal(transientConfig({ ...setup, engine: 'ngspice' }, board, true).periodic, false);
  assert.equal(transientConfig(setup, board, true).periodic, true);
  const resistor = { kind: 'R', connection: 'series', ohm: '120' };
  const receiver = setup.receivers[0];
  const run = (ladder: object[]) => transientConfig({ ...setup, receivers: [{ ...receiver, ladder }] }, board, true);
  assert.equal(run([resistor]).engine, 'ngspice');
  for (const item of [{ ...resistor, ohm: '0' }, { ...resistor, ohm: '-5' }, { ...resistor, ohm: 'Infinity' },
    { ...resistor, kind: 'TVS' }, { ...resistor, kind: 'constructor' }, { ...resistor, connection: 'float' }])
    assert.throws(() => run([item]), /外接/);
  assert.throws(() => run(Array(13).fill(resistor)), /12/);
});
