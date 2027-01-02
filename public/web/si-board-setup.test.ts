import assert from 'node:assert/strict';
import test from 'node:test';
import { referenceHint, referenceOptions } from './si-board-routing.js';
import { bindSetup, missingNetMessage, newPath, newSetup, receiverShunts, resistors, reversePath, shunts, transientConfig, validateSetup } from './si-board-setup.js';

function net(name: string, ...ids: string[]) {
  return { name, pins: ids.map(id => ({ id, layer: 0 })) };
}

test('reference candidates preserve distinct verified multilayer nets and never change the setup', () => {
  const setup = { ...newSetup(), reference: 'AGND', sources: [{ name: 'PWM' }], receivers: [{ name: 'ADC', series: { other_net: 'FB' } }] };
  const names = ['GND', 'PGND', 'AGND', 'PWM', 'ADC', 'FB'];
  const board = { nets: names.map(name => ({ ...net(name), layers: [0, 2, 3] })),
    suggestions: { reference: ['PGND', 'GND', 'GND', 'PWM', 'FB', 'unknown'].map(net => ({ net })) } };
  const before = structuredClone(setup);
  assert.deepEqual(referenceOptions(board, setup).map(n => n.name), ['PGND', 'GND', 'AGND']);
  assert.deepEqual(setup, before);
  assert.deepEqual(referenceOptions(null, newSetup()), []);
});

test('reference pad hints prefer same part and leave coincident picks for explicit review', () => {
  const ref = { pins: [{ id: 'R2_1', x: 2, y: 0 }, { id: 'U10_4', x: 7, y: 0 }] };
  assert.equal(referenceHint({ id: 'U10_1', x: 2, y: 1 }, ref)?.pin.id, 'U10_4');
  for (const id of ['P7_1', 'Q6_4']) {
    assert.equal(referenceHint({ id, x: 1, y: 1 }, ref)?.pin.id, 'R2_1');
  }
  assert.equal(referenceHint(null, ref), null);
  assert.equal(referenceHint({ id: 'X_1', x: 0, y: 0 }, { pins: [] }), null);
});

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

test('distributed PEEC preserves only editable inputs and validates a physical AC sweep', () => {
  const { board, setup } = fixture();
  const peec = { mode: 'distributed', mesh_mm: '.2', branches: [], mhz: '0，.001,115.123,500' };
  const draft = { ...setup, sources: [setup.sources[0]], receivers: [setup.receivers[0]], peec };
  const restored = bindSetup(JSON.parse(JSON.stringify(draft)), board).setup;
  assert.deepEqual(restored.peec, peec);
  assert.throws(() => transientConfig(restored, board, false), /确认/);
  restored.receivers[0].port.ref_start = 'C6_1'; // same reference copper, independent pin
  const cfg = transientConfig(restored, board, true);
  assert.deepEqual(cfg.peec, { mode: 'distributed', mesh_mm: .2, branches: [],
    hz: [0, 1000, 115123000, 500000000], confirmed: true });
  assert.equal(cfg.er, 4.2);
  assert.deepEqual(restored.peec, peec);
  for (const mhz of ['0', '0,.000999', '1e-400,1', '-1', '1,,2', '5,4', '12,12', '501', 'NaN', '0,1,2,3,4,5,6,7,8'])
    assert.throws(() => transientConfig({ ...draft, peec: { ...peec, mhz } }, board, true), /频率|交流/);
  for (const er of ['', '0', '15.01', 'Infinity'])
    assert.throws(() => transientConfig({ ...draft, er }, board, true), /介电常数/);
  assert.throws(() => transientConfig({ ...setup, peec }, board, true), /一条施扰/);
  assert.throws(() => transientConfig({ ...draft, receivers: [{ ...draft.receivers[0], reference: 'AGND',
    port: path('H_A', 'P1_1', 'R3_1', 'J4_1', 'J4_2').port }] }, board, true), /同一参考网/);
  assert.throws(() => validateSetup({ ...draft, peec: { ...peec, mhz: 20 } }));
  assert.throws(() => validateSetup({ ...draft, peec: { ...peec, distributed: true } }));
});

test('paired PEEC preserves explicit terminations and polarity but not consent', () => {
  const { board, setup } = fixture();
  const pair = { p: 'H_A', n: 'PWMUH', mhz: '0,115,175', rs_p: '0', rs_n: '7',
    rl_p: '开路', rl_n: '1000', rd: '120' };
  const draft = { ...setup, sources: [setup.sources[0]], receivers: [setup.receivers[0]],
    peec: { mode: 'pair', mesh_mm: '.2', branches: [], pair } };
  const bound = bindSetup(JSON.parse(JSON.stringify(draft)), board).setup;
  assert.deepEqual(bound.peec.pair, pair);
  assert.throws(() => transientConfig(bound, board, false), /确认/);
  assert.deepEqual(transientConfig(bound, board, true).peec.pair, {
    p: 'H_A', n: 'PWMUH', hz: [0, 115e6, 175e6], confirmed: true,
    rs_p: 0, rs_n: 7, rl_p: 'open', rl_n: 1000, rd: 120,
  });
  assert.equal(bound.peec.pair.confirmed, undefined);
  for (const bad of [{ p: 'PWMUH' }, { rs_n: '' }, { rd: '0' }, { rs_p: '开路' },
    { mhz: '115,' }, { mhz: '115,115' }, { mhz: '501' }, { mhz: '0,1,2,3,4,5,6,7,8' }]) {
    assert.throws(() => transientConfig({ ...draft, peec: { ...draft.peec, pair: { ...pair, ...bad } } }, board, true));
  }
  const cap = { ...draft, peec: { ...draft.peec, distributed: true } };
  assert.equal(transientConfig(cap, board, true).peec.distributed, true);
  assert.equal(transientConfig(bound, board, true).peec.distributed, undefined);
  assert.throws(() => validateSetup({ ...cap, peec: { ...cap.peec, distributed: 'true' } }));
  assert.throws(() => transientConfig({ ...cap, peec: { ...cap.peec, pair: { ...pair, mhz: '0' } } }, board, true), /交流/);
  bound.receivers[0].port.ref_start = 'C6_1';
  assert.throws(() => transientConfig(bound, board, true), /参考脚/);
});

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

test('per-source PWM frequency survives draft rebinding and overrides only that source', () => {
  const { board, setup } = fixture();
  const saved = { ...setup, sources: [
    { ...setup.sources[0], frequency_kHz: '' },
    { ...setup.sources[1], frequency_kHz: '48' },
  ] };
  const restored = bindSetup(saved, board);
  assert.deepEqual(restored.setup, saved);
  for (const engine of ['auto', 'ngspice']) {
    const cfg = transientConfig({ ...restored.setup, engine }, board, true);
    assert.equal(cfg.frequency_kHz, 24);
    assert.ok(!('frequency_kHz' in cfg.sources[0]));
    assert.equal(cfg.sources[1].frequency_kHz, 48);
    assert.equal(cfg.periodic, engine === 'auto');
  }
  for (const frequency_kHz of [0, '100001', 'NaN', Infinity, false]) {
    const sources = [{ ...saved.sources[0], frequency_kHz }];
    assert.throws(() => transientConfig({ ...saved, sources }, board, true), /频率|配置不完整/);
  }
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

test('a board π filter keeps each capacitor on its own copper through save, reversal and rebinding', () => {
  const { board, setup } = fixture();
  board.nets.push(net('OUT', 'R3_2', 'ADC_1', 'C9_1'));
  board.nets.find(n => n.name === 'GND')!.pins.push({ id: 'C9_2', layer: 0 });
  const series = { ...resistors(board, 'H_A', 'GND')[0], value_ohm: '100' };
  const receiver = { ...setup.receivers[0], port: { ...setup.receivers[0].port, end: 'ADC_1' }, series };
  const [sourceCap, inputCap] = receiverShunts(board, receiver, 'GND');
  const row = { ...receiver, component: { ...inputCap, value_pF: '470' }, extra_component: { ...sourceCap, value_pF: '220' } };
  const draft = { ...setup, receivers: [row] };
  const run = (rx: object) => transientConfig({ ...setup, receivers: [rx] }, board, true).receivers[0];
  const before = run(row);
  assert.equal(before.component.value_pF, 470);
  assert.equal(before.extra_component.value_pF, 220);
  assert.equal(before.extra_component.pad, 'C6_2');
  const saved = bindSetup(JSON.parse(JSON.stringify(draft)), board);
  assert.equal(saved.lost, false);
  assert.deepEqual(run(saved.setup.receivers[0]), before);
  reversePath(row);
  const reversed = run(row);
  assert.deepEqual(reversed.component, { ...before.component, side: 'source' });
  assert.deepEqual(reversed.extra_component, { ...before.extra_component, side: 'input' });
  reversePath(row);
  assert.deepEqual(run(row), before);
  const missing = (id: string) => bindSetup(draft, { nets: board.nets.map(n => ({
    ...n, pins: n.pins.filter(p => p.id !== id),
  })) });
  const lostSecond = missing('C6_1');
  assert.equal(lostSecond.lost, true);
  assert.equal(lostSecond.setup.receivers[0].component.ref, 'C9');
  assert.equal(lostSecond.setup.receivers[0].extra_component, undefined);
  const lostFirst = missing('C9_1');
  assert.equal(lostFirst.lost, true);
  assert.equal(lostFirst.setup.receivers[0].component, undefined);
  assert.equal(lostFirst.setup.receivers[0].extra_component, undefined);
  assert.throws(() => run({ ...row, component: undefined }), /两侧/);
  const virtual = { ...row.extra_component, virtual: true, ref: 'VC1' };
  const withSecond = (part: object) => run({ ...row, extra_component: { ...virtual, ...part } });
  assert.equal(withSecond({}).extra_component.virtual, true);
  assert.throws(() => withSecond({ side: 'input' }), /两侧/);
  assert.throws(() => withSecond({ side: undefined }), /两侧/);
  assert.throws(() => withSecond({ ref: 'c9' }), /重复装配/);
  assert.throws(() => withSecond({ value_pF: '' }), /并联电容/);
  assert.throws(() => withSecond({ ground_pad: '' }), /两端焊盘/);
  assert.throws(() => withSecond({ pad: 'C9_1' }), /已失效/);
  assert.throws(() => withSecond({ ground_pad: 'J4_1' }), /已失效/);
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

test('fit history survives JSON rebinding but never enters numeric ladder requests', () => {
  const { board, setup } = fixture();
  const params = { nH: 220, ohm: 330, dcr_ohm: .08 };
  const part = { kind: 'FB', connection: 'series', ...params };
  const fit = { kind: 'FB', params, first_Hz: 1e6, last_Hz: 1e9, points: 101,
    rms_pct: .2, max_pct: .6, rmsLimit: 5, maxLimit: 10 };
  function restore(record: unknown) {
    const ladder = [{ ...part, fit: record }];
    Object.assign(setup.receivers[0], { ladder });
    const restored = bindSetup(JSON.parse(JSON.stringify(setup)), board).setup;
    assert.deepEqual(transientConfig(setup, board, true).receivers[0].ladder, [part]);
    assert.deepEqual(transientConfig(restored, board, true).receivers[0].ladder, [part]);
    return restored.receivers[0].ladder[0];
  }
  assert.deepEqual(restore({ ...fit, path: 'ignore', text: 'ignore' }), { ...part, fit });
  for (const record of [undefined, null, true, [], {}, { ...fit, kind: 'L' },
    { ...fit, points: 5 }, { ...fit, points: 6.5 }, { ...fit, last_Hz: 1e5 },
    { ...fit, first_Hz: '100' }, { ...fit, rms_pct: -1 }, { ...fit, max_pct: .1 },
    { ...fit, max_pct: 11 }, { ...fit, maxLimit: Infinity }, { ...fit, params: null },
    { ...fit, params: { ...params, dcr_ohm: .09 } }, { ...fit, params: { ...params, nH: 221 } }])
    assert.deepEqual(restore(record), part);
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

test('separate and linked references bind their pads and keep actual route direction on reversal', () => {
  const { board, setup } = fixture();
  const receiver = { ...setup.receivers[0], reference: 'AGND', port: {
    ...setup.receivers[0].port, ref_start: 'J4_1', ref_end: 'J4_2' } };
  const source = { ...setup.sources[0], end_reference: 'AGND',
    port: { ...setup.sources[0].port, ref_end: 'J4_2' },
    harness: { end: [['-1', 3], [0, '2.5']] } };
  const link = { net: 'GND', pad: 'J1_1', other_net: 'AGND', other_pad: 'J4_2', resistance_mOhm: '12.5' };
  const split = { ...setup, receivers: [receiver] };
  assert.equal(transientConfig(split, board, true).receivers[0].reference, 'AGND');
  assert.throws(() => transientConfig({ ...split, reference_link: link }, board, true), /未使用/);
  const crossed = { ...split, sources: [source] };
  assert.throws(() => transientConfig(crossed, board, true, true), /单点跨接/);
  const saved = { ...crossed, reference_link: link };
  const bound = bindSetup(saved, board);
  assert.deepEqual(bound, { setup: saved, lost: false });
  const cfg = transientConfig(bound.setup, board, true);
  assert.equal(cfg.reference_link.resistance_mOhm, 12.5);
  assert.deepEqual(cfg.sources[0].harness.end, [[-1, 3], [0, 2.5]]);
  reversePath(source, setup.reference);
  const reversed = transientConfig(saved, board, true);
  assert.equal(reversed.sources[0].reference, 'AGND');
  assert.equal(reversed.sources[0].end_reference, 'GND');
  assert.deepEqual(reversed.sources[0].harness.start, cfg.sources[0].harness.end);
  reversePath(source, setup.reference);
  assert.deepEqual(transientConfig(saved, board, true), cfg);
  const missingPin = { nets: board.nets.map(n => ({ ...n, pins: n.pins.filter(p => p.id !== 'J4_2') })) };
  const changed = bindSetup(saved, missingPin);
  assert.equal(changed.lost, true);
  assert.equal(changed.setup.reference_link.other_pad, '');
  assert.equal(changed.setup.sources[0].port.ref_end, '');
  assert.equal(changed.setup.receivers[0].port.ref_start, 'J4_1');
});

test('an external harness and per-end reference remain present with a custom stimulus', () => {
  const { board, setup } = fixture();
  const stimulus = { voltage: { kind: 'pwl', points: [[0, 0], [10, 5]] },
    current: { kind: 'sine', amplitude: 1, offset: 0, frequency_kHz: 2, phase_deg: 0 } };
  const source = { ...setup.sources[0], stimulus, reference: 'AGND',
    port: { ...setup.sources[0].port, ref_start: 'J4_1', ref_end: 'J4_2' },
    harness: { start: [['1', 2]] } };
  const run = (s: object) => transientConfig({ ...setup, sources: [s] }, board, true);
  const cfg = run(source);
  assert.equal(cfg.engine, 'ngspice');
  assert.equal(cfg.sources[0].reference, 'AGND');
  assert.deepEqual(cfg.sources[0].harness.start, [[1, 2]]);
  for (const point of [['', 1], [1001, 1], [null, 1], ['Infinity', 0], ['x', 'y']])
    assert.throws(() => run({ ...source, harness: { start: [point] } }), /线束/);
  assert.throws(() => run({ ...source, harness: { start: Array(17).fill([0, 0]) } }), /16/);
  assert.throws(() => run({ ...source, reference: 'ADC_SENSE', port: {
    ...source.port, ref_start: 'J3_1', ref_end: 'J3_2' } }), /不同的网络/);
  assert.throws(() => run({ ...source, end_reference: 'GND' }), /失效/);
});


test('missing net guidance reports the actual connectivity conflict or how to supply pin data', () => {
  const board = { conflicts: [['PGND', 'GND']], split: { ADC: 3 } };
  assert.match(missingNetMessage(board, 'GND'), /PGND.*共铜/);
  assert.match(missingNetMessage(board, 'ADC'), /3 个分离铜岛/);
  assert.match(missingNetMessage(board, 'SENSOR'), /FlyingProbeTesting.json/);
});


test('a formerly separate reference pad moved to the default net needs a new selection', () => {
  const { setup, board } = fixture();
  const source = { ...setup.sources[0], reference: 'AGND', port: {
    ...setup.sources[0].port, ref_start: 'J4_1', ref_end: 'J4_2' } };
  board.nets.find(n => n.name === 'AGND')!.name = 'OBSOLETE';
  board.nets.find(n => n.name === 'GND')!.pins.push({ id: 'J4_1', layer: 0 }, { id: 'J4_2', layer: 0 });
  const bound = bindSetup({ ...setup, sources: [source] }, board);
  assert.equal(bound.lost, true);
  assert.equal(bound.setup.sources[0].port.ref_start, '');
  assert.equal(bound.setup.sources[0].port.ref_end, '');
});
