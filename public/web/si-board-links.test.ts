import assert from 'node:assert/strict';
import test from 'node:test';
import { assignLoop, assignReturns, bindResistor, boardRun, boardScenario, capacitanceSplit,
  checkReturns, componentChoices, missingTerms } from './si-board-links.js';
import { multiConfig } from './signal-integrity-multi.js';
import { closureRows } from './signal-integrity-screen.js';

// Pin identities match the BLDC routing. Numerical inputs below are synthetic.
function fixture() {
  const data = {
    reference: 'GND', er: 4.2, method: 'board_electrostatic_fvm', warnings: ['screening'],
    aggressors: ['W'], victims: ['H_C'],
    cells: [
      { aggressor: 'W', victim: 'H_C', status: 'estimated', cm_pF: .3 },
      { aggressor: 'W', victim: '$1N3188', status: 'estimated', cm_pF: .1 },
    ],
    chains: [{ net: 'H_C', pins: [{ id: 'P3_1' }, { id: 'C4_2' }, { id: 'R5_1' }],
      endpoints: [{ pin: 'P3_1' }], links: [
        { kind: 'R', ref: 'R5', from_pin: 'R5_1', to_pin: 'R5_2', to_net: '$1N3188',
          pins: [{ id: 'R5_2' }, { id: 'P5_3' }], neighbors: [] },
        { kind: 'C', ref: 'C4', from_pin: 'C4_2', to_pin: 'C4_1', to_net: 'GND' },
        { kind: 'C', ref: 'C9', from_pin: 'C9_1', to_pin: 'C9_2', to_net: '+3.3V' },
      ] }],
  };
  const previous = { sources: [{ name: 'W', swing_V: 32 }], receivers: [] };
  return { data, state: boardScenario(data, previous, { swing_V: 24 }, { input_pF: 20 }, ['swing_V'], ['input_pF']) };
}

test('board mapping copies the selected data, keeps matched operating points and never silently accepts unknown links', () => {
  const { data, state } = fixture();
  data.cells[0].cm_pF = 99;
  assert.equal(state.sources[0].swing_V, 32);
  assert.equal(state.receivers[0].preset, true);
  assert.equal(state.receivers[0].receiver_pin, 'P3_1');
  assert.deepEqual(missingTerms(state.sources, state.receivers).map(row => row.term), ['mutual_nH', 'transfer_mOhm']);
  assert.throws(() => boardRun(state, false, true), /确认/);
  assert.throws(() => boardRun(state, true, false), /仅计算已知/);
  const run = boardRun(state, true, true);
  assert.equal(run.provenance.known_terms_only, true);
  assert.equal(run.provenance.omitted.length, 2);
  assert.deepEqual(run.receivers[0].couplings[0], { cm_pF: .3, mutual_nH: 0, transfer_mOhm: 0 });
  assert.equal(state.receivers[0].couplings[0].mutual_nH, null);
  state.receivers[0].couplings[0].cm_pF = null;
  assert.throws(() => boardRun(state, true, true), /没有任何已知/);
  assert.throws(() => boardScenario({ ...data, cells: [...data.cells, data.cells[0]] }, state, {}, {}, [], []), /重复/);
  assert.throws(() => boardScenario({ ...data, reference: 'W' }, state, {}, {}, [], []), /无效/);
});

test('real two-pin RC association tracks the chosen receiver side and exports A/B attribution', () => {
  const { state } = fixture();
  const rec = state.receivers[0];
  rec.filter_enabled = true;
  bindResistor(state.board, rec, 'R5');
  assert.deepEqual(componentChoices(state.board, rec).capacitors.map(p => p.ref), ['C4']);
  assert.throws(() => boardRun(state, true, true), /电容/);
  rec.capacitor = 'C4';
  assert.throws(() => boardRun(state, true, true), /实际串阻与电容值/);
  Object.assign(rec, { filter_ohm: 100, filter_pF: 1000, receiver_pin: 'P5_3' });
  const run = boardRun(state, true, true);
  const output = multiConfig(20, state.sources, run.receivers).receivers[0];
  assert.equal(output.filter_cap_side, 'source');
  assert.equal(output.couplings[0].cm_pF, .4);
  assert.ok(Math.abs(output.couplings[0].coupling_before_pct - 75) < 1e-12);
  assert.equal(run.provenance.receivers[0].rc.capacitor.ground_pad, 'C4_1');
  assert.equal(run.provenance.receivers[0].rc.B.pad, 'R5_2');
  assert.ok(!('origins' in output.couplings[0]));
  rec.receiver_pin = 'P3_1';
  const inverse = boardRun(state, true, true).receivers[0];
  assert.equal(inverse.filter_cap_side, 'input');
  assert.equal(inverse.couplings[0].coupling_before_pct, 25);
  rec.receiver_pin = 'C4_2';
  assert.throws(() => boardRun(state, true, true), /接收脚/);
  assert.equal(capacitanceSplit(.2, null), null);
  assert.deepEqual(capacitanceSplit(null, .3, true), { cm_pF: .3, coupling_before_pct: 0, partial: true });
  assert.throws(() => capacitanceSplit(-.01, 1), /非负/);
});

test('board selection keeps overrides by net and binds π shunts to opposite nets with one reference', () => {
  const { data, state } = fixture();
  const previous = { ...state, sources: [{ name: 'W', frequency_kHz: '25', phase_deg: -90, delay_ns: '100' }] };
  const next = boardScenario({ ...data, aggressors: ['U','W'] }, previous,
    { frequency_kHz: '', phase_deg: 0, delay_ns: 0 }, {}, ['frequency_kHz','phase_deg','delay_ns'], []);
  const cfg = multiConfig('20', next.sources, []);
  assert.ok(!('frequency_kHz' in cfg.sources[0]));
  assert.deepEqual([cfg.sources[1].frequency_kHz,cfg.sources[1].phase_deg,cfg.sources[1].delay_ns], [25,-90,100]);

  const links = state.board.chains[0].links;
  links.push({ kind: 'C', ref: 'C3', from_pin: 'C3_2', to_pin: 'C3_1', to_net: 'GND' });
  const r = links[0];
  r.pins.push({ id: 'C5_1' });
  r.neighbors.push({ kind: 'C', ref: 'C5', from_pin: 'C5_1', to_pin: 'C5_2', to_net: 'GND' });
  r.neighbors.push({ kind: 'C', ref: 'C6', from_pin: 'C6_1', to_pin: 'C6_2', to_net: 'AGND' });
  const rec = state.receivers[0];
  rec.filter_enabled = true;
  bindResistor(state.board, rec, 'R5');
  Object.assign(rec, { filter_ohm: 100, capacitor: 'C4', filter_pF: 1000, receiver_pin: 'P5_3' });
  assert.deepEqual(componentChoices(state.board, rec).opposite.map(row => row.ref), ['C5']);
  for (const ref of ['C3','C4','C6','stale']) {
    rec.extra_capacitor = ref;
    assert.throws(() => boardRun(state, true, true), /另一侧/);
  }
  rec.extra_capacitor = 'C5';
  assert.throws(() => boardRun(state, true, true), /电容值/);
  rec.filter_extra_pF = '220';
  rec.receiver_pin = 'C5_1';
  assert.throws(() => boardRun(state, true, true), /接收脚/);
  rec.receiver_pin = 'P5_3';
  const ready = boardRun(state, true, true);
  assert.equal(ready.provenance.receivers[0].rc.extra_capacitor.ground_pad, 'C5_2');
  const filtered = multiConfig(20, state.sources, ready.receivers).receivers[0];
  assert.deepEqual([filtered.filter_cap_side, filtered.filter_pF, filtered.filter_extra_pF], ['source', 1000, 220]);
  rec.receiver_pin = 'P3_1';
  assert.equal(boardRun(state, true, true).receivers[0].filter_cap_side, 'input');
  bindResistor(state.board, rec, '');
  assert.deepEqual([rec.extra_capacitor,rec.filter_extra_pF], ['', '']);
});

test('signed loop and high-impedance probe map require matching nets, polarity and separate confirmation', () => {
  const { state } = fixture();
  const endpoints = { start: 'a', end: 'b', return_start: 'g1', return_end: 'g2' };
  const loop = { status: 'estimated', reference: 'GND', source: { net: 'W', ...endpoints },
    victim: { net: 'H_C', ...endpoints }, mutual_nH: -.17 };
  for (const bad of [{ reference: 'PGND' }, { source: { net: 'W2' } }, { status: 'unavailable' },
    { victim: { ...loop.victim, end: 'a' } }]) {
    assert.throws(() => assignLoop(state, { ...loop, ...bad }));
  }
  assignLoop(state, loop);
  const cfg = { action: 'returns', model: 'dc_shared_return', net: 'GND', unit_current_A: 1,
    drives: [{ id: 'D1', source: { id: 'A' }, sink: { id: 'B' } }], drive_ids: ['D1'],
    probes: [{ id: 'P1', positive: { id: 'C' }, negative: { id: 'D' } }], probe_ids: ['P1'],
    transfer_mOhm: [[-.014]] };
  for (const bad of [{ net: 'PGND' }, { transfer_mOhm: [[NaN]] }, { z_matrix: [] }, { drive_ids: ['D2'] }])
    assert.throws(() => checkReturns(state, { ...cfg, ...bad }));
  assert.throws(() => assignReturns(state, cfg, ['D1'], ['P1'], false));
  assert.throws(() => assignReturns(state, cfg, ['D2'], ['P1'], true));
  assignReturns(state, cfg, ['D1'], ['P1'], true);
  const run = boardRun(state, true, false);
  assert.equal(run.provenance.known_terms_only, false);
  assert.deepEqual(run.receivers[0].couplings[0], { cm_pF: .3, mutual_nH: -.17, transfer_mOhm: -.014 });
});

test('closure height comparison keeps the nominal loop, its polarity and unresolved scenarios distinct', () => {
  const { state } = fixture();
  const pins = { start: 'P_1', end: 'Q_1', return_start: 'G_1', return_end: 'G_2' };
  const cfg = { action: 'loop', reference: 'GND', mesh_mm: .75, contact_mm: .35, assume_closure: true,
    source: { net: 'W', ...pins }, victim: { net: 'H_C', ...pins, start: 'P_2', end: 'Q_2' } };
  const heights = [.5, 1, 1.5];
  const cases = heights.flatMap((source_height_mm, i) => heights.map((victim_height_mm, j) => {
    const unresolved = i === 0 && j === 2;
    const fine_nH = (i * 3 + j - 6) / 100;
    return { source_height_mm, victim_height_mm, status: unresolved ? 'unresolved' : 'estimated',
      mutual_nH: unresolved ? null : fine_nH, fine_nH, delta_nH: .001 };
  })).reverse();
  const loop = { ...cfg, status: 'estimated', mutual_nH: -.02, closure_height_mm: 1, wire_radius_mm: .2,
    closure_terms_nH: .4, closure_sensitivity: { heights_mm: heights, cases, resolved_count: 8, sign_change: true,
      max_shift_nH: .04 } };
  const rows = closureRows(cfg, loop);
  assert.equal(rows[1][1].mutual_nH, -.02);
  assert.equal(rows[0][2].mutual_nH, null);
  assert.equal(rows[2][1].mutual_nH, .01);
  for (const mismatch of [{ contact_mm: .4 }, { mesh_mm: .5 }, { mutual_nH: .02 }, { closure_height_mm: .5 },
    { victim: { ...cfg.victim, return_end: 'G_7' } }, { assume_closure: false },
    { closure_sensitivity: { ...loop.closure_sensitivity, cases: [cases[1], ...cases.slice(1)] } }]) {
    assert.equal(closureRows(cfg, { ...loop, ...mismatch }), null);
  }
  assignLoop(state, loop);
  cases.length = 0;
  const { provenance, receivers } = boardRun(state, true, true);
  const evidence = provenance.receivers[0].pairs[0].loop;
  assert.equal(evidence.mesh_mm, .75);
  assert.equal(evidence.closure_sensitivity.cases.length, 9);
  assert.equal(evidence.closure_sensitivity.sign_change, true);
  assert.equal(evidence.closure_terms_nH, .4);
  assert.deepEqual(multiConfig(20, state.sources, receivers).receivers[0].couplings[0],
    { cm_pF: .3, mutual_nH: -.02, transfer_mOhm: 0 });
});
