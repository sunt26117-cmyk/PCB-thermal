import assert from 'node:assert/strict';
import test from 'node:test';
import { assignLoop, assignReturns, bindResistor, boardRun, boardScenario, capacitanceSplit,
  checkReturns, componentChoices, missingTerms } from './si-board-links.js';
import { multiConfig } from './signal-integrity-multi.js';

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
