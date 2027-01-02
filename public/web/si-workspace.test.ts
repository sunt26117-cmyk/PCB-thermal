import assert from 'node:assert/strict';
import test from 'node:test';
import { boardTab, createOutlineQueue, selectionForScreen, setupFromScreen, mergeScreenSetup } from './si-workspace.js';
import { newSetup } from './si-board-setup.js';
import { emptyMultiDraft } from './signal-integrity-multi.js';
import { validateSignalDraft } from './si-project.js';
import { boardFilterNotes } from './si-board-results.js';

test('standalone v1 tabs reopen on the board and never manufacture a result', () => {
  for (const tab of ['wave', 'multi', 'transient', null]) assert.equal(boardTab(tab), 'board');
  assert.equal(boardTab('results'), 'conditions');
  assert.equal(boardTab('conditions'), 'conditions');
  validateSignalDraft({ version: 1, wave: {}, ground: {}, multi: emptyMultiDraft() });
});

const screen = { sources: ['S1', 'S2'], contacts: [{ net: 'A', pin: 'U1', reference_pin: 'G1' }], reference: 'G' };
const cap = { action: 'board_caps', aggressors: screen.sources, victims: ['A'], reference: 'G', er: 4.2, pitch_mm: .2 };
test('screening choices become board paths, retaining the matched signal settings but no measured coefficients', () => {
  const base = newSetup();
  Object.assign(base.sources[0], { name: 'S2', current_A: 9, frequency_kHz: 67 });
  const next = setupFromScreen(base, cap, screen);
  assert.equal(base.sources.length, 1);
  assert.equal(next.sources.length, 2);
  assert.equal(next.sources[1].current_A, 9);
  assert.equal(next.sources[1].frequency_kHz, 67);
  assert.equal(next.receivers[0].port.end, 'U1');
  assert.equal(next.receivers[0].port.ref_end, 'G1');
  assert.equal(next.er, 4.2);
  assert.deepEqual(selectionForScreen(screen), { aggressor_0:'S1', aggressor_1:'S2', victim_0:'A', ground:'G' });
  assert.throws(() => setupFromScreen(base, { ...cap, reference:'S1' }, screen), /参考网/);
  const repeated = { ...screen, contacts: [...screen.contacts, { net: 'A', pin:'U2', reference_pin:'G2' }] };
  assert.equal(setupFromScreen(base, cap, repeated).receivers[0].port.end, '');
});

test('directed return runs from far pin to near pin and changing reference drops old shunts', () => {
  const base = setupFromScreen(newSetup(), cap, screen);
  const primary = { side:'source', pad:'C1', ground_pad:'G1', ref:'C1', value_pF:100 };
  const other = { side:'input', pad:'C2', ground_pad:'G2', ref:'C2', value_pF:220 };
  Object.assign(base.receivers[0], {component:primary, extra_component:other});
  assert.match(boardFilterNotes(base.receivers[0], true)[1], /C2 220 pF/);
  const path = { net:'S1', start:'P1', end:'P2', return_start:'N2', return_end:'N1' };
  const cfg = { action:'loop', source:path, victim:{...path, net:'A'}, reference:'AGND', mesh_mm:1, contact_mm:.3 };
  const next = setupFromScreen(base, cfg, screen);
  assert.deepEqual(next.sources[0].port, {start:'P1',end:'P2',ref_start:'N1',ref_end:'N2'});
  assert.ok(!next.receivers[0].component && !next.receivers[0].extra_component);
  assert.equal(base.receivers[0].extra_component.ref, 'C2');
});

test('screen merge retains manual ports, filters, unrelated paths and rejects a reference change', () => {
  const base = setupFromScreen(newSetup(), cap, screen);
  Object.assign(base.receivers[0], { component: { ref: 'C12' }, ladder: [{ kind: 'L' }] });
  const before = structuredClone(base);
  const next = mergeScreenSetup(base, { ...cap, aggressors: ['S1'], victims: ['A', 'B'] }, screen);
  assert.deepEqual(next.sources, base.sources);
  assert.deepEqual(next.receivers[0], base.receivers[0]);
  assert.equal(next.receivers[1].name, 'B');
  assert.throws(() => mergeScreenSetup(base, { ...cap, reference: 'PGND' }, screen), /参考网/);
  assert.deepEqual(base, before);
});

test('only current PCB selection can install outlines, even after reset to the same net name', async () => {
  const cache = new Set<string>(), fetched: string[] = [], warnings: string[] = [];
  let blocked = true;
  const queue = createOutlineQueue({
    available: n => cache.has(n), blocked: () => blocked,
    fetch: async name => { fetched.push(name); return name === 'huge' ? [] : [name]; },
    accept: name => cache.add(name), warn: reason => warnings.push(reason),
  });
  queue.select(['old']);
  assert.equal(queue.current(), null);
  blocked = false;
  queue.resume();
  queue.select(['new', 'new']);
  while (queue.current()) await queue.current();
  assert.deepEqual([...cache], ['new']);
  queue.select(['again']);
  queue.reset();
  queue.select(['again', 'new', 'huge']);
  while (queue.current()) await queue.current();
  queue.select(['huge']);
  assert.deepEqual(fetched, ['old', 'new', 'again', 'again', 'huge']);
  assert.deepEqual([...cache], ['new', 'again']);
  assert.equal(warnings.length, 1);
  assert.equal(queue.current(), null);
});
