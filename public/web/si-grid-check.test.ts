import test from 'node:test';
import assert from 'node:assert/strict';
import { gridRequest } from './si-grid-check.js';

const draft = () => ({
  confirmed: true, action: 'board_transient', reference: 'R',
  sources: [{ name: 'A' }], receivers: [{ name: 'B' }],
  peec: { mode: 'distributed', mesh_mm: .3, hz: [1e6], branches: [] }
});

test('grid diagnostics preserve confirmed transient settings and exact separate sweep frequencies', () => {
  const config = draft(), before = structuredClone(config);
  const check = gridRequest(config, '.45，.43,.36', '0,115,115.000001', 7);
  assert.deepEqual(config, before);
  assert.equal(check.action, 'peec_convergence');
  assert.deepEqual(check.convergence, { pitches_mm: [.45,.43,.36], hz: [0,115e6,115000001], sub: 7 });
  config.peec.mode = 'preview';
  assert.deepEqual(gridRequest(config, '1.5,.05', '0', 5).convergence.hz, [0]);
});

test('grid sweep rejects empty, duplicate, overflow, underflow, unordered or unsupported requests', () => {
  for (const p of ['.05', '.3,.3', '.3,.3000000001', '.45,', '.049,.3', '.2,1.51', '.1,.2,.3,.4', 'NaN,0.1'])
    assert.throws(() => gridRequest(draft(), p, '1', 7));
  for (const f of ['', '0', '1,', '2,1', '0.0009', '1e-999,1', '0x10', '1,1', '1,2,3,4', '500.001', '1e999'])
    assert.throws(() => gridRequest(draft(), '.2,.1', f, 7));
  for (const override of [{ confirmed: false }, { sources: [{}, {}] }, { reference_link: {} },
    { receivers: [{ reference: 'Other' }] }, { sources: [{ harness: {} }] }, { receivers: [{ ladder: [{}] }] },
    { peec: { mode: 'pair' } }, { peec: { mode: 'replace' } }, { peec: { mode: 'preview', branches: [{}] } }])
    assert.throws(() => gridRequest({ ...draft(), ...override }, '.2,.1', '1', 7));
  assert.throws(() => gridRequest(draft(), '.2,.1', '1', 6));
});
