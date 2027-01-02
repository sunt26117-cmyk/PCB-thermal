import test from 'node:test';
import assert from 'node:assert/strict';
import { geometryNotes } from './si-peec-results.js';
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

test('show physical contacts separately from partitions and disclose each closure', () => {
  const notes = geometryNotes({ mode: 'distributed', via_contacts: { segments: 2, branches: 9,
    multi_contacts: 3, layer_contacts: 4, poorly_mapped_contacts: 1, min_mapped_contact_fraction: .6,
    mean_mapped_contact_fraction: .9 }, closure_geometry: [
    { net: 'A', model: 'cad_anchor_approx' }, { net: 'B', model: 'legacy_snapped' }] }).join(' ');
  assert.match(notes, /2 个实体段.*9 条分支.*低于 90% 的层接触 1 个/);
  assert.match(notes, /A CAD 端点.*B 原网格节点闭合.*限同一外层/);
});
