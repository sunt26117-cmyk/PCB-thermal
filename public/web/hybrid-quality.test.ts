import assert from 'node:assert/strict';
import test from 'node:test';
import { estimateHybridSizes, hybridPeakCurrent, validHybridSizes } from './hybrid-quality.js';
import { StateStore } from './state.js';

test('automatic mesh quality persists as a single project setting and defaults to balanced', () => {
  const store = new StateStore();
  for (const preset of ['fast', 'fine', 'balanced', null, 'unknown']) {
    store.loadProject({ hybrid_quality: preset });
    const saved = JSON.parse(store.serializeProject());
    const expected = preset === 'fast' || preset === 'fine' ? preset : 'balanced';
    assert.equal(saved.hybrid_quality, expected);
    assert.equal(saved.submodel.hybrid_quality, undefined);
    assert.equal(saved.electrical.hybrid_quality, undefined);
  }
});

test('hybrid size estimates cover nominal, dense and high-load cases', () => {
  const project = { sources: [['Q1', 1, 3, 3, 2, 2, .04]], cell: 1, pth: true };
  const pitches = (p: object, board?: object) => {
    const sizes = estimateHybridSizes(p, board);
    assert.ok(validHybridSizes(sizes));
    assert.equal(sizes.recommended, 'balanced');
    for (const profile of Object.values(sizes.profiles)) assert.equal(profile.triangle_mm, .16 * profile.pitch_mm);
    return Object.values(sizes.profiles).map(({ pitch_mm }) => pitch_mm);
  };
  assert.deepEqual(pitches(project), [.32, .2, .125]);
  assert.deepEqual(pitches({ ...project, drill: {} }), [.2, .125, .08]);
  assert.deepEqual(pitches(project, { vias: Array(20) }), [.16, .1, .0625]);
  assert.deepEqual(pitches({ ...project, sources: [['Q1', 1, 3, 3, 2, 2, 1]] }), [.16, .1, .0625]);
  assert.deepEqual(pitches({ ...project, cell: .5 }), [.2, .125, .08]);
  assert.deepEqual(pitches({ ...project, cell: .25 }), [.16, .1, .0625]);
  assert.equal(validHybridSizes({ profiles: { fast: { pitch_mm: .3, triangle_mm: .04 } } }), false);
});

test('current driven estimates use the highest profiled current across the networks', () => {
  const electrical = { enabled: true, action: 'coupled', return_mode: 'amps', ports: [
    { role: 'out', outlet_A: 3 }, { role: 'out', outlet_A: 4 },
  ], additional_networks: [{ current_A: 20, current_profile: [{ scale: .5 }, { scale: .75 }] }] };
  assert.equal(hybridPeakCurrent(electrical), 15);
  assert.equal(hybridPeakCurrent({ ...electrical, additional_networks: [] }), 7);
  assert.equal(hybridPeakCurrent({ ...electrical, enabled: false }), 0);
  assert.equal(hybridPeakCurrent({ ...electrical, action: 'dc' }), 0);
  assert.equal(estimateHybridSizes({ electrical }).profiles.balanced.pitch_mm, .1);
});
