import assert from 'node:assert/strict';
import test from 'node:test';
import { buildElectricalPayload, normalizeElectrical, readElectricalLimit } from './electrical-utils.js';
import { StateStore } from './state.js';

function loadProjectWithLimits(limits: object) {
  const store = new StateStore();
  const project = store.state.project;
  store.loadProject({
    ...project,
    electrical: {
      ...project.electrical,
      enabled: true,
      current_A: 4,
      ports: [5, 25].map((x_mm, i) => ({
        role: i === 0 ? 'in' : 'out', layer: 1, x_mm, y_mm: 5, w_mm: 2, h_mm: 2,
      })),
      ...limits,
    },
  });
  return store;
}

test('optional limits preserve small decimals and numeric strings through save, reload and solve', () => {
  const store = loadProjectWithLimits({ rise_limit_K: '2.5', drop_limit_mV: '1e-2' });
  const saved = JSON.parse(store.serializeProject());
  store.loadProject(saved);
  assert.equal(saved.electrical.rise_limit_K, 2.5);
  assert.equal(saved.electrical.drop_limit_mV, 0.01);
  for (const action of ['coupled', 'ampacity']) {
    const payload = buildElectricalPayload(store.state.project, action);
    assert.equal(payload.rise_limit_K, 2.5);
    assert.equal(payload.drop_limit_mV, 0.01);
  }
  assert.equal(readElectricalLimit(2000, 'rise_limit_K'), 2000);
  assert.equal(readElectricalLimit(1e12, 'drop_limit_mV'), 1e12);
});

test('only blank optional limits are omitted from the solver request', () => {
  const { state } = loadProjectWithLimits({ rise_limit_K: null, drop_limit_mV: '  ' });
  const payload = buildElectricalPayload(state.project, 'coupled');
  assert.equal(Object.hasOwn(payload, 'rise_limit_K'), false);
  assert.equal(Object.hasOwn(payload, 'drop_limit_mV'), false);
  assert.equal(normalizeElectrical({}).drop_limit_mV, null);
});

test('invalid saved limits survive serialization and block only solves that use them', () => {
  const cases = [
    ['drop_limit_mV', '-5', -5, /压降限值须大于 0/],
    ['drop_limit_mV', '0', 0, /压降限值须大于 0/],
    ['drop_limit_mV', 1e12 + 1, 1e12 + 1, /压降限值须大于 0/],
    ['drop_limit_mV', 'abc', 'abc', /压降限值须填写有限数字/],
    ['drop_limit_mV', '1e999', '1e999', /压降限值须填写有限数字/],
    ['drop_limit_mV', true, true, /压降限值须填写有限数字/],
    ['rise_limit_K', 2001, 2001, /温升限值须大于 0/],
    ['rise_limit_K', NaN, 'NaN', /温升限值须填写有限数字/],
  ] as const;
  for (const [field, raw, savedValue, message] of cases) {
    const store = loadProjectWithLimits({ [field]: raw });
    const saved = JSON.parse(store.serializeProject());
    assert.equal(saved.electrical[field], savedValue);
    store.loadProject(saved);
    for (const action of ['coupled', 'ampacity']) {
      assert.throws(() => buildElectricalPayload(store.state.project, action), message);
    }
    for (const action of ['dc', 'pick']) {
      assert.equal(buildElectricalPayload(store.state.project, action).action, action);
    }
  }
});
