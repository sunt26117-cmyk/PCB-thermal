import assert from 'node:assert/strict';
import test from 'node:test';
import { StateStore } from './state.js';
import { applyDeviceGeometry, bindDeviceGeometryEditor, selectedDeviceGeometry } from './device-geometry.js';
import { pruneOrphanedSourceBindings } from './physics-utils.js';

test('shared geometry commits the selected device as one undo operation', () => {
  const store = new StateStore();
  const [first, second] = store.state.project.sources;
  const firstOriginal = first.slice();
  const secondOriginal = second.slice();
  store.updateView({selectedItem:{kind:'source', index:0}});
  const target = selectedDeviceGeometry(store.state);
  assert.equal(applyDeviceGeometry(store, target, [23,49,7,4]).changed, true);
  assert.deepEqual(first.slice(2,6), [23,49,7,4]);
  assert.deepEqual(second, secondOriginal);
  assert.equal(store.state.history.undo.length, 1);
  assert.equal(store.undo(), true);
  assert.deepEqual(store.state.project.sources[0], firstOriginal);
  assert.equal(selectedDeviceGeometry(store.state), null);
});

test('drafts cannot update a different selection, a replaced row or a different project', () => {
  const store = new StateStore();
  const before = structuredClone(store.state.project.sources);
  store.updateView({selectedItem:{kind:'source', index:0}});
  const device = selectedDeviceGeometry(store.state);
  store.updateView({selectedItem:{kind:'probe', index:0}});
  assert.equal(applyDeviceGeometry(store, device, [18,18,2,2]).changed, false);
  assert.deepEqual(store.state.project.sources, before);
  const probe = selectedDeviceGeometry(store.state);
  assert.equal(applyDeviceGeometry(store, probe, [18,18,2,2]).changed, true);
  assert.deepEqual(store.state.project.probes[0].slice(2,6), [18,18,2,2]);

  store.updateView({selectedItem:{kind:'source', index:0}});
  const deleted = selectedDeviceGeometry(store.state);
  store.state.project.sources.shift();
  assert.equal(applyDeviceGeometry(store, deleted, [19,19,2,2]).changed, false);
  assert.deepEqual(store.state.project.sources[0], before[1]);
  assert.equal(store.state.history.undo.length, 1);

  const older = selectedDeviceGeometry(store.state);
  store.loadProject(store.projectSnapshot());
  store.updateView({selectedItem:{kind:'source', index:0}});
  assert.equal(applyDeviceGeometry(store, older, [19,19,2,2]).changed, false);
});

test('invalid values and pad-bound sources leave the model and history intact', () => {
  const store = new StateStore();
  store.updateView({selectedItem:{kind:'source', index:0}});
  let device = selectedDeviceGeometry(store.state);
  assert.equal(applyDeviceGeometry(store, device, [1,2,8,8]).changed, false);
  assert.equal(applyDeviceGeometry(store, device, [1,2,NaN,3]).changed, false);
  store.state.project.sourcePads[device.name] = [[1,20,20,4,4]];
  device = selectedDeviceGeometry(store.state);
  assert.equal(device.locked, true);
  assert.equal(applyDeviceGeometry(store, device, [20,20,4,4]).changed, false);
  assert.equal(store.state.history.undo.length, 0);
});

test('the shared P(T) button follows selection, independent power models and a renamed source', () => {
  function control() {
    return {
      value:'', textContent:'', title:'', disabled:false, hidden:false,
      get valueAsNumber() { return this.value === '' ? NaN : Number(this.value); },
      onclick: () => {},
      setAttribute: () => {},
      classList:{add: () => {}, remove: () => {}},
    };
  }

  const store = new StateStore();
  const p = store.state.project;
  const [first, second] = p.sources;
  const [firstName, secondName] = [first[0], second[0]];
  const selectors = ['#deviceGeometryTarget', '#deviceGeometryStatus', 'button[type="submit"]',
    '#btnSelectedPowerModel', '#btnSelectedSourcePads'];
  const controls = new Map(selectors.map(selector => [selector, control()]));
  const inputs = Array.from({length:4}, control);
  const form = Object.assign(new EventTarget(), {
    querySelector: (selector: string) => controls.get(selector),
    querySelectorAll: () => inputs,
  });
  const power = controls.get('#btnSelectedPowerModel')!;
  const opened: string[] = [];
  bindDeviceGeometryEditor(store, form, () => {}, (name: string) => opened.push(name), () => {});
  assert.equal(power.disabled, true);
  power.onclick();
  assert.deepEqual(opened, []);

  store.updateView({selectedItem:{kind:'source', index:0}});
  assert.equal(power.disabled, false);
  assert.equal(power.textContent, 'P(T) · 恒定');
  power.onclick();
  p.nonlinear.powerModels[firstName] = {enabled:true, kind:'alpha', alpha:.0064};
  store.markProjectDirty();
  assert.equal(power.textContent, 'P(T) · α');

  store.updateView({selectedItem:{kind:'source', index:1}});
  assert.equal(power.textContent, 'P(T) · 恒定');
  power.onclick();
  p.nonlinear.powerModels[secondName] = {enabled:true, kind:'beta', beta:.025};
  store.markProjectDirty();
  assert.equal(power.textContent, 'P(T) · β');

  store.updateView({selectedItem:{kind:'source', index:0}});
  assert.equal(power.textContent, 'P(T) · α');
  first[0] = 'Q1_RENAMED';
  pruneOrphanedSourceBindings(p, {[firstName]:first[0]});
  store.markProjectDirty();
  assert.equal(power.title, '编辑 Q1_RENAMED 的温度功耗模型');
  assert.equal(power.textContent, 'P(T) · α');
  assert.deepEqual(p.nonlinear.powerModels[secondName], {enabled:true, kind:'beta', beta:.025});
  assert.equal(p.nonlinear.powerModels[firstName], undefined);
  power.onclick();

  store.updateView({selectedItem:{kind:'probe', index:0}});
  assert.equal(power.disabled, true);
  power.onclick();
  assert.deepEqual(opened, [firstName, secondName, 'Q1_RENAMED']);
});
