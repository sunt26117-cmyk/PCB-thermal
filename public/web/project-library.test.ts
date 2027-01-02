import test from 'node:test';
import assert from 'node:assert/strict';
import { StateStore } from './state.js';
import { blankProject, createProjectLibrary, projectSummary } from './project-library.js';

test('saved simulation restores locked temperature limits without inheriting an older project range', () => {
  const store = new StateStore();
  store.setResult({t:[0]}, null, {maxBoardC:50}, {});
  store.updateView({scaleMode:'locked', lockMinC:28.5, lockMaxC:76.75});
  const snapshot = store.projectSnapshot({includeSimulation:true});
  const restored = new StateStore();
  restored.loadProject(snapshot);
  assert.equal(restored.state.view.scaleMode, 'locked');
  assert.equal(restored.state.view.lockMinC, 28.5);
  assert.equal(restored.state.view.lockMaxC, 76.75);
  delete snapshot.savedSimulation.lockMinC;
  delete snapshot.savedSimulation.lockMaxC;
  restored.loadProject(snapshot);
  assert.equal(restored.state.view.lockMinC, 25);
  assert.equal(restored.state.view.lockMaxC, 125);
});
function rig(onIdentityChange = () => {}) {
  const store = new StateStore();
  const writes: any[] = [];
  const documents = new Map<string, string>();
  let actions: any;
  const ui = {
    show() {}, hide() {},
    edit: async (value: any) => ({ ...value, name:'sample', category:'A' }),
    confirmLeave: async () => 'cancel',
  };
  let draft: any = null;
  const panel = {
    getDraft: () => structuredClone(draft),
    restoreDraft(value: any) { draft = structuredClone(value); },
    isOpen: () => false, open() {},
  };
  let saveHook = async () => {};
  const library = createProjectLibrary({
    store, panel, onIdentityChange, thumbnail: () => undefined, notify() {}, recover() {}, onStatus() {},
    createUI(methods: any) { actions = methods; return ui; },
    load(raw: any) {
      store.loadProject(raw);
      panel.restoreDraft(raw?.workspace?.signal ?? null);
    },
    async request(op: string, data: any = {}) {
      if (op === 'list') return {items:[], categories:[]};
      if (op === 'get') return JSON.parse(documents.get(data.id)!);
      if (op === 'save') {
        writes.push(structuredClone(data));
        await saveHook();
        const { project, ...meta } = data;
        const item = {...meta, id:data.id ?? 'p-' + writes.length, revision:(data.revision ?? 0)+1};
        documents.set(item.id, JSON.stringify({ item, project }));
        return { item };
      }
      if (op === 'update') return {item:{...data, revision:data.revision + 1}};
      if (op === 'removeCategory' || op === 'trash') return {ok:true};
      throw Error(op);
    },
  });
  return {store, writes, panel, library, actions, ui, hook(fn: () => Promise<void>) {saveHook = fn;}};
}

test('thermal field cap and stale state survive JSON without retaining a previous field', () => {
  const store = new StateStore();
  store.setResult({t:[0],z:[[[5]]]}, new Float32Array([5,3]), {maxBoardC:30, totalP:1}, {});
  const small = store.projectSnapshot({includeSimulation:true, maxFieldBytes:8});
  assert.equal(projectSummary(small).status,'field');
  const reduced = store.projectSnapshot({includeSimulation:true, maxFieldBytes:7});
  assert.equal(projectSummary(reduced).status,'summary');
  assert.equal(reduced.savedSimulation.fieldOmittedReason, 'exceeded_size_cap');
  store.loadProject(reduced);
  assert.equal(store.state.result.fieldData, null);
  assert.equal(store.state.result.snapshotSummary.maxBoardC,30);
  store.markProjectDirty();
  assert.equal(projectSummary(store.projectSnapshot({includeSimulation:true})).status,'stale');
  assert.ok(!store.projectSnapshot().savedSimulation);
});

test('cold DC and ampacity restore with the last thermal result but no derived dense maps', () => {
  for (const action of ['dc','ampacity']) {
    const store = new StateStore();
    const fields = {J_A_mm2:'dense'}, network = {mask_bits_le:'mask'};
    const data = {fields,network,networks:[{fields,network,name:'VIN'}],copper_W:.33,
      ampacity: action === 'dc' ? undefined : {status:'bracketed',allowable_A:11.2}};
    store.setResult({t:[0],z:[[[5]]],electrical:data}, null, {maxBoardC:30}, {});
    store.setElectricalRuntime(action, data);
    const json = store.serializeProject({includeSimulation:true});
    assert.doesNotMatch(json,/dense|mask_bits_le/);
    const raw = JSON.parse(json);
    assert.equal(projectSummary(raw).allowableA, data.ampacity?.allowable_A);
    if (data.ampacity) {
      data.ampacity.status = 'undetermined';
      assert.equal(projectSummary(store.projectSnapshot({includeSimulation:true})).allowableA, undefined);
    }
    store.loadProject(raw);
    assert.equal(store.state.electricalRuntime.action, action);
    assert.equal(store.state.electricalRuntime.data.networks[0].name,'VIN');
    assert.equal(store.state.electricalRuntime.decodedMaps,null);
    assert.equal(store.state.result.data.electrical.copper_W,.33);
    assert.ok(!store.projectSnapshot().savedElectrical);
    store.loadProject(blankProject());
    assert.equal(store.state.electricalRuntime.data,null);
  }
});

test('a successful save-as and detachment rotate the project scope, normal saves do not', async () => {
  let changes = 0;
  const {library, actions} = rig(() => { changes++; });
  await library.save();
  await library.save();
  assert.equal(changes, 0);
  await library.save(true);
  assert.equal(changes, 1);
  await actions.trash({id:actions.currentId(), revision:1});
  assert.equal(changes, 2);
});

test('metadata edits do not stale results and JSON imports never inherit the library id', async () => {
  const {library,store,writes,actions,ui} = rig();
  store.setResult({t:[0]}, null, {maxBoardC:50}, {});
  const item = await library.save();
  assert.equal(library.dirty(),false);
  await actions.update(item,{name:'renamed',category:'B'});
  assert.equal(store.state.result.stale,false);
  assert.equal(library.dirty(),false);
  await library.save();
  assert.equal(writes[1].revision,2);
  assert.equal(writes[1].name,'renamed');
  store.markProjectDirty();
  assert.equal(await library.external(blankProject(),'import'),false);
  assert.equal(actions.currentId(),'p-1');
  ui.confirmLeave=async ()=>'discard';
  await library.external({...blankProject(),workspace:{version:1,id:'p-1'}},'open');
  assert.equal(actions.currentId(),undefined);
  await library.save();
  assert.ok(!('id' in writes.at(-1)));
  await actions.trash({id:actions.currentId(),revision:1});
  assert.equal(actions.currentId(),undefined);
});

test('an edit during save, a conflict, and a failed save-before-switch preserve unsaved input', async () => {
  const {library,store,actions,writes,ui,hook} = rig();
  hook(async () => {store.state.project.ambient=61; store.markProjectDirty();});
  await library.save();
  assert.equal(library.dirty(),true);
  assert.notEqual(writes[0].project.ambient,61);
  ui.confirmLeave=async ()=>'save';
  hook(async () => {throw Error('409');});
  await assert.rejects(library.external(blankProject(),'x'),/409/);
  assert.equal(store.state.project.ambient,61);
  assert.equal(library.dirty(),true);
  await actions.removeCategory('A');
  hook(async () => {});
  await library.save();
  assert.equal(writes.at(-1).revision,1);
  await library.save(true);
  assert.ok(!('id' in writes.at(-1)));
});

test('standalone SI is a real project, invalid SI is rejected before storing and switching', async () => {
  const {library,store,actions,panel,writes} = rig();
  await library.external(blankProject(),'new');
  panel.getDraft=() => ({version:1,wave:{frequency_kHz:'20'},ground:{},summary:'PWM',
    multi:{frequency:20,sources:[{name:'A'}], receivers:[{name:'B',couplings:[{}]}]}});
  panel.isOpen=()=>true;
  library.changed();
  await library.save();
  assert.deepEqual(writes[0].summary.types,['signal']);
  assert.equal(writes[0].summary.lastMode,'signal');
  assert.equal(writes[0].project.workspace.signal.wave.frequency_kHz,'20');
  assert.deepEqual(store.state.project.sources,[]);
  const invalid = {...blankProject(),workspace:{version:1,signal:{version:1}}};
  await assert.rejects(actions.importFile({text:async()=>JSON.stringify(invalid)}),/信号/);
  assert.equal(writes.length,1);
  assert.equal(actions.currentId(),'p-1');
});

test('thermal power table, actual lookup and PWM inputs survive library reload and JSON import without leaking', async () => {
  const {library, store, panel, actions, writes} = rig();
  const q1 = {kind:'power_table', enabled:true, tempNode:'Junction', tRef:25,
    powerTable:[[25,.1],[85,.18],[125,.29]]};
  const feedback = {Q1:{node:'Junction', temperature_C:105, power_W:.235, clamped:false}};
  const signal = {version:1, tab:'wave', wave:{frequency_kHz:'33', filter_enabled:true, filter_pF:'220'},
    ground:{}, multi:{frequency:33, sources:[{name:'PWM'}], receivers:[{name:'ADC', couplings:[{}]}]}};
  await library.create();
  const p = store.state.project;
  p.sources = [['Q1',1,10,5,2,2,.1]];
  p.packages = [{name:'Q1', stages:[[20,.05]]}];
  p.mode = 'load';
  p.nonlinear.enabled = true;
  p.nonlinear.powerModels.Q1 = structuredClone(q1);
  store.markProjectDirty();
  store.setResult({nonlinear_log:{table_feedback:structuredClone(feedback)}}, null,
    {maxBoardC:100.3, totalP:.235}, {});
  panel.restoreDraft(signal);
  library.changed();
  const saved = await library.save();
  assert.deepEqual(new Set(saved.summary.types),new Set(['thermal','signal']));
  assert.equal(saved.summary.status,'summary');
  const document = JSON.stringify(writes.at(-1).project);
  function checkRestored() {
    assert.equal(store.state.project.nonlinear.enabled,true);
    assert.deepEqual(store.state.project.packages,[{name:'Q1',stages:[[20,.05]]}]);
    assert.deepEqual(store.state.project.nonlinear.powerModels.Q1,q1);
    assert.deepEqual(store.state.result.data.nonlinear_log.table_feedback,feedback);
    assert.deepEqual(panel.getDraft(),signal);
    assert.equal(library.dirty(),false);
  }
  await library.create();
  const clean = library.snapshot(true);
  assert.deepEqual(clean.nonlinear.powerModels,{});
  assert.deepEqual(clean.packages,[]);
  assert.equal(clean.savedSimulation,undefined);
  assert.equal(clean.workspace.signal,undefined);
  assert.deepEqual(clean.workspace.types,['thermal']);
  await actions.open(saved);
  checkRestored();
  await actions.importFile({name:'mixed.json',text:async()=>document});
  checkRestored();
  assert.notEqual(actions.currentId(),saved.id);
  // The recovery snapshot keeps all inputs, but excludes previous solve data.
  const recovery = library.snapshot(false);
  assert.deepEqual(recovery.nonlinear.powerModels.Q1,q1);
  assert.deepEqual(recovery.workspace.signal,signal);
  assert.equal(recovery.savedSimulation,undefined);
});
