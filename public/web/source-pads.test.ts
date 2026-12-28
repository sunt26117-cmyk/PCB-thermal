import assert from 'node:assert/strict';
import test from 'node:test';
import { StateStore } from './state.js';
import { makePadGroup, restorePadChoices, validatePackagePaths } from './source-pads.js';
import { pruneOrphanedSourceBindings, migrateProjectV061 } from './physics-utils.js';

const pads = [[11,7,4,2],[14,7,2,2],[27,6,1,1]];
const make = (weights, manual = false) => makePadGroup(pads, weights, manual,30,20);

test('source envelope excludes unconfirmed pads and preserves absolute coordinates', () => {
  const group = make([1,1,null]);
  assert.deepEqual(group.region,[12,7,6,2]);
  assert.deepEqual(group.pads,[{dx:-1,dy:0,w:4,h:2},{dx:2,dy:0,w:2,h:2}]);
  assert.deepEqual([...group.shares.values()],[2/3,1/3]);
  assert.deepEqual(make([null,1,null]).region,[14,7,2,2]);
  assert.throws(()=>make([null,null,null]),/勾选/);
});

test('relative weights exclude zero, reject invalid geometry and rematch by position after reorder', () => {
  const group = make([3,1,0],true);
  const source = ['Q1',1,...group.region,9];
  assert.equal(group.pads.length,2);
  assert.deepEqual([...group.shares.values()],[0.75,0.25]);
  assert.deepEqual(restorePadChoices(pads.toReversed(),source,group.pads),[null,1,3]);
  assert.equal(restorePadChoices(pads.slice(1),source,group.pads),null);
  for (const invalid of [-1,NaN,Infinity]) assert.throws(()=>make([1,invalid,0],true),/非负/);
  assert.throws(()=>make([0,0,0],true),/大于/);
  assert.throws(()=>makePadGroup([pads[0],pads[0]],[1,1],false,30,20),/重叠/);
  assert.throws(()=>makePadGroup(pads,[1,1,1],false,15,20),/板框/);
});

test('saved source bindings follow rename, remove, undo and redo without crossing projects', () => {
  const store = new StateStore();
  let p = store.state.project;
  const group = make([2,3,null],true);
  p.sources = [['Q7',1,...group.region,4]];
  p.sourcePads = {Q7:group.pads};
  p.sourcePadRefs = {Q7:'Q7'};
  p.sources[0][0] = 'Motor';
  pruneOrphanedSourceBindings(p,{Q7:'Motor'});
  store.loadProject(JSON.parse(store.serializeProject()));
  p = store.state.project;
  assert.deepEqual(p.sourcePads,{Motor:group.pads});
  assert.deepEqual(p.sourcePadRefs,{Motor:'Q7'});
  store.pushUndo();
  p.sources = [];
  pruneOrphanedSourceBindings(p);
  assert.deepEqual(p.sourcePads,{});
  assert.deepEqual(p.sourcePadRefs,{});
  store.undo();
  assert.deepEqual(p.sourcePads.Motor,group.pads);
  store.redo();
  assert.deepEqual(p.sourcePads,{});
  store.loadProject(null);
  assert.equal(store.undo(),false);
  assert.deepEqual(migrateProjectV061({sources:[]}).sourcePads,{});
});

test('named heat paths normalize independently and survive project save and undo', () => {
  const group = makePadGroup(pads, [3,1,7], true, 30, 20, ['D','D','S']);
  assert.deepEqual(group.pads.map(pad => pad.path), ['D','D','S']);
  assert.deepEqual([...group.shares.values()], [0.75,0.25,1]);
  const store = new StateStore();
  let p = store.state.project;
  p.sources = [['Q7',1,...group.region,4]];
  p.sourcePads = {Q7:group.pads};
  p.packagePaths = {Q7:{junction_J_K:0.03,paths:{D:{r_K_W:0.9,stages:[[0.4,0.8]]},S:{r_K_W:2}}}};
  const model = p.packagePaths.Q7;
  const savedPaths = [];
  assert.deepEqual(restorePadChoices(pads.toReversed(),p.sources[0],group.pads,savedPaths),[7,1,3]);
  assert.deepEqual(savedPaths,['S','D','D']);
  store.loadProject(JSON.parse(store.serializeProject()));
  p = store.state.project;
  assert.deepEqual(p.packagePaths.Q7,model);
  store.pushUndo();
  p.sources[0][0] = 'Motor';
  pruneOrphanedSourceBindings(p,{Q7:'Motor'});
  assert.deepEqual(p.packagePaths,{Motor:model});
  assert.equal(store.undo(),true);
  assert.deepEqual(p.packagePaths,{Q7:model});
  assert.equal(store.redo(),true);
  assert.deepEqual(p.packagePaths,{Motor:model});
  p.sources.length = 0;
  pruneOrphanedSourceBindings(p);
  assert.deepEqual(p.packagePaths,{});
});

test('rejects invalid heat paths and coexistence with a single-path ladder', () => {
  const group = makePadGroup(pads,[1,1,null],false,30,20,['D','S','']);
  const valid = {
    sources: [['Q1',1,...group.region,4]],
    sourcePads: {Q1:group.pads},
    packagePaths: {Q1:{junction_J_K:0.03,paths:{D:{r_K_W:1},S:{r_K_W:2}}}},
  };
  assert.deepEqual(validatePackagePaths(valid),valid.packagePaths);
  const bad = (change, error) => {
    const input = structuredClone(valid);
    change(input);
    assert.throws(() => validatePackagePaths(input),error);
  };
  bad(p=>p.packages=[{name:'Q1',stages:[[1,1]]}],/不能同时/);
  bad(p=>delete p.packagePaths.Q1.paths.S,/已定义/);
  bad(p=>p.packagePaths.Q1.paths.Extra={r_K_W:1},/至少一个/);
  bad(p=>p.packagePaths.Q1.junction_J_K=0,/结热容/);
  bad(p=>p.packagePaths.Q1.paths.S.r_K_W=NaN,/热阻/);
  bad(p=>p.packagePaths.Q1.paths.S.stages=Array(12).fill([1,1]),/最多 11 级/);
  bad(p=>delete p.packagePaths,/缺少多端/);
  bad(p=>p.sourcePads.Q1[1].weight=-2,/权重无效/);
  assert.throws(() => makePadGroup(pads,[1,1,null],false,30,20,['D','9_invalid','']),/路径名/);
});
