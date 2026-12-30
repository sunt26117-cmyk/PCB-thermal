import assert from 'node:assert/strict';
import test from 'node:test';
import { StateStore } from './state.js';
import { createDefaultElectrical, normalizeElectrical, buildElectricalPayload, buildElectricalCsv,
  revalidateElectricalPorts, networkCurrent, setReturnMode } from './electrical-utils.js';
import { parseCurrentTable } from './current-table.js';

function project() {
  const port = (role, via_index) => ({ role, via_index, layer: 1 });
  const electrical = { ...createDefaultElectrical(), enabled: true, current_A: 12,
    ports: [port('in',0),port('out',1)], additional_networks: [
      { name:'  电源 B ', current_A: 4, return_mode:'split',
        ports:[port('out',3),port('in',2),port('out',4)] },
    ] };
  return { layers: 2, electrical };
}

test('independent DC/coupled currents and split returns, preview only the active network', () => {
  const p = project();
  for (const action of ['coupled','dc']) {
    const payload = buildElectricalPayload(p, action, null, 1);
    assert.equal(payload.current_A,12);
    assert.deepEqual(payload.ports.map(x => x.via_index), [0,1]);
    const net = payload.additional_networks[0];
    assert.equal(net.name,'电源 B');
    assert.equal(net.current_A,4);
    assert.deepEqual(net.ports.map(x => x.via_index), [2,3,4]);
    assert.deepEqual(net.ports.slice(1).map(x => x.share), [0.5,0.5]);
  }
  const preview = buildElectricalPayload(p,'pick',null,1);
  assert.equal(preview.current_A,4);
  assert.equal(preview.additional_networks,undefined);
  assert.deepEqual(preview.ports.map(x=>x.via_index),[3,2,4]);
  assert.throws(()=>buildElectricalPayload(p,'ampacity'),/多网络/);
  p.electrical.additional_networks[0].ports = [];
  assert.throws(()=>buildElectricalPayload(p,'dc'),/电源 B/);
});

test('unique network names, max 8, legacy load, and geometry invalidation', () => {
  const {electrical} = project();
  const extra = electrical.additional_networks[0];
  assert.deepEqual(normalizeElectrical({}).additional_networks,[]);
  assert.throws(()=>normalizeElectrical({ additional_networks:[extra,extra] }),/重复/);
  assert.throws(()=>normalizeElectrical({ additional_networks:[{...extra,name:' 主网络 '}] }),/重复/);
  assert.throws(()=>normalizeElectrical({ additional_networks:Array(8).fill(extra) }),/最多/);
  assert.equal(revalidateElectricalPorts(electrical,{viasChanged:true}).removedCount,5);
  assert.deepEqual(extra.ports,[]);
  revalidateElectricalPorts(electrical,{clearAll:true});
  assert.deepEqual(electrical.additional_networks,[]);
});

test('independent profiles, explicit reference currents and joint search survive save and undo', () => {
  const p:any = {...project(), runMode:'pulse', heat:.35};
  const el = p.electrical;
  el.current_profile = [{time_s:0, scale:.5}, {time_s:.1, scale:0}];
  const b = el.additional_networks[0];
  b.current_profile = [{time_s:0, scale:0}, {time_s:.12, scale:1}];
  el.search.fixed_ratio = true;
  const store = new StateStore();
  Object.assign(store.state.project,p);
  store.pushUndo();
  el.current_profile = [];
  store.undo();
  const restored = store.state.project.electrical;
  assert.equal(restored.current_profile.length,2);
  restored.search.fixed_ratio = true;
  store.loadProject(JSON.parse(store.serializeProject()));
  const payload = buildElectricalPayload(store.state.project,'ampacity');
  assert.equal(payload.search.fixed_ratio,true);
  assert.equal(payload.current_profile[0].scale,.5);
  assert.deepEqual(payload.additional_networks[0].current_profile,b.current_profile);
  assert.equal(buildElectricalPayload(p,'pick',null,1).current_profile,undefined);
  assert.throws(()=>buildElectricalPayload(p,'dc'),/单脉冲/);
  assert.throws(()=>buildElectricalPayload({...p,runMode:'steady'},'coupled'),/单脉冲/);
  const data = {ampacity:{fixed_ratio:true,networks:[
    {name:'=B',rated_A:4,ratio:1/3,lower_A:3,upper_A:4,allowable_A:3,current_profile:b.current_profile}]}};
  assert.match(buildElectricalCsv(data),/\[FixedRatioAmpacity\]/);
  assert.match(buildElectricalCsv(data),/\[CurrentProfiles\]/);
  assert.match(buildElectricalCsv(data),/'=B/);
});

test('joint search rejects implicit ratios, malformed or out-of-window schedules', () => {
  const p:any = {...project(), runMode:'pulse', heat:1};
  const el = p.electrical;
  el.search.fixed_ratio = 'true';
  assert.throws(()=>buildElectricalPayload(p,'ampacity'),/固定比例/);
  el.search.fixed_ratio = true;
  delete el.current_A;
  assert.throws(()=>buildElectricalPayload(p,'ampacity'),/标称/);
  el.current_A = 1;
  for (const points of [[[0,0]], [[0,2]], [[.1,1]], [[0,1],[1,0]], [[0,1],[.2,0],[.2,1]], [[0,1],[1e-14,0]]]) {
    el.current_profile = points.map(([time_s,scale]) => ({time_s,scale}));
    assert.throws(()=>buildElectricalPayload(p,'ampacity'),/关断|倍率|递增|过密/);
  }
  el.current_profile = Array.from({length:17},(_,i) => ({time_s:i/100,scale:1}));
  el.additional_networks[0].current_profile = [{time_s:0,scale:1},{time_s:.25,scale:0}];
  assert.throws(()=>buildElectricalPayload(p,'coupled'),/合计/);
});

test('project round trip, undo, saved coupled snapshot, stale flag, and network CSV', () => {
  const store = new StateStore();
  store.state.project.electrical = project().electrical;
  store.pushUndo();
  store.state.project.electrical.additional_networks = [];
  store.undo();
  assert.equal(store.state.project.electrical.additional_networks.length,1);
  const electrical = {networks: [{name:'电源 B',current_A:4,copper_W:0.25,ports:[{name:'=OUT'}]}],
    vias:[{via_index:7,network_name:'电源 B',segment_W:[0.125],barrel_mid_C:[32.5678]}]};
  store.setResult({electrical},null,{},{});
  const saved = JSON.parse(store.serializeProject({includeSimulation:true}));
  store.loadProject(saved);
  assert.equal(store.state.project.electrical.additional_networks[0].name,'电源 B');
  assert.deepEqual(store.state.electricalRuntime.data,electrical);
  assert.equal(store.state.electricalRuntime.stale,false);
  saved.savedSimulation.stale=true;
  store.loadProject(saved);
  assert.equal(store.state.electricalRuntime.stale,true);
  const csv=buildElectricalCsv(electrical);
  assert.match(csv,/\[Networks\]/);
  assert.match(csv,/'=OUT/);
  assert.match(csv,/电源 B.*32\.5678.*0\.125/);
});

test('blank current survives saving and allows copper selection but no electrical solve', () => {
  const store = new StateStore();
  const el = createDefaultElectrical();
  assert.equal(el.current_A, null);
  store.state.project.electrical = { ...el, enabled: true, ports: project().electrical.ports };
  store.loadProject(JSON.parse(store.serializeProject()));
  const p = store.state.project;
  assert.equal(p.electrical.current_A, null);
  const pick = buildElectricalPayload(p, 'pick');
  assert.equal(pick.current_A, null);
  assert.deepEqual(pick.ports.map(port => port.via_index), [0, 1]);
  for (const action of ['dc', 'coupled', 'ampacity'])
    assert.throws(() => buildElectricalPayload(p, action), /标称电流/);
});

test('legacy decimal current and occupied network names migrate without overwriting user names', () => {
  const store = new StateStore();
  const p = JSON.parse(store.serializeProject());
  const { electrical } = project();
  p.electrical = { ports: electrical.ports, enabled: true, current_A: '20',
    additional_networks: [{ ...electrical.additional_networks[0], name: ' 网络 1 ' }] };
  store.loadProject(p);
  const el = store.state.project.electrical;
  assert.equal(el.current_A, 20);
  assert.equal(el.name, '网络 2');
  assert.equal(el.additional_networks[0].name, '网络 1');
  assert.throws(() => normalizeElectrical({ ...el, name: ' 网络 1 ' }), /重复/);
  el.name = '电机母线';
  store.loadProject(JSON.parse(store.serializeProject()));
  const request = buildElectricalPayload(store.state.project, 'dc');
  assert.equal(request.name, '电机母线');
  assert.equal(request.current_A, 20);
  assert.equal(request.additional_networks[0].name, '网络 1');
});

function commonInlet() {
  const store = new StateStore();
  const { electrical } = project();
  Object.assign(store.state.project, { runMode: 'pulse', heat: 1 });
  store.state.project.electrical = { ...electrical, name: '母线', return_mode: 'amps',
    current_A: 99, additional_networks: [], ports: [
      { role: 'out', layer: 1, via_index: 1, outlet_A: 3, share: .5 },
      { role: 'in', layer: 1, via_index: 0 },
      { role: 'out', layer: 1, via_index: 2, outlet_A: 7, share: .5 },
    ] };
  return store;
}

test('outlet amps override stale totals and shares, preserving 3:7 through mode changes and history', () => {
  const store = commonInlet();
  const p = store.state.project, el = p.electrical;
  assert.equal(networkCurrent(el), 10);
  for (const action of ['dc', 'coupled', 'ampacity']) {
    const req = buildElectricalPayload(p, action);
    assert.equal(req.current_A, 10);
    assert.equal(req.return_mode, 'split');
    assert.deepEqual(req.ports.map(port => port.via_index), [0, 1, 2]);
    assert.deepEqual(req.ports.slice(1).map(port => port.share), [.3, .7]);
    assert.equal(req.additional_networks, undefined);
  }
  store.pushUndo();
  setReturnMode(el, 'split');
  el.name = '脉冲母线';
  Object.assign(el, parseCurrentTable('0,0\n0.1,12\n0.4,3\n0.8,0', p.heat));
  store.undo();
  assert.equal(p.electrical.name, '母线');
  assert.equal(p.electrical.return_mode, 'amps');
  assert.equal(networkCurrent(p.electrical), 10);
  assert.equal(p.electrical.current_profile, undefined);
  store.redo();
  assert.equal(p.electrical.name, '脉冲母线');
  assert.equal(p.electrical.return_mode, 'split');
  assert.equal(networkCurrent(p.electrical), 12);
  store.loadProject(JSON.parse(store.serializeProject()));
  const req = buildElectricalPayload(store.state.project, 'coupled');
  assert.deepEqual(req.ports.slice(1).map(port => port.share), [.3, .7]);
  assert.deepEqual(req.current_profile.map(row => row.scale), [0, 1, .25, 0]);
});

test('a missing outlet current permits preview only and cannot silently become an equal split', () => {
  const p = commonInlet().state.project, el = p.electrical;
  delete el.ports[2].outlet_A;
  assert.equal(networkCurrent(el), null);
  assert.equal(buildElectricalPayload(p, 'pick').current_A, null);
  for (const action of ['dc', 'coupled', 'ampacity'])
    assert.throws(() => buildElectricalPayload(p, action), /出口电流/);
  const before = structuredClone(el);
  assert.throws(() => setReturnMode(el, 'split'), /出口电流/);
  assert.deepEqual(el, before);
});

test('one network supports a pulse table and CSV recovers absolute amps even after final shutoff', () => {
  const p = commonInlet().state.project, el = p.electrical;
  setReturnMode(el, 'split');
  assert.equal(el.current_A, 10);
  Object.assign(el, parseCurrentTable('time_s,current_A\n0,0\n0.1,8\n0.25,2\n0.5,0', p.heat));
  assert.throws(() => setReturnMode(el, 'amps'), /电流表/);
  assert.throws(() => buildElectricalPayload(p, 'dc'), /单脉冲/);
  assert.throws(() => buildElectricalPayload({ ...p, runMode: 'steady' }, 'coupled'), /单脉冲/);
  assert.equal(buildElectricalPayload(p, 'pick').current_profile, undefined);
  const req = buildElectricalPayload(p, 'coupled');
  assert.equal(req.current_A, 8);
  assert.deepEqual(buildElectricalPayload(p, 'ampacity').current_profile, req.current_profile);
  const csv = buildElectricalCsv({ name: req.name, rated_A: req.current_A, current_A: 0,
    sample_s: 1, current_profile: req.current_profile });
  assert.match(csv, /\[CurrentProfiles\]/);
  assert.deepEqual(csv.split('\r\n').filter(row => row.startsWith('"profile"')), [
    '"profile","母线",8,0,0,1,0',
    '"profile","母线",8,0.1,1,1,8',
    '"profile","母线",8,0.25,0.25,1,2',
    '"profile","母线",8,0.5,0,1,0',
  ]);
});
