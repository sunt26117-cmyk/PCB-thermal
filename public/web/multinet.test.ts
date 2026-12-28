import assert from 'node:assert/strict';
import test from 'node:test';
import { StateStore } from './state.js';
import { createDefaultElectrical, normalizeElectrical, buildElectricalPayload, buildElectricalCsv,
  revalidateElectricalPorts } from './electrical-utils.js';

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
