import test from 'node:test';
import assert from 'node:assert/strict';
import { StateStore } from './state.js';
import { projectSummary } from './project-library.js';

function electric() {
  const pack = (values: number[]) => Buffer.from(Float32Array.from(values).buffer).toString('base64');
  return {
    network: {shape:[1,2,2], pitch_mm:.125, origin_mm:[-1,3], mask_bits_le:'DQ=='},
    fields: {J_A_mm2:pack([12.5,0,-.25]), drop_mV:pack([-3.25,8,1]), copper_W:pack([0,.3,.1])},
  };
}

test('manual save above 24 MiB is lossless including offsets, signed zero and NaN bits', async () => {
  const store = new StateStore();
  const size = 7*4*512*512;
  const t = new Float32Array(size+2).subarray(1,-1);
  const words = new Uint32Array(t.buffer,t.byteOffset,t.length);
  words.set([0x7fc01234,0x80000000,0x3f800001]); t[size-1] = 175.125;
  const data = {electrical:electric(),auto_hybrid:{windows:[{thermal:{temperature_C:[[56.4]]}}]}};
  store.setResult(data,t,{},{});
  const snap = JSON.parse(JSON.stringify(await store.archiveProject()));
  assert.equal(projectSummary(snap).status,'field');
  assert.equal(snap.savedSimulation.temperatureGzip.bytes,28*1024**2);
  assert.ok(snap.savedSimulation.temperatureGzip.gzip.length < t.byteLength);
  assert.ok(!snap.savedSimulation.fieldDataB64 && !snap.savedSimulation.data.auto_hybrid);
  const other = new StateStore();
  await other.loadArchive(snap);
  assert.deepEqual(new Uint32Array(other.state.result.fieldData.buffer),words);
  assert.deepEqual(other.state.result.data.auto_hybrid,data.auto_hybrid);
  assert.deepEqual(other.state.result.data.electrical,electric());
  assert.deepEqual(other.state.electricalRuntime.decodedMaps.J_A_mm2.data,Float32Array.of(12.5,NaN,0,-.25));
  assert.deepEqual(other.state.electricalRuntime.decodedMaps.drop_mV.data,Float32Array.of(-3.25,NaN,8,1));
  const second = new StateStore();
  await second.loadArchive(await other.archiveProject());
  assert.deepEqual(second.state.result.data.electrical,electric());
});

test('DC and ampacity save original sparse maps, never an unrelated preview or stale overlay', async () => {
  for (const action of ['dc','ampacity']) {
    const store=new StateStore();
    store.setElectricalRuntime(action,electric());
    store.setElectricalRuntime('pick',{}, {pixel_count:200});
    const doc=await store.archiveProject();
    assert.equal(projectSummary(doc).status,'field');
    const other=new StateStore();
    await other.loadArchive(JSON.parse(JSON.stringify(doc)));
    assert.equal(other.state.electricalRuntime.decodedMaps.pixel_count,3);
    assert.deepEqual(other.state.electricalRuntime.data,electric());
    assert.equal(other.state.electricalRuntime.networkHighlight,null);
    other.markProjectDirty();
    await store.loadArchive(await other.archiveProject());
    assert.equal(store.state.electricalRuntime.decodedMaps,null);
    assert.equal(store.state.electricalRuntime.stale,true);
  }
});

test('rejected archives leave current project intact, legacy Base64 still opens', async () => {
  const store=new StateStore();
  store.setResult({electrical:electric()},Float32Array.of(.25),{},{});
  const old=store.projectSnapshot({includeSimulation:true});
  const next=await store.archiveProject();
  const prior=store.state.result;
  for (const key of ['temperatureGzip','mapsGzip']) {
    const copy=structuredClone(next).savedSimulation;
    if (key==='temperatureGzip') copy.temperatureGzip.gzip='AAAA';
    else copy.mapsGzip.network.shape=[100,100000,100000];
    await assert.rejects(store.loadArchive({savedSimulation:copy}));
    assert.equal(store.state.result,prior);
  }
  await store.loadArchive(old);
  assert.deepEqual(store.state.result.fieldData,Float32Array.of(.25));
});

test('temperature slices must fit the archive before any project is replaced', async () => {
  const store = new StateStore();
  const meta = {moments:1, cases:1, layers:1, ny:2, nx:2};
  store.setResult({fields_meta:meta}, new Float32Array(4), {}, {});
  const prior = store.state.result;
  const doc = await store.archiveProject();
  for (const edit of [
    {fields_meta:{...meta,nx:3}},
    {fields_meta:{...meta,ny:0}},
    {window_fields_meta:[{...meta,offset_floats:4}]},
    {submodel_fields_meta:{...meta,offset_floats:-1}},
  ]) {
    const bad = structuredClone(doc);
    Object.assign(bad.savedSimulation.data,edit);
    await assert.rejects(store.loadArchive(bad), /云图/);
    assert.equal(store.state.result,prior);
  }
});
