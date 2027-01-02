import test from 'node:test';
import assert from 'node:assert/strict';
import { inspectP3Table, mergeP3Tables, p3PowerFrame, validateP3Schedule } from './p3-power.js';
import { parseDelimitedRows, parseProfileFile } from './profile-import.js';
import { formatTimeLabel, independentThermalRequest, migrateProjectV061, pruneOrphanedSourceBindings, verificationRequest } from './physics-utils.js';
import { StateStore } from './state.js';

const sources = [['U1',1,2,2,1,1,0],['U2',2,3,3,1,1,7]];
const table = (s:string) => inspectP3Table({fileName:'loss.csv',rows:parseDelimitedRows(s)},sources);
const project = () => ({
  independent_pitch_mm:.6, files:[{},{}], mode:'load', runMode:'multistage', steps:4,
  sources:structuredClone(sources),
  multistage:[{t:0,powers:{U1:1,U2:0}},{t:1,powers:{U1:0,U2:0}}],
});

test('P3 joins reversed files at all physical edges with left holds and no end-marker energy', async () => {
  const txt = new TextEncoder().encode('time_ms\tU2(mW)\n0\t0\n500\t1000\n700\t0\n1000\t9000');
  const a = inspectP3Table(await parseProfileFile(txt,'loss.txt',{textOnly:true}),sources);
  const b = table('U1(W),time_s\n1,0\n0,0.7\n8,1');
  const {schedule,energyJ,count,appliedPeakW} = mergeP3Tables([a,b],sources,4);
  assert.deepEqual(schedule, [
    {t:0,powers:{U1:1,U2:0}}, {t:.5,powers:{U1:1,U2:1}},
    {t:.7,powers:{U1:0,U2:0}}, {t:1,powers:{U1:8,U2:9}},
  ]);
  assert.equal(count,12);
  assert.ok(Math.abs(energyJ-.9)<1e-14);
  assert.equal(appliedPeakW,2);
  assert.ok(independentThermalRequest({...project(),multistage:schedule},true));
  await assert.rejects(parseProfileFile(new Uint8Array([80,75,3,4]),'file.csv',{textOnly:true}));
  for (const text of ['time_s,U1(W)\n0,1"2\n1,0','time_s,U1(W)\n0,"12\n1,0'])
    await assert.rejects(parseProfileFile(new TextEncoder().encode(text),'file.csv',{textOnly:true}),/引号/);
});

test('P3 preserves sub-microsecond power edges and requires explicit units and source choices', () => {
  const input = table('0,0,0\n0,0.000004,1000\n0,1,0');
  assert.throws(() => mergeP3Tables([input],sources,4),/时间/);
  const [b,t,a] = input.columns;
  t.role = 'time';
  t.unit = 'us';
  b.role='1';
  b.unit='W';
  a.role='0';
  assert.throws(() => mergeP3Tables([input],sources,4),/单位/);
  a.unit='mW';
  const {schedule,energyJ} = mergeP3Tables([input],sources,4);
  assert.equal(schedule[1].t,4e-12);
  assert.equal(schedule[1].powers.U1,1);
  assert.equal(energyJ,1e-6-4e-12);
  assert.equal(formatTimeLabel(4e-12),'0.004 ns');
  assert.equal(formatTimeLabel(9e-6),'9 µs');
  assert.throws(() => validateP3Schedule(schedule,sources,5),/1 ps/);
});

test('P3 rejects V/I, invalid units, missing sources, extrapolation, malformed and nonphysical rows', () => {
  for (const h of ['V(out)','I(Q3)','voltage','Current','电流','倍率','U1_V','U1(A)','U1(MW)','U1[mA]'])
    assert.throws(() => table('time_s,'+h+'\n0,1\n1,2'),/不支持/);
  const a=table('time_s,U1(W)\n0,1\n1,2');
  assert.throws(() => mergeP3Tables([a],sources,4),/缺少/);
  assert.throws(() => mergeP3Tables([a,a],sources,4),/重复/);
  assert.throws(() => mergeP3Tables([a,table('time_s,U2(W)\n0,1\n2,2')],sources,4),/外推/);
  for (const rows of ['1,1,1\n2,1,1','0,1,1\n0,1,1','0,1,1\n2,0,1\n1,2,1','0,1,1\n1,1,',
    '0,1,1\n1,1,1e999','0,1,1\n1,NaN,0','0,-1,0\n1,0,0','0,1,0\n1,0,1001',
    '0,1,0\n1,0x10,0','0,1,0\n100001,1,0','0,1,0\n1,1,1\n1.000000000001,0,0'])
    assert.throws(() => mergeP3Tables([table('t(s),U1(W),U2(W)\n'+rows)],sources,4));
});

test('P3 never thins input to the solver budget or submits a conventional FVM verification', () => {
  const rows = Array.from({length:151},(_,i) => ({t:i,powers:{U1:1,U2:0}}));
  assert.equal(validateP3Schedule(rows,sources,4),600);
  for (const steps of [3,4.5,5,61]) assert.throws(() => validateP3Schedule(rows,sources,steps));
  for (const kind of ['steps','mesh']) {
    assert.throws(() => verificationRequest(project(),{independent_thermal:{active:true}},kind),/P3/);
    assert.throws(() => verificationRequest({independent_thermal:{}},{},kind),/P3/);
  }
});

test('P3 open/save retains incomplete drafts for repair without injecting nominal power or examples', () => {
  for (const multistage of [undefined, [], [{}], [null], [{t:0,powers:{}}],
    [{t:0,powers:{U1:1}},{t:1,powers:{U1:0}}]]) {
    const store = new StateStore();
    store.loadProject({...project(),multistage});
    const saved = JSON.parse(JSON.stringify(store.projectSnapshot()));
    const p = migrateProjectV061(saved);
    assert.deepEqual(p.multistage, multistage?.map(x => x ?? {}) ?? []);
    assert.throws(() => independentThermalRequest(p,true),/P3/);
  }
  const valid = project();
  assert.deepEqual(migrateProjectV061(valid).multistage,valid.multistage);
  const absent = migrateProjectV061({...project(),sources:undefined});
  assert.deepEqual(absent.sources,[]);
  assert.throws(() => independentThermalRequest(absent,true),/P3/);
  assert.ok(migrateProjectV061({multistage:[]}).multistage.length >= 2);
});

test('P3 source addition does not energize a cooling interval and renames carry only recorded watts', () => {
  const p=project();
  p.sources.push(['U3',1,6,5,1,1,3]);
  pruneOrphanedSourceBindings(p);
  p.sources[2][0]='Q2';
  p.sources[0][0]='Q1';
  pruneOrphanedSourceBindings(p,{U1:'Q1',U3:'Q2'});
  assert.deepEqual(p.multistage,[{t:0,powers:{Q1:1,U2:0}},{t:1,powers:{Q1:0,U2:0}}]);
  assert.throws(() => independentThermalRequest(p,true),/热源名称/);
});

test('P3 frame zero is the mean reference, missing steps never display a replacement or nominal value', () => {
  const schedule={names:['U1','U2'],mean_W:[.5,.25],steps:[{source_W:[1,1]},{source_W:[0,0]}]};
  assert.equal(p3PowerFrame(schedule,0)?.total,.75);
  assert.equal(p3PowerFrame(schedule,1)?.total,2);
  assert.equal(p3PowerFrame(schedule,2)?.total,0);
  assert.equal(p3PowerFrame(schedule,3)?.total,null);
  assert.equal(p3PowerFrame(undefined,1),null);
});
