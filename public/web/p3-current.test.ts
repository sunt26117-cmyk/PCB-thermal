import test from 'node:test';
import assert from 'node:assert/strict';
import { currentTerminals, buildElectricalPayload, createDefaultElectrical, revalidateElectricalPorts } from './electrical-utils.js';
import { meshInputKey, StateStore } from './state.js';
import { parseDelimitedRows } from './profile-import.js';
import { mapCurrentRows, inspectCurrentRows, checkCurrentSteps } from './p3-current.js';
import { p3DcRequest, p3FeedbackLines } from './p3-feedback.js';
import { independentThermalRequest } from './physics-utils.js';

function board():any {
  const port = (role:string,x_mm:number,layer=1) => ({role,layer,x_mm,y_mm:4,w_mm:1,h_mm:1});
  return {
    independent_pitch_mm:.6, independent_dc:true, mode:'load', runMode:'pulse', cool:0, heat:1, steps:4,
    layers:2, files:[{},{}], sources:[], probes:[['T',1,3,4,2,2]], nonlinear:{enabled:true},
    electrical:{...createDefaultElectrical(), name:'A',
      ports:[port('out',8),port('in',1)],
      additional_networks:[{name:'B',current_A:2,return_mode:'split',
        ports:[port('out',9,2),port('in',1,2),port('out',6,2)]}]},
  };
}
const table = (text:string) => inspectCurrentRows(parseDelimitedRows(text,true));
const col = (index:number,unit:string) => ({index,unit});
const text = 'I(R1)\ttime\tV(x)\n-6\t0\t4\n6\t1\t5';
const choices = [col(1,'s'),col(0,'A')];
function drive(p:any) {
  p.electrical.p3_current=mapCurrentRows(p,currentTerminals(p,0),table(text),'total','linear',choices);
}

test('P3 signed I(t) uses explicit LTspice columns, requires physical units and never binds voltage',()=>{
  const p=board(), net=currentTerminals(p,0);
  const convert = (s:string,m=choices) => mapCurrentRows(p,net,table(s),'total','linear',m).waveform.points;
  assert.deepEqual(convert(text),[[0,-6],[1,6]]);
  assert.deepEqual(convert('I(mA),time_us\n-6000,0\n100,700000\n6000,1000000',[col(1,'us'),col(0,'mA')]),
    [[0,-6],[.7,.1],[1,6]]);
  assert.deepEqual(convert('0 0\n0 1'),[[0,0],[1,0]]);
  assert.throws(()=>convert(text,[col(1,'s'),col(2,'A')]));
  assert.throws(()=>convert(text,[col(1,''),col(0,'A')]));
  assert.throws(()=>convert(text,[col(1,'s'),col(0,'')]));
  assert.throws(()=>convert('I(mA),time_s\n1,0\n2,1'));
  for (const h of ['V(R1)','I[uA]','I(kA)','Q1(W)','voltage','t_A','power_A','I_V','V(IN)_A','电压(A)'])
    assert.throws(()=>convert(h+',time_s\n1,0\n2,1'),h);
  for (const s of ['-1 .1\n1 1','1 0\n2 .5\n2 .4\n0 1','0 0\n0 0\n0 1','1 0\n1 .99','1 0\n1 1.01',
    '1 0\n1.1e6 1','1 0\n-1e-10 1','1 0\n1e-999 1','1 0\nInfinity 1','1 0\nNaN 1','1 0\n0','1 0'])
    assert.throws(()=>convert(s),s);
});

test('P3 current binding follows canonical physical terminals and preserves legacy settings, undo, mesh and save',()=>{
  const p=board(), key=meshInputKey(p);
  drive(p);
  assert.equal(meshInputKey(p),key);
  const dc=p3DcRequest(p);
  assert.equal(dc.ports[0].x_mm,1);
  assert.equal(dc.current_A,undefined);
  assert.equal(dc.additional_networks[0].current_A,2);
  assert.deepEqual(Object.keys(dc.waveform).sort(),['interpolation','mode','points']);
  assert.throws(()=>buildElectricalPayload(p,'dc'),/标称/);
  p.electrical.current_A=3;
  assert.equal(buildElectricalPayload(p,'dc').current_A,3);
  assert.ok(!JSON.stringify(buildElectricalPayload(p,'dc')).includes('waveform'));
  const store=new StateStore();
  store.loadProject(p);
  const copy=new StateStore();
  copy.loadProject(JSON.parse(store.serializeProject()));
  assert.deepEqual(p3DcRequest(copy.state.project),dc);
  copy.pushUndo();
  delete copy.state.project.electrical.p3_current;
  copy.undo();
  assert.deepEqual(p3DcRequest(copy.state.project),dc);
  p.electrical.p3_current.waveform.points[1][1]=77;
  assert.equal(dc.waveform.points[1][1],6);
  for (const patch of [{p3_direction:'reverse'},{p3_direction:'off'},{name:'C'},
      {return_mode:'split'},{current_profile:[{time_s:0,scale:1}]}]) {
    assert.throws(()=>p3DcRequest({...p,electrical:{...p.electrical,...patch}}));
  }
  p.electrical.ports[1].x_mm+=.01;
  assert.throws(()=>p3DcRequest(p),/重新导入/);
  revalidateElectricalPorts(p.electrical,{clearAll:true});
  assert.equal(p.electrical.p3_current,undefined);
});

test('P3 split ports enforce KCL, disallow duplicate mapping and reject changed return geometry',()=>{
  const p=board(), net=currentTerminals(p,1);
  drive(p);
  const s='time_ms,IN_A,OUT2_A,OUT1_mA\n0,0,2,-2000\n300,-3,1,2000\n1000,0,0,0';
  const mapping=[col(0,'ms'),col(1,'A'),col(3,'mA'),col(2,'A')];
  const convert=(raw=s,m=mapping)=>mapCurrentRows(p,net,table(raw),'ports','left_hold',m);
  assert.throws(()=>convert(s.replace('-2000','-1999')),/KCL/);
  assert.throws(()=>convert(s,[...mapping.slice(0,3),mapping[2]]),/同一列/);
  assert.throws(()=>mapCurrentRows(p,{...net,return_mode:'shared'},table(s),'ports','left_hold',mapping));
  const n=p.electrical.additional_networks[0];
  n.p3_current=convert();
  const dc=p3DcRequest(p).additional_networks[0];
  assert.deepEqual(dc.waveform.points,[[0,0,-2,2],[.3,-3,2,1],[1,0,0,0]]);
  assert.equal(dc.current_A,undefined);
  n.ports.reverse();
  assert.throws(()=>p3DcRequest(p),/重新导入/);
});

test('P3 thermal timeline inserts signed physical events without merging separate records or truncating',()=>{
  const p=board();
  const wave=(...t:number[])=>({points:[0,...t,1].map(x=>[x,0])});
  assert.equal(checkCurrentSteps(p,[wave(.25),wave(.3,.3001)]),6);
  assert.throws(()=>checkCurrentSteps(p,[wave(.3),wave(.3+1e-14)]),/过密/);
  assert.throws(()=>checkCurrentSteps(p,[wave(...Array.from({length:599},(_,i)=>(i+1)/610))]),/600/);
  const short = {...p,heat:1e-9,electrical:{...p.electrical,current_A:3}};
  assert.throws(()=>independentThermalRequest(short,true),/0.01/);
  short.electrical.p3_current=mapCurrentRows(short,currentTerminals(short,0),
    table('time_ns,I_A\n0,0\n1,0'),'total','linear',[col(0,'ns'),col(1,'A')]);
  assert.equal(independentThermalRequest(short,true).independent_thermal.dc.waveform.points[1][0],1e-9);
  drive(p);
  for (const change of [{heat:2},{cool:.1},{steps:61},{runMode:'steady'},{runMode:'periodic'}])
    assert.throws(()=>p3DcRequest({...p,...change}));
  Object.assign(p,{runMode:'multistage',sources:[['Q',1,2,2,1,1,.1]],
    multistage:[{t:0,powers:{Q:.2}},{t:.4,powers:{Q:0}},{t:1,powers:{Q:0}}]});
  assert.equal(checkCurrentSteps(p,[wave(.3,.3001,.5)]),10);
  assert.equal(p3DcRequest(p).waveform.interpolation,'linear');
});

test('P3 zero-mean current is not off, missing RMS is not reconstructed from mean',()=>{
  const p=board();
  drive(p);
  p.electrical.additional_networks=[];
  const dc=p3DcRequest(p);
  const n={name:'A',waveform:true,current_A:0,port_A:[0,0],port_V:[0,0],rms_A:3,port_rms_A:[3,3],joule_W:.4};
  const feedback={names:[],frames:[{total_W:.4,source_W:[],networks:[n]}]};
  const read=()=>p3FeedbackLines({snapshotInputs:{independent_thermal:{dc}},data:{independent_thermal:{feedback}}},0).join(' ');
  assert.match(read(),/均值 0 A · RMS 3 A/);
  assert.doesNotMatch(read(),/关断|等效电阻/);
  n.port_rms_A.pop();
  assert.match(read(),/无法显示分网/);
});
