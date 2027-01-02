import test from 'node:test';
import assert from 'node:assert/strict';
import { independentThermalRequest, thermalInputs } from './physics-utils.js';
import { buildElectricalPayload, createDefaultElectrical, revalidateElectricalPorts } from './electrical-utils.js';
import { p3FeedbackFrame, p3FeedbackLines, p3HasPowerLaw } from './p3-feedback.js';
import { StateStore } from './state.js';

function board() {
  return {
    independent_pitch_mm:.6, mode:'load', runMode:'pulse', cool:0, layers:2, files:[{},{}],
    sources:[], probes:[['T',1,3,4,2,2]], nonlinear:{enabled:true},
    electrical:{...createDefaultElectrical(), name:'DC', current_A:3,
      ports:[{role:'out',layer:2,x_mm:9,y_mm:4,w_mm:1,h_mm:1},
             {role:'in',layer:1,x_mm:1,y_mm:4,w_mm:1,h_mm:1}]},
  };
}

test('P3 DC is explicit, with one real constant-current rail and no legacy electrical solver flags', () => {
  const p = board();
  assert.equal(independentThermalRequest({...p,nonlinear:{enabled:false}},true).independent_thermal.dc,undefined);
  const raw = {...p,independent_dc:true};
  const plain = structuredClone(raw);
  const req = independentThermalRequest(raw,true);
  assert.deepEqual(raw,plain);
  assert.deepEqual(Object.keys(req),['independent_thermal']);
  const dc = req.independent_thermal.dc;
  assert.deepEqual(dc.ports.map(p=>p.layer),[1,2]);
  assert.equal(dc.return_mode,'shared');
  assert.equal(dc.current_A,3);
  for (const k of ['rho_ohm_m','reference_C','alpha_per_K','cell_mm','pixel_mm'])
    assert.equal(dc[k],p.electrical[k]);
  for (const k of ['temperature_C','action','maps','thermal_mode','transient_backend']) assert.ok(!(k in dc));
  const store = new StateStore();
  store.loadProject(raw);
  const copy = new StateStore();
  copy.loadProject(JSON.parse(store.serializeProject()));
  assert.deepEqual(independentThermalRequest(copy.state.project,true),req);
});

test('P3 DC rejects missing, ambiguous and unsupported inputs', () => {
  const p = {...board(),independent_dc:true};
  const dc = p.electrical;
  for (const opts of [{enabled:true},{current_A:null},{ports:[]},{ports:[dc.ports[0]]},
      {current_profile:[{time_s:0,scale:1}]},{additional_networks:[{name:'other'}]},
      {ports:[dc.ports[0],{...dc.ports[1],w_mm:0}]},{rects:[{}]},{via_arrays:[{}]}]) {
    assert.throws(()=>independentThermalRequest({...p,electrical:{...dc,...opts}},true));
  }
  for (const change of [{nonlinear:{enabled:false}},{probes:[]},
      {runMode:'multistage',steps:4,sources:[['Q',1,2,2,1,1,.1]],
       multistage:[{t:0,powers:{Q:1}},{t:1,powers:{Q:0}}]}])
    assert.throws(()=>independentThermalRequest({...p,...change},true),/P3/);
});

test('P3 nonlinear uses the existing temperature model, fixed convection and explicit radiation', () => {
  const p = board();
  p.sources.push(['Q',1,3,4,1,1,.1]);
  const model = {enabled:true,kind:'mos_split',pCond:.08,pSw:.02,pOther:0,krTable:[[0,.9],[25,1],[100,1.3]]};
  const nl = {enabled:true, powerModels:{Q:model},copperK:{enabled:true,level:2},
    convectionInputMode:'conv_only',radiation:{enabled:true,emissivity:.9}};
  p.nonlinear=nl;
  assert.ok(p3HasPowerLaw(p));
  assert.deepEqual(independentThermalRequest(p,true),{independent_thermal:{pitch_mm:.6}});
  assert.deepEqual(thermalInputs(p).nonlinear.powerModels.Q,model);
  for (const change of [{enabled:false},{autoNaturalConv:true},{copperK:{enabled:true,level:3}},
      {radiation:{enabled:true,emissivity:1.2}}])
    assert.throws(()=>independentThermalRequest({...p,nonlinear:{...nl,...change}},true),/P3/);
  assert.equal(thermalInputs({...p,nonlinear:{...nl,convectionInputMode:'combined'}}).nonlinear.radiation.enabled,false);
});

test('P3 feedback reads the matching accepted frame and adds neither via heat nor nameplate watts', () => {
  const frame = {total_W:1.2,source_W:[1],joule_W:.2,via_W:.04,temperatures_C:[42],max_dT_K:.0001};
  const feedback = {names:['Q'],frames:[frame,{...frame,total_W:.7,source_W:[.5]}]};
  const snapshot = {snapshotInputs:{independent_thermal:{dc:{name:'L',current_A:5}},
      nonlinear:{powerModels:{Q:{kind:'mos_split'}}}, packages:{Q:[[1,.2]]}},
    data:{independent_thermal:{feedback}}};
  assert.equal(p3FeedbackFrame(feedback,0).total,1.2);
  assert.equal(p3FeedbackFrame(feedback,1).total,.7);
  assert.equal(p3FeedbackFrame(feedback,2).total,null);
  assert.equal(p3FeedbackFrame({...feedback,frames:[{...frame,source_W:[NaN]}]},0).total,null);
  const rows = p3FeedbackLines(snapshot,1).join(' ');
  assert.match(rows,/0.5 W · 结温反馈 42/);
  assert.match(rows,/铜损 0.2 W（含孔壁 0.04 W）/);
  assert.match(rows,/恒流 5 A/);
  assert.deepEqual(p3FeedbackLines({data:{}},0),[]);
});

test('P3 directions stay with their own rail and do not alter legacy DC, name changes or outlet shares', () => {
  const p = {...board(), independent_dc:true};
  const el = p.electrical;
  const [outlet,inlet] = el.ports;
  const rail = {name:'B',p3_direction:'reverse',return_mode:'amps',
    ports:[{...outlet,outlet_A:2},inlet,{...outlet,x_mm:8,outlet_A:6}]};
  el.additional_networks = [{...rail,name:'A',p3_direction:'off'},rail];
  const dc = project => independentThermalRequest(project,true).independent_thermal.dc;
  assert.deepEqual(dc(p).additional_networks.map(n=>n.current_A),[0,-8]);
  assert.deepEqual(dc(p).additional_networks[1].ports.slice(1).map(n=>n.share),[.25,.75]);
  el.additional_networks.shift();
  rail.name='B2';
  el.p3_direction='off';
  const store = new StateStore();
  store.loadProject(p);
  const copy = new StateStore();
  copy.loadProject(JSON.parse(store.serializeProject()));
  assert.deepEqual(dc(copy.state.project),dc(p));
  assert.equal(dc(p).current_A,0);
  assert.equal(dc(p).additional_networks[0].current_A,-8);
  const legacy = buildElectricalPayload(copy.state.project,'dc');
  assert.equal(legacy.current_A,3);
  assert.equal(legacy.additional_networks[0].current_A,8);
  assert.ok(!JSON.stringify(legacy).includes('p3_direction'));
  rail.p3_direction='off';
  assert.throws(()=>dc(p),/非零/);
  rail.p3_direction='invalid';
  assert.throws(()=>dc(p),/方向/);
  rail.p3_direction='reverse';
  rail.current_profile=[{time_s:0,scale:1}];
  assert.throws(()=>dc(p),/电流表/);
  revalidateElectricalPorts(el,{clearAll:true});
  assert.equal(el.p3_direction,undefined);
});

test('P3 displays separate signed port differences even when local reference offsets differ', () => {
  const ports = [{name:'a'},{name:'b'}];
  const dc = {name:'P',ports,additional_networks:[{name:'N',ports}]};
  const networks = [{name:'P',current_A:1,port_A:[1,-1],port_V:[10.001,10]},
    {name:'N',current_A:-1,port_A:[-1,1],port_V:[-20.002,-20]}];
  const feedback = {names:[],frames:[{total_W:.003,source_W:[],joule_W:.003,networks}]};
  const rows = p3FeedbackLines({snapshotInputs:{independent_thermal:{dc}},data:{independent_thermal:{feedback}}},0);
  assert.deepEqual(rows.filter(r=>r.startsWith('OUT')),['OUT1 · b · -1 A · 压降 1 mV','OUT1 · b · 1 A · 压降 -2 mV']);
  const read = () => p3FeedbackLines({snapshotInputs:{independent_thermal:{dc}},data:{independent_thermal:{feedback}}},0).join(' ');
  networks.reverse();
  assert.match(read(),/无法显示分网/);
  networks.reverse();
  networks[1].port_A.pop();
  assert.match(read(),/无法显示分网/);
  assert.doesNotMatch(read(),/OUT1/);
});
