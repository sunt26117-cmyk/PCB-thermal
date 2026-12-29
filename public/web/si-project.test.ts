import assert from 'node:assert/strict';
import test from 'node:test';
import { formValues, resolveBoardInputs, restoreForm, signalSummary, validateSignalDraft } from './si-project.js';
import { multiDraft } from './signal-integrity-multi.js';

const pins = [{ id: 'B_1' }, { id: 'B_2' }];
const board = { width_mm: 18, height_mm: 9, layers: ['Top', 'Bottom'],
  nets: ['W','HALL','GND'].map(name => ({ name, layers:[0,1], pins })) };
const selection = { aggressor:'W', victim:'HALL', ground:'GND' };
const input = {
  selection, reference:'GND', ports:{ source:'B_1', sink:'B_2', positive:'@point' },
  copperPoints:{ positive:{x:.98765,y:8.98,layer:1} },
};
function manual() {
  return {
    frequency: 42, sources:[{name:'W', swing_V:'25', frequency_kHz:''}],
    receivers:[{name:'HALL', filter_enabled:true, filter_ohm:'12', filter_pF:'60',
      filter_cap_side:'source', couplings:[{cm_pF:.2, mutual_nH:-.01, transfer_mOhm:0}]}], board:null,
  };
}

test('saved board ports bind by net + pin, never by index, and preserve subpixel precision', () => {
  assert.deepEqual(resolveBoardInputs(input,board),{ ...input, unmatched:false });
  const edited = { ...board, nets: [
    { ...board.nets[2], pins:[pins[1]], layers:[0] }, board.nets[0],
  ] };
  const restored = resolveBoardInputs(input,edited);
  assert.equal(restored.unmatched, true);
  assert.equal(restored.selection.victim, '');
  assert.equal(restored.ports.sink,'B_2');
  assert.equal(restored.ports.source,'');
  assert.equal(restored.ports.positive,'');
  assert.deepEqual(restored.copperPoints,{});
});

test('SI waveform retains switches, blank fields and zero and never creates arbitrary properties', () => {
  const controls = [
    {type:'checkbox',name:'filter_enabled',checked:true},
    {type:'number',name:'filter_extra_pF',value:'0'},
    {type:'number',name:'sample_ns',value:''},
    {type:'select-one',name:'filter_cap_side',value:'source'},
  ];
  const form = {querySelectorAll:() => controls,reset() { controls[0].checked=false; controls[1].value='5'; }};
  const before=formValues(form);
  restoreForm(form,{...before,rogue:'unknown'});
  assert.deepEqual(formValues(form),{filter_enabled:true, filter_extra_pF:'0', sample_ns:'',filter_cap_side:'source'});
});

test('compact SI summary excludes wave samples and unconfigured actions', () => {
  const cfg = {action:'waveform'};
  const result = {peak_abs_mV:4.7,time_ns:new Array(10000).fill(1)};
  assert.equal(signalSummary(cfg,result),'单路 PWM · 峰值 4.7 mV');
  assert.equal(signalSummary(cfg,{multi:true, receivers:[result,{peak_abs_mV:6.2}]}),'多路 PWM · 2 路接收 · 最大峰值 6.2 mV');
  assert.equal(signalSummary({action:'inspect'},board),'');
});

test('board-linked RC editor snapshot excludes meshes, preserves manual fallback and isolates mutations', () => {
  const state=manual();
  const data = { ...state, original:manual(),
    board:{reference:'GND',aggressors:['W'],victims:['HALL'],cells:[
      {aggressor:'W',victim:'HALL',status:'estimated',cm_pF:.2}],
      chains:[{net:'HALL',pins,links:[]}],meshes:[{hugeField:[1,2]}]},
    receivers:[{...state.receivers[0],resistor:'R1',receiver_pin:'B_2',
      couplings:[{...state.receivers[0].couplings[0],origins:{cm_pF:'pcb_estimate'}}]}],
    result:{time_ns:[0,1,2]} };
  const copy=JSON.parse(JSON.stringify(multiDraft(data)));
  assert.ok(!('result' in copy || 'meshes' in copy.board));
  assert.deepEqual(copy.original,manual());
  assert.deepEqual(copy.receivers,data.receivers);
  data.receivers[0].filter_pF='100';
  assert.equal(copy.receivers[0].filter_pF,'60');
  assert.throws(()=>multiDraft({...data,sources:[{name:'U'}]}), /网名/);
});

test('invalid SI drafts cannot silently replace an open workspace', () => {
  const draft={version:1,ground:{},wave:{frequency_kHz:'',filter_enabled:false},multi:manual()};
  validateSignalDraft(null);
  validateSignalDraft(draft);
  assert.throws(()=>validateSignalDraft({...draft,version:9}),/版本/);
  assert.throws(()=>validateSignalDraft({...draft,multi:{...draft.multi,receivers:[]}}),/多路/);
  assert.throws(()=>validateSignalDraft({...draft,board:{...input,screen:{contacts:[],sources:[]}}}),/端口/);
  assert.throws(()=>validateSignalDraft({...draft,segment:{fields:['reset']}}),/平行段/);
});
