import assert from 'node:assert/strict';
import test from 'node:test';
import { planPcba, evaluatePose, validatePcba, registrationFits } from './pcba-fit.js';
import { matchPcbaParts } from './pcba-match.js';
import { StateStore } from './state.js';

const rect = [[0,0],[60,0],[60,40],[0,40]];
const board = {w:60,h:40,outline:rect,layers:4};
const project = {w:60,h:40,thick:1.6,layers:4};
const near = (x:number,y:number) => assert.ok(Math.abs(x-y)<1e-7, x+' vs '+y);

function solid(id:string, vertices:number[][], ref='') {
  const axis=[0,1,2].map(i=>vertices.map(v=>v[i]));
  return {id,name:ref||id,ref,vertices:vertices.flat(),indices:[0,1,2,0,2,3,4,5,6,4,6,7],
    bounds:[...axis.map(a=>Math.min(...a)),...axis.map(a=>Math.max(...a))], volume_mm3:1};
}
function plate(transform=(p:number[])=>p) {
  return solid('P1',[-.8,.8].flatMap(z=>rect.map(p=>transform([...p,z]))));
}
function pin(id:string,ref:string,x:number,y:number, transform=(p:number[])=>p) {
  return solid(id,[.8,1.1].flatMap(z=>rect.map(([a,b])=>transform([x+a/300-.1,y+b/200-.1,z]))),ref);
}

test('rigid registration recovers a translated edge-on assembly and uses actual designators',()=>{
  const move=([x,y,z]:number[])=>[z+100,x-20,y+40];
  const model={board_id:'P1',parts:[plate(move),pin('P2','Q1',7,13,move),pin('P3','R2',36,27,move)]};
  const b={...board,components:[{ref:'Q1',layer:1,x:7,y:13},{ref:'R2',layer:1,x:36,y:27}]};
  const p=planPcba(model,b,project);
  const best=p.options[0];
  assert.ok(!p.ambiguous && !best.mismatch);
  assert.equal(best.validRefs,2);
  near(p.frame.thick,1.6);
  const expected=[0,1,0,20,0,0,1,-40,1,0,0,-100];
  expected.forEach((v,i)=>near(best.matrix[i],v));
  assert.equal(matchPcbaParts({...model,matrix:best.matrix},b,project).P2.method,'reference');
});

test('a symmetric rim needs confirmation and a small notch or displacement blocks overlay',()=>{
  const model={board_id:'P1',parts:[plate()]};
  const p=planPcba(model,board,project);
  assert.ok(p.ambiguous && !p.options[0].mismatch);
  assert.ok(evaluatePose(p,{...p.options[0],dx:.25}).mismatch);
  const notch={...board,outline:[[0,0],[60,0],[60,40],[42,40],[42,39],[41,39],[41,40],[0,40]]};
  const bad=planPcba(model,notch,project);
  assert.ok(bad.areaError<.001 && bad.options[0].mismatch);
  near(bad.options[0].outlineError,1);
});

test('anonymous pad flashes vote only with distinct contacts and do not assign designators',()=>{
  const parts=[plate()], flashes:number[][]=[];
  for(let i=0;i<5;i++) {
    for(const x of [3+i*4,4+i*4]) {
      parts.push(pin('P'+(parts.length+1),'R'+(i+1),x,6));
      flashes.push([1,x,6,.4,.5]);
    }
  }
  const b={...board,flashes,components:[{source:'pad',ref:'PAD1',x:3,y:6,layer:1}]};
  const model={board_id:'P1',parts};
  const p=planPcba(model,b,project);
  assert.ok(p.padChoice && !p.ambiguous && !p.refs.length);
  assert.equal(p.options[0].evidence.length,5);
  assert.equal(evaluatePose(p,{...p.options[0],angle:Math.PI}).evidence.length,0);
  assert.equal(matchPcbaParts({...model,matrix:p.options[0].matrix},b,project).P2.method,'step');
  assert.ok(planPcba(model,{...b,flashes:flashes.filter((_,i)=>i%2)},project).ambiguous);
});

test('a flexible tongue below the midplane carries its own top and bottom devices',()=>{
  const matrix=[1,0,0,0,0,1,0,0,0,0,1,0];
  const flex=(z:number)=>([x,y,h]:number[])=>[x,y,z+h-.8];
  const parts=[pin('P4','LED1',10,8,flex(-.6)),pin('P5','R1',11,8,flex(-1)),
    pin('P6','C1',32,14)];
  const model={matrix,board_ids:['P1','P2'],parts,board_group:{sheets:[
    {rim:[[0,0,-.65],[18,0,-.65],[18,12,-.65],[0,12,-.65]],thickness_mm:.1}
  ]}};
  const m=matchPcbaParts(model,board,project);
  assert.equal(m.P4.side,'top');near(m.P4.mount_shift_mm,1.4);
  assert.equal(m.P5.side,'bottom');near(m.P5.mount_shift_mm,-.1);
  assert.equal(m.P6.side,'top');assert.equal(m.P6.mount_shift_mm,undefined);
  const turned=matchPcbaParts({...model,matrix:[1,0,0,0,0,-1,0,40,0,0,-1,0]},board,project);
  assert.equal(turned.P4.side,'bottom');near(turned.P4.mount_shift_mm,-1.4);
});

test('project round trip checks triangle indices, proper rotation and actual board registration',()=>{
  const s=new StateStore(), t=new StateStore();
  const parts=[plate(),pin('P2','U1',14,19)];
  const model={board_id:'P1',parts,sha256:'fake-for-test',detached:false,visible:true,
    thickness_mm:1.6,board_mm:[60,40,1.6],pose:{angle:0,dx:0,dy:0,flip:false,turn:0},
    matrix:[1,0,0,0,0,1,0,0,0,0,1,0]};
  Object.assign(s.state.project,project,{pcba:{...model,matches:matchPcbaParts(model,board,project)}});
  t.loadProject(JSON.parse(s.serializeProject()));
  const a=t.state.project.pcba;
  assert.ok(registrationFits(a,board,project));
  assert.equal(a.matches.P2.ref,'U1');
  a.matrix[3]=55;
  assert.ok(!registrationFits(a,board,project));
  a.matrix[3]=0;
  a.matrix[10]=-1;
  assert.throws(()=>validatePcba(a));
  a.matrix[10]=1;
  a.parts[1].indices[0]=999;
  assert.throws(()=>validatePcba(a));
});

test('asymmetric mounting holes resolve a circular rim at a non-cardinal angle',()=>{
  const yaw=.41;
  const c=Math.cos(yaw),s=Math.sin(yaw);
  const ring=(x:number,y:number,r:number,n:number)=>Array.from({length:n},(_,i)=>
    [x+r*Math.cos(i*2*Math.PI/n),y+r*Math.sin(i*2*Math.PI/n)]);
  const outline=ring(20,20,20,96);
  const drills=[[8,16,2],[28,13,3],[24,32,2]];
  const points:number[][]=[], indices:number[]=[];
  // Isolated test of rim extraction from the two planar faces. Interior
  // triangles within each ring cancel when reconstructing boundary loops.
  for(const z of [-.8,.8]) for(const loop of [outline,...drills.map(([x,y,d])=>ring(x,y,d/2,16))]) {
    const start=points.length;
    for (const [x,y] of loop) points.push([c*x-s*y,s*x+c*y,z]);
    for(let i=1;i+1<loop.length;i++) indices.push(start,start+i,start+i+1);
  }
  const body={...solid('P1',points),indices};
  const p=planPcba({board_id:'P1',parts:[body]},{w:40,h:40,outline,non_plated:drills},project);
  near(p.options[0].angle,-yaw);
  assert.equal(p.options[0].matched,3);
  assert.equal(p.ambiguous,false);
});
