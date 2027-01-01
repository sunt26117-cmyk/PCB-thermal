// Rigid CAD -> PCB frame. Board coordinates in mm, origin lower left, +Z toward L1.
// This module operates only on the display assembly and the existing preview.
import { pcbHoles } from './ecu-holes.js';
import { transformBounds, sheetLookup } from './pcba-match.js';

const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const sub = (a,b) => a.map((v,i) => v-b[i]);
const cross = ([x,y,z],[u,v,w]) => [y*w-z*v,z*u-x*w,x*v-y*u];
const unit = a => { const d = Math.hypot(...a); return a.map(v => v/d); };
const mul = (a,k) => a.map(x => x*k);
const plus = (a,b) => a.map((x,i) => x+b[i]);
const dist = (p,q) => Math.hypot(p[0]-q[0],p[1]-q[1]);
const vec = (a,n) => Array.isArray(a) && a.length===n && a.every(x=>Number.isFinite(x) && Math.abs(x)<1e8);
const degrees = Math.PI/180;
const signedArea = loop => loop.reduce((s,[x,y],i) => {
  const b = loop[(i+1)%loop.length];
  return s+x*b[1]-y*b[0];
},0)/2;
const canonical = a => {
  const main = a.reduce((j,x,i) => Math.abs(x)>Math.abs(a[j])?i:j,0);
  return a[main]<0 ? mul(a,-1) : a;
};
const invalid = () => { throw Error('PCBA 装配数据无效，请重新导入 STEP'); };

export function validatePcba(model, placed=true) {
  if (!Array.isArray(model?.parts) || !model.parts.length || model.parts.length>8192 ||
      typeof model.sha256!=='string' || !model.sha256 ||
      (model.warnings!=null && (!Array.isArray(model.warnings) || model.warnings.some(x=>typeof x!=='string')))) invalid();
  let nv=0, nt=0;
  const ids=new Set();
  for (const p of model.parts) {
    if (!p || typeof p.id!=='string' || !/^P[1-9]\d*$/.test(p.id) || ids.has(p.id) ||
        typeof p.name!=='string' || p.ref!=null && typeof p.ref!=='string' ||
        p.color!=null && !/^#[a-f\d]{6}$/i.test(p.color) ||
        !vec(p.bounds,6) || p.bounds.slice(0,3).some((x,i)=>x>=p.bounds[3+i])) invalid();
    const v=p.vertices, t=p.indices;
    if (!Array.isArray(v) || !Array.isArray(t) || v.length<9 || t.length<3 || v.length%3 || t.length%3 ||
        (nv+=v.length/3)>600000 || (nt+=t.length/3)>300000 ||
        !vec(v,v.length) || !t.every(i=>Number.isInteger(i) && i>=0 && i<v.length/3)) invalid();
    ids.add(p.id);
  }
  if (model.board_id && !ids.has(model.board_id)) invalid();
  if (model.thickness_mm!=null && !(Number.isFinite(model.thickness_mm) &&
      model.thickness_mm>0 && model.thickness_mm<1e5)) invalid();
  const group=model.board_group;
  if (group && (!Array.isArray(group.ids) || group.ids.length<2 || group.ids.length>ids.size ||
      !group.ids.every(id=>ids.has(id)) || new Set(group.ids).size!==group.ids.length ||
      !vec(group.normal,3) || Math.abs(Math.hypot(...group.normal)-1)>1e-6 ||
      !Number.isFinite(group.thickness_mm) || group.thickness_mm<=0 ||
      !Array.isArray(group.rim) || group.rim.length<3 || group.rim.length>600000 ||
      group.rim.some(p=>!vec(p,3)))) invalid();
  if (group?.sheets!=null) {
    const sheets=group.sheets;
    if (!Array.isArray(sheets) || sheets.length!==group.ids.length || sheets.length>16 ||
        new Set(sheets.map(s=>s?.id)).size!==sheets.length ||
        sheets.some(s=>!group.ids.includes(s?.id) || !Number.isFinite(s.thickness_mm) ||
          s.thickness_mm<=0 || s.thickness_mm>group.thickness_mm+.025 ||
          !Array.isArray(s.rim) || s.rim.length<3 || s.rim.length>60000 || s.rim.some(p=>!vec(p,3)))) invalid();
  }
  if (model.board_ids && (!group || !Array.isArray(model.board_ids) ||
      model.board_ids.length!==group.ids.length || model.board_ids.some((id,i)=>id!==group.ids[i]) ||
      model.board_id!==group.ids[0])) invalid();
  if (!placed) return;
  const m=model.matrix;
  if ((!model.board_id && model.detached!==true) || !vec(m,12) || typeof model.visible!=='boolean' ||
      !model.matches || typeof model.matches!=='object' || Array.isArray(model.matches) ||
      model.selected_id && !ids.has(model.selected_id) ||
      typeof model.detached!=='boolean' || !vec(model.board_mm,3) || model.board_mm.some(v=>v<=0) ||
      (!model.detached && !model.pose) || (model.pose && (typeof model.pose.flip!=='boolean' ||
        !vec([model.pose.angle,model.pose.dx,model.pose.dy,model.pose.turn],4)))) invalid();
  const rows = [0,4,8].map(i=>m.slice(i,i+3));
  if (rows.some(r=>Math.abs(dot(r,r)-1)>1e-7) || Math.abs(dot(cross(rows[0],rows[1]),rows[2])-1)>1e-7 ||
      rows.some((u,i)=>Math.abs(dot(u,rows[(i+1)%3]))>1e-7)) invalid();
  for (const [id,v] of Object.entries(model.matches)) {
    if (!ids.has(id) || id===model.board_id || model.board_ids?.includes(id) || typeof v?.ref!=='string' ||
        (v.mount_shift_mm!=null && (!Number.isFinite(v.mount_shift_mm) ||
          Math.abs(v.mount_shift_mm)>model.thickness_mm+.025)) ||
        !['reference','position','unmatched','conflict','step'].includes(v.method)) invalid();
  }
}

function bounds2(ring) {
  let x=Infinity,y=Infinity,X=-Infinity,Y=-Infinity;
  for (const [u,v] of ring) {x=Math.min(x,u); X=Math.max(X,u); y=Math.min(y,v); Y=Math.max(Y,v);}
  return {x,y,X,Y,w:X-x,h:Y-y,c:[(X+x)/2,(Y+y)/2]};
}

// Weld only tessellation seams on one face. Cancelling shared edges leaves the
// complete rim, including routed notches which a convex hull would erase.
function loopsForFace(pts,tri,z) {
  const coords=[], index=new Map(), edges=new Map();
  function id(p) {
    const key=Math.round(p[0]*1e5)+','+Math.round(p[1]*1e5);
    if (!index.has(key)) {index.set(key,coords.length); coords.push(p.slice(0,2));}
    return index.get(key);
  }
  for(let i=0;i<tri.length;i+=3) {
    const face=[pts[tri[i]],pts[tri[i+1]],pts[tri[i+2]]];
    if (face.some(p=>Math.abs(p[2]-z)>1e-5)) continue;
    const ids=face.map(id);
    for(let j=0;j<3;j++) {
      const a=ids[j],b=ids[(j+1)%3];
      if(a===b) continue;
      const key=Math.min(a,b)*pts.length+Math.max(a,b);
      if(edges.has(key)) edges.delete(key); else edges.set(key,[a,b]);
    }
  }
  const next=new Map();
  function add(a,b) { if(!next.has(a)) next.set(a,[]); next.get(a).push(b); }
  for (const [a,b] of edges.values()) {add(a,b);add(b,a);}
  const loops=[];
  while(next.size) {
    const start=next.keys().next().value, ring=[];
    let now=start,prev=-1;
    do {
      const pair=next.get(now);
      if(pair?.length!==2) return [];
      ring.push(coords[now]); next.delete(now);
      const to=pair[0]===prev?pair[1]:pair[0];
      prev=now; now=to;
    } while(now!==start);
    if(ring.length>=3) loops.push({ring,area:Math.abs(signedArea(ring))});
  }
  return loops.sort((a,b)=>b.area-a.area);
}

function circle(ring) {
  if(ring.length<8) return null;
  // Three distant points determine the centre, independent of the tessellation phase.
  const a=ring[0], b=ring[Math.floor(ring.length/3)], c=ring[Math.floor(2*ring.length/3)];
  const [x,y]=sub(b,a), [u,v]=sub(c,a), det=2*(x*v-y*u);
  if(Math.abs(det)<1e-9) return null;
  const r=x*x+y*y, s=u*u+v*v;
  const center=plus(a,[(r*v-s*y)/det,(x*s-u*r)/det]);
  const radius=dist(center,a);
  if(radius<.57 || ring.some(p=>Math.abs(dist(p,center)-radius)>.025)) return null;
  return {p:center,d:radius*2};
}

export function extractBoardFace(part) {
  if(!part) throw Error('请指定 STEP 中的 PCB 板体');
  const vertices=part.vertices, tri=part.indices, axes=new Map(), raw=[];
  for(let i=0;i<vertices.length;i+=3) raw.push(vertices.slice(i,i+3));
  for(let i=0;i<tri.length;i+=3) {
    const a=raw[tri[i]], b=raw[tri[i+1]], c=raw[tri[i+2]];
    const n=cross(sub(b,a),sub(c,a)), w=Math.hypot(...n);
    if(w<1e-12) continue;
    const normal=canonical(unit(n)),key=normal.map(x=>Math.round(x*1e6)).join(',');
    if(!axes.has(key)) axes.set(key,{normal,weight:0});
    axes.get(key).weight+=w;
  }
  const main=[...axes.values()].sort((a,b)=>b.weight-a.weight)[0];
  if(!main) throw Error('板实体没有可用平面');
  const z=main.normal;
  const x=unit(cross(Math.abs(z[1])<.9?[0,1,0]:[0,0,1],z)), y=cross(z,x);
  const pts=raw.map(p=>[dot(p,x),dot(p,y),dot(p,z)]);
  let low=Infinity,high=-Infinity;
  for(const p of pts) {low=Math.min(low,p[2]);high=Math.max(high,p[2]);}
  const faces=[low,high].map(h=>loopsForFace(pts,tri,h)).filter(f=>f.length);
  faces.sort((a,b)=>b[0].area-a[0].area);
  if(!faces.length || high-low<1e-5 || faces[0][0].area<1e-5)
    throw Error('板体平面没有闭合外框，请重新选择 PCB 实体');
  const [outer,...inner]=faces[0], holes=inner.map(v=>circle(v.ring)).filter(Boolean);
  return {x,y,z,mid:(low+high)/2,thick:high-low,ring:outer.ring,holes,area:outer.area,
    partial:faces.length<2 || Math.abs(faces[1][0].area-outer.area)>.002*outer.area};
}

// Query nearest rim segments, not just vertices. The two drawings can have
// unrelated samplings. A bounding box tree keeps dense circular profiles cheap.
function indexRing(ring) {
  function build(lines) {
    const box=bounds2(lines.flat());
    if(lines.length<=12) return {...box,lines};
    const axis=box.w>=box.h?0:1;
    lines.sort(([a,b],[c,d])=>a[axis]+b[axis]-c[axis]-d[axis]);
    const k=lines.length>>1;
    return {...box,l:build(lines.slice(0,k)),r:build(lines.slice(k))};
  }
  const tree=build(ring.map((a,i)=>[a,ring[(i+1)%ring.length]]));
  return ([x,y])=>{
    let best=Infinity;
    function visit(t) {
      if(x<t.x-best || x>t.X+best || y<t.y-best || y>t.Y+best) return;
      if(!t.lines) {
        const nearLeft=(x-t.l.c[0])**2+(y-t.l.c[1])**2<=(x-t.r.c[0])**2+(y-t.r.c[1])**2;
        visit(nearLeft?t.l:t.r);visit(nearLeft?t.r:t.l);return;
      }
      for(const [[a,b],[c,d]] of t.lines) {
        const dx=c-a,dy=d-b;
        const f=Math.max(0,Math.min(1,((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy||1)));
        best=Math.min(best,Math.hypot(x-a-f*dx,y-b-f*dy));
      }
    }
    visit(tree); return best;
  };
}

function deviation(loop,distance) {
  let max=0;
  loop.forEach((p,i)=>{
    const q=loop[(i+1)%loop.length];
    max=Math.max(max,distance(p),distance([(p[0]+q[0])/2,(p[1]+q[1])/2]));
  });
  return max;
}

function bearing(ring) {
  let length=0, angle=0;
  ring.forEach((p,i)=>{
    const q=ring[(i+1)%ring.length], d=dist(p,q);
    if(d>length) {length=d;angle=Math.atan2(q[1]-p[1],q[0]-p[0]);}
  });
  return angle;
}

const refKey = s=>String(s??'').trim().toUpperCase();
function anchors(assembly,board,frame) {
  const refs=new Map(), components=new Map();
  const lookup=sheetLookup(assembly,[...frame.x,0,...frame.y,0,...frame.z,-frame.mid]);
  for(const part of assembly.parts) {
    const ref=refKey(part.ref);
    if(!ref || assembly.board_id===part.id) continue;
    const b=part.bounds,p=[0,1,2].map(k=>(b[k]+b[k+3])/2);
    if(!refs.has(ref) || part.volume_mm3>refs.get(ref).volume) {
      const xy=[dot(frame.x,p),dot(frame.y,p)], sheet=lookup(...xy);
      refs.set(ref,{volume:part.volume_mm3,p:xy,z:dot(frame.z,p)-frame.mid-(sheet?.mid??0),
        half:sheet?.half??frame.thick/2});
    }
  }
  for(const c of board.components||[]) {
    const ref=refKey(c.ref);
    if(!ref || ['ic_cluster','pad'].includes(c.source) || !vec([c.x,c.y],2)) continue;
    components.set(ref,components.has(ref)?null:c);
  }
  return [...refs].filter(([k])=>components.get(k)).map(([k,s])=>({...s,c:components.get(k)}));
}

function matchHoles(moving,target) {
  const pairs=[];
  for(let i=0;i<moving.length;i++) for(let j=0;j<target.length;j++) {
    if(Math.abs(moving[i].d-target[j].d)>.25) continue;
    const d=dist(moving[i].p,target[j].p);
    if(d<=.25) pairs.push({i,j,d});
  }
  const src=new Set(), dst=new Set(), errors=[];
  for(const {i,j,d} of pairs.sort((a,b)=>a.d-b.d)) {
    if(src.has(i)||dst.has(j)) continue;
    src.add(i);dst.add(j);errors.push(d);
  }
  return {matched:errors.length,maxHole:errors.length?Math.max(...errors):null};
}

// A circular rim does not constrain yaw. Pair a long hole baseline with
// equal-diameter candidates. Cap ambiguous arrays instead of fitting each via.
function holeBearings(holes,targets) {
  if(holes.length<2 || targets.length<2) return [];
  const points=holes.slice(0,512);
  const far=p=>points.reduce((a,b)=>dist(a.p,p.p)>dist(b.p,p.p)?a:b);
  const start=far(points[0]), end=far(start), span=dist(start.p,end.p);
  if(span<2) return [];
  const angle=(a,b)=>Math.atan2(b.p[1]-a.p[1],b.p[0]-a.p[0]);
  const options=[];
  for(const u of targets) {
    if(Math.abs(u.d-start.d)>.25) continue;
    for(const v of targets) {
      if(Math.abs(v.d-end.d)>.25 || Math.abs(dist(u.p,v.p)-span)>.25) continue;
      options.push([angle(start,end),angle(u,v)]);
      if(options.length>8) return [];
    }
  }
  return options;
}

// When no labelled land pattern is available, use anonymous pad flashes to
// disambiguate symmetric outlines. This is geometric evidence only. It never
// assigns a reference, a net or a heat source to an anonymous pad.
function footprintEvidence(assembly,frame,board) {
  const pads=new Map(), devices=new Map();
  const key=(side,x,y)=>side+','+Math.floor(x)+','+Math.floor(y);
  const stack=board?.layers;
  if(!(stack>=2)) return {pads,devices};
  for(const row of board.flashes||[]) {
    const [layer,x,y,w,h]=row;
    if((layer!==1 && layer!==stack) || !vec([x,y,w,h],4) || Math.min(w,h)<.08 || Math.max(w,h)>2) continue;
    const k=key(layer===1?1:-1,x,y);
    if(!pads.has(k)) pads.set(k,[]);
    pads.get(k).push({x,y,w,h});
  }
  if(!pads.size) return {pads,devices};
  const matrix=[...frame.x,0,...frame.y,0,...frame.z,-frame.mid];
  for(const part of assembly.parts) {
    if(!part.ref || part.id===assembly.board_id) continue;
    const [x,y,z,X,Y,Z]=transformBounds(part,matrix);
    const side=z+Z>0?1:-1;
    if(Math.abs((side===1?z:-Z)-frame.thick/2)>.12 || Math.max(X-x,Y-y)>2.6) continue;
    if(!devices.has(part.ref)) devices.set(part.ref,[]);
    devices.get(part.ref).push({p:[(x+X)/2,(y+Y)/2],side});
  }
  for(const [name,parts] of devices) if(parts.length<2) devices.delete(name);
  return {devices,pads,key};
}

function padPairs({devices,pads,key},xy,f) {
  const pairs=[];
  for(const [ref,parts] of devices) {
    const hits=new Map();
    for(const {p,side} of parts) {
      const [x,y]=xy(p);
      let pad=null,best=Infinity;
      for(let i=-1;i<=1;i++) for(let j=-1;j<=1;j++) {
        for(const q of pads.get(key(side*f,x+i,y+j))||[]) {
          const d=Math.hypot(q.x-x,q.y-y);
          if(d<best && Math.abs(q.x-x)<=q.w*.5+.03 && Math.abs(q.y-y)<=q.h*.5+.03) {best=d;pad=q;}
        }
      }
      if(pad && best<=.4 && (!hits.has(pad) || best<hits.get(pad).d)) hits.set(pad,{x,y,d:best});
    }
    if(hits.size>=2) pairs.push({ref,hits:[...hits.values()]});
  }
  return pairs;
}

function rotation(angle,flip) {
  const a=Math.cos(angle),b=Math.sin(angle),f=flip?-1:1;
  return {a,b,f,rot:([x,y])=>[a*x-f*b*y,b*x+f*a*y]};
}

export function evaluatePose(plan,pose) {
  const {frame,ring,box,refs,targetHoles}=plan;
  const {angle,flip,dx=0,dy=0}=pose;
  if(!vec([angle,dx,dy],3)) throw Error('请填写有效的角度和位移');
  const {a,b,f,rot}=rotation(angle,flip);
  const turned=frame.ring.map(rot), c=bounds2(turned).c;
  const offset=plus(sub(box.c,c),[dx,dy]);
  const xy=p=>plus(rot(p),offset);
  const matrix=[...plus(mul(frame.x,a),mul(frame.y,-b*f)),offset[0],
    ...plus(mul(frame.x,b),mul(frame.y,a*f)),offset[1], ...mul(frame.z,f),-frame.mid*f];
  const rim=turned.map(p=>plus(p,offset)), size=bounds2(rim);
  const outlineError=Math.max(deviation(rim,plan.nearest),deviation(ring,indexRing(rim)));
  const holes=frame.holes.map(h=>({...h,p:xy(h.p)}));
  const {matched,maxHole}=matchHoles(holes.slice(0,512),targetHoles);
  let validRefs=0, errors=0;
  for(const {p,z,c,half} of refs) {
    const e=dist(xy(p),[c.x,c.y]);
    const tol=Math.max(.5,Math.min(3,Math.hypot(c.w||0,c.h||0)*.3));
    if(e<=tol && (Math.abs(z)<half*.8 || !c.layer || (c.layer===1)===(z*f>0))) {
      validRefs++; errors+=e/tol;
    }
  }
  const score=outlineError+4*(refs.length-validRefs)+2*(Math.min(frame.holes.length,targetHoles.length)-matched)
    + (maxHole??0)+errors*.15;
  const evidence=padPairs(plan.footprints,xy,f);
  return {angle,flip,dx,dy,matrix,rim,size,outlineError,holes,matched,maxHole,validRefs,score,evidence,
    mismatch:outlineError>.2 || plan.areaError>.01};
}

function groupFace(group) {
  const z=canonical(unit(group.normal)), x=unit(cross(Math.abs(z[1])<.9?[0,1,0]:[0,0,1],z));
  const y=cross(z,x), ring=group.rim.map(p=>[dot(x,p),dot(y,p)]);
  return {x,y,z,ring,area:Math.abs(signedArea(ring)),holes:[],partial:false,
    mid:dot(z,group.rim[0]),thick:group.thickness_mm};
}

function alignmentInput(assembly,board,project) {
  const frame=assembly.board_ids ? groupFace(assembly.board_group) :
    extractBoardFace(assembly.parts.find(p=>p.id===assembly.board_id));
  const w=board?.w||project.w,h=board?.h||project.h;
  if(!vec([w,h],2)||w<=0||h<=0) throw Error('请先完成板卡预览');
  const ring=board?.outline?.length>=3 ? board.outline : [[0,0],[w,0],[w,h],[0,h]];
  const area=Math.abs(signedArea(ring));
  if(!area) throw Error('预览板框面积无效，无法配准');
  const box=bounds2(ring), nearest=indexRing(ring);
  const targetHoles=pcbHoles(board,project).slice(0,512).map(({x,y,d})=>({p:[x,y],d}));
  const refs=anchors(assembly,board||{},frame);
  return {frame,ring,box,nearest,targetHoles,refs,footprints:footprintEvidence(assembly,frame,board),
    areaError:Math.abs(area-frame.area)/area,
    hasOutline:!!(board?.outline?.length || (project.files?.length && project.edge)),
    thicknessError:Math.abs(frame.thick-project.thick)};
}

// Reconstruct the intended rigid transform against the *current* contour.
// Reopening an edited project must not keep an unrelated overlay of equal size.
export function registrationFits(model,board,project) {
  try {
    if(!board || !model.pose || Math.abs(model.board_mm[0]-board.w)>.02 ||
        Math.abs(model.board_mm[1]-board.h)>.02) return false;
    const plan=alignmentInput(model,board,project);
    const fit=evaluatePose(plan,{...model.pose,angle:model.pose.angle+model.pose.turn*degrees});
    return !fit.mismatch && Math.abs(model.thickness_mm-plan.frame.thick)<1e-6 &&
      fit.matrix.every((v,i)=>Math.abs(v-model.matrix[i])<1e-6);
  } catch {return false;}
}

export function planPcba(assembly,board,project) {
  const plan=alignmentInput(assembly,board,project);
  const {ring,frame,refs}=plan;
  const list=[];
  const holeAngles=holeBearings(frame.holes,plan.targetHoles);
  for(const flip of [false,true]) {
    const f=flip?-1:1;
    const start=bearing(ring)-f*bearing(frame.ring);
    const angles=[0,start,start+Math.PI/2,start+Math.PI,start+Math.PI*1.5];
    for(const [from,to] of holeAngles) angles.push(to-f*from);
    // A round board has no preferred long side. Use named landmarks as well.
    if(refs.length>=2) {
      const r=refs[0], other=refs.reduce((m,v)=>dist(r.p,m.p)>dist(r.p,v.p)?m:v);
      const u=sub(other.p,r.p), v=[other.c.x-r.c.x,other.c.y-r.c.y];
      if(Math.hypot(...u)>1 && Math.hypot(...v)>1) angles.push(Math.atan2(v[1],v[0])-f*Math.atan2(u[1],u[0]));
    }
    for(const t of angles) {
      const angle=Math.atan2(Math.sin(t),Math.cos(t));
      if(!list.some(c=>c.flip===flip && Math.abs(Math.sin((c.angle-angle)/2))<1e-6))
        list.push(evaluatePose(plan,{angle,flip}));
    }
  }
  list.sort((a,b)=>Number(a.mismatch)-Number(b.mismatch)||a.score-b.score||Number(a.flip)-Number(b.flip)||Math.abs(a.angle)-Math.abs(b.angle));
  // Restrict the vote to otherwise tied poses. One or two lucky matches
  // must never override a real cutout, mounting hole or labelled component.
  const tied=list.filter(c=>!c.mismatch && c.score-list[0].score<.05);
  const leaders=tied.sort((a,b)=>b.evidence.length-a.evidence.length);
  if(leaders.length>1) {
    const first=leaders[0], runner=leaders.find(c=>c.flip!==first.flip || Math.abs(Math.sin((c.angle-first.angle)/2))>.004);
    if(runner && first.evidence.length>=4 &&
        first.evidence.length-runner.evidence.length>=Math.max(3,.2*first.evidence.length)) {
      plan.padChoice=true;
      list.splice(list.indexOf(first),1);
      list.unshift(first);
    }
  }
  const best=list[0];
  plan.options=list;
  plan.ambiguous=!plan.padChoice && list.slice(1).some(c=>c.mismatch===best.mismatch && c.score-best.score<.05 &&
    (c.flip!==best.flip || Math.abs(Math.sin((c.angle-best.angle)/2))>.004));
  return plan;
}
