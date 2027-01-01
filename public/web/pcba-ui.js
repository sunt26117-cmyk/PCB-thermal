import { validatePcba, planPcba, evaluatePose, registrationFits } from './pcba-fit.js';
import { matchPcbaParts } from './pcba-match.js';
import { previewPcba } from './pcba-preview.js';

const el = name => document.getElementById('pcba'+name);
const fmt = (x,d=2) => Number.isFinite(x) ? x.toFixed(d) : '—';
const label = { reference:'位号匹配', position:'位置匹配', conflict:'位置或位号冲突', step:'STEP 标识', unmatched:'未匹配' };
const isMatch = m => ['reference','position'].includes(m?.method);
const isRef = (p,m) => isMatch(m) || (m?.method==='step' && p.ref);
const boardPart = (a,id) => id===a.board_id || a.board_ids?.includes(id);
const neutral = [1,0,0,0, 0,1,0,0, 0,0,1,0];

function describe(a,part) {
  if(!part) return '点击 3D 元件或按位号查找';
  if(boardPart(a,part.id)) return 'PCB 板体 · '+part.name;
  const m=a.matches?.[part.id];
  const side=({top:'顶面',bottom:'底面'})[m?.side];
  return [m?.ref!==part.name && !part.name.startsWith(m?.ref+' / ') && m?.ref,part.name,side,label[m?.method],
    Number.isFinite(m?.distance_mm) && '中心偏差 '+fmt(m.distance_mm)+' mm'].filter(Boolean).join(' · ');
}

function metrics(entries) {
  const host=el('Metrics');
  host.replaceChildren();
  for(const [title,value] of entries) {
    const t=document.createElement('span'),v=document.createElement('strong');
    t.textContent=title; v.textContent=value;host.append(t,v);
  }
}

function plot(plan,fit) {
  const svg=el('Overlay'), box=plan.box, s=fit.size;
  const x=Math.min(box.x,s.x),X=Math.max(box.X,s.X),y=Math.min(box.y,s.y),Y=Math.max(box.Y,s.Y);
  const zoom=Math.min(442/(X-x),286/(Y-y));
  const xy=([u,v])=>[250+(u-(X+x)/2)*zoom,171-(v-(Y+y)/2)*zoom];
  svg.replaceChildren();
  function draw(tag,attrs) {
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs)) node.setAttribute(k,v);
    svg.append(node);return node;
  }
  function rim(ring,holes,color,dash) {
    const style={stroke:color, 'stroke-width':dash?2:2.5, 'stroke-dasharray':dash || 'none',fill:'none'};
    draw('polygon',{...style,points:ring.map(p=>xy(p).join(',')).join(' '),
      fill:dash?'none':'var(--accent-soft)'});
    for(const h of holes) {
      const [cx,cy]=xy(h.p);
      draw('circle',{...style,cx,cy,r:Math.max(2,h.d*zoom/2)});
    }
  }
  rim(plan.ring,plan.targetHoles,'var(--accent)','');
  rim(fit.rim,fit.holes,'#de921e','6 4');
  for(const item of fit.evidence.slice(0,300)) {
    for(const hit of item.hits.slice(0,16)) {
      const [cx,cy]=xy([hit.x,hit.y]);
      draw('circle',{cx,cy,r:1.8,fill:'var(--accent)'});
    }
  }
  for(const {p,c} of plan.refs.slice(0,160)) {
    const [cx,cy]=xy([c.x,c.y]);
    const [a,b]=xy([fit.matrix[3]+p[0]*Math.cos(fit.angle)-p[1]*Math.sin(fit.angle)*(fit.flip?-1:1),
      fit.matrix[7]+p[0]*Math.sin(fit.angle)+p[1]*Math.cos(fit.angle)*(fit.flip?-1:1)]);
    if(Math.hypot(cx-a,cy-b)>3) draw('line',{x1:cx,y1:cy,x2:a,y2:b,stroke:'#dd785b','stroke-width':1});
    draw('circle',{cx,cy,r:2.3,fill:'var(--accent)'});
    draw('circle',{cx:a,cy:b,r:3.5,stroke:'#de921e',fill:'none'});
  }
}

function counts(model) {
  const known=new Set(), aligned=new Set();
  let conflicts=0;
  for(const p of model.parts) {
    const m=model.matches?.[p.id];
    if(!m) continue;
    if(p.ref) known.add(p.ref);
    if(isMatch(m)) aligned.add(m.ref);
    if(m.method==='conflict') conflicts++;
  }
  return {known:known.size,aligned:aligned.size,conflicts};
}

export function initPcba({ store, request, apply, locate, viewer, notify }) {
  const dialog=el('Dialog'), current=()=>store.state.project.pcba;
  const waitingForOutline=()=>!!store.state.project.files?.length && !store.state.board;
  let draft, source, plan, fit, preview, revision, project, pending=false, shown, lastRef;
  const manual=['X','Y','Turn'];
  const notice=(text,warn=true)=>{el('Status').textContent=text; el('Status').dataset.warn=String(warn);};
  function hidePreview() {
    preview?.dispose(); preview=null;
    el('OrbitHost').hidden=true; el('OrbitHint').hidden=true;
    el('Overlay').style.display=''; el('Legend').hidden=false;
    el('Plan').setAttribute('aria-pressed','true');el('Orbit').setAttribute('aria-pressed','false');
  }
  function orbit(id='') {
    hidePreview();
    el('Overlay').style.display='none';el('Legend').hidden=true;el('OrbitHost').hidden=false;el('OrbitHint').hidden=false;
    el('OrbitHint').textContent='拖动旋转 · 滚轮缩放 · 点击查看元件';
    el('Plan').setAttribute('aria-pressed','false'); el('Orbit').setAttribute('aria-pressed','true');
    const selected=id=>{
      const part=draft.parts.find(p=>p.id===id);
      el('OrbitHint').textContent=describe(draft,part);
      draft.selected_id=boardPart(draft,id)?'':id;
    };
    try {
      preview=previewPcba(el('OrbitHost'),draft,plan?.box.w||project.w,plan?.box.h||project.h,selected);
      if(id) {preview.setSelection(id);selected(id);}
    } catch(e) {hidePreview();notify('3D 预览初始化失败 · '+e.message,6000);notice('3D 预览失败 · '+e.message);}
  }
  function refreshApproval() {
    el('Apply').disabled=!fit || fit.mismatch || (!el('ConfirmRow').hidden && !el('Confirm').checked);
  }
  function updatePose() {
    hidePreview();fit=null;el('Confirm').checked=false;refreshApproval();
    if(!plan) return;
    const pose=plan.options[Number(el('Pose').value)];
    const [dx,dy,turn]=manual.map(k=>el(k).valueAsNumber);
    if(!pose || ![dx,dy,turn].every(Number.isFinite)) {notice('请填写有效的手动偏移和角度');return;}
    fit=(!dx&&!dy&&!turn)?pose:evaluatePose(plan,{...pose,angle:pose.angle+turn*Math.PI/180,dx,dy});
    draft.matrix=fit.matrix;
    draft.thickness_mm=plan.frame.thick;
    draft.pose={angle:pose.angle,flip:pose.flip,dx,dy,turn};
    draft.matches=matchPcbaParts(draft,store.state.board,project);
    const n=counts(draft), f=plan.frame;
    plot(plan,fit);
    const errors=[];
    if(fit.mismatch) errors.push('板框不符，请核对板体和版本。可独立保存装配');
    if(!plan.hasOutline) errors.push('缺少 Gerber 外框，仅与当前矩形板尺寸对照');
    if(plan.ambiguous) errors.push('存在多个相似方向，请核对顶底面和位号');
    if(f.partial) errors.push('板体上下轮廓有差异');
    if(plan.thicknessError>.1) errors.push('工程板厚 '+fmt(project.thick,3)+' mm。叠加显示时元件随板面移动，原装配尺寸见 3D 装配');
    const best=plan.options[0];
    if(plan.padChoice && (fit.flip!==best.flip || Math.abs(Math.sin((fit.angle-best.angle)/2))>.004 ||
        fit.evidence.length<best.evidence.length*.8)) errors.push('当前方向或位置偏离焊盘推荐，原对准 '+best.evidence.length+' 组');
    if(draft.board_ids && source.board_group?.sheets?.some(s=>s.thickness_mm<f.thick-.025))
      errors.push('各板片厚度不同，主视图按统一板面显示');
    if(fit.matched<Math.min(f.holes.length,plan.targetHoles.length)) errors.push('部分定位孔不吻合');
    if(n.conflicts) errors.push(n.conflicts+' 个实体位置或位号冲突，未关联');
    if(!draft.board_ids && source.board_group) errors.push('当前只用单片板体校准');
    if(!draft.board_ids && !source.board_id) errors.push('请确认板体选择');
    metrics([
      ['STEP 长 × 宽 × 厚 (mm)',[fit.size.w,fit.size.h,f.thick].map(v=>fmt(v,3)).join(' × ')],
      ['板框采样最大偏差',fmt(fit.outlineError,3)+' mm'],
      ['外框面积差',fmt(100*plan.areaError,2)+'%'],
      ['定位孔吻合',plan.targetHoles.length && f.holes.length ? fit.matched+' 对'+(fit.maxHole==null?'':' · '+fmt(fit.maxHole,3)+' mm'):'无可比孔位'],
      ['实体 / STEP 位号',draft.parts.length+' / '+n.known],
      ...(plan.footprints.devices.size?[['多端对准焊盘',fit.evidence.length+' / '+plan.footprints.devices.size+' 个器件']]:[]),
      ['Gerber 位号关联',plan.refs.length||n.aligned?n.aligned+' 个':'无可比位号'],
    ]);
    notice(errors.join('。') || '外轮廓吻合，已推荐装配方向。请核对叠图后应用。',!!errors.length);
    el('ConfirmRow').hidden=fit.mismatch || !errors.length;
    refreshApproval();
  }
  function resetPose() {
    for(const key of manual) el(key).value='0';
    updatePose();
  }
  function setBoard(restore=false) {
    hidePreview();plan=null;fit=null;
    const value=el('Body').value;
    draft.board_ids=value==='group'?source.board_group.ids:undefined;
    draft.board_id=draft.board_ids?.[0]||value;
    draft.matrix=neutral.slice();draft.pose=null;delete draft.thickness_mm;
    draft.matches=matchPcbaParts(draft,null,project);
    el('ConfirmRow').hidden=true;el('Overlay').replaceChildren();
    el('Pose').replaceChildren();el('Adjust').hidden=true;
    refreshApproval();
    try {
      plan=planPcba(draft,store.state.board,project);
      el('Adjust').hidden=false;
      const poses=plan.options;
      el('Pose').replaceChildren(...poses.map((o,i)=>new Option(
        (i===0 && !plan.ambiguous && !o.mismatch?'推荐 · ':'')+(o.flip?'翻面 · ':'')+fmt(o.angle*180/Math.PI,2)+'° · 偏差 '+fmt(o.outlineError,2)+' mm'+
        (plan.footprints.devices.size?' · '+o.evidence.length+' 组焊盘':''),String(i))));
      const saved=restore && source.pose;
      const idx=saved?poses.findIndex(p=>p.flip===saved.flip && Math.abs(p.angle-saved.angle)<1e-7):-1;
      if(idx>=0) {
        el('Pose').value=String(idx);
        ['dx','dy','turn'].forEach((key,i)=>{el(manual[i]).value=String(saved[key]);});
        updatePose();
      } else resetPose();
    } catch(e) {
      plan=null;fit=null;refreshApproval();notice(e.message);
      metrics([['装配实体',draft.parts.length],['STEP 位号',counts(draft).known]]);
    }
  }
  function open(model,focus='') {
    if(waitingForOutline()) return notify('正在等待 Gerber 板框，预览完成后再校准');
    source=model;draft={...source};project=store.state.project;revision=store.state.projectRevision;
    el('Filename').textContent=model.filename||'STEP';
    el('Warning').textContent=(model.warnings||[]).join(' ');
    el('Remove').hidden=!current();
    el('Adjust').open=false;
    const parts=[...model.parts].sort((a,b)=>Number(!!a.ref)-Number(!!b.ref)||b.area_mm2-a.area_mm2);
    const group=model.board_group;
    el('Body').replaceChildren(new Option('请选择 PCB 板体',''),
      ...(group?[new Option('组合板体 · '+group.ids.join(' + '),'group')]:[]),
      ...parts.map(p=>new Option(p.id+' · '+p.name,p.id)));
    el('Body').value=model.board_ids || (group && !model.board_id)?'group':model.board_id||'';
    dialog.showModal();setBoard(true);
    if(focus || !fit || fit.mismatch || model.detached || !plan.hasOutline) orbit(focus);
  }
  function renderParts() {
    const model=current();
    if(!model) return;
    const search=el('Search').value.trim().toLowerCase(),rows=[],used=new Set();
    for(const part of model.parts) {
      if(boardPart(model,part.id)) continue;
      const m=model.matches[part.id], title=m?.ref||part.name;
      if(search && ![part.id,title,part.name].join(' ').toLowerCase().includes(search)) continue;
      if(isRef(part,m) && used.has(title)) continue;
      if(isRef(part,m)) used.add(title);
      const item=new Option(title+' · '+(label[m?.method]||part.id),part.id);
      if(part.id===model.selected_id || (isRef(part,m) && model.matches[model.selected_id]?.ref===title)) item.selected=true;
      rows.push(item);
    }
    el('Part').replaceChildren(new Option(rows.length?'选择装配元件':'无匹配元件',''),...rows);
    if(!el('Part').value && search && rows.length===1) el('Part').value=rows[0].value;
    el('PartInfo').textContent=describe(model,model.parts.find(p=>p.id===el('Part').value));
    el('Locate').disabled=!el('Part').value;
  }
  function sync() {
    const model=current();
    el('Card').hidden=!window.__NATIVE_DESKTOP__ && !model;
    const blocked=pending || !!store.state.busy || waitingForOutline();
    el('Pick').disabled=blocked || !window.__NATIVE_DESKTOP__ || window.__SOLVER_CAPS__?.cad===false;
    el('Edit').disabled=blocked;
    el('Edit').hidden=el('Loaded').hidden=!model;
    el('Pick').textContent=model?'替换':'导入 STEP';
    el('Summary').textContent=window.__SOLVER_CAPS__?.cad===false?'此版本未安装 STEP 组件':'STEP / STP · 几何参考';
    if(model) {
      const n=counts(model);
      el('Edit').textContent=model.detached?'查看装配':'校准';
      el('Summary').textContent=n.known+' 个位号 · '+(model.detached?'独立预览':n.aligned?n.aligned+' 个已关联':'STEP 装配');
      el('Summary').title=model.filename||'';
      el('Show').parentElement.hidden=model.detached===true;
      el('Show').checked=model.visible;
      if(shown!==model) el('Search').value='';
      renderParts();
    }
    if(waitingForOutline()) el('Summary').textContent='等待 Gerber 板框预览';
    shown=model;
  }
  function commit(detached) {
    if(project!==store.state.project || revision!==store.state.projectRevision || store.state.busy) {
      notice('工程已变化，请关闭后重新校准');return;
    }
    if(!detached && (!fit || el('Apply').disabled)) return;
    draft.detached=detached;draft.visible=!detached;
    draft.matches=matchPcbaParts(draft,detached?null:store.state.board,project);
    draft.selected_id=Object.hasOwn(draft.matches,draft.selected_id)?draft.selected_id:'';
    draft.board_mm=[store.state.board?.w||project.w,store.state.board?.h||project.h,project.thick];
    validatePcba(draft);dialog.close();apply(draft);
  }
  function select(id,focus=false) {
    const model=current(),p=model?.parts.find(p=>p.id===id);
    if(!model || !p || waitingForOutline()) return;
    if(model.detached && focus) {open(model,id);return;}
    model.selected_id=id;
    if(el('Part').value!==id) el('Search').value='';
    renderParts();
    if(!model.detached) {
      viewer()?.setPcbaSelection(id);
      const m=model.matches[id];
      if(isMatch(m)) {lastRef=m.ref;store.updateView({selectedComponentRef:m.ref,selectedItem:null});}
      if(focus) {
        if(!model.visible) {model.visible=true;el('Show').checked=true;store.emit('pcba');}
        locate(id);
      }
      document.getElementById('pickBadge3D').textContent=describe(model,p);
    }
  }
  el('Pick').onclick=()=>el('File').click();
  el('File').onchange=async e=>{
    const file=e.target.files[0];e.target.value='';
    if(!file || pending || store.state.busy) return;
    if(!/\.st(e)?p$/i.test(file.name) || file.size>64*1024*1024 || !file.size)
      return notify('请选择不超过 64 MiB 的非空 STEP / STP 文件',5000);
    const owner=store.state.project, rev=store.state.projectRevision;
    pending=true;
    try {
      const model=await request(file);
      validatePcba(model,false);
      if(owner!==store.state.project || rev!==store.state.projectRevision) throw Error('工程已变化，请重新导入装配');
      open({...model,filename:file.name});
    } catch(err) {notify('PCBA 导入失败 · '+err.message,7000);}
    finally {pending=false;sync();}
  };
  el('Edit').onclick=()=>{if(current() && !store.state.busy) open(current());};
  el('Body').onchange=()=>setBoard();
  el('Pose').onchange=resetPose;
  el('Reset').onclick=()=>{el('Pose').selectedIndex=0;resetPose();};
  for(const key of manual) el(key).oninput=updatePose;
  el('Confirm').onchange=refreshApproval;
  el('Plan').onclick=hidePreview;
  el('Orbit').onclick=()=>orbit();
  el('Apply').onclick=()=>commit(false);
  el('Keep').onclick=()=>commit(true);
  el('Remove').onclick=()=>{dialog.close();apply(null);};
  el('Close').onclick=el('Cancel').onclick=()=>dialog.close();
  dialog.addEventListener('close',()=>{if(!dialog.open) {hidePreview();plan=fit=source=draft=project=null;}});
  el('Show').onchange=()=>{
    const model=current();
    if(model) {model.visible=el('Show').checked;viewer()?.setPcbaVisible(model.visible);store.emit('pcba');}
  };
  el('Search').oninput=renderParts;
  el('Search').onkeydown=e=>{if(e.key==='Enter') {e.preventDefault();select(el('Part').value,true);}};
  el('Part').onchange=()=>{if(el('Part').value) select(el('Part').value);else renderParts();};
  el('Locate').onclick=()=>select(el('Part').value,true);
  window.addEventListener('pcba-pick',e=>select(e.detail?.id));
  window.addEventListener('pcb-desktop-ready',sync);
  store.subscribe((state,event)=>{
    const model=current();
    if(event==='board' && model && !model.detached && state.board &&
       !registrationFits(model,state.board,state.project)) {
      model.detached=true;model.visible=false;
      viewer()?.setPcba(null);sync();
      notify('板框或配准位置已改变，STEP 装配已切到独立预览，请重新校准',5000);
    }
    if(model!==shown || event==='project-loaded' || event==='pcba' || event==='board') sync();
    const ref=state.view.selectedComponentRef;
    if(event==='view' && ref!==lastRef && model && !model.detached) {
      lastRef=ref;
      const id=Object.keys(model.matches).find(k=>isMatch(model.matches[k]) && model.matches[k].ref===ref);
      if(id) select(id);
    }
  });
  sync();
  return {sync};
}
