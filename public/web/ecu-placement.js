import {
  angles, centerEcu, flipEcu, midpoint, normalAxis, partTranslation, placedPoint,
  plateClearances, roles, rotationMatrix, setAngles, translate,
} from './ecu-model.js';
import { pcbHoles, stepHoles, matchHoles, fitHoles } from './ecu-holes.js';

const tools = { move:'移动', rotate:'旋转与翻转', align:'对孔' };
const fixed = n => Number.isFinite(n) ? String(Number(n.toFixed(4))) : '—';
const xyz = ['X','Y','Z'];
const button = (id, label) => `<button type="button" class="btn btn-xs" id="ecu${id}">${label}</button>`;
const fields = (key, unit) => `<div class="ecu-offsets">${xyz.map((axis,i) =>
  `<div class="ecu-axis">
    <label for="ecu${key}${axis}">${axis} <small>${unit}</small></label>
    <button class="btn" data-axis="${i}" data-sign="-1" aria-label="${axis} 减小">−</button>
    <input type="number" step="any" required id="ecu${key}${axis}">
    <button class="btn" data-axis="${i}" data-sign="1" aria-label="${axis} 增大">+</button>
  </div>`).join('')}</div>`;
const menu = `
  <div class="ecu-tabs">${Object.entries(tools).map(([key,label]) =>
    `<button data-tool="${key}" class="btn">${label}</button>`).join('')}</div>
  <label class="ecu-target">操作对象<select id="ecuTarget"></select></label>
  <div data-tool-panel="move">
    <div class="ecu-row">
      <label>步长 <select id="ecuMoveStep">${[0.01,0.1,0.5,1,5,10].map(n =>
        `<option value="${n}" ${n===1?'selected':''}>${n} mm</option>`).join('')}</select></label>
      ${button('XY','XY 居中')}${button('Z','Z 居中')}
    </div>
    ${fields('Offset','mm')}
    <small id="ecuMoveHint"></small>
  </div>
  <div data-tool-panel="rotate">
    <div class="ecu-row">
      <label>步长 <select id="ecuAngleStep">${[1,5,15,45,90].map(n =>
        `<option value="${n}" ${n===90?'selected':''}>${n}°</option>`).join('')}</select></label>
      ${button('FlipX','绕 X 翻面')}${button('FlipY','绕 Y 翻面')}
    </div>
    ${fields('Angle','°')}
    <small>整组绕原装配中心按 X → Y → Z 旋转。翻面会互换上盖和底壳，板上 TIM 保持原位。</small>
  </div>
  <div data-tool-panel="align">
    <div class="ecu-row">${button('AutoFit','自动匹配')}${button('ManualFit','手选孔对')}<small id="ecuHoleCount"></small></div>
    <div id="ecuHolePick" hidden>
      <label class="ecu-target">PCB 孔<select id="ecuPcbHole"></select></label>
      <label class="ecu-target">STEP 孔<select id="ecuStepHole"></select></label>
    </div>
    <small>板面投影　<span style="color:#efbe33">○ PCB 孔</span>　<span style="color:#42b5d9">＋ STEP 孔</span></small>
    <div id="ecuFitText" role="status"></div>
    <div class="ecu-row">${button('UseFit','按建议移动')}<small>只调整 XY，保留 Z 和角度。</small></div>
  </div>
  <div class="ecu-row ecu-revert">${button('RestorePlacement','恢复初始姿态')}${button('JumpParts','材料与热接触 ↓')}</div>
  <div id="ecuClearance" role="status"></div>
  <small>净空与覆盖余量按等效平板计算，未检查零件间碰撞。</small>`;

export function mountPlacement(root, draft, project, board, initial, tool, redraw, markHoles) {
  const get = id => root.querySelector('#ecu'+id);
  root.innerHTML = menu;
  const target = get('Target');
  target.add(new Option('整个装配 · '+draft.parts.length+' 件','-1'));
  draft.parts.forEach((p,i) => target.add(new Option(p.id+' · '+p.name,String(i))));
  const moves = xyz.map(k => get('Offset'+k)), turns = xyz.map(k => get('Angle'+k));
  const allInputs = [...moves,...turns];
  const valid = () => allInputs.every(el => Number.isFinite(el.valueAsNumber) && Math.abs(el.valueAsNumber)<=1e7);
  const part = () => draft.parts[Number(target.value)];
  const pcb = pcbHoles(board,project);
  let manual = false, fit;
  function offsets() {
    if (part()) return partTranslation(draft,part());
    const center = placedPoint(draft,null,midpoint(draft.bounds));
    return center.map((v,i) => v-[project.w/2,project.h/2,0][i]);
  }
  function holes() {
    const step = stepHoles(part() ? [part()] : draft.parts, (p,v) => placedPoint(draft,p,v));
    get('HoleCount').textContent = 'PCB '+pcb.length+' 孔 · STEP '+step.length+' 孔';
    get('HolePick').hidden = !manual;
    function populate(select,arr) {
      const index = select.selectedIndex;
      select.replaceChildren(...arr.map(p => new Option(
        `${p.partId ?? p.kind}  Ø${fixed(p.d)}  (${fixed(p.x)}, ${fixed(p.y)})`)));
      if (index>=0 && index<arr.length) select.selectedIndex = index;
      return arr[select.selectedIndex];
    }
    fit = manual ? fitHoles([{pcb:populate(get('PcbHole'),pcb), step:populate(get('StepHole'),step)}])
      : matchHoles(pcb,step);
    if (manual && fit.ok) markHoles([fit.pairs[0].pcb],[fit.pairs[0].step]);
    else markHoles(pcb,step);
    const text = get('FitText');
    text.textContent = !pcb.length ? '当前 PCB 没有符合条件的安装孔。请核对钻孔文件。'
      : !step.length ? '没有可用的垂直圆孔。请检查姿态，旧工程可重新导入 STEP 以提取孔位。'
      : !fit.ok ? fit.reason
      : `${fit.pairs.length} 对孔 · ΔX ${fixed(fit.dx)} mm，ΔY ${fixed(fit.dy)} mm · ${manual?'单孔定位，方向需自行确认':'最大偏差 '+fixed(fit.maxError)+' mm'}`;
    if (fit.ok && !manual) {
      const list = document.createElement('details');
      list.innerHTML = '<summary>核对孔位（mm）</summary>';
      for (const {pcb:a,step:b} of fit.pairs) {
        const row = document.createElement('div');
        row.textContent = `${b.partId} (${fixed(b.x)}, ${fixed(b.y)}) → ${a.kind} (${fixed(a.x)}, ${fixed(a.y)})`;
        list.append(row);
      }
      text.append(list);
    }
    get('UseFit').disabled = !fit.ok || Math.hypot(fit.dx,fit.dy)<1e-7;
  }
  function refresh(edit = null) {
    const selected = Number(target.value);
    const pos = offsets(), rot = angles(draft);
    if (!edit) allInputs.forEach((el,i) => { el.value = Number((i<3 ? pos[i] : rot[i-3]).toFixed(8)); });
    get('MoveHint').textContent = part() ? '选中件为青色。数值为相对原装配的 PCB 轴偏移，居中按零件中心计算。'
      : '相对板框中心，板中面 Z = 0。从 L1 俯视，+X 向右，+Y 向上，+Z 朝向 L1。';
    const warning = get('Clearance');
    const plates = plateClearances(draft,project);
    const tilted = normalAxis(rotationMatrix(draft))<0;
    warning.classList.toggle('ecu-warning',!valid() || tilted || plates.some(p => !p.valid));
    warning.textContent = !valid() ? '请填入完整数值，绝对值不得超过 10⁷。预览保留上次有效位置。'
      : tilted ? '当前倾角可预览和保存。热耦合要求等效盖板与 PCB 平行。'
      : plates.map(p => `${roles[p.role]}净空 ${fixed(p.gap)} mm，覆盖余量 ${fixed(p.margin)} mm${p.valid?'':' · 请核对'}`).join('\n')
        || '在下方指定上盖与底壳，可检查净空。';
    if (tool==='align') holes();
    const different = (a,b) => a.some((v,i) => Math.abs(v-b[i])>1e-8);
    const changed = different(rot,angles(initial)) || different(draft.offset_mm,initial.offset_mm) ||
      draft.parts.some((p,i) => different(p.shift_mm ?? [0,0,0],initial.parts[i].shift_mm ?? [0,0,0]) || p.role!==initial.parts[i].role);
    redraw(selected,valid(),changed);
  }
  function move(axis,delta) {
    if (!valid() || !Number.isFinite(delta)) return;
    translate(draft,part(),[0,1,2].map(i => i===axis ? delta : 0));
    refresh();
  }
  function switchTool(next) {
    if (tool==='align' && next!=='align') markHoles();
    tool = next;
    for (const tab of root.querySelectorAll('[data-tool]')) tab.setAttribute('aria-pressed',String(tab.dataset.tool===tool));
    for (const panel of root.querySelectorAll('[data-tool-panel]')) panel.hidden = panel.dataset.toolPanel!==tool;
    target.disabled = tool==='rotate';
    if (target.disabled) target.value = '-1';
    refresh();
  }
  root.querySelectorAll('[data-tool]').forEach(b => { b.onclick = () => switchTool(b.dataset.tool); });
  target.onchange = () => { manual = false; refresh(); };
  allInputs.forEach((el,i) => {
    el.oninput = () => {
      if (valid()) {
        if (i<3) translate(draft,part(),moves.map((v,k) => v.valueAsNumber-offsets()[k]));
        else setAngles(draft,turns.map(v => v.valueAsNumber));
      }
      refresh(el);
    };
  });
  root.querySelectorAll('[data-axis]').forEach(b => {
    b.onclick = () => {
      if (!valid()) return;
      const i = Number(b.dataset.axis);
      if (tool==='move') return move(i,Number(b.dataset.sign)*Number(get('MoveStep').value));
      const a = angles(draft);
      a[i] = (a[i]+Number(b.dataset.sign)*Number(get('AngleStep').value))%360;
      setAngles(draft,a);
      refresh();
    };
  });
  for (const axes of ['XY','Z']) get(axes).onclick = () => {
    if (part()) {
      const c = placedPoint(draft,part(),midpoint(part().bounds));
      translate(draft,part(),[project.w/2,project.h/2,0].map((v,i) => axes.includes(xyz[i]) ? v-c[i] : 0));
    } else centerEcu(draft,project,axes.toLowerCase());
    refresh();
  };
  for (const axis of ['X','Y']) get('Flip'+axis).onclick = () => { flipEcu(draft,axis.toLowerCase()); refresh(); };
  get('RestorePlacement').onclick = () => {
    setAngles(draft,angles(initial));
    draft.offset_mm = [...initial.offset_mm];
    draft.parts.forEach((p,i) => {
      const src = initial.parts[i];
      if (src.shift_mm) p.shift_mm = [...src.shift_mm];
      else delete p.shift_mm;
      p.role = src.role;
    });
    refresh();
  };
  get('JumpParts').onclick = () => document.getElementById('ecuParts').closest('section').scrollIntoView({block:'start'});
  get('AutoFit').onclick = () => { manual=false; holes(); };
  get('ManualFit').onclick = () => { manual=true; holes(); };
  get('PcbHole').onchange = get('StepHole').onchange = holes;
  get('UseFit').onclick = () => {
    if (fit?.ok) { translate(draft,part(),[fit.dx,fit.dy,0]); refresh(); }
  };
  switchTool(tool);
  return {move,refresh,valid};
}
