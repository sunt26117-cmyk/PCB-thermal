import { sampleFieldAtMM } from './physics-utils.js';
import { prepareDialog } from './modal.js';

const coords = ['xmin', 'ymin', 'xmax', 'ymax'];
const number = (name, label, value = '', attrs = '') =>
  `<label class="field">${label}<input type="number" name="${name}" value="${value}" required step="any" ${attrs}></label>`;
const bounds = prefix => '<div class="hp-bounds">' + coords.map(k => number(prefix + k, k)).join('') + '</div>';

function createDialog() {
  const dialog = document.createElement('dialog');
  dialog.id = 'dlgHybrid';
  dialog.className = 'cae-modal';
  dialog.innerHTML = `
    <header class="modal-head"><div><h2>局部混合网格复核</h2>
      <p>三角形与四边形有限元 · 使用当前板图和叠层，单独计算，不覆盖整板结果</p></div></header>
    <section class="modal-content">
      <form id="hpForm"><fieldset>
        <div class="sub-box">
          <div class="sub-box-title">板内窗口 · mm <span id="hpSize"></span></div>
          <div class="note-hint">以板框左下角为原点，Y 向上。切边避开钻孔。</div>
          ${bounds('')}
          <label class="check-label"><input type="checkbox" name="mapped" disabled> 稳态切边沿用整板当前帧（逐层）</label>
          <div id="hpFrame" class="note-hint"></div>
          <div class="form-grid-3">
            ${number('pitch','<span id="hpPitchLabel">热网格 mm</span>',.25,'min=".005" max="10"')}
            ${number('cut','切边恒温 °C')}
            ${number('h','对流 W/(m²·K)',10,'min="0"')}
          </div>
          <label class="check-label"><input type="checkbox" name="loadAdaptive" aria-describedby="hpAdaptiveHint"> 负载驱动分级加密</label>
          <div id="hpAdaptiveHint" class="note-hint" hidden>
            粗网格预解按输入电流和热源功耗估算铜损和温度梯度，再结合距离确定加密范围。保护电极、过孔和热源，远处步长可依次放大为最小步长的 2、4、8 倍。构网优先保留真实窄缝和孔边轮廓，抑制孔边、斜边的碎三角。预解和重新构网有额外开销。
          </div>
          <fieldset id="hpAdaptive" hidden disabled>
            <label class="field">三角形最短边下限 mm
              <input type="number" name="minEdge" min="0" step="any" aria-describedby="hpMinEdgeHint">
            </label>
            <div id="hpMinEdgeHint" class="note-hint">留空或填 0 使用自动控制。真实窄缝等几何特征使严格下限无法满足时，求解会停止并报告原因。</div>
          </fieldset>
        </div>
        <div class="sub-box">
          <div class="sub-box-title">单层通流 · 留空仅算热
            <button class="btn btn-xs" id="hpRead" type="button">读取网络与引脚</button></div>
          <label class="field">网络名称<input name="net" type="text" list="hpNets" placeholder="纯热复核" autocomplete="off"></label>
          <datalist id="hpNets"></datalist><datalist id="hpPins"></datalist>
          <fieldset id="hpElectric" hidden disabled>
            <div class="form-grid">
              <label class="field">入口引脚 ID<input type="text" name="source" list="hpPins" required></label>
              <label class="field">出口引脚 ID<input type="text" name="sink" list="hpPins" required></label>
            </div>
            <div id="hpPinLocation" class="note-hint"></div>
            <div class="form-grid-3">
              ${number('amps','电流 A')}${number('diameter','接触直径 mm',.6,'min=".01"')}
              ${number('ep','<span id="hpElectricPitchLabel">电网格 mm</span>',.25,'min=".005" max="10"')}
            </div>
          </fieldset>
        </div>
        <div class="sub-box">
          <label class="check-label"><input type="checkbox" name="heater"> 施加矩形热源 · mm</label>
          <fieldset id="hpHeater" hidden disabled>
            ${bounds('heat')}
            <div class="form-grid"><label class="field">铜层<select name="layer"></select></label>
              ${number('watts','总功率 W','','min="0"')}</div>
          </fieldset>
        </div>
        <div class="sub-box">
          <label class="check-label"><input type="checkbox" name="transient"> 从环境温度开始瞬态计算</label>
          <fieldset id="hpTime" hidden disabled>
            <div class="form-grid">${number('dt','步长 s',.1,'min="1e-9"')}
              <label class="field">步数<input type="number" name="steps" min="1" max="500" value="10" required></label></div>
          </fieldset>
        </div>
      </fieldset></form>
      <section class="hp-view">
        <div class="row-between">
          <label>复核视图 <select id="hpLayer" disabled class="cae-input" style="width:auto"></select></label>
          <label class="check-label"><input type="checkbox" id="hpLines" checked> 单元边界</label>
        </div>
        <div class="hp-preview">
          <canvas aria-label="局部求解网格、热层温度与电位"></canvas>
          <p>填写窗口坐标，设置热源或通流条件<br>计算后可切换热层与电网格</p>
        </div>
        <div class="hp-report"></div>
        <div class="note-hint">切边指定恒温或冻结整板当前帧，上下表面对流。过孔参与导热，电流仅在同层隔离铜片的两个面接触间流动。
          请单独设置激励，整板器件功耗、端口和时序不会自动带入。</div>
      </section>
    </section>
    <footer class="modal-foot"><span role="status" class="modal-status"></span>
      <button type="button" class="btn" id="hpCancel" hidden>取消计算</button>
      <button type="submit" class="btn btn-primary" form="hpForm" id="hpRun">运行局部复核</button></footer>`;
  prepareDialog(dialog);
  document.body.append(dialog);
  return dialog;
}

export function patchConfig(fields) {
  const n = k => fields[k].valueAsNumber;
  const box = prefix => {
    const b = coords.map(k => n(prefix+k));
    if (!(b[2] > b[0] && b[3] > b[1])) throw Error('请检查' + (prefix ? '热源' : '窗口') + '坐标，最大值须大于最小值');
    return b;
  };
  const cfg = { bounds_mm: box(''), pitch_mm: n('pitch'), h: n('h'), cut_C: n('cut'), view: true };
  if (fields.loadAdaptive.checked) {
    cfg.load_adaptive = true;
    const edge = n('minEdge');
    if (edge > 0) cfg.min_edge_mm = edge;
  }
  const net = fields.net.value.trim();
  if (net) {
    const source = fields.source.value.trim(), sink = fields.sink.value.trim();
    if (!source || !sink || source === sink) throw Error('请指定两个不同的同层引脚');
    Object.assign(cfg, { net, source, sink, current_A: n('amps'), contact_mm: n('diameter'), electric_pitch_mm: n('ep') });
  }
  if (fields.heater.checked) cfg.heaters = [{ layer: Number(fields.layer.value), bounds_mm: box('heat'), power_W: n('watts') }];
  if (fields.transient.checked) Object.assign(cfg, { dt_s: n('dt'), steps: n('steps') });
  return cfg;
}

function canMap(state) {
  const {result, project, view} = state;
  const meta = result?.data?.fields_meta;
  return !!(result?.fieldData && !result.stale && meta && meta.layers === project.layers &&
    view.caseIdx >= 0 && view.caseIdx < meta.cases && view.momentIdx >= 0 && view.momentIdx < meta.moments);
}

// Include every cell centre inside the cut. Piecewise linear interpolation
// on each edge then reproduces the selected board frame's bilinear trace.
export function cutProfile(state, [x0,y0,x1,y1]) {
  if (!canMap(state)) throw Error('请先计算整板温度场，并确认结果尚未过期');
  const { result, project, view } = state, meta = result.data.fields_meta;
  const { w, h } = project;
  if (x0 < 0 || y0 < 0 || x1 > w || y1 > h) throw Error('切边超出整板温度场');
  const knots = (a,b,width,n) => [a, ...Array.from({length:n}, (_,i)=>(i+.5)*width/n)
    .filter(x=>x>a && x<b), b];
  const x = knots(x0,x1,w,meta.nx), y = knots(y0,y1,h,meta.ny);
  const side = (along, fixed, horizontal) => Array.from({length:meta.layers}, (_,k) => along.map(t => {
    const point = sampleFieldAtMM(result.fieldData, meta, view.momentIdx, view.caseIdx, k,
      horizontal?t:fixed, horizontal?fixed:t, w, h, result.snapshotAmbient ?? project.ambient);
    if (!Number.isFinite(point?.bilinearTempC)) throw Error('窗口切边经过无效温度格，请调整窗口');
    return point.bilinearTempC;
  }));
  return {x,y,bottom:side(x,y0,true),top:side(x,y1,true),left:side(y,x0,false),right:side(y,x1,false)};
}

function draw(canvas, result, layer, lines) {
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const density = window.devicePixelRatio || 1;
  canvas.width = width * density;
  canvas.height = height * density;
  if (!result) return;
  const ctx = canvas.getContext('2d');
  ctx.scale(density, density);
  const [left, bottom, right, top] = result.bounds_mm;
  const scale = Math.min((width-24)/(right-left), (height-52)/(top-bottom));
  const mesh = layer === 'electric' ? result.electric : result.thermal;
  const electric = layer === 'electric';
  const values = electric ? mesh.voltage_V?.map(v => v * 1000) : mesh.temperature_C[layer];
  let lo = Infinity, hi = -Infinity;
  for (const v of values ?? []) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const xy = mesh.xy.map(([x,y]) => [width/2 + (x-(left+right)/2)*scale, (height-28)/2 - (y-(bottom+top)/2)*scale]);
  const color = f => `hsl(${219-216*f} 84% 58%)`;
  ctx.strokeStyle = 'rgba(3,15,33,.58)';
  ctx.lineWidth = .65;
  for (const cells of [mesh.quad, mesh.tri]) {
    for (const cell of cells) {
      ctx.beginPath();
      let total = 0;
      for (const i of cell) {
        ctx.lineTo(xy[i][0], xy[i][1]);
        if (values) total += values[i];
      }
      ctx.closePath();
      ctx.fillStyle = values ? color((total/cell.length-lo)/Math.max(1e-9,hi-lo))
        : cell.length === 4 ? '#53cad3' : '#ffbc63';
      ctx.fill();
      if (lines) ctx.stroke();
    }
  }
  ctx.font = '12px sans-serif';
  ctx.fillStyle = '#d9e5fa';
  ctx.textAlign = 'center';
  if (values) {
    const ramp = ctx.createLinearGradient(18,0,width-18,0);
    for (let i=0; i<=20; i++) ramp.addColorStop(i/20, color(hi-lo < 1e-9 ? 0 : i/20));
    ctx.fillText(`${electric ? "节点电位" : "节点温度"} ${lo.toFixed(3)} – ${hi.toFixed(3)} ${electric ? "mV" : "°C"}  ·  单元节点均值`, width/2, height-18, width-24);
    ctx.fillStyle = ramp;
    ctx.fillRect(18,height-11,width-36,4);
  } else {
    ctx.fillText('电网格  ·  橙色三角形 / 青色四边形', width/2, height-12, width-24);
  }
}

function report(r) {
  const end = r.history.at(-1);
  const rows = [
    `${r.electric ? "电热耦合 · " + r.current_A + " A" : "纯热"}  ·  ${r.mapped_cut ? '逐层切边' : '切边 '+r.cut_C+' °C'}  ·  板图 ${r.import_s.toFixed(2)} s  ·  建模 ${r.build_s.toFixed(2)} s  ·  求解 ${r.solve_s.toFixed(2)} s`,
    `${end ? Number(end.time_s.toPrecision(6))+' s 末态' : '稳态'}峰温  ${r.peak_C.toFixed(3)} °C  ·  L${r.peak_layer+1}  (${r.peak_xy_mm.map(v=>v.toFixed(3)).join(', ')}) mm`,
    `热网格每层  △ ${r.thermal_xy_tri}  □ ${r.thermal_xy_quad}  ·  共 ${r.thermal_nodes} 节点  ·  ${r.vias} 个导热孔`,
  ];
  if (r.electric) rows.push(
    `电网格 L${r.layer+1}  △ ${r.electric_tri}  □ ${r.electric_quad}  ·  ${r.electric_nodes} 节点  ·  ${r.iterations} 次迭代`,
    `压降 ${(r.drop_V*1000).toPrecision(5)} mV  ·  焦耳热 ${r.joule_W.toPrecision(5)} W  ·  映射误差 ${r.projection_error_W.toExponential(1)} W`);
  if (r.load_adaptive) {
    const { pilot_s, thermal, electric, geometry } = r.load_adaptive;
    const mm = value => Number(value.toPrecision(6));
    const sizes = ({ min_mm, max_mm, core_pct }) =>
      `${mm(min_mm)} – ${mm(max_mm)} mm  ·  最细目标面积 ${core_pct.toFixed(1)}%`;
    rows.push(`负载驱动分级加密  ·  预解 ${pilot_s.toFixed(3)} s`,
      `热网格目标步长 ${sizes(thermal)}`);
    if (electric) rows.push(`电网格目标步长 ${sizes(electric)}`);
    if (geometry) {
      const edge = geometry.min_edge_mm == null ? '无三角形' : mm(geometry.min_edge_mm) + ' mm';
      rows.push(`三角形最短边 ${edge}  ·  短边低于各网最小步长 10% 的三角形 ${geometry.short_triangles} 个`,
        `孔边界点 ${geometry.rim_vertices_before} → ${geometry.rim_vertices_after} 个`);
    }
  }
  rows.push(`热源 ${r.heater_W.toPrecision(4)} W  ·  切边 ${r.cut_W.toPrecision(4)} W  ·  对流 ${r.convection_W.toPrecision(4)} W`,
    `储热速率 ${r.storage_W.toPrecision(4)} W  ·  热平衡误差 ${r.balance_W.toExponential(1)} W`, ...r.warnings);
  return rows.join('\n');
}

export function initHybridPatch({ button, state, request, cancel }) {
  const enable = () => { button.style.display = ''; };
  if (window.__NATIVE_DESKTOP__) enable();
  else window.addEventListener('pcb-desktop-ready', enable, { once: true });

  let dialog, open;
  button.onclick = () => {
    if (!window.__NATIVE_DESKTOP__ || state.busy) return;
    if (!dialog) {
      dialog = createDialog();
      open = bind(dialog, state, request, cancel);
    }
    open();
  };
}

function bind(dialog, state, request, cancel) {
  const $ = s => dialog.querySelector(s);
  const form = $('form'), fields = form.elements, status = $('.modal-status');
  const layer = $('#hpLayer'), lines = $('#hpLines'), canvas = $('canvas');
  const close = $('.modal-dismiss'), run = $('#hpRun'), stop = $('#hpCancel');
  let result, nets = [], revision;
  const paint = () => draw(canvas, result, layer.value, lines.checked);
  new ResizeObserver(paint).observe(canvas);
  layer.onchange = lines.onchange = paint;
  function syncFields() {
    const net = fields.net.value.trim();
    const adaptive = fields.loadAdaptive.checked;
    $('#hpAdaptiveHint').hidden = !adaptive;
    $('#hpAdaptive').hidden = $('#hpAdaptive').disabled = !adaptive;
    $('#hpPitchLabel').textContent = adaptive ? '热网格最小步长 mm' : '热网格 mm';
    $('#hpElectricPitchLabel').textContent = adaptive ? '电网格最小步长 mm' : '电网格 mm';
    for (const [selector, enabled] of [['#hpElectric', net], ['#hpHeater', fields.heater.checked], ['#hpTime', fields.transient.checked]]) {
      $(selector).hidden = $(selector).disabled = !enabled;
    }
    fields.mapped.disabled = fields.transient.checked || !canMap(state);
    if (fields.mapped.disabled) fields.mapped.checked = false;
    fields.cut.disabled = fields.mapped.checked;
    $('#hpFrame').textContent = fields.transient.checked ? '瞬态采用固定切边温度' :
      canMap(state) ? `工况 ${state.view.caseIdx+1} · 帧 ${state.view.momentIdx+1} · 仅读取边缘温度` : '逐层切边需要有效的整板温度场';
    const pins = nets.find(n => n.name === net)?.pins || [];
    const location = p => `L${p.layer+1} (${p.x.toFixed(3)}, ${p.y.toFixed(3)}) mm`;
    $('#hpPins').replaceChildren(...pins.map(p => new Option(location(p), p.id)));
    $('#hpPinLocation').textContent = [fields.source, fields.sink]
      .map(f => pins.find(p => p.id === f.value.trim())).filter(Boolean)
      .map(p => p.id + ' · ' + location(p)).join('  →  ');
  }
  function display(data) {
    result = data;
    layer.disabled = lines.disabled = !data;
    layer.replaceChildren(...(data?.thermal.temperature_C || []).map((_,i) => new Option('热层 L'+(i+1), i)));
    if (data?.electric) layer.add(new Option('电网格 · 电位 L'+(data.layer+1), 'electric'));
    if (data) layer.value = String(data.peak_layer);
    $('.hp-preview p').hidden = !!data;
    $('.hp-report').textContent = data ? report(data) : '';
    paint();
  }
  function message(text, error = false) {
    status.textContent = text;
    status.toggleAttribute('data-error', error);
  }
  form.oninput = event => {
    if (event.target === fields.net) fields.source.value = fields.sink.value = '';
    syncFields();
    if (result) display(null);
    message('');
  };
  async function submit(inspect) {
    if (run.disabled) return;
    try {
      const config = inspect ? null : patchConfig(fields);
      if (config && fields.mapped.checked) {
        delete config.cut_C;
        config.cut_profile = cutProfile(state, config.bounds_mm);
      }
      close.disabled = run.disabled = $('fieldset').disabled = true;
      stop.hidden = false;
      message(inspect ? '正在读取铜网与引脚…' : config.load_adaptive ? '正在预解、分级构网并求解…' : '正在划分网格并求解…');
      const data = await request(config);
      if (inspect) {
        nets = data.nets;
        $('#hpNets').replaceChildren(...nets.map(n => new Option(n.pins.length+' 个引脚', n.name)));
        syncFields();
        message(`已识别 ${nets.length} 个网络。请选择同一网络、同一铜层的两个面接触引脚。`);
      } else {
        display(data);
        message('局部复核完成');
      }
    } catch (err) {
      message(err.message || String(err), true);
    } finally {
      close.disabled = run.disabled = $('fieldset').disabled = false;
      stop.hidden = true;
    }
  }
  form.onsubmit = event => { event.preventDefault(); void submit(false); };
  $('#hpRead').onclick = () => submit(true);
  stop.onclick = () => { message('正在取消…'); cancel(); };
  dialog.oncancel = event => { if (run.disabled) { event.preventDefault(); stop.click(); } };
  dialog.onkeydown = event => event.stopPropagation();
  return () => {
    const p = state.project;
    if (revision !== state.projectRevision) {
      revision = state.projectRevision;
      form.reset();
      fields.cut.value = p.ambient;
      fields.layer.replaceChildren(...Array.from({ length: p.layers }, (_,i) => new Option('L'+(i+1),i)));
      nets = [];
      $('#hpNets').replaceChildren();
      $('#hpSize').textContent = `${p.w} × ${p.h} mm · 环境 ${p.ambient} °C`;
      syncFields();
      display(null);
      message(p.files?.length ? '' : '请先导入含铜层的 Gerber 工程');
    }
    if (result?.mapped_cut) display(null);
    syncFields();
    dialog.showModal();
  };
}
