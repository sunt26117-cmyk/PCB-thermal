import { sampleFieldAtMM } from './physics-utils.js';
import { HYBRID_QUALITY_LABELS, hybridSizeText, normalizeHybridQuality } from './hybrid-quality.js';
import { prepareDialog } from './modal.js';

const coords = ['xmin', 'ymin', 'xmax', 'ymax'];
const coordPlaceholders = { xmin: '0', ymin: '0', xmax: '20', ymax: '20' };
const number = (name, label, value = '', attrs = '') =>
  `<label class="field">${label}<input type="number" name="${name}" value="${value}" required step="any" ${attrs}></label>`;
const bounds = prefix => '<div class="hp-bounds">' + coords.map(k =>
  number(prefix + k, k, '', prefix ? '' : `placeholder="${coordPlaceholders[k]}"`)
).join('') + '</div>';

export function automaticHybridRequest(project, electrical, native) {
  const enabled = electrical
    ? ['coupled', 'ampacity', 'dc'].includes(electrical.action)
      && (electrical.thermal_mode ?? (electrical.action === 'dc' ? project.electrical?.thermal_mode : null)) === 'smart'
    : !project.ecu?.enabled && project.submodel?.enabled && project.submodel.smart_mesh === true;
  return native && enabled ? {
    auto_hybrid: true, hybrid_primary: project.hybrid_primary !== false,
    ...(project.mixed_backend ? { mixed_backend: project.mixed_backend } : {}),
    hybrid_quality: normalizeHybridQuality(project.hybrid_quality),
  } : {};
}

export function automaticHybridSummary(result) {
  const auto = result?.data?.auto_hybrid;
  if (result?.stale) return null;
  const mixed = result?.data?.mixed_mesh;
  const fallback = mixed?.active === false ? `整板已回退 · ${mixed.reason}` : '';
  if (typeof auto?.active !== 'boolean') return fallback ? { windows: [], text: fallback } : null;
  const windows = auto.active && Array.isArray(auto.windows)
    ? auto.windows.filter(window => window?.bounds_mm?.length === 4 && (window.thermal?.temperature_C?.length ||
      (window.scope === 'board' && window.electric?.xy?.length && window.electric.voltage_V?.length)))
    : [];
  if (fallback) return { windows, text: fallback + (windows.length ? ` · 另有 ${windows.length} 个局部窗口` : '') };
  if (auto.scope === 'board' && windows.length) {
    const row = windows[0];
    if (!row.thermal) {
      const grid = row.electric;
      return { windows, text: `冷态直流 · ${grid.xy.length.toLocaleString()} 电节点 · 三角形 ${grid.tri.length} · 四边形 ${grid.quad.length} · ${row.backend.electric.actual}` };
    }
    const label = Number.isFinite(row.sample_current_A) ? `载流反推 · 试算 ${Number(row.sample_current_A.toPrecision(6))} A` : '整板主求解';
    return { windows, text: `${label} · ${row.thermal_nodes.toLocaleString()} 热节点 · ${row.backend.thermal.actual}` };
  }
  if (!windows.length) {
    const reason = typeof auto.reason === 'string' && auto.reason ? ` · ${auto.reason}` : '';
    return { windows, text: `本次未生成局部混合网格${reason}` };
  }
  const peaks = windows.map(window => window.peak_C).filter(Number.isFinite);
  const peak = peaks.length ? ` · 窗内最高 ${Math.max(...peaks).toFixed(2)} °C` : '';
  return { windows, text: `本次已计算 ${windows.length} 个窗口${peak}` };
}

function createDialog() {
  const dialog = document.createElement('dialog');
  dialog.id = 'dlgHybrid';
  dialog.className = 'cae-modal';
  dialog.tabIndex = -1;
  dialog.innerHTML = `
    <header class="modal-head"><div><h2>局部混合网格复核</h2>
      <p>三角形与四边形有限元 · 使用当前板图和叠层，单独计算，不覆盖整板结果</p></div></header>
    <section class="modal-content">
      <form id="hpForm"><fieldset>
        <div class="sub-box">
          <div class="sub-box-title">
            <span>板内窗口 · mm</span>
            <div class="row-bar">
              <span id="hpSize" class="unit"></span>
              <button class="btn btn-xs" id="hpPickRect" type="button" title="临时关闭弹窗并在 2D 画布上拖拽框选复核窗口">在 2D 框选</button>
            </div>
          </div>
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
          <label id="hpLayerWrap" class="hp-layer-wrap">复核视图 <select id="hpLayer" disabled class="cae-input" style="width:auto"></select></label>
          <label class="check-label"><input type="checkbox" id="hpLines" checked> 单元边界</label>
        </div>
        <div class="hp-preview">
          <canvas aria-label="局部求解网格、热层温度与电位"></canvas>
          <p>填写窗口坐标或点击「在 2D 框选」<br>计算后可切换热层与电网格</p>
        </div>
        <div class="hp-report"></div>
        <div class="note-hint">切边指定恒温或冻结整板当前帧，上下表面对流。过孔参与导热，电流仅在同层隔离铜片的两个面接触间流动。
          请单独设置激励，整板器件功耗、端口和时序不会自动带入。</div>
      </section>
    </section>
    <footer class="modal-foot"><span role="status" class="modal-status"></span>
      <button type="button" class="btn modal-close" id="hpCloseBtn">关闭</button>
      <button type="button" class="btn btn-danger" id="hpCancel" hidden>取消计算</button>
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

const fitView = { zoom: 1, x: 0, y: 0 };
const maxZoom = 128;

// Store the offset in board mm. The layer, field type and screen DPI do not
// change which point is being inspected. Reserve a fixed strip for the legend.
function plotScale([left, bottom, right, top], width, height) {
  return Math.max(1e-9, Math.min((width-24)/(right-left), (height-52)/(top-bottom)));
}

export function moveHybridView(camera, bounds, width, height, { factor = 1, dx = 0, dy = 0,
    x = width/2, y = (height-28)/2 } = {}) {
  const zoom = Math.max(1, Math.min(maxZoom, camera.zoom*factor));
  if (zoom === 1) return fitView;
  const scale = plotScale(bounds, width, height);
  const move = (offset, cursor, delta, span) => {
    const next = offset + (cursor*(1/zoom-1/camera.zoom) + delta/zoom)/scale;
    return Math.max(-span/2, Math.min(span/2, next));
  };
  return { zoom, x: move(camera.x, x-width/2, dx, bounds[2]-bounds[0]),
    y: move(camera.y, y-(height-28)/2, dy, bounds[3]-bounds[1]) };
}

function draw(canvas, result, layer, lines, showField = true, electricLayer = 0, camera = fitView) {
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const density = window.devicePixelRatio || 1;
  canvas.width = width * density;
  canvas.height = height * density;
  if (!result) return;
  const ctx = canvas.getContext('2d');
  ctx.scale(density, density);
  const [left, bottom, right, top] = result.bounds_mm;
  const scale = plotScale(result.bounds_mm, width, height)*camera.zoom;
  const cx = (left+right)/2-camera.x, cy = (bottom+top)/2+camera.y;
  const plotHeight = height-28;
  const mesh = layer === 'electric' ? result.electric : result.thermal;
  const electric = layer === 'electric';
  const values = showField ? electric ? mesh.voltage_V : mesh.temperature_C[layer] : null;
  const unitScale = electric ? 1000 : 1;
  const minimumSpan = 1e-9 / unitScale;
  let lo = Infinity, hi = -Infinity;
  const filtered = electric && Array.isArray(mesh.layer);
  if (filtered && !mesh.layer.includes(electricLayer)) {
    ctx.fillStyle = '#d9e5fa';
    ctx.textAlign = 'center';
    ctx.fillText('该层没有参与求解的电网络', width/2, height/2);
    return;
  }
  for (let i=0; i<(values?.length ?? 0); i++) {
    if (filtered && mesh.layer[i] !== electricLayer) continue;
    lo = Math.min(lo, values[i]); hi = Math.max(hi, values[i]);
  }
  const xy = mesh.xy;
  const xMin = cx-width/(2*scale), xMax = cx+width/(2*scale);
  const yMin = cy-plotHeight/(2*scale), yMax = cy+plotHeight/(2*scale);
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, width, plotHeight);
  ctx.clip();
  ctx.translate(width/2, plotHeight/2);
  ctx.scale(scale, -scale);
  ctx.translate(-cx, -cy);
  const color = f => `hsl(${219-216*f} 84% 58%)`;
  ctx.strokeStyle = 'rgba(3,15,33,.58)';
  ctx.lineWidth = .65/scale;
  for (const cells of [mesh.quad, mesh.tri]) {
    for (const cell of cells) {
      if (filtered && mesh.layer[cell[0]] !== electricLayer) continue;
      // Skip only cells wholly beyond a shared clip plane. A large cell
      // crossing the viewport is visible even if all its vertices are outside.
      if (camera.zoom > 1) {
        let outside = 15;
        for (const i of cell) {
          const p = xy[i];
          outside &= (p[0] < xMin ? 1 : p[0] > xMax ? 2 : 0) | (p[1] < yMin ? 4 : p[1] > yMax ? 8 : 0);
          if (!outside) break;
        }
        if (outside) continue;
      }
      ctx.beginPath();
      let total = 0;
      for (const i of cell) {
        ctx.lineTo(xy[i][0], xy[i][1]);
        if (values) total += values[i];
      }
      ctx.closePath();
      ctx.fillStyle = values ? color((total/cell.length-lo)/Math.max(minimumSpan,hi-lo))
        : cell.length === 4 ? '#53cad3' : '#ffbc63';
      ctx.fill();
      if (lines) ctx.stroke();
    }
  }
  ctx.restore();
  ctx.font = '12px sans-serif';
  ctx.fillStyle = '#d9e5fa';
  ctx.textAlign = 'center';
  if (values) {
    const ramp = ctx.createLinearGradient(18,0,width-18,0);
    for (let i=0; i<=20; i++) ramp.addColorStop(i/20, color(hi-lo < minimumSpan ? 0 : i/20));
    ctx.fillText(`${electric ? '节点电位' : '节点温度'} ${(lo*unitScale).toFixed(3)} – ${(hi*unitScale).toFixed(3)} ${electric ? 'mV' : '°C'}  ·  单元节点均值`, width/2, height-16, width-24);
    ctx.fillStyle = ramp;
    ctx.fillRect(18,height-11,width-36,4);
  } else {
    ctx.fillText(`${electric ? '电网格' : '热网格'}  ·  橙色三角形 / 青色四边形`, width/2, height-12, width-24);
  }
}

export function hybridPatchReport(r, automatic = false) {
  if (r.scope === 'board' && r.electric && !r.thermal) {
    const e = r.electric;
    return [
      `冷态直流 · ${r.networks} 路电网 · ${e.xy.length} 电节点`,
      `三角形 ${e.tri.length} · 四边形 ${e.quad.length} · 镀孔 ${r.vias}`,
      `${HYBRID_QUALITY_LABELS[r.quality.preset]} · 实际目标步长 ${hybridSizeText(r.quality.pitch_mm)} mm · ${r.backend.electric.actual}`,
      ...(r.backend.electric.fallbacks || []), ...(r.warnings || []),
    ].join('\n');
  }
  const end = r.history?.at(-1);
  const position = r.peak_xy_mm.map(v => v.toFixed(3)).join(', ');
  const time = Number.isFinite(r.time_s) ? `${Number(r.time_s.toPrecision(6))} s 工况` : '稳态工况';
  if (r.scope === 'board') {
    const rows = [
      `${time}整板峰温 ${r.peak_C.toFixed(3)} °C  ·  L${r.peak_layer+1} (${position}) mm`,
      `${HYBRID_QUALITY_LABELS[r.quality.preset]} · 方格 ${hybridSizeText(r.quality.pitch_mm)} mm · 三角短边目标 ${hybridSizeText(r.quality.triangle_mm)} mm`,
      `热节点 ${r.thermal_nodes} · 三角形 ${r.thermal_xy_tri} · 四边形 ${r.thermal_xy_quad} · 镀孔 ${r.vias}`,
    ];
    if (Number.isFinite(r.sample_current_A)) {
      rows.unshift(`载流反推试算场 · 首路 ${Number(r.sample_current_A.toPrecision(6))} A · 允许电流请查看反推区间`);
    }
    if (Number.isFinite(r.geometry?.min_edge_mm)) {
      rows.push(`热网格实际最短边 ${Number(r.geometry.min_edge_mm.toPrecision(4))} mm · 约束内部节点 ${r.geometry.constrained_xy ?? 0} 个/层`);
    }
    if (r.electric) rows.push(`${r.networks} 路电网 · ${r.electric.xy.length} 电节点 · 功率投影误差 ${r.mapping_max_error_W.toExponential(2)} W`);
    for (const [key, label] of [['thermal','热'], ['electric','电']]) {
      const s = r.backend[key];
      if (s?.mkl_fallback) rows.push(`${label}求解回退 · ${s.mkl_fallback}`);
      if (s?.actual) rows.push(`${label}求解 · ${r.backend.requested} → ${s.actual}  ·  最大相对残差 ${s.max_relative_residual.toExponential(1)}`,
        ...s.fallbacks.map(reason => `${label}求解回退 · ${reason}`));
    }
    if (r.feedback?.refined_cells) rows.push(`根据初算细化 ${r.feedback.refined_cells} 个区域`);
    const sections = r.current_sections;
    const grade = r.section_grade;
    if (sections) {
      const count = grade?.accepted ?? 0;
      const extra = grade?.limited ? ' · 受网格预算限制' : '';
      rows.push(`铜颈与拥挤 · 复核 ${sections.checked} 个截面 · 初算追加细化 ${count} 处${extra}`);
      for (const c of sections.candidates.filter(c => c.reason && Number.isFinite(c.width_mm)).slice(0, 3)) {
        const kind = c.reason === 'neck' ? '缩颈' : '拥挤';
        const status = c.decision === 'resolved' ? '已有足够横向分辨率' : c.decision === 'refine' ? '建议复核' : '保留观察';
        rows.push(`${kind} · L${c.layer} (${c.x_mm.toFixed(3)}, ${c.y_mm.toFixed(3)}) mm · 铜宽 ${c.width_mm.toFixed(3)} mm · 有效载流宽度 ${c.effective_width_mm.toFixed(3)} mm · ${status}`);
      }
    }
    const pairs = r.geometry?.heated_trace_pairs;
    if (pairs) rows.push(`热源下识别 ${pairs} 对近重合铜边，每对保留一个温度节点`);
    for (const p of r.heated_sources ?? []) {
      if (p.resin_W > 1e-9) rows.push(`${p.name} 设定注热 · 铜 ${p.copper_W.toFixed(4)} W · 基材 ${p.resin_W.toFixed(4)} W`);
    }
    const flow = r.heat_flow;
    if (flow?.top_vias?.length || flow?.pad_W) {
      const phase = flow.phase === 'steady' ? '稳态' : `加热结束 ${flow.sample_s} s`;
      rows.push(`${phase} · 导热垫散热 ${flow.pad_W.toPrecision(4)} W`);
      for (const v of flow.top_vias) {
        rows.push(`过孔 (${v.x_mm.toFixed(2)}, ${v.y_mm.toFixed(2)}) mm · L${v.upper_layer} / L${v.upper_layer+1} 截面绝对换热 ${(v.max_absolute_W * 1000).toPrecision(4)} mW`);
      }
    }
    rows.push(`${r.mesh_reused ? '复用网格与准备' : '建网与初算'} ${r.build_s.toFixed(2)} s · 主求解 ${r.solve_s.toFixed(2)} s`, ...r.warnings);
    return rows.join('\n');
  }
  const headline = automatic
    ? `${time}的窗内峰温 ${r.peak_C.toFixed(3)} °C  ·  L${r.peak_layer+1} (${position}) mm`
    : `${end ? Number(end.time_s.toPrecision(6))+' s 末态' : '稳态'}峰温  ${r.peak_C.toFixed(3)} °C  ·  L${r.peak_layer+1}  (${position}) mm`;
  const electricLoad = r.electrical_load;
  const load = electricLoad?.mode === 'projected' ? '整板铜耗投影' : r.electric ? `电热耦合 · ${r.current_A} A` : '纯热';
  const cutSource = r.cut_source === 'submodel' ? '热子模型' : '整板';
  const boundary = r.mapped_cut ? (automatic ? `沿用${cutSource}逐层切边温度` : '逐层切边') : `切边 ${r.cut_C} °C`;
  const source = `${load}  ·  ${boundary}  ·  板图 ${r.import_s.toFixed(2)} s  ·  建模 ${r.build_s.toFixed(2)} s  ·  求解 ${r.solve_s.toFixed(2)} s`;
  const rows = automatic ? [headline, source] : [source, headline];
  const heater = `${r.heater_W.toPrecision(4)} W`;
  if (automatic) {
    rows.push(`窗内热源功率 ${heater}`);
    const factors = r.direct_factors;
    if (factors?.pardiso || factors?.superlu) {
      const backends = [factors.pardiso && `MKL PARDISO × ${factors.pardiso}`, factors.superlu && `SuperLU × ${factors.superlu}`];
      rows.push(`局部矩阵分解（含预解）  ·  ${backends.filter(Boolean).join('  /  ')}`);
    }
    const junctions = Object.entries(r.junction_C || {}).filter(([, value]) => Number.isFinite(value))
      .map(([name, value]) => `${name} ${value.toFixed(3)} °C`);
    if (junctions.length) rows.push(`窗内封装结温  ${junctions.join('  ·  ')}`);
    const quality = r.quality;
    if (quality && Number.isFinite(quality.pitch_mm) && Number.isFinite(quality.triangle_mm)) {
      const preset = HYBRID_QUALITY_LABELS[normalizeHybridQuality(quality.preset)];
      const electricPitch = r.electric && Number.isFinite(quality.electric_pitch_mm)
        ? `  ·  电网格步长 ${hybridSizeText(quality.electric_pitch_mm)} mm` : '';
      rows.push(`混合网格 · ${preset}  ·  热网格步长 ${hybridSizeText(quality.pitch_mm)} mm  ·  三角短边目标 ${hybridSizeText(quality.triangle_mm)} mm${electricPitch}`);
    }
  }
  rows.push(`热网格每层  △ ${r.thermal_xy_tri}  □ ${r.thermal_xy_quad}  ·  共 ${r.thermal_nodes} 节点  ·  ${r.vias} 个导热孔`);
  if (r.electric) rows.push(
    `电网格 L${r.layer+1}  △ ${r.electric_tri}  □ ${r.electric_quad}  ·  ${r.electric_nodes} 节点  ·  ${r.iterations} 次迭代`,
    `${automatic ? '窗内压降' : '压降'} ${(r.drop_V*1000).toPrecision(5)} mV  ·  焦耳热 ${r.joule_W.toPrecision(5)} W  ·  映射误差 ${r.projection_error_W.toExponential(1)} W`);
  if (electricLoad?.mode === 'projected') {
    const watts = v => Number.isFinite(v) ? `${v.toPrecision(5)} W` : '—';
    rows.push(`投影基准铜耗 ${watts(electricLoad.global_W)}（整板） · 末态投影铜耗 ${watts(r.joule_W ?? electricLoad.projected_W)}（窗内）`);
    const amps = Array.isArray(electricLoad.sample_A) ? electricLoad.sample_A : [electricLoad.sample_A];
    const sample = amps.filter(Number.isFinite).map(a => Number(a.toPrecision(5)));
    if (sample.length) rows.push(`整板铜耗采样电流 ${sample.join(' / ')} A`);
    if (electricLoad.reason && !r.warnings?.includes(electricLoad.reason)) rows.push(electricLoad.reason);
  }
  if (r.load_adaptive) {
    const { pilot_s, thermal, electric, geometry } = r.load_adaptive;
    const mm = value => Number(value.toPrecision(6));
    const sizes = ({ min_mm, max_mm, core_pct }) =>
      `${mm(min_mm)} – ${mm(max_mm)} mm  ·  最细目标面积 ${core_pct.toFixed(1)}%`;
    rows.push(`负载驱动分级加密  ·  预解 ${pilot_s.toFixed(3)} s`,
      `热网格目标步长 ${sizes(thermal)}`);
    if (electric) rows.push(`电网格目标步长 ${sizes(electric)}`);
    if (geometry) {
      if (automatic && Number.isFinite(geometry.thermal_edge_target_mm) &&
          geometry.thermal_edge_target_mm !== r.quality?.triangle_mm) {
        rows.push(`局部加密后热网格短边目标 ${mm(geometry.thermal_edge_target_mm)} mm`);
      }
      const edge = geometry.min_edge_mm == null ? '无三角形' : mm(geometry.min_edge_mm) + ' mm';
      rows.push(`三角形最短边 ${edge}  ·  短边低于各网最小步长 10% 的三角形 ${geometry.short_triangles} 个`,
        `孔边界点 ${geometry.rim_vertices_before} → ${geometry.rim_vertices_after} 个`);
    }
  }
  for (const [key, label] of [['thermal', '热'], ['electric', '电']]) {
    const stats = r.backend?.[key];
    if (stats?.actual) rows.push(`${label}求解 · ${stats.actual} · 最大相对残差 ${stats.max_relative_residual.toExponential(1)}`,
      ...stats.fallbacks.map(reason => `${label}求解回退 · ${reason}`));
  }
  const heat = automatic ? '' : `热源 ${heater}  ·  `;
  rows.push(`${heat}切边 ${r.cut_W.toPrecision(4)} W  ·  对流 ${r.convection_W.toPrecision(4)} W`,
    `储热速率 ${r.storage_W.toPrecision(4)} W  ·  热平衡误差 ${r.balance_W.toExponential(1)} W`, ...(r.warnings || []));
  return rows.join('\n');
}

function createAutomaticHybridDialog() {
  const dialog = document.createElement('dialog');
  dialog.id = 'dlgAutoHybrid';
  dialog.className = 'cae-modal';
  dialog.innerHTML = `
    <header class="modal-head"><div><h2>自动混合网格</h2><p class="hp-board-peak"></p></div></header>
    <section class="modal-content hp-view">
      <div class="hp-controls">
        <label>窗口 <select class="cae-input" name="window"></select></label>
        <label>视图 <select class="cae-input" name="view"></select></label>
        <label>板层 <select class="cae-input" name="layer"></select></label>
        <label class="check-label"><input type="checkbox" checked> 单元边界</label>
        <div class="hp-zoom" role="group" aria-label="网格缩放">
          <button type="button" class="btn btn-xs" data-zoom="out" aria-label="缩小">−</button>
          <output>100%</output>
          <button type="button" class="btn btn-xs" data-zoom="in" aria-label="放大">+</button>
          <button type="button" class="btn btn-xs" data-zoom="fit">复位</button>
        </div>
      </div>
      <p class="hp-coordinates note-hint"></p>
      <p class="hp-omissions note-hint" hidden></p>
      <div class="hp-preview"><canvas tabindex="0" aria-label="混合网格、温度与电位。滚轮或加减键缩放，拖动或方向键平移，双击或按 0 复位"></canvas></div>
      <div class="hp-report"></div>
    </section>`;
  prepareDialog(dialog);
  document.body.append(dialog);
  const $ = selector => dialog.querySelector(selector);
  const selectWindow = $('[name=window]'), view = $('[name=view]'), layer = $('[name=layer]');
  const lines = $('input'), canvas = $('canvas');
  let windows = [], selected, camera = fitView, drag, frame;
  const plus = $('[data-zoom=in]'), minus = $('[data-zoom=out]'), reset = $('[data-zoom=fit]');
  function move(change) {
    if (!selected) return;
    const bounds = canvas.getBoundingClientRect();
    camera = change ? moveHybridView(camera, selected.bounds_mm, bounds.width, bounds.height, change) : fitView;
    if (!frame) frame = requestAnimationFrame(() => { frame = null; paint(); });
  }
  plus.onclick = () => move({ factor: 1.5 });
  minus.onclick = () => move({ factor: 1/1.5 });
  reset.onclick = canvas.ondblclick = () => move();
  canvas.addEventListener('wheel', event => {
    const box = canvas.getBoundingClientRect();
    const x = event.clientX-box.left, y = event.clientY-box.top;
    if (y >= box.height-28) return;
    event.preventDefault();
    const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? box.height : 1);
    move({ x, y, factor: Math.exp(-Math.max(-250, Math.min(250, delta))*.0025) });
  }, { passive: false });
  canvas.onpointerdown = event => {
    if (event.button !== 0 || camera.zoom === 1 || drag || event.offsetY >= canvas.clientHeight-28) return;
    canvas.setPointerCapture(event.pointerId);
    drag = event;
    canvas.classList.add('panning');
  };
  canvas.onpointermove = event => {
    if (event.pointerId !== drag?.pointerId) return;
    move({ dx: event.clientX-drag.clientX, dy: event.clientY-drag.clientY });
    drag = event;
  };
  canvas.onlostpointercapture = canvas.onpointercancel = canvas.onpointerup = event => {
    if (event.pointerId !== drag?.pointerId) return;
    drag = null;
    canvas.classList.remove('panning');
  };
  canvas.onkeydown = event => {
    const change = { '+': {factor:1.5}, '=': {factor:1.5}, '-': {factor:1/1.5}, '0': null, Home: null,
      ArrowLeft: {dx:48}, ArrowRight: {dx:-48}, ArrowUp: {dy:48}, ArrowDown: {dy:-48} };
    if (!Object.hasOwn(change, event.key)) return;
    event.preventDefault();
    move(change[event.key]);
  };

  function paint() {
    if (!dialog.open || !selected) return;
    const electric = view.value === 'voltage' || view.value === 'electricMesh';
    layer.disabled = electric && !selected.electric.layer;
    $('.hp-zoom output').value = Math.round(camera.zoom*100)+'%';
    minus.disabled = reset.disabled = camera.zoom === 1;
    plus.disabled = camera.zoom === maxZoom;
    canvas.classList.toggle('zoomed', camera.zoom > 1);
    draw(canvas, selected, electric ? 'electric' : layer.value, lines.checked,
      view.value === 'temperature' || view.value === 'voltage', Number(layer.value), camera);
  }

  function displayWindow() {
    const currentView = view.value;
    camera = fitView;
    selected = windows[Number(selectWindow.value)];
    const board = selected.scope === 'board';
    selectWindow.parentElement.hidden = board;
    view.replaceChildren();
    if (selected.thermal) {
      view.add(new Option(board ? '整板温度' : '窗内温度', 'temperature'));
      view.add(new Option('热网格', 'thermalMesh'));
    }
    if (selected.electric) {
      view.add(new Option(board ? '电位' : `窗内电位 · L${selected.layer+1}`, 'voltage'));
      view.add(new Option(board ? '电网格' : `电网格 · L${selected.layer+1}`, 'electricMesh'));
    }
    if ([...view.options].some(option => option.value === currentView)) view.value = currentView;
    const indices = selected.thermal ? selected.thermal.temperature_C.map((_, i) => i)
      : [...new Set(selected.electric.layer || [0])].sort((a, b) => a-b);
    layer.replaceChildren(...indices.map(i => new Option(`L${i+1}`, i)));
    layer.value = String(selected.peak_layer ?? 0);
    if (!layer.value) layer.selectedIndex = 0;
    const [xmin, ymin, xmax, ymax] = selected.bounds_mm.map(value => Number(value.toFixed(3)));
    $('.hp-coordinates').textContent = `${board ? "整板" : "窗口"}范围 (${xmin}, ${ymin}) – (${xmax}, ${ymax}) mm · 板框左下角为原点 · 滚轮缩放，拖动平移，双击复位`;
    $('.hp-report').textContent = hybridPatchReport(selected, true);
    paint();
  }

  new ResizeObserver(paint).observe(canvas);
  selectWindow.onchange = displayWindow;
  view.onchange = layer.onchange = lines.onchange = paint;
  dialog.onkeydown = event => event.stopPropagation();
  dialog.addEventListener('close', () => {
    if (!dialog.open) {
      windows = [];
      drag = selected = null;
      canvas.classList.remove('panning');
    }
  });
  return {
    dialog,
    show(result, data) {
      windows = data;
      selectWindow.replaceChildren(...windows.map((window, index) => new Option(window.label || `窗口 ${index+1}`, index)));
      selectWindow.selectedIndex = windows.reduce((hottest, window, i) =>
        window.peak_C > windows[hottest].peak_C ? i : hottest, 0);
      const peak = result.snapshotSummary?.maxBoardC;
      $('.hp-board-peak').textContent = Number.isFinite(peak)
        ? `本次整板最高温度 ${peak.toFixed(2)} °C · 下方为窗内计算结果`
        : '下方显示所选窗口的局部计算结果';
      if (windows[0]?.scope === 'board') {
        $('.hp-board-peak').textContent = Number.isFinite(peak)
          ? `本次整板最高温度 ${peak.toFixed(2)} °C · 整板主求解网格` : '整板主求解网格';
      }
      if (!windows[0].thermal) $('.hp-board-peak').textContent = '冷态直流 · 整板电网格与电位';
      const skipped = result.data.auto_hybrid.reason;
      $('.hp-omissions').hidden = !skipped;
      $('.hp-omissions').textContent = skipped ? `部分窗口未完成 · ${skipped}` : '';
      displayWindow();
      dialog.showModal();
      paint();
    },
  };
}

export function initAutomaticHybrid({ banner, summary, button, state }) {
  let viewer, snapshot, stale, busy;
  // A standalone solve never overwrites the temperature maps. Prefer its
  // own preview (including an explicit fallback or a missing view).
  const current = () => {
    const rt = state.electricalRuntime;
    // Saved standalone runs only contain the summary. Never borrow the
    // previous thermal solve's windows when the preview was not persisted.
    if (['dc', 'ampacity'].includes(rt?.action) && rt.data)
      return rt.stale ? rt : (rt.meshView ?? rt);
    return rt?.meshView && !rt.stale ? rt.meshView : state.result;
  };
  button.onclick = () => {
    if (state.busy || viewer?.dialog.open) return;
    const result = current();
    const data = automaticHybridSummary(result);
    if (!data?.windows.length) return;
    viewer ??= createAutomaticHybridDialog();
    viewer.show(result, data.windows);
  };
  return () => {
    const result = current();
    if (snapshot === result && stale === result.stale && busy === state.busy) return;
    snapshot = result;
    stale = snapshot.stale;
    busy = state.busy;
    if (viewer?.dialog.open) viewer.dialog.close();
    const data = busy ? null : automaticHybridSummary(snapshot);
    banner.hidden = !data;
    button.hidden = !data?.windows.length;
    summary.textContent = data?.text ?? '';
  };
}

export function initHybridPatch({ button, state, request, cancel, onPickWindow }) {
  const enable = () => { button.style.display = ''; };
  if (window.__NATIVE_DESKTOP__) enable();
  else window.addEventListener('pcb-desktop-ready', enable, { once: true });

  let dialog, api;
  button.onclick = () => {
    if (!window.__NATIVE_DESKTOP__ || state.busy) return;
    if (!dialog) {
      dialog = createDialog();
      api = bind(dialog, state, request, cancel, onPickWindow);
    }
    api.open();
  };
  return {
    applyPickedWindow(rect) {
      api?.applyPickedWindow(rect);
    },
    reopen() {
      api?.reopen();
    },
  };
}

function bind(dialog, state, request, cancel, onPickWindow) {
  const $ = s => dialog.querySelector(s);
  const form = $('form'), fields = form.elements, status = $('.modal-status');
  const layer = $('#hpLayer'), layerWrap = $('#hpLayerWrap'), lines = $('#hpLines'), canvas = $('canvas');
  const close = $('.modal-dismiss'), closeBtn = $('#hpCloseBtn'), pickBtn = $('#hpPickRect'), run = $('#hpRun'), stop = $('#hpCancel');
  let result, nets = [], revision;
  const paint = () => draw(canvas, result, layer.value, lines.checked);
  new ResizeObserver(paint).observe(canvas);
  layer.onchange = lines.onchange = paint;
  if (closeBtn) closeBtn.onclick = () => dialog.close();
  if (pickBtn) {
    pickBtn.hidden = typeof onPickWindow !== 'function';
    pickBtn.onclick = () => {
      if (run.disabled || typeof onPickWindow !== 'function') return;
      dialog.close();
      onPickWindow();
    };
  }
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
    layerWrap?.classList.toggle('is-empty', !data);
    layer.replaceChildren(...(data?.thermal.temperature_C || []).map((_,i) => new Option('热层 L'+(i+1), i)));
    if (data?.electric) layer.add(new Option('电网格 · 电位 L'+(data.layer+1), 'electric'));
    if (data) layer.value = String(data.peak_layer);
    $('.hp-preview p').hidden = !!data;
    $('.hp-report').textContent = data ? hybridPatchReport(data) : '';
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
      if (closeBtn) closeBtn.disabled = true;
      if (pickBtn) pickBtn.disabled = true;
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
      if (closeBtn) closeBtn.disabled = false;
      if (pickBtn) pickBtn.disabled = false;
      stop.hidden = true;
    }
  }
  form.onsubmit = event => { event.preventDefault(); void submit(false); };
  $('#hpRead').onclick = () => submit(true);
  stop.onclick = () => { message('正在取消…'); cancel(); };
  dialog.oncancel = event => { if (run.disabled) { event.preventDefault(); stop.click(); } };
  dialog.onkeydown = event => event.stopPropagation();
  const open = () => {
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
    if (!dialog.open) dialog.showModal();
    dialog.focus({ preventScroll: true });
  };
  return {
    open,
    reopen() {
      if (!dialog.open) dialog.showModal();
      dialog.focus({ preventScroll: true });
    },
    applyPickedWindow(rect) {
      const r2 = v => Math.round(v * 100) / 100;
      fields.xmin.value = String(r2(rect.x - rect.a / 2));
      fields.ymin.value = String(r2(rect.y - rect.c / 2));
      fields.xmax.value = String(r2(rect.x + rect.a / 2));
      fields.ymax.value = String(r2(rect.y + rect.c / 2));
      syncFields();
      if (result) display(null);
      message(`已填入窗口 [${fields.xmin.value}, ${fields.ymin.value}] → [${fields.xmax.value}, ${fields.ymax.value}] mm`);
      if (!dialog.open) dialog.showModal();
      dialog.focus({ preventScroll: true });
    },
  };
}
