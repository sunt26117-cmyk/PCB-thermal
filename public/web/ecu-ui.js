import { roles, materials, plateClearances, checkTim, makeTim, createEcu, copyEcu, suggestCovers, validateEcu } from './ecu-model.js';
import { mountPlacement } from './ecu-placement.js';
import { assemblyPreview } from './ecu-view.js';

const $ = id => document.getElementById(id);
const fmt = (x, digits = 2) => Number.isFinite(x) ? x.toFixed(digits) : '—';
const esc = text => String(text ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const options = (items, selected) => Object.entries(items).map(([k, v]) =>
  `<option value="${k}" ${k === selected ? 'selected' : ''}>${v}</option>`).join('');
const input = (name, value, label) =>
  `<input type="number" step="any" aria-label="${label}" data-key="${name}" value="${Number(value)}">`;
const field = (key, v, label) => `<label>${label}${input(key, v, label)}</label>`;
const materialKeys = { wall_mm: '壁厚 mm', k: 'k W/(m·K)', rho: 'ρ kg/m³', cp: 'cp J/(kg·K)' };
const boundaries = {
  air_cm3: '净空气 cm³', pitch_mm: '壳网格 mm', inside: '内壁 hᵢ', outside: '外壁 hₒ',
  seam_W_K: '壳缝 W/K', base_W_K: '底座 W/K',
};

export function ecuResults(result) {
  const e = result?.data?.ecu;
  if (!e || !Array.isArray(e.parts)) return '';
  const end = Number.isFinite(e.end_time_s) && Array.isArray(e.end?.parts)
    ? ecuResultTable(e.end, '瞬态结束 · ' + e.end_time_s.toPrecision(5) + ' s') : '';
  return `<div class="sub-box ecu-results">
    <strong>ECU 外壳 · ${esc(e.model)}${result.stale ? '（参数已改，结果已过期）' : ''}</strong>
    <div>最高温取各实体热网格单元中心的最大值。塑料壳或小面积 TIM 建议减小壳网格步长并复算。</div>
    ${ecuResultTable(e, '单工况稳态参考')}${end}
    </div>`;
}

function ecuResultTable(e, title) {
  const rows = e.parts.map(p =>
    `<tr><td>${esc(p.id)} · ${esc(p.name)} / ${esc(roles[p.role])}</td><td>${fmt(p.mass_g)}</td><td>${fmt(p.capacity_J_K)}</td><td>${fmt(p.mean_C)}</td><td>${fmt(p.peak_C)}</td><td>${fmt(p.ambient_W, 4)}</td></tr>`).join('');
  const balance = Number.isFinite(e.balance_W) ? '　能量收支差 ' + e.balance_W.toExponential(2) + ' W' : '';
  return `<div><b>${title}</b>　腔内空气 ${fmt(e.air_C)} °C　温度节点 ${esc(e.nodes)}${balance}</div>
    <table><thead><tr><th>实体</th><th>质量 g</th><th>热容 J/K</th><th>平均 °C</th><th>单元最高 °C</th><th>对外 W</th></tr></thead><tbody>${rows}</tbody></table>
    ${Array.isArray(e.contacts) && e.contacts.length ? '<div>接触热流（负值表示反向）' + e.contacts.map((c, i) => {
      const path = Number.isInteger(c.block_index) && Number.isFinite(c.wall_heat_W)
        ? `板 → 散热块 ${c.block_index + 1}　${fmt(c.heat_W, 4)} W，块 → 壳　${fmt(c.wall_heat_W, 4)} W`
        : `板侧流出　${fmt(c.heat_W, 4)} W`;
      return `<br>垫 ${i + 1} · ${esc(c.part_id)}（${esc(roles[c.side] || c.side)}） ${fmt(c.area_mm2)} mm² · ${path}`;
    }).join('') + '</div>' : ''}
    `;
}

function partsTable(parts) {
  return `<table><thead><tr><th>实体 / 体积 mm³</th><th>热角色</th><th>材料预设</th>${Object.values(materialKeys).map(t => '<th>' + t + '</th>').join('')}<th>质量 g</th></tr></thead>
    <tbody>${parts.map((part, i) => {
      const preset = Object.keys(materials).find(m => Object.entries(materials[m]).every(([k, v]) => part[k] === v));
      return `<tr data-part="${i}">
        <td>${esc(part.id)} · ${esc(part.name)}<br><small>${fmt(part.volume_mm3, 1)}</small></td>
        <td><select aria-label="实体角色" data-key="role">${options(roles, part.role)}</select></td>
        <td><select aria-label="材料预设" data-key="preset">${options(Object.fromEntries(['自定义', ...Object.keys(materials)].map(m => [m, m])), preset || '自定义')}</select></td>
        ${Object.entries(materialKeys).map(([key, label]) => '<td>' + input(key, part[key], label) + '</td>').join('')}
        <td data-mass>${fmt(part.volume_mm3 * part.rho / 1e6)}</td>
      </tr>`;
    }).join('')}</tbody></table>`;
}

export function initEcu({ store, request, cancel, apply }) {
  const dialog = $('ecuDialog');
  let draft, pads, preview, project, revision, placement, tool, pending = false;
  let applyError = false;
  const status = (msg = '', invalid = false) => {
    applyError = invalid;
    $('ecuMessage').textContent = msg;
  };
  const value = key => dialog.querySelector('[data-key="' + key + '"]').valueAsNumber;
  const contacts = () => {
    $('ecuContacts').innerHTML = pads.length ? pads.map(([l, x, y, a, b, h], index) =>
      `<div> L${Number(l)} → ${l === 1 ? '上盖' : l === project.layers ? '底壳' : '内层无效'}　中心 (${fmt(x)}, ${fmt(y)})　${fmt(a)} × ${fmt(b)} mm　h = ${fmt(h)} W/(m²·K)
      <button class="btn btn-xs" data-del="${index}">删除</button></div>`).join('') : '未指定普通 TIM。未确认的接触不会自动补入。';
  };
  function updatePlacement() {
    placement?.refresh();
  }
  function render(imported = false) {
    preview?.dispose();
    preview = placement = null;
    $('ecuApply').disabled = !draft;
    $('ecuRemove').hidden = !project.ecu;
    $('ecuEnableLine').hidden = !draft;
    $('ecuEnabled').checked = Boolean(draft?.enabled);
    $('ecuFilename').textContent = draft ? (draft.filename || '已保存的 STEP 装配') : '选择 STEP / STP 装配文件';
    $('ecuResult').innerHTML = ecuResults(store.state.result);
    const main = $('ecuMain');
    if (!draft) {
      main.innerHTML = '<section>导入后可预览装配、指定上下盖与材料、配置板面接触。原有 PCBA、热源和布线将保留。<br>建议使用含独立上盖和底壳的密闭单腔装配。内含的板件、元器件请标为参考件。</section>';
      return;
    }
    const { bounds: b, parts } = draft;
    const original = copyEcu(draft);
    const span = b.slice(0,3).map((n, i) => fmt(b[i+3] - n)).join(' × ');
    main.innerHTML = `
      <div class="ecu-grid">
        <section>
          <div class="ecu-row"><b>装配预览 · 1×</b><button class="btn btn-xs" id="ecuReset">复位视角</button><button class="btn btn-xs" id="ecuTop">俯视</button><button class="btn btn-xs" id="ecuFront">前视</button><span id="ecuPlacementChanged" hidden>姿态未应用</span></div>
          <div id="ecuCanvas"></div>
          <div>拖动彩色轴移动选中对象，拖动空白旋转视角，滚轮缩放。</div>
          <small>绿 · 板框　蓝 · 上盖　橙 · 底壳　紫 · 侧壁　灰 · 参考件<br>主视图器件和垫片为示意。</small>
          <small>STEP ${span} mm　·　PCB ${fmt(project.w)} × ${fmt(project.h)} × ${fmt(project.thick)} mm</small>
          ${draft.warnings?.length ? '<div class="ecu-warning">' + draft.warnings.map(esc).join('<br>') + '</div>' : ''}
        </section>
        <section id="ecuPlacement"></section>
      </div>
      <section>
        <div class="ecu-row"><b>实体与材料</b><button id="ecuSuggest" class="btn btn-xs">按投影面积和高度建议上下盖</button></div>
        <div id="ecuParts">${partsTable(parts)}</div>
        <small>仅一个上盖和一个底壳参与平板分区，侧壁等效处理。参考件不计热容。材料默认铝合金，初始壁厚按 2V/A 估算，均可修改。</small>
      </section>
      <section><b>密闭单腔 · 热边界</b>
        <div class="ecu-fields">${Object.entries(boundaries).map(([k,label]) => field(k,draft[k],label)).join('')}</div>
        <small>内壁与腔内空气、外壁与环境的 h 单位为 W/(m²·K)。板面沿用原对流设置。壳缝连接上盖与底壳，底座连接底壳与环境，两项总热导均可为 0。<br>空气初值按包围盒扣除全部实体和板体估计，请填写实际净容积。壳网格 0.25–100 mm。塑料壳或小面积 TIM 建议加密，超过 50,000 节点时增大步长。</small>
      </section>
      <section><b>板面 → 同侧壳体 · 等效接触</b>
        <div id="ecuContacts"></div>
        <div class="ecu-fields">
          <label>板面<select id="ecuSide"><option value="1">L1 → 上盖</option><option value="${project.layers}">L${project.layers} → 底壳</option></select></label>
          ${[['tx',project.w/2,'中心 X'], ['ty',project.h/2,'中心 Y'], ['tw',10,'宽'], ['th',10,'高'], ['tt',1,'压缩厚度'], ['tk',2,'k W/(m·K)']].map(args => field(...args)).join('')}
          <button class="btn" id="ecuAdd">添加 TIM</button>
        </div>
        <small>尺寸单位 mm。按 h = 1000k/t 保存为普通导热垫，禁用或移除外壳后仍保留在板上。请确认覆盖范围和等效热阻，仅计至壳体，避免重复。封装顶面不自动接触。现有散热块 ${project.heatsinkBlocks.length} 个。</small>
      </section>`;
    contacts();
    try { preview = assemblyPreview($('ecuCanvas'), project, store.state.board, draft, (i,delta) => placement?.move(i,delta)); }
    catch { $('ecuCanvas').textContent = '3D 预览不可用，请检查 WebGL 支持。'; }
    placement = mountPlacement($('ecuPlacement'),draft,project,store.state.board,original,tool,(idx,valid,changed) => {
      if (applyError) status();
      $('ecuApply').disabled = !valid;
      $('ecuPlacementChanged').hidden = !imported && !changed;
      $('ecuParts').querySelectorAll('[data-key="role"]').forEach((sel,i) => {
        if (sel.value !== parts[i].role) sel.value = parts[i].role;
      });
      preview?.update(idx);
    },(...groups) => preview?.markHoles(...groups));
    $('ecuReset').onclick = () => preview?.reset();
    $('ecuTop').onclick = () => preview?.reset('top');
    $('ecuFront').onclick = () => preview?.reset('front');
    $('ecuSuggest').onclick = () => {
      suggestCovers(parts,draft);
      updatePlacement();
    };
    $('ecuAdd').onclick = () => {
      try {
        const pad = makeTim(project, Number($('ecuSide').value), ...['tx','ty','tw','th','tt','tk'].map(value));
        checkTim(project, [...pads, pad]);
        pads.push(pad);
        contacts();
        status();
      } catch (e) { status(e.message); }
    };
    $('ecuContacts').onclick = e => {
      if (e.target.dataset.del == null) return;
      pads.splice(Number(e.target.dataset.del), 1);
      contacts();
    };
  }
  $('ecuMain').oninput = ({ target }) => {
    const key = target.dataset.key;
    if (!key) return;
    const row = target.closest('[data-part]');
    if (row) {
      const p = draft.parts[Number(row.dataset.part)];
      if (key === 'role') { p.role = target.value; updatePlacement(); }
      else if (key === 'preset') {
        const preset = materials[target.value];
        if (preset) for (const [k,v] of Object.entries(preset)) {
          p[k] = v;
          row.querySelector('[data-key="'+k+'"]').value = v;
        }
      } else {
        p[key] = target.valueAsNumber;
        if (key === 'wall_mm') updatePlacement();
        if (key !== 'wall_mm') row.querySelector('[data-key="preset"]').value = '自定义';
      }
      row.querySelector('[data-mass]').textContent = fmt(p.volume_mm3 * p.rho / 1e6);
    } else if (Object.hasOwn(boundaries, key)) draft[key] = target.valueAsNumber;
  };
  const open = (action = 'move') => {
    if (pending || store.state.busy || !window.__NATIVE_DESKTOP__) return;
    tool = action === 'import' ? 'move' : action;
    project = store.state.project;
    revision = store.state.projectRevision;
    pads = project.pads.map(p => p.slice());
    draft = project.ecu && copyEcu(project.ecu);
    status();
    dialog.showModal();
    render();
    $('ecuImport').disabled = window.__SOLVER_CAPS__?.cad === false;
    if ($('ecuImport').disabled) status('此版本未安装 STEP 运行库。已有工程里的外壳仍可编辑和求解。');
    $('ecuBody').scrollTop = 0;
    if (action === 'import') $('ecuImport').click();
  };
  $('btnEcu').onclick = $('btnEcuBoundary').onclick = () => open();
  $('ecuDock').querySelectorAll('[data-tool]').forEach(b => { b.onclick = () => open(b.dataset.tool); });
  $('ecuEnabled').onchange = () => { if (applyError) status(); };
  $('ecuImport').onclick = () => $('ecuFile').click();
  $('ecuFile').onchange = async e => {
    const file = e.target.files[0];
    e.target.value = '';
    if (!file || pending) return;
    if (!/\.st(e)?p$/i.test(file.name)) return status('请选择 .step 或 .stp 文件');
    pending = true;
    $('ecuImport').disabled = true;
    $('ecuMain').inert = $('ecuApply').disabled = $('ecuRemove').disabled = true;
    status('正在解析实体和显示网格…');
    try {
      const data = await request(file);
      if (!dialog.open) return;
      draft = createEcu(data, file.name, project);
      render(true);
      $('ecuBody').scrollTop = 0;
      status('仅预览。请核对角色、位置、材料和接触后应用。');
    } catch (err) { status(err.message); }
    finally {
      pending = false;
      $('ecuImport').disabled = $('ecuMain').inert = $('ecuRemove').disabled = false;
      $('ecuApply').disabled = !placement?.valid();
    }
  };
  function commit(remove) {
    if (pending) return;
    if (revision !== store.state.projectRevision) return status('工程已变更，请关闭后重新打开');
    if (!remove) {
      if (!placement?.valid()) return;
      draft.show_model = true;
      draft.enabled = $('ecuEnabled').checked;
      try {
        validateEcu(draft, false);
        if (draft.enabled) {
          if (project.layers < 2) throw Error('外壳热耦合至少需要两层铜');
          const invalid = plateClearances(draft, project).find(p => !p.valid);
          if (invalid) {
            const reason = invalid.margin < -1e-5 ? '投影未覆盖板框，请核对 XY 位置和转向'
              : invalid.gap < -1e-6 ? '等效内壁穿入 PCB，请核对 Z 位置与壁厚' : '等效壁厚超过零件高度';
            throw Error(roles[invalid.role] + reason + '。如只需保存装配，可取消勾选热耦合。');
          }
          checkTim(project, pads);
        }
      } catch (e) { return status(e.message, true); }
    }
    const ecu = remove ? null : draft;
    const nextPads = remove ? project.pads : pads;
    dialog.close();
    apply(ecu, nextPads);
  }
  $('ecuApply').onclick = () => commit(false);
  $('ecuRemove').onclick = () => commit(true);
  $('ecuClose').onclick = () => dialog.close();
  dialog.addEventListener('keydown', e => e.stopPropagation());
  dialog.onclose = () => {
    if (dialog.open) return;
    if (pending) cancel();
    preview?.dispose();
    preview = project = pads = draft = placement = null;
    $('ecuMain').replaceChildren();
  };
}
