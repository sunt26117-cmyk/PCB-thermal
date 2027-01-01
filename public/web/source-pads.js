const PATH_NAME = /^[A-Za-z][A-Za-z0-9_-]{0,23}$/;
const positive = value => typeof value === 'number' && Number.isFinite(value) && value > 0 && Number.isFinite(1/value);
const record = value => value && typeof value === 'object' && !Array.isArray(value);

export function validatePackagePaths(project) {
  const configs = project.packagePaths === undefined ? {} : project.packagePaths;
  if (!record(configs)) throw Error('多端热模型配置无效');
  const packages = project.packages || [];
  const legacyNames = new Set(Array.isArray(packages)
    ? packages.map(row => Array.isArray(row) ? row[0] : row?.name)
    : Object.keys(packages));
  for (const [name, config] of Object.entries(configs)) {
    const pads = Object.hasOwn(project.sourcePads || {}, name) ? project.sourcePads[name] : null;
    if (!project.sources?.some(row => row[0] === name) || !Array.isArray(pads) || !pads.length)
      throw Error(name + ' 的多端热模型需要对应的多焊盘热源');
    if (legacyNames.has(name)) throw Error(name + ' 不能同时使用单路 Cauer 和多端热模型');
    if (!record(config) || Object.keys(config).length !== 2 || !positive(config.junction_J_K) || !record(config.paths) || !Object.keys(config.paths).length || Object.keys(config.paths).length > 32)
      throw Error(name + ' 需要正的结热容及 1–32 条热路径');
    const used = new Set();
    const manual = pads.some(pad => record(pad) && Object.hasOwn(pad, 'weight'));
    for (const pad of pads) {
      if (!record(pad) || ![pad.dx,pad.dy,pad.w,pad.h].every(Number.isFinite) || pad.w <= 0 || pad.h <= 0 ||
          (manual && (!Number.isFinite(pad.weight) || pad.weight < 0))) throw Error(name + ' 的焊盘几何或权重无效');
      if (typeof pad.path !== 'string' || !Object.hasOwn(config.paths, pad.path))
        throw Error(name + ' 的参与焊盘须属于已定义的热路径');
      if (pad.weight !== 0) used.add(pad.path);
    }
    for (const [path, spec] of Object.entries(config.paths)) {
      if (!PATH_NAME.test(path)) throw Error('路径名须为 1–24 位，以英文字母开头，仅用字母、数字、下划线或连字符');
      if (!used.has(path)) throw Error(path + ' 路径须有至少一个参与焊盘');
      if (!record(spec) || Object.keys(spec).some(key => key !== 'r_K_W' && key !== 'stages') || !positive(spec.r_K_W)) throw Error(path + ' 末端热阻 R 须为正数');
      if (spec.stages !== undefined && (!Array.isArray(spec.stages) || spec.stages.length > 11 ||
          spec.stages.some(stage => !Array.isArray(stage) || stage.length !== 2 || !stage.every(positive))))
        throw Error(path + ' 最多 11 级中间 RC，每级须为一对正值 R、C');
    }
  }
  for (const [name, pads] of Object.entries(project.sourcePads || {})) {
    if (Array.isArray(pads) && pads.some(pad => pad?.path !== undefined) && !Object.hasOwn(configs, name))
      throw Error(name + ' 的焊盘设置了路径，但缺少多端热模型');
  }
  return configs;
}

/** Geometry is in absolute board coordinates until the final source envelope is known. */
export function makePadGroup(candidates, weights, manual, width, height, pathNames = null) {
  const entries = [];
  for (const [i, pad] of candidates.entries()) {
    if (weights[i] == null) continue;
    if (!Array.isArray(pad) || pad.length !== 4 || !pad.every(Number.isFinite)) throw Error('焊盘坐标无效');
    const [x,y,w,h] = pad;
    const weight = manual ? weights[i] : w*h;
    if (!Number.isFinite(weight) || weight < 0) throw Error('请输入非负权重');
    if (!weight) continue;
    if (!(w>0 && h>0) || x-w/2 < -1e-7 || y-h/2 < -1e-7 || x+w/2 > width+1e-7 || y+h/2 > height+1e-7)
      throw Error(`焊盘 #${i+1} 超出板框或尺寸无效`);
    if (entries.length >= 256) throw Error('每个器件最多支持 256 个焊盘');
    const overlap = entries.find(e => Math.abs(e.x-x) < (w+e.w)/2-1e-9 && Math.abs(e.y-y) < (h+e.h)/2-1e-9);
    if (overlap) throw Error(`焊盘 #${overlap.i+1} 与 #${i+1} 重叠，请复核候选项`);
    const path = pathNames ? pathNames[i]?.trim() : null;
    if (pathNames && !PATH_NAME.test(path || ''))
      throw Error('焊盘 #' + (i+1) + ' 的路径名须为 1–24 位，以英文字母开头，仅用字母、数字、下划线或连字符');
    entries.push({i,x,y,w,h,weight,path});
  }
  const sum = entries.reduce((a,e)=>a+e.weight,0);
  if (!sum || !Number.isFinite(sum)) throw Error('请勾选参与导热的焊盘，权重和须大于 0');
  const pathWeights = new Map();
  for (const entry of entries) {
    if (entry.path) pathWeights.set(entry.path, (pathWeights.get(entry.path) || 0) + entry.weight);
  }
  const left = Math.min(...entries.map(e=>e.x-e.w/2));
  const right = Math.max(...entries.map(e=>e.x+e.w/2));
  const top = Math.max(...entries.map(e=>e.y+e.h/2));
  const bottom = Math.min(...entries.map(e=>e.y-e.h/2));
  const cx = (left+right)/2, cy = (top+bottom)/2;
  return {
    region: [cx,cy,right-left,top-bottom],
    pads: entries.map(e=>({dx:e.x-cx,dy:e.y-cy,w:e.w,h:e.h,...(manual ? {weight:e.weight} : {}),...(e.path ? {path:e.path} : {})})),
    shares: new Map(entries.map(e=>[e.i,e.weight/(e.path ? pathWeights.get(e.path) : sum)])),
  };
}

export function restorePadChoices(candidates, source, pads, paths = []) {
  const choices = candidates.map(()=>null);
  for (const p of pads || []) {
    const expected = [source[2]+p.dx,source[3]+p.dy,p.w,p.h];
    const i = candidates.findIndex((row,i)=>choices[i] == null &&
      row.every((v,j)=>Math.abs(v-expected[j]) < 1e-6));
    if (i < 0) return null;
    choices[i] = p.weight ?? 1;
    paths[i] = p.path ?? '';
  }
  return choices;
}

export function editPadGroup(comp, project, hasPackage, commit) {
  const $ = id => document.getElementById(id);
  const dlg = $('sourcePadDialog');
  const candidates = comp.pads.filter(row=>Array.isArray(row) && row.length===4 && row.every(Number.isFinite) && row[2]>0 && row[3]>0);
  const count = Math.max(comp.pad_count || 0, comp.pads.length);
  const bound = Object.keys(project.sourcePadRefs || {}).find(key=>project.sourcePadRefs[key] === comp.ref);
  const name = bound || comp.ref;
  const source = project.sources.find(row=>row[0] === name);
  const previous = source && project.sourcePads?.[name];
  const previousPaths = [];
  const choices = previous && source[1] !== comp.layer ? null : restorePadChoices(candidates,source,previous,previousPaths);
  const autoSingleChoice = source && !previous && candidates.length
    ? candidates.map(row => row.every((v, j) => Math.abs(v - source[j + 2]) < 1e-4) ? 1 : null)
    : null;
  const effectiveChoices = choices || (autoSingleChoice?.some(v => v != null) ? autoSingleChoice : null);
  const fmtCoord = v => Number(Number(v).toFixed(3));
  const previousConfig = Object.hasOwn(project.packagePaths || {}, name) ? project.packagePaths[name] : null;
  const cauer = hasPackage(name);
  $('spTitle').textContent = `${comp.ref} · L${comp.layer} · ${source ? '更新热源 '+name : '新建单个热源'}`;
  $('spOrigin').textContent = `来源 ${comp.source || '未知'} · 可见 ${candidates.length}/${count} 个焊盘。新焊盘默认不选，请按封装资料确认散热路径，编号仅表示候选顺序。` +
    (comp.source === 'ic_cluster' || comp.pad_match === 'proximity' ? ' 位置聚类可能混入邻件。' : '') +
    (candidates.length < count ? ' 返回列表已截断或含无效焊盘，未列出的焊盘不参与分配。' : '') +
    (!choices && !autoSingleChoice ? ' 原几何已变化，请重新勾选。' : '');
  $('spPower').value = source?.[6] ?? 4;
  $('spMode').value = previous?.[0]?.weight != null ? 'manual' : 'auto';
  $('spPathMode').checked = Boolean(previousConfig);
  $('spPathMode').disabled = cauer;
  $('spPathMode').title = cauer ? '请先删除现有单路 Cauer 模型' : '';
  $('spJunction').value = previousConfig?.junction_J_K ?? '';
  $('spPathRows').replaceChildren();
  const drafts = new Map(Object.entries(previousConfig?.paths || {}).map(([path, spec]) => [
    path, [spec.r_K_W, (spec.stages || []).map(stage => stage.join(', ')).join('\n')],
  ]));
  let renderedPaths = [];
  $('spRows').innerHTML = candidates.map(([x,y,w,h],i)=>`
    <tr><td><label><input type="checkbox" aria-label="焊盘 ${i+1}" ${effectiveChoices?.[i]!=null?'checked':''}> #${i+1}</label></td>
    <td class="mono" title="精确坐标: ${x}, ${y}">${fmtCoord(x)}, ${fmtCoord(y)}</td><td class="mono" title="精确尺寸: ${w} × ${h}">${fmtCoord(w)} × ${fmtCoord(h)}</td>
    <td><input type="number" aria-label="焊盘 ${i+1} 权重" min="0" step="any" value="${effectiveChoices?.[i] ?? 1}"></td>
    <td hidden><input type="text" maxlength="24" placeholder="如 D 或 S"></td>
    <td>—</td><td>—</td></tr>`).join('');
  const rows = Array.from($('spRows').rows);
  rows.forEach((row, i) => {
    const pin = comp.pad_labels?.[comp.pads.indexOf(candidates[i])];
    if (pin) row.cells[0].querySelector('label').append(' · ' + pin);
    const pathInput = row.querySelector('input[type="text"]');
    pathInput.setAttribute('aria-label', '焊盘 ' + (i+1) + ' 路径组');
    pathInput.value = choices ? previousPaths[i] || '' : '';
  });
  function renderPathInputs(names) {
    const host = $('spPathRows');
    for (const field of host.children) {
      drafts.set(field.dataset.path, [field.querySelector('input').value, field.querySelector('textarea').value]);
    }
    if (names.join(',') === renderedPaths.join(',')) return;
    renderedPaths = names;
    host.innerHTML = names.map(path =>
      '<fieldset data-path="' + path + '"><legend>' + path + '</legend>' +
      '<label for="spEnd-' + path + '">末端热阻 R (K/W)</label>' +
      '<input id="spEnd-' + path + '" type="number" min="0" step="any">' +
      '<label for="spStages-' + path + '">中间 RC（可选，从结到末端，每行 R, C，单位 K/W、J/K）</label>' +
      '<textarea id="spStages-' + path + '" rows="2" placeholder="留空表示无中间级"></textarea></fieldset>'
    ).join('');
    for (const path of names) {
      const [r, stages] = drafts.get(path) || ['', ''];
      $('spEnd-' + path).value = r;
      $('spStages-' + path).value = stages;
    }
  }
  const update = () => {
    const manual = $('spMode').value === 'manual';
    const multiport = $('spPathMode').checked && !cauer;
    const dynamic = cauer || multiport;
    const power = $('spPower').valueAsNumber;
    $('spPathSpec').hidden = !multiport;
    $('spPathHead').hidden = !multiport;
    $('spHelp').textContent = (cauer ? '已绑定单路 Cauer，删除原模型后可启用多端热模型。' : '') +
      (manual ? '按相对权重归一化，0 不参与。' : '按有效铜面积归一化，下表以矩形面积预估。') +
      (multiport ? '各组独立分配末端热导；器件总功耗注入同一个结节点，热流动态求解。'
        : cauer ? '总功耗进入同一个 Cauer 结节点，按比例分配末级热导，实际热流随各焊盘温度动态变化。'
        : '总功耗按占比分配到所选焊盘。功耗曲线或温度模型仍作用于器件总功耗。');
    $('spShare').textContent = multiport ? '组内标称热导占比' : cauer ? '标称热导占比' : '标称占比';
    $('spWatts').textContent = dynamic ? '热流' : '标称 W';
    const names = [];
    const weights = rows.map((row, i) => {
      const [check,input,path] = row.querySelectorAll('input');
      row.cells[5].textContent = row.cells[6].textContent = '—';
      input.disabled = !manual || !check.checked;
      input.hidden = !manual;
      row.cells[4].hidden = !multiport;
      path.disabled = !multiport || !check.checked || (manual && input.valueAsNumber === 0);
      names[i] = path.value.trim();
      return check.checked ? (manual ? input.valueAsNumber : 1) : null;
    });
    const activeNames = names.filter((path, i) => weights[i] > 0 && PATH_NAME.test(path));
    renderPathInputs(multiport ? [...new Set(activeNames)].slice(0,32) : []);
    $('spApply').disabled = true;
    try {
      if (!Number.isFinite(power) || power < 0 || power > 1000) throw Error('总功耗须在 0–1000 W 范围内');
      const group = makePadGroup(candidates,weights,manual,project.w,project.h,multiport ? names : null);
      for (const [i,share] of group.shares) {
        rows[i].cells[5].textContent = (share*100).toFixed(2)+'%';
        rows[i].cells[6].textContent = dynamic ? '动态' : (power*share).toFixed(4);
      }
      let packagePath = null;
      if (multiport) {
        const paths = [...new Set(group.pads.map(pad => pad.path))];
        if (paths.length > 32) throw Error('每个器件最多 32 条热路径');
        packagePath = {
          junction_J_K: $('spJunction').valueAsNumber,
          paths: Object.fromEntries(paths.map(path => {
            const lines = $('spStages-' + path).value.split(/\r?\n/).filter(line => line.trim());
            const stages = lines.map(line => line.trim().split(/\s*,\s*|\s+/).map(Number));
            return [path, {r_K_W: $('spEnd-' + path).valueAsNumber, ...(stages.length ? {stages} : {})}];
          })),
        };
        validatePackagePaths({sources:[[name]], sourcePads:{[name]:group.pads}, packagePaths:{[name]:packagePath}});
      }
      $('spStatus').textContent = group.pads.length + ' 个参与 · 总计 ' + power + ' W';
      $('spApply').disabled = false;
      return {name,group,power,packagePath};
    } catch(err) {
      $('spStatus').textContent = err.message;
    }
  };
  dlg.oninput = update;
  dlg.onchange = update;
  const largest = candidates.reduce((best, [, , w, h], i) =>
    best < 0 || w * h > candidates[best][2] * candidates[best][3] ? i : best, -1);
  for (const id of ['spAll', 'spLargest', 'spNone']) {
    $(id).disabled = !rows.length;
    $(id).onclick = () => {
      rows.forEach((row, i) => {
        row.querySelector('input[type="checkbox"]').checked = id === 'spAll' || (id === 'spLargest' && i === largest);
      });
      update();
    };
  }
  $('spCancel').onclick = () => dlg.close();
  $('spApply').onclick = () => {
    const result = update();
    if (!result) return;
    dlg.close();
    commit(result);
  };
  update();
  dlg.showModal();
}
