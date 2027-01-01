import { markerRect } from './canvas-geometry.js';
import { powerModelLabel } from './device-geometry.js';
import { activeNetwork } from './electrical-utils.js';
import { pruneOrphanedSourceBindings } from './physics-utils.js';
import { fitRegion, nextRegionName } from './project-tools.js';

const labels = {source:'热源', probe:'测点', pad:'导热垫', heatsink:'散热块',
  el_port:'电端口', el_rect:'铜皮', el_region:'加密区'};
const coordinates = [['ctxEditX','x'], ['ctxEditY','y'], ['ctxEditW','a'], ['ctxEditH','c']];
const byId = id => document.getElementById(id);

export function setupCanvasContext({store, syncFormFromState, renderAllViews, commitCanvasRect,
  focusTargetOnCanvas, openHeatsinkWizard, openPowerModelModal, openSourcePads, openCauerModal, showToast}) {
  const bar = byId('ctxEditBar');
  const menu = byId('canvasMarkerMenu');
  const error = byId('ctxEditError');
  const empty = byId('inspectorEmptyState');
  let previous = null;

  function selected(hit = store.state.view.selectedItem) {
    const state = store.state;
    const rect = markerRect(state, hit);
    if (!rect) return null;
    const p = state.project;
    const {kind, index} = hit;
    const lists = {source:p.sources, probe:p.probes, pad:p.pads, heatsink:p.heatsinkBlocks,
      el_port:activeNetwork(p.electrical, state.view.networkIndex)?.ports, el_rect:p.electrical?.rects};
    const rows = lists[kind];
    const row = rows?.[index];
    const name = kind === 'source' || kind === 'probe' ? row[0] : row?.name || labels[kind];
    return {hit, kind, index, p, rows, row, name, rect};
  }

  function sync() {
    const item = selected();
    bar.hidden = !item;
    if (empty) empty.hidden = Boolean(item);
    if (bar.hidden) { previous = null; return; }
    const {kind, index, p, row, name, rect} = item;
    const key = [kind,index,store.state.view.networkIndex].join('/');
    if (key !== previous) {
      error.textContent = '';
      // Auto-open inspector to Properties tab on a fresh selection so editing is always one click away
      if (store.state.view.viewportTab !== 'matrix' && !store.state.meshInspecting) {
        window.__setInspectorOpen?.(true, 'props');
      }
    }
    previous = key;
    const source = kind === 'source';
    const port = kind === 'el_port';
    const pad = kind === 'pad';
    const via = port && row.via_index != null;
    byId('ctxEditTag').textContent = labels[kind];
    const layerHint = byId('ctxLayerHint');
    if (layerHint) {
      const otherLayer = rect.layer !== store.state.view.activeLayer + 1;
      layerHint.hidden = !otherLayer;
      layerHint.textContent = otherLayer ? `位于 L${rect.layer}` : '';
    }
    byId('ctxEditName').hidden = !(source || kind === 'probe' || port);
    const nameFieldWrap = byId('ctxEditName').closest('.field');
    if (nameFieldWrap) nameFieldWrap.hidden = byId('ctxEditName').hidden;
    byId('ctxEditName').value = name;
    byId('ctxEditValWrap').hidden = !source && !pad;
    byId('ctxEditVal').value = source ? row[6] : pad ? row[5] : '';
    byId('ctxEditValLabel').textContent = source ? 'W' : 'W/(m²·K)';
    const valTitle = byId('ctxEditValTitle');
    if (valTitle && valTitle.firstChild) valTitle.firstChild.textContent = source ? '功耗 ' : '对流 ';
    byId('ctxEditRole').hidden = !port;
    const roleWrap = byId('ctxEditRoleWrap');
    if (roleWrap) roleWrap.hidden = !port;
    if (port) byId('ctxEditRole').value = row.role;
    byId('ctxViaLabel').hidden = !via;
    if (via) byId('ctxViaLabel').textContent = 'Via #' + row.via_index;
    const layer = byId('ctxEditLayer');
    layer.hidden = via || kind === 'el_region';
    const layerWrap = byId('ctxEditLayerWrap');
    if (layerWrap) layerWrap.hidden = layer.hidden;
    layer.disabled = rect.locked;
    const layers = pad || kind === 'heatsink' ? [1,p.layers] : Array.from({length:p.layers}, (_, i) => i+1);
    layer.replaceChildren(...[...new Set(layers)].map(l => new Option('L'+l, l, false, l === rect.layer)));
    byId('ctxEditGeometry').hidden = via;
    for (const [id, property] of coordinates) {
      const input = byId(id);
      input.value = rect[property];
      input.disabled = rect.locked;
      input.removeAttribute('aria-invalid');
    }
    const lockNote = byId('ctxLockNote');
    if (lockNote) lockNote.hidden = !rect.locked;
    byId('ctxEditPackage').hidden = !source;
    const pmBtn = byId('ctxEditPowerModel');
    pmBtn.hidden = !source;
    if (source) {
      const mode = powerModelLabel(p.nonlinear?.powerModels?.[name]);
      pmBtn.textContent = 'P(T) · ' + mode;
      pmBtn.title = '编辑 ' + name + ' 的温度功耗模型';
    }
    const padsCount = source ? (p.sourcePads?.[name]?.length || 0) : 0;
    const padsBtn = byId('ctxEditSourcePads');
    padsBtn.hidden = !source || !padsCount;
    if (padsCount) padsBtn.textContent = padsCount + ' 焊盘';
    byId('ctxEditHeatsink').hidden = kind !== 'heatsink';
    byId('ctxEditCopy').hidden = !canCopy(item);
  }

  function edit(item, change) {
    const reason = item.kind === 'el_region' ? 'region' : item.kind === 'el_port' ? 'ports' : 'geometry';
    store.pushUndo(reason);
    change();
    error.textContent = '';
    store.markProjectDirty(reason);
    syncFormFromState();
    renderAllViews();
  }
  byId('ctxEditName').onchange = ({target}) => {
    const item = selected();
    if (!item) return;
    const {kind, row, rows, name, p} = item;
    const next = target.value.trim();
    const port = kind === 'el_port';
    if (next === name) return;
    if (!/^[A-Za-z0-9_\u4e00-\u9fff][A-Za-z0-9_\u4e00-\u9fff-]*$/.test(next) ||
        rows.some(r => r !== row && (port ? r.name : r[0]) === next)) {
      target.value = name;
      error.textContent = '请输入合法且唯一的名称。';
      return;
    }
    edit(item, () => {
      if (port) row.name = next;
      else row[0] = next;
      if (kind === 'source') pruneOrphanedSourceBindings(p, {[name]:next});
    });
  };
  byId('ctxEditVal').onchange = ({target}) => {
    const item = selected();
    if (!item || !['source','pad'].includes(item.kind)) return;
    const value = target.valueAsNumber;
    const col = item.kind === 'source' ? 6 : 5;
    if (!Number.isFinite(value) || value < 0 || (col === 6 && value > 1000)) {
      error.textContent = '请输入范围内的非负数值。';
      return;
    }
    if (value !== item.row[col]) edit(item, () => { item.row[col] = value; });
  };
  function changeLayer(item, layer) {
    if (!item || item.rect.locked || layer === item.rect.layer) return;
    edit(item, () => {
      const {kind, row} = item;
      if (kind === 'el_port' || kind === 'el_rect') row.layer = layer;
      else if (kind === 'heatsink') row.pads[0][0] = layer;
      else row[kind === 'pad' ? 0 : 1] = layer;
      store.updateView({ activeLayer: layer - 1 });
    });
  }
  byId('ctxEditLayer').onchange = ({target}) => changeLayer(selected(), Number(target.value));
  byId('ctxEditRole').onchange = ({target}) => {
    const item = selected();
    if (item?.kind !== 'el_port' || item.row.role === target.value) return;
    if (target.value === 'in' && item.rows.some(port => port !== item.row && port.role === 'in')) {
      target.value = item.row.role;
      error.textContent = '本网络已有入口，请先修改原入口。';
      return;
    }
    edit(item, () => {item.row.role = target.value;});
  };
  for (const [id, property] of coordinates) byId(id).onchange = ({target}) => {
    const item = selected();
    if (!item || item.rect.locked) return;
    const value = target.valueAsNumber;
    if (value === item.rect[property]) return;
    if (commitCanvasRect(item.hit, {...item.rect, [property]:value})) {
      error.textContent = '';
      return;
    }
    target.setAttribute('aria-invalid','true');
    error.textContent = '中心须位于板内，宽高须有效并完整落在板框内。';
  };

  const canCopy = item => item && !item.rect.locked &&
    ['source','probe','pad','el_rect'].includes(item.kind);
  function copy(item) {
    if (!canCopy(item)) return;
    const {kind, row, rect, rows, p} = item;
    if (['source','probe'].includes(kind) && rows.length >= 24) return showToast('区域数量已达 24 个上限');
    const clone = structuredClone(row);
    const offset = fitRegion(rect.x+1, rect.y+1, rect.a, rect.c, p.w, p.h);
    if (kind === 'el_rect') Object.assign(clone, {x_mm:offset.x,y_mm:offset.y});
    else {
      const col = kind === 'pad' ? 1 : 2;
      clone[col] = offset.x;
      clone[col+1] = offset.y;
      if (col === 2) clone[0] = nextRegionName(rows, kind === 'source' ? 'U' : 'P');
    }
    edit(item, () => {
      rows.push(clone);
      store.state.view.selectedItem = {kind,index:rows.length-1};
    });
  }
  function remove(item) {
    if (!item) return;
    edit(item, () => {
      if (item.kind === 'el_region') item.p.electrical.region_mm = null;
      else item.rows.splice(item.index, 1);
      if (item.kind === 'source') pruneOrphanedSourceBindings(item.p);
      store.state.view.selectedItem = null;
    });
  }
  function openPackage(item) {
    if (item?.kind !== 'source') return;
    if (Object.hasOwn(item.p.packagePaths || {}, item.name)) openSourcePads(item.name);
    else openCauerModal(item.name, 4);
  }

  byId('ctxEditPackage').onclick = () => openPackage(selected());
  byId('ctxEditPowerModel').onclick = () => {
    const item = selected();
    if (item?.kind === 'source') openPowerModelModal(item.name);
  };
  byId('ctxEditSourcePads').onclick = () => {
    const item = selected();
    if (item?.kind === 'source') openSourcePads(item.name);
  };
  byId('ctxEditHeatsink').onclick = () => {
    const item = selected();
    if (item?.kind === 'heatsink') openHeatsinkWizard(item.index);
  };
  byId('ctxEditCopy').onclick = () => copy(selected());
  byId('ctxEditDel').onclick = () => remove(selected());

  const close = () => {menu.hidden = true;};
  document.addEventListener('pointerdown', e => {
    if (!menu.hidden && !menu.contains(e.target)) close();
  });
  window.addEventListener('resize', close);
  menu.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      close();
      byId('canvas2d').focus({preventScroll:true});
    } else if (['ArrowUp','ArrowDown'].includes(e.key)) {
      e.preventDefault();
      e.stopPropagation();
      const buttons = [...menu.children];
      const next = buttons.indexOf(e.target) + (e.key === 'ArrowUp' ? -1 : 1);
      buttons[(next + buttons.length) % buttons.length]?.focus();
    }
  });
  document.addEventListener('pcb-marker-menu', ({detail:{hit,clientX,clientY}}) => {
    const item = selected(hit);
    if (!item) return;
    const {kind, rect, p, name, index} = item;
    const entries = [
      ['居中定位', () => focusTargetOnCanvas({...hit, ...rect, w:rect.a, h:rect.c, label:name})],
      canCopy(item) && ['复制', () => copy(item)],
      kind === 'source' && ['编辑封装', () => openPackage(item)],
      kind === 'source' && ['编辑 P(T)', () => openPowerModelModal(name)],
      kind === 'heatsink' && ['编辑热阻参数', () => openHeatsinkWizard(index)],
      !rect.locked && kind !== 'el_region' && ['切换层', () => changeLayer(item,
        ['pad','heatsink'].includes(kind) ? rect.layer === 1 ? p.layers : 1 : rect.layer % p.layers + 1)],
      ['删除', () => remove(item)],
    ].filter(Boolean);
    menu.replaceChildren(...entries.map(([label, action]) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'menu-item';
      button.textContent = label;
      button.onclick = () => {close(); if (store.state.project === p) action();};
      return button;
    }));
    menu.hidden = false;
    menu.style.left = Math.max(6, Math.min(clientX, innerWidth-menu.offsetWidth-6))+'px';
    menu.style.top = Math.max(6, Math.min(clientY, innerHeight-menu.offsetHeight-6))+'px';
    menu.firstElementChild?.focus({preventScroll:true});
  });
  return sync;
}
