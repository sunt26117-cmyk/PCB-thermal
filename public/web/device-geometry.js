export function selectedDeviceGeometry(state) {
  const hit = state.view.selectedItem;
  if (hit?.kind !== 'source' && hit?.kind !== 'probe') return null;
  const project = state.project;
  const rows = hit.kind === 'source' ? project.sources : project.probes;
  const row = rows[hit.index];
  if (!row) return null;
  return {
    project, row, kind: hit.kind, index: hit.index, name: row[0],
    values: row.slice(2, 6),
    locked: hit.kind === 'source' && Object.hasOwn(project.sourcePads || {}, row[0]),
  };
}

export function sameDeviceGeometry(a, b) {
  return a === b || Boolean(a && b && a.project === b.project && a.row === b.row &&
    a.kind === b.kind && a.index === b.index && a.name === b.name && a.locked === b.locked &&
    a.values.every((value, i) => value === b.values[i]));
}

export function deviceGeometryError(values, width, height) {
  if (values.length !== 4 || !values.every(Number.isFinite)) return '请输入有效的中心坐标和尺寸。';
  const [x, y, w, h] = values;
  if (w < .001 || h < .001 || x-w/2 < -1.e-9 || y-h/2 < -1.e-9 ||
      x+w/2 > width+1.e-9 || y+h/2 > height+1.e-9) {
    return '宽高须大于或等于 0.001 mm，且区域须完整位于板框内。';
  }
  return '';
}

export function applyDeviceGeometry(store, target, values) {
  const live = selectedDeviceGeometry(store.state);
  if (!target || !sameDeviceGeometry(target, live)) return {changed:false, error:'选中项已变化，请重新编辑。'};
  if (live.locked) return {changed:false, error:'该热源已绑定焊盘，请在「多焊盘」中调整几何。'};
  const error = deviceGeometryError(values, live.project.w, live.project.h);
  if (error) return {changed:false, error};
  if (values.every((value, i) => value === live.values[i])) return {changed:false, error:''};
  store.pushUndo();
  live.row.splice(2, 4, ...values);
  store.markProjectDirty('geometry');
  return {changed:true, error:''};
}

export function powerModelLabel(model) {
  if (!model || model.enabled === false) return '恒定';
  return ({mos_split:'MOS', power_table:'查表', beta:'β'})[model.kind] || 'α';
}

export function selectedSourceActions(state) {
  const hit = state.view.selectedItem;
  const p = state.project;
  if (hit?.kind !== 'source' || !p.sources[hit.index]) return null;
  const name = p.sources[hit.index][0];
  const mode = powerModelLabel(p.nonlinear?.powerModels?.[name]);
  return {name, mode, pads:p.sourcePads?.[name]?.length || 0};
}

export function bindDeviceGeometryEditor(store, form, onApply, onPower, onPads) {
  const title = form.querySelector('#deviceGeometryTarget');
  const status = form.querySelector('#deviceGeometryStatus');
  const apply = form.querySelector('button[type="submit"]');
  const power = form.querySelector('#btnSelectedPowerModel');
  const pads = form.querySelector('#btnSelectedSourcePads');
  const inputs = [...form.querySelectorAll('input')];
  let target, lastActions;
  const showSourceActions = () => {
    const next = selectedSourceActions(store.state);
    if (lastActions === next || (next && lastActions && next.name === lastActions.name &&
      next.mode === lastActions.mode && next.pads === lastActions.pads)) return;
    lastActions = next;
    power.disabled = !next;
    power.textContent = next ? 'P(T) · ' + next.mode : 'P(T)';
    power.title = next ? '编辑 ' + next.name + ' 的温度功耗模型' : '请先选择发热器件';
    power.setAttribute('aria-label', power.title);
    pads.hidden = !next?.pads;
    pads.textContent = next?.pads ? next.pads + ' 焊盘' : '焊盘';
    pads.title = next?.pads ? '编辑 ' + next.name + ' 的焊盘' : '';
  };
  power.onclick = () => {
    const source = selectedSourceActions(store.state);
    if (source) onPower(source.name);
  };
  pads.onclick = () => {
    const source = selectedSourceActions(store.state);
    if (source?.pads) onPads(source.name);
  };

  const values = () => inputs.map(input => input.valueAsNumber);
  const updateDraft = () => {
    const changed = target && values().some((value, i) => value !== target.values[i]);
    apply.disabled = !changed || target.locked;
    status.classList.remove('field-error');
    status.textContent = !target ? '请在列表或画布选择发热器件或测点。'
      : target.locked ? '该热源已绑定焊盘，请在「多焊盘」中调整几何。'
      : changed ? '按 Enter 或点击应用保存，切换对象会清除待应用的修改。' : '';
  };
  const sync = () => {
    showSourceActions();
    const live = selectedDeviceGeometry(store.state);
    if (sameDeviceGeometry(target, live)) return;
    target = live;
    title.textContent = target ? (target.kind === 'source' ? '热源 · ' : '测点 · ') + target.name : '未选中';
    title.title = title.textContent;
    inputs.forEach((input, i) => {
      input.disabled = !target || target.locked;
      input.value = target ? String(target.values[i]) : '';
    });
    updateDraft();
  };
  form.addEventListener('input', updateDraft);
  form.addEventListener('submit', event => {
    event.preventDefault();
    if (apply.disabled) return;
    const result = applyDeviceGeometry(store, target, values());
    if (result.error) {
      status.classList.add('field-error');
      status.textContent = result.error;
    }
    if (result.changed) onApply();
  });
  store.subscribe(sync);
  sync();
}
