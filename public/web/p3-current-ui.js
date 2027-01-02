import { currentTerminals } from './electrical-utils.js';
import { parseProfileFile } from './profile-import.js';
import { currentEnd, inspectCurrentRows, mapCurrentRows, timeChoices, ampChoices, checkCurrentSteps, readCurrentDrive } from './p3-current.js';

const byId = id => document.getElementById(id);
const portName = i => i ? 'OUT'+i : 'IN';

export function currentControls(n,i,label,select) {
  const drive = n.p3_current;
  const group = document.createElement('div');
  const open = document.createElement('button');
  open.type = 'button';
  open.id = 'p3Import'+i;
  open.className = 'btn btn-xs';
  open.dataset.importCurrent = String(i);
  open.textContent = drive ? '查看 / 更换 I(t)' : '导入 I(t)';
  if (drive) {
    const {points,mode,interpolation} = drive.waveform;
    label.removeAttribute('for');
    label.textContent = n.name+' · I(t) · '+(mode==='ports'?'逐端口':'总电流')+' · '+
      (interpolation==='linear'?'线性':'左保持')+' · '+points.length+' 点 · '+points.at(-1)[0]+' s';
    const clear = document.createElement('button');
    clear.type = 'button';
    clear.className = 'btn btn-xs';
    clear.textContent = '恢复恒流';
    clear.dataset.clearCurrent = String(i);
    group.append(open,clear);
  } else group.append(select,open);
  return group;
}

function showPoints(wave) {
  const table = document.createElement('table');
  const header = table.createTHead().insertRow();
  wave.points[0].forEach((_,i) => {
    const th = document.createElement('th');
    th.textContent = i ? portName(i-1)+' (A)' : '时间 (s)';
    header.append(th);
  });
  const body = table.createTBody();
  for (const row of wave.points) {
    const tr = body.insertRow();
    for (const value of row) tr.insertCell().textContent = value;
  }
  byId('p3CurrentPreview').replaceChildren(table);
}

function mappingRow(text,columns,isTime) {
  const row = document.createElement('div');
  const label = document.createElement('span');
  label.textContent = text;
  const select = document.createElement('select');
  const units = document.createElement('select');
  select.setAttribute('aria-label',text+' · 文件列');
  units.setAttribute('aria-label',text+' · 单位');
  select.add(new Option('请选择列',''));
  columns.forEach(({role,label},idx) => {
    if (!role || role === (isTime?'time':'current')) select.add(new Option(label,String(idx)));
  });
  units.add(new Option('单位',''));
  for (const u of (isTime ? timeChoices : ampChoices)) units.add(new Option(u,u));
  const refreshUnits = () => {
    const fixed = columns[select.value]?.unit;
    units.value = fixed || '';
    units.disabled = !!fixed || select.value === '';
  };
  select.onchange = refreshUnits;
  if (isTime && select.length === 2) select.selectedIndex = 1;
  refreshUnits();
  row.append(label,select,units);
  byId('p3CurrentMapping').append(row);
  return () => ({index:select.value==='' ? null : Number(select.value), unit:units.value});
}

export function editP3Current(store,index,sync) {
  const {project:p,projectRevision} = store.state;
  const nets = [p.electrical,...p.electrical.additional_networks];
  const target = nets[index];
  const update = drive => {
    if (store.state.busy || store.state.project !== p || store.state.projectRevision !== projectRevision)
      throw Error('工程状态已改变，请重新导入。');
    store.pushUndo();
    target.p3_current = drive;
    delete target.p3_direction;
    store.markProjectDirty('excitation');
    sync();
  };
  if (index < 0 || !target) return;
  const net = currentTerminals(p,index);
  const end = currentEnd(p);
  const dlg = byId('dlgP3Current'), file = byId('p3CurrentFile'), apply = byId('applyP3Current');
  const mode = byId('p3CurrentMode'), interp = byId('p3CurrentInterpolation'), host = byId('p3CurrentMapping');
  const status = byId('p3CurrentStatus'), preview = byId('p3CurrentPreview');
  byId('p3CurrentInfo').textContent = net.name+' · '+net.ports.length+' 个端口 · 0 至 '+end+' s · '+
    (net.return_mode==='shared' ? '等电位回流' : '固定份额');
  let table, mapping, reads = 0;
  const reset = message => {
    status.textContent = message;
    status.className = 'closure-bar warn';
    preview.replaceChildren();
    apply.disabled = true;
  };
  const refresh = () => {
    if (!table) return;
    try {
      const drive = mapCurrentRows(p,net,table,mode.value,interp.value,mapping.map(read=>read()));
      const count = checkCurrentSteps(p,[drive.waveform]);
      status.className = 'closure-bar info';
      status.textContent = drive.waveform.points.length+' 点 · 本路与基础热步合并共 '+count+' 步，提交时再合并其余网络断点。请核对下表换算值。';
      showPoints(drive.waveform);
      apply.disabled = false;
      return drive;
    } catch (err) { reset(err.message); }
  };
  const render = () => {
    host.replaceChildren();
    byId('p3CurrentGuide').textContent = mode.value === 'ports'
      ? '每行电流之和须为零。原份额仅用于拓扑检查，实际分流由端口列确定。'
      : '按原回流方式分配 IN 总电流。逐端口导入需先选择固定份额分流，最多 8 个端口。';
    if (!table) return;
    mapping = [mappingRow('时间',table.columns,true)];
    for (const [i,port] of net.ports.entries()) {
      const location = port.via_index != null ? '孔索引 '+port.via_index :
        'L'+port.layer+' · ('+port.x_mm+', '+port.y_mm+') mm';
      const title = portName(i)+(port.name===portName(i)?'':' · '+port.name)+' · '+location;
      if (i && mode.value === 'total') {
        const outlet = document.createElement('div');
        outlet.className = 'note-hint';
        outlet.textContent = title+(port.share == null ? ' · 等电位' : ' · 份额 '+Number(port.share.toPrecision(5)));
        host.append(outlet);
      } else mapping.push(mappingRow(title,table.columns,false));
    }
    refresh();
  };
  file.value = '';
  const saved = target.p3_current;
  mode.value = saved?.waveform.mode ?? 'total';
  mode.options[1].disabled = net.return_mode !== 'split' || net.ports.length > 8;
  interp.value = saved?.waveform.interpolation ?? '';
  mode.disabled = interp.disabled = true;
  reset('请选择 TXT、CSV 或 TSV 文件。');
  render();
  if (saved) {
    try {
      readCurrentDrive(p,net,saved);
      status.className = 'closure-bar info';
      status.textContent = '上次导入的记录。选择新文件后才能更换，取消保留原值。';
    } catch (err) {
      status.textContent = err.message+' 下表仅供查看历史记录。';
      if (mode.options[1].disabled) mode.value = 'total';
    }
    showPoints(saved.waveform);
  }
  file.onchange = async () => {
    const ticket = ++reads;
    const f = file.files[0];
    table = null;
    mode.disabled = interp.disabled = true;
    host.replaceChildren();
    reset(f ? '读取中…' : '请选择文件。');
    if (!f) return;
    try {
      if (!/\.(txt|csv|tsv)$/i.test(f.name) || f.size > 2*1024*1024) throw Error('请使用 2 MiB 以内的 TXT/CSV/TSV。');
      const {rows} = await parseProfileFile(f,f.name,{textOnly:true});
      if (!dlg.open || ticket !== reads) return;
      table = inspectCurrentRows(rows);
      interp.value = '';
      mode.disabled = interp.disabled = false;
      render();
    } catch (err) {
      if (ticket === reads) reset(err.message.replace('功率表','电流表'));
    }
  };
  mode.onchange = render;
  host.onchange = interp.onchange = refresh;
  apply.onclick = () => {
    const drive = refresh();
    if (!drive) return;
    try { update(drive); dlg.close(); } catch(err) { reset(err.message); }
  };
  dlg.onclose = () => {
    ++reads;
    file.value = '';
    table = null;
    host.replaceChildren();
    preview.replaceChildren();
    file.onchange = mode.onchange = interp.onchange = host.onchange = apply.onclick = dlg.onclose = null;
  };
  dlg.showModal();
}
