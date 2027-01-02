// Signed P3 drives are independent of the legacy peak/scale editor.
// Columns are selected explicitly. Never infer currents from voltage or power.
import { p3Number, validateP3Schedule } from './p3-power.js';

export const timeChoices = ['s','ms','us','ns'];
export const ampChoices = ['A','mA'];
const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

function currentColumn(header) {
  const h = header.normalize('NFKC').replace(/[µμ]/g,'u').trim();
  if (!h) return {role:'',unit:''}; // headerless input
  // LTspice I(R1) is a trace name. Parenthesized suffixes elsewhere must be known units.
  const suffix = /(?:[ _/]+(ms|us|ns|s|mA|A)|\(\s*(ms|us|ns|s|mA|A)\s*\)|\[\s*(ms|us|ns|s|mA|A)\s*\])$/.exec(h);
  const trace = /^I\([^()]+\)$/i.test(h) && !/^I\([umnpkM]?[AVWs]\)$/i.test(h);
  const unit = trace ? '' : (suffix?.slice(1).find(Boolean) ??
    ([...timeChoices,...ampChoices].includes(h) ? h : ''));
  const name = unit ? h.slice(0,suffix ? suffix.index : 0).trim() : h;
  const time = /^(?:t|time|时间|时刻)$/i.test(name);
  const current = /^(?:I\d*|current|电流|IN|OUT\d*)$/i.test(name) || trace || (unit && /^I\([^()]+\)$/i.test(name));
  const named = !time && /^[\p{L}\d_.-]+$/u.test(name) &&
    !/^(?:[munpk]?[VWUP](?:\d|$|_)|volt|power|loss|time|电压|功率|功耗|时间|时刻)/i.test(name) &&
    !/(?:^|[_-])(?:[munpk]?[vwas]|ms|us|ns|time|电压|功率)$/i.test(name);
  if ((time || !name) && (!unit || timeChoices.includes(unit))) return {role:'time',unit};
  if ((current || !name || (named && unit)) && (!unit || ampChoices.includes(unit)))
    return {role:'current',unit};
  return {role:'blocked',unit:''};
}

export function inspectCurrentRows(rows) {
  const width = rows[0]?.length;
  if (!width || width < 2 || width > 64 || rows.some(r => r.length !== width))
    throw Error('需 2–64 列，请检查分隔符、缺列和额外列。');
  const header = !rows[0].every(v => decimal.test(v));
  const names = header ? rows[0].map(s=>s.trim()) : Array(width).fill('');
  if (header && (new Set(names).size !== width ||
      names.some(n => !n || n.length > 128 || decimal.test(n) || /^(nan|[-+]?inf(?:inity)?)$/i.test(n))))
    throw Error('需完整且不重复的表头，或完整数字行。');
  const data = header ? rows.slice(1) : rows;
  if (data.length < 2 || data.length > 601) throw Error('每路需 2–601 点，不自动缩点。');
  const columns = names.map((name,j) => ({...currentColumn(name),label:(j+1)+' · '+(name || '无表头')}));
  if (header && !['time','current'].every(r => columns.some(c => c.role === r)))
    throw Error('未找到时间或电流列。请使用 time_ms、I(R1)、IN_A、OUT1_mA 等表头。');
  return {columns,data};
}

export function currentEnd(p) {
  if (p.runMode === 'multistage') {
    validateP3Schedule(p.multistage,p.sources,p.steps);
    return p.multistage.at(-1).t;
  }
  if (p.runMode !== 'pulse' || p.cool !== 0 || !Number.isFinite(p.heat) || p.heat < 1e-9 || p.heat > 1e5)
    throw Error('P3 I(t) 需单脉冲（加热 1 ns–100000 s、冷却 0）或多段功耗。');
  return p.heat;
}

const ulp = t => 2 ** (Math.floor(Math.log2(t))-52);

// Only a generated subdivision may coincide to round-off with an input edge.
// Two distinct physical events, however close, are never tolerance-merged.
export function checkCurrentSteps(p, waves) {
  const end = currentEnd(p);
  if (!Number.isInteger(p.steps) || p.steps < 4 || p.steps > 60) throw Error('P3 每段需 4–60 个整数步。');
  const stages = p.runMode === 'multistage' ? p.multistage.map(row => row.t) : [0,end];
  const physical = new Set(stages);
  for (const wave of waves) {
    if (Math.abs(wave.points.at(-1)[0]-end) > 8*ulp(end))
      throw Error('各网络 I(t) 的末点须与本次结束时间一致。');
    for (const [t] of wave.points.slice(1,-1)) physical.add(t);
  }
  const knots = [...physical].sort((a,b)=>a-b);
  const points = [...knots];
  let pos = 0;
  for (let k=1; k<stages.length; k++) {
    const start = stages[k-1], dt = (stages[k]-start)/p.steps;
    for (let j=1; j<p.steps; j++) {
      const t = p.runMode === 'multistage' ? start+dt*j : end*(j/p.steps);
      while (pos < knots.length && knots[pos] < t) pos++;
      if (!knots.slice(pos-1,pos+1).some(v=>Math.abs(v-t) <= 8*ulp(Math.max(v,t)))) points.push(t);
    }
  }
  if (points.length > 601) throw Error('P3 时序与热步合计超过 600 步，请调整步数或记录。不自动缩点。');
  points.sort((a,b)=>a-b);
  for (let i=1; i<points.length; i++) {
    if (points[i]-points[i-1] < Math.max(1e-12,1e4*ulp(points[i])))
      throw Error('P3 时间点过密，热步须至少 1 ps 且有足够时间精度。');
  }
  return points.length-1;
}

function validateWaveform(waveform, width, end) {
  const {mode,interpolation,points} = waveform ?? {};
  if (!['linear','left_hold'].includes(interpolation) || !['total','ports'].includes(mode))
    throw Error('请明确选择 I(t) 模式和插值方式。');
  if (!Array.isArray(points) || points.length < 2 || points.length > 601)
    throw Error('I(t) 需 2–601 点。');
  const size = mode === 'total' ? 2 : (width ?? points[0]?.length);
  if (!(size >= (mode === 'ports' ? 3 : 2) && size <= 9))
    throw Error('逐端口波形需 2–8 个端口。');
  points.forEach((row,i) => {
    if (!Array.isArray(row) || row.length !== size || !row.every(Number.isFinite))
      throw Error('I(t) 需有限数字且各行与端口数量一致。');
    if (row[0] > 1e5 || (i ? row[0] <= points[i-1][0] : row[0] !== 0))
      throw Error('时间须从 0 s 严格递增，不能重复或倒序。');
    const a = row.slice(1);
    if (a.some(v => v !== 0 && (Math.abs(v) < 1e-9 || Math.abs(v) > 1e6)))
      throw Error('非零端口电流绝对值须在 1e-9 至 1e6 A 之间。');
    if (mode === 'ports' && Math.abs(a.reduce((s,v)=>s+v,0)) > Math.max(1e-12,1e-10*Math.max(...a.map(Math.abs))))
      throw Error('时刻 '+row[0]+' s 不满足 KCL，各端口有符号电流之和须为零。');
  });
  if (end != null && (points.at(-2)[0] >= end || Math.abs(points.at(-1)[0]-end) > 8*ulp(end)))
    throw Error('末点须与本次结束时间 '+end+' s 一致，不外推或截断。');
}

// Keep stale bindings in an editable project, but never submit them.
export function p3CurrentSettings(net) {
  if (net?.p3_current === undefined) return {};
  const {binding,waveform} = net.p3_current ?? {};
  if (typeof binding !== 'string' || !binding || binding.length > 65536 || net.p3_direction !== undefined)
    throw Error('无效的 P3 I(t) 绑定，波形与反向或关断不能同时启用。');
  validateWaveform(waveform);
  const {mode,interpolation,points} = waveform;
  return {p3_current:{binding,waveform:{mode,interpolation,points:points.map(r => [...r])}}};
}

function bindingFor(net) {
  return JSON.stringify([net.name,net.return_mode,net.ports]);
}

export function readCurrentDrive(p,net,drive) {
  if (drive.binding !== bindingFor(net))
    throw Error(net.name+' · 网络、分流或端口已更改，请重新导入 I(t) 并核对映射。');
  if (drive.waveform.mode === 'ports' && net.return_mode !== 'split')
    throw Error('逐端口 I(t) 仅支持固定份额分流，实际电流由各端口列指定。');
  validateWaveform(drive.waveform,net.ports.length+1,currentEnd(p));
  const {mode,interpolation,points} = drive.waveform;
  return {mode,interpolation,points:points.map(row=>[...row])};
}

export function mapCurrentRows(p,net,{columns,data},mode,interpolation,mapping) {
  if (mapping.length !== (mode === 'ports' ? net.ports.length+1 : 2))
    throw Error('请指定全部端口。');
  const used = new Set();
  mapping.forEach(({index,unit},i) => {
    const c = columns[index];
    if (!Number.isInteger(index) || !c || (c.role && c.role !== (i ? 'current' : 'time')))
      throw Error('请选择时间与各路电流列，不可使用电压、功率或未知单位。');
    if (used.has(index)) throw Error('同一列不能绑定多个端口。');
    used.add(index);
    if (!(i ? ampChoices : timeChoices).includes(unit) || (c.unit && c.unit !== unit))
      throw Error('请为每一列指定与表头一致的单位。');
  });
  const points = data.map((r,i) => mapping.map(({index,unit}) =>
    p3Number(r[index],unit,'数据行 '+(i+1)+' · '+columns[index].label)));
  const drive = {binding:bindingFor(net),waveform:{mode,interpolation,points}};
  readCurrentDrive(p,net,drive);
  return drive;
}
