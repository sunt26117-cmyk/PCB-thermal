// Fixed-material P3 uses the project's existing left-held multistage format.
// Never repair, sort or thin an individual trace. Only union validated knots.
import { powerProfileStats } from './profile-import.js';

export const timeUnits = ['s', 'ms', 'us', 'ns', 'min'];
export const wattUnits = ['W', 'mW', 'uW', 'kW'];
const exponent = { s:0, ms:-3, us:-6, ns:-9, min:0, W:0, mW:-3, uW:-6, kW:3, A:0, mA:-3 };
const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

export function p3Number(cell, unit, where) {
  const text = String(cell ?? '').trim();
  if (!decimal.test(text)) throw Error(where + ' 需填写十进制数字');
  // Shift decimal exponents before rounding. E.g. 700 ms and 0.7 s
  // must represent one edge, without tolerance-merging adjacent real edges.
  const [base, exp = '0'] = text.toLowerCase().split('e');
  const value = Number(base + 'e' + (Number(exp) + exponent[unit])) * (unit === 'min' ? 60 : 1);
  if (!Number.isFinite(value) || (value === 0 && /[1-9]/.test(base)))
    throw Error(where + ' 数值越界');
  return value;
}

function sourceNames(sources) {
  if (!Array.isArray(sources) || sources.length > 24 || sources.some(s => !Array.isArray(s)))
    throw Error('P3 多段工况需提供 1–24 个热源');
  const names = sources.map(s => s[0]);
  if (!names.length || names.some(n => typeof n !== 'string' || !n.trim() || n.trim() !== n) ||
      new Set(names).size !== names.length) throw Error('P3 需唯一、非空且首尾无空格的热源名称');
  return names;
}

export function validateP3Schedule(rows, sources, steps) {
  const names = sourceNames(sources);
  if (!Array.isArray(rows) || rows.length < 2) throw Error('P3 至少需要起点和结束时刻');
  if (!Number.isInteger(steps) || steps < 4 || steps > 60) throw Error('P3 每段需 4–60 个整数步');
  const count = (rows.length - 1) * steps;
  if (count > 600) throw Error(`P3 共 ${count} 步，超过 600 步。请调整每段步数或输入记录，不自动缩点。`);
  for (const [i, row] of rows.entries()) {
    const where = 'P3 节点 ' + (i + 1);
    if (!row || typeof row !== 'object' || Object.keys(row).length !== 2 ||
        !Object.hasOwn(row,'t') || !Object.hasOwn(row,'powers'))
      throw Error(where + ' 仅支持时间和各热源功率');
    if (!Number.isFinite(row?.t) || row.t > 1e5 || (i === 0 ? row.t !== 0 : row.t <= rows[i-1].t))
      throw Error(where + ' 时间无效，须从 0 s 严格递增至不超过 100000 s');
    if (i) {
      const start = rows[i-1].t;
      const dt = (row.t - start) / steps;
      if (dt < 1e-12) throw Error(where + ' 前一段的步长小于 1 ps，请核对时间单位和每段步数');
      if (2 ** (Math.floor(Math.log2(row.t)) - 52) > dt * 1e-4)
        throw Error(where + ' 时间精度不足，无法分步');
    }
    const powers = row.powers;
    if (!powers || typeof powers !== 'object' || Array.isArray(powers) ||
        Object.keys(powers).length !== names.length || names.some(n => !Object.hasOwn(powers,n)))
      throw Error(where + ' 与工程热源名称不匹配，请重新导入或按当前热源重建功率表');
    for (const n of names) {
      if (!Number.isFinite(powers[n]) || powers[n] < 0 || powers[n] > 1000)
        throw Error(where + ' 的 ' + n + ' 功耗必须在 0–1000 W 之间');
    }
  }
  return count;
}

// Time can be in any column. Unitless columns require explicit user selection.
function column(header, names) {
  const h = header.trim();
  const parts = h.match(/^(.*?)(?:\s*[(（[]\s*([^()（）[\]]+?)\s*[)）\]]|[ _/]+([^ _/]+))$/);
  const suffix = (parts?.[2] || parts?.[3] || h).replace(/[µμ]/g,'u');
  const knownUnit = timeUnits.includes(suffix) || wattUnits.includes(suffix);
  const name = knownUnit ? (parts?.[1] || '').trim() : h;
  const time = /^(?:time|t|时间|时刻)$/i.test(name) || timeUnits.includes(suffix);
  const invalid = (!knownUnit && (parts?.[2] || /^(?:time|t|时间|时刻)[ _/]/i.test(h) ||
      /(?:^|[ _/])(?:[munpkM]?[VA]|volts?|amps?|seconds?|[munpkM]?[wW])$/i.test(h))) ||
    /^(?:[munpkM]?[VAI](?:\b|_)|volt(?:age)?\b|current\b|电压|电流|倍率|scale\b|factor\b)/i.test(name) ||
    (time && knownUnit && !timeUnits.includes(suffix));
  if (invalid) throw Error('列“' + h + '”不支持。仅可导入时间与耗散功率，不能将 V/I 或倍率作为 W');
  const role = time ? 'time' : names.includes(name) ? String(names.indexOf(name)) : '';
  return {header:h, role, unit:knownUnit ? suffix : '', fixedUnit:knownUnit, time};
}

export function inspectP3Table({fileName,rows}, sources) {
  const names = sourceNames(sources);
  const width = rows[0]?.length;
  if (!width || width < 2 || width > names.length + 1 || rows.some(r => r.length !== width))
    throw Error(fileName + ' 需要一列时间和每个热源各一列功耗，请检查缺列或多余列');
  const header = !rows[0].every(c => decimal.test(String(c).trim()));
  if (header && rows[0].some(c => !String(c).trim() || decimal.test(String(c).trim()) ||
      /^(nan|[-+]?inf(?:inity)?)$/i.test(String(c).trim())))
    throw Error('首行必须是完整的表头或完整数字行');
  const data = header ? rows.slice(1) : rows;
  if (data.length < 2 || data.length > 151) throw Error(fileName + ' 需 2–151 个节点，每段至少 4 步，总计最多 600 步');
  const columns = rows[0].map((h,i) => {
    const c = column(header ? String(h) : '',names);
    c.header ||= '列 ' + (i+1);
    return c;
  });
  return {fileName, columns, data};
}

export function mergeP3Tables(tables, sources, steps) {
  const names = sourceNames(sources);
  const traces = new Map();
  const knots = new Set();
  let end;
  for (const {fileName,columns,data} of tables) {
    const ti = columns.findIndex(c => c.role === 'time');
    if (ti < 0 || columns.filter(c => c.role === 'time').length !== 1)
      throw Error(fileName + ' 请指定一列时间');
    if (!timeUnits.includes(columns[ti].unit)) throw Error(fileName + ' 请选择时间单位');
    const times = data.map((r,i) => p3Number(r[ti],columns[ti].unit,fileName+' 第 '+(i+1)+' 个时刻'));
    if (times.some((t,i) => i ? t <= times[i-1] : t !== 0))
      throw Error(fileName + ' 时间需从 0 开始严格递增，不允许重复或倒序');
    end ??= times.at(-1);
    if (end !== times.at(-1)) throw Error('各文件需使用相同结束时刻，不进行外推');
    times.forEach(t => knots.add(t));
    columns.forEach(({header,role,unit},j) => {
      if (j === ti) return;
      const name = names[role];
      if (!Number.isInteger(Number(role)) || !name || !wattUnits.includes(unit))
        throw Error(fileName + ' 请为“'+ header +'”选择热源及功率单位');
      if (traces.has(name)) throw Error('热源 ' + name + ' 重复指定');
      const watts = data.map((r,i) => p3Number(r[j],unit,name+' 第 '+(i+1)+' 个功率值'));
      traces.set(name,{times,watts,at:0});
    });
  }
  const missing = names.filter(n => !traces.has(n));
  if (missing.length) throw Error('缺少热源功率列（无功耗请明确填 0）' + missing.join('、'));
  const schedule = [...knots].sort((a,b) => a-b).map(t => ({
    t, powers:Object.fromEntries(names.map(n => {
      const trace = traces.get(n);
      while (trace.times[trace.at+1] <= t) trace.at++;
      return [n,trace.watts[trace.at]];
    })),
  }));
  const count = validateP3Schedule(schedule,sources,steps);
  return {schedule, count, ...powerProfileStats(schedule)};
}

export function p3PowerFrame(schedule,index) {
  if (!schedule) return null;
  const step = index === 0 ? null : schedule.steps?.[index-1];
  const values = index === 0 ? schedule.mean_W : step?.source_W;
  if (!Array.isArray(schedule.names) || !Array.isArray(values) || !values.every(Number.isFinite) ||
      values.length !== schedule.names.length)
    return {label:'无功率帧', total:null};
  return {label:index === 0 ? '平均功率' : '本步功率', total:values.reduce((a,b) => a+b,0), values, step};
}
