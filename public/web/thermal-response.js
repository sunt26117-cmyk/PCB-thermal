import { evaluateThermalVerdict } from './physics-utils.js';

export function steadyOnly(snapshot) {
  const data = snapshot?.data;
  if (data?.time_kind) return data.time_kind === 'steady';
  return (data?.runMode ?? snapshot?.snapshotInputs?.runMode) === 'steady';
}

// No view, project edits or selected frame may change the engineering decision.
export function solvedVerdict(snapshot) {
  const {data, snapshotSummary: summary, snapshotInputs: input} = snapshot;
  const el = data.electrical;
  const log = data.nonlinear_log;
  const peakC = data.peak_ref_C ?? summary?.peakRefC ?? el?.peak_C ?? null;
  const tLimitC = data.t_limit_C ?? summary?.tLimitC ?? input?.nonlinear?.tLimitC ?? 175;
  const checked = evaluateThermalVerdict({peakC, tLimitC, converged: log?.converged !== false,
    fuse: ['extreme_temp_fuse', 'thermal_runaway_risk'].includes(log?.status)});
  const marginK = data.design_margin_K ?? el?.margin_K ?? checked.marginK ?? summary?.designMarginK ?? null;
  const first = el?.first_exceeded;
  const dropLimit = el?.drop_limit_mV ?? first?.drop_limit_mV ?? input?.electrical?.drop_limit_mV;
  const drop = el?.max_drop_mV ?? first?.drop_mV;
  const dropMargin = Number.isFinite(dropLimit) && Number.isFinite(drop) ? dropLimit - drop : null;
  const overDrop = first?.constraint === 'drop' || (dropMargin !== null && dropMargin < 0);
  let verdict = data.verdict ?? summary?.verdict ?? checked.verdict;
  if (el?.resolved === false || (!data.verdict && log?.converged === false)) verdict = 'undetermined';
  else if (verdict !== 'undetermined' && (el?.exceeded || overDrop || marginK < 0)) verdict = 'exceeded';
  const label = verdict === 'pass' ? '通过' : verdict === 'exceeded' ? '超限' : '无法判定';
  return { verdict, label, peakC, tLimitC, marginK, dropMargin, overDrop };
}

export function temperatureColumns(snapshot) {
  const columns = [
    ...(snapshot.snapshotProbes ?? []).map((name, index) => ({ name, index, role: 'probe' })),
    ...(snapshot.data.aux_names ?? []).map((name, index) => ({ name, index, role: 'aux' })),
  ];
  const counts = new Map();
  for (const { name } of columns) counts.set(name, (counts.get(name) ?? 0) + 1);
  const labels = new Set(counts.keys());
  return columns.map(column => {
    const { name, index, role } = column;
    let key = `${role}:${index}`;
    while (counts.has(key)) key = ':' + key;
    if (counts.get(name) === 1) return { ...column, key, label: name };

    const type = role === 'probe' ? '测点' : /^Tj_/.test(name) ? '结温' : '辅助节点';
    const description = `${type} ${index + 1}`;
    let label = `${name} (${description})`;
    let suffix = 2;
    while (labels.has(label)) label = `${name} (${description} · ${suffix++})`;
    labels.add(label);
    return { ...column, key, label };
  });
}

// Result columns belong to the submitted request, including when viewing a stale solve.
// A missing value is unknown, never a measured zero temperature rise.
export function temperatureSeries(snapshot, caseIndex = 0) {
  const { data, snapshotAmbient: ambient } = snapshot;
  const times = data?.t;
  if (steadyOnly(snapshot) || !Number.isFinite(ambient) || !Array.isArray(times) || times.length < 2) return [];
  const series = [];
  for (const column of temperatureColumns(snapshot)) {
    const { name, index, role } = column;
    if (!name || (role === 'aux' && !/^(Tj_|HS_|Shell_in$|Air$)/.test(name)
        && !(data.independent_thermal?.active && name === 'Shell_out'))) continue;
    const samples = role === 'probe' ? data.z : data.aux;
    if (samples?.length !== times.length) continue;
    const values = [];
    for (const step of samples) {
      const rise = step?.[caseIndex]?.[index];
      if (!Number.isFinite(rise)) break;
      values.push(ambient + rise);
    }
    if (values.length === times.length) {
      series.push({ ...column, times, values, dashed: role === 'aux' && !name.startsWith('Tj_') });
    }
  }
  return series;
}

// A single-source load and a unit response both have exactly one row.
// Use the immutable request that produced the result, never the row count,
// the number of watts, or the selector in the currently edited project.
export function isUnitResponse(snapshot) {
  const input = snapshot?.snapshotInputs;
  const result = snapshot?.data;
  if (input?.mode !== 'unit' || result?.nonlinearMode !== false || result.electrical ||
      input.electrical?.enabled || input.nonlinear?.enabled || result.submodel) return false;
  const {sources, probes} = input;
  return Array.isArray(sources) && sources.length > 0 && Array.isArray(probes) &&
    Array.isArray(result.steady) && result.steady.length === sources.length &&
    result.steady.every(row => Array.isArray(row) && row.length === probes.length && row.every(Number.isFinite));
}

export function mixProbeTemperatures(snapshot, project) {
  if (!isUnitResponse(snapshot) || project.mode !== 'unit' || project.electrical?.enabled ||
      project.nonlinear?.enabled || !Number.isFinite(snapshot.snapshotAmbient) ||
      (snapshot.stale && !snapshot.powerOnlyEdits)) return null;
  const input = snapshot.snapshotInputs;
  // Only amplitudes can be changed on an existing unit-response matrix.
  const matches = (rows, saved) => rows.length === saved.length && rows.every((row, i) =>
    Array.isArray(saved[i]) && row.slice(0, 6).every((value, j) => value === saved[i][j]));
  if (!matches(project.sources, input.sources) || !matches(project.probes, input.probes)) return null;
  const powers = project.sources.map(s => Number(s[6]));
  if (!powers.every(Number.isFinite)) return null;
  return input.probes.map((probe, j) => {
    const rise = powers.reduce((sum, p, i) => sum + p * snapshot.data.steady[i][j], 0);
    return { name: probe[0], rise, temp: snapshot.snapshotAmbient + rise };
  });
}
