function csvCell(value) {
  if (value == null) return '';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : '';
  const text = String(value);
  const safe = /^[\s]*[=+@-]/.test(text) ? "'" + text : text;
  return '"' + safe.replaceAll('"', '""') + '"';
}

export function resultCsv(snapshot, activeCase = 0) {
  const { data, snapshotAmbient, snapshotProbes, snapshotCases } = snapshot;
  const labels = [...snapshotProbes, ...(data.aux_names ?? [])];
  const caseName = snapshotCases[activeCase] ?? '同时发热';
  const head = ['time_s', 'case', ...labels.map((name) => name + '_C')];
  const temp = (row, length) => Array.from({ length }, (_, i) =>
    Number.isFinite(row?.[i]) ? Number((snapshotAmbient + row[i]).toFixed(3)) : null);
  const rows = (data.t || []).map((time, i) => [
    time,
    caseName,
    ...temp(data.z?.[i]?.[activeCase], snapshotProbes.length),
    ...temp(data.aux?.[i]?.[activeCase], (data.aux_names ?? []).length),
  ]);
  return '\uFEFF' + [head, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n');
}

export function calculationReport(snapshot) {
  const { data } = snapshot;
  const hasCauerTj = Boolean(data.has_cauer_tj ?? (data.aux_names || []).some((nm) => nm.startsWith('Tj_')));
  const perf = data.submodel?.perf || data.perf || null;
  return {
    version: '1.0.0',
    solvedAt: snapshot.snapshotTime,
    projectChangedSinceSolve: snapshot.stale,
    ambient_C: snapshot.snapshotAmbient,
    tLimit_C: data.t_limit_C ?? snapshot.snapshotInputs?.nonlinear?.tLimitC ?? 175,
    verdict: data.verdict ?? snapshot.snapshotSummary?.verdict ?? 'undetermined',
    verdictLabel: data.verdict_label ?? snapshot.snapshotSummary?.verdictLabel ?? '无法判定',
    designMargin_K: data.design_margin_K ?? snapshot.snapshotSummary?.designMarginK ?? null,
    peakRef_C: data.peak_ref_C ?? snapshot.snapshotSummary?.peakRefC ?? null,
    stopReason: data.stop_reason ?? data.submodel?.stop_reason ?? 'completed',
    refinementStatus: data.refinement_status ?? data.submodel?.refinement_status ?? 'not_enabled',
    windowStrategy: data.window_strategy ?? data.submodel?.window_strategy ?? null,
    hasCauerTj,
    tjConclusion: data.tj_conclusion ?? (hasCauerTj ? 'available' : '无结温结论'),
    meshSource: data.submodel ? 'global_coarse+submodel_fine' : 'global_coarse',
    summary: snapshot.snapshotSummary,
    inputs: snapshot.snapshotInputs,
    environment: snapshot.snapshotInputs?.environment || null,
    sourceAudit: (data.ports || []).filter((pt) => pt.role === 'source'),
    probes: snapshot.snapshotProbes,
    cases: snapshot.snapshotCases,
    time_s: data.t,
    probeRise_K: data.z,
    steadyRise_K: data.steady,
    auxiliaryNodes: data.aux_names,
    auxiliaryRise_K: data.aux,
    power_W: data.power_W,
    nonlinear_log: data.nonlinear_log,
    boundary_flux: data.boundary_flux,
    ecu: data.ecu,
    perf,
    marginTrials: data.submodel?.margin_trials || null,
    submodel: data.submodel || null,
    submodel_windows: data.submodel_windows || null,
    electrical: data.electrical
      ? (() => {
          const { fields: _f, network: _n, ...elMeta } = data.electrical;
          return elMeta;
        })()
      : null,
    notes: data.notes,
  };
}

export function downloadResult(content, type, name) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
