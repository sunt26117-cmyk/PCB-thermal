import { solvedVerdict, steadyOnly, temperatureColumns } from './thermal-response.js';
import { snapshotHeatPower } from './physics-utils.js';

function csvCell(value) {
  if (value == null) return '';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : '';
  const text = String(value);
  const safe = /^[\s]*[=+@-]/.test(text) ? "'" + text : text;
  return '"' + safe.replaceAll('"', '""') + '"';
}

export function resultCsv(snapshot, activeCase = 0) {
  const { data, snapshotAmbient, snapshotProbes, snapshotCases } = snapshot;
  const labels = temperatureColumns(snapshot).map(column => column.label + '_C');
  const caseName = snapshotCases[activeCase] ?? '同时发热';
  const steady = steadyOnly(snapshot);
  const head = [steady ? 'kind' : 'time_s', 'case', ...labels];
  const temp = (row, length) => Array.from({ length }, (_, i) =>
    Number.isFinite(row?.[i]) ? Number((snapshotAmbient + row[i]).toFixed(3)) : null);
  const rows = steady ? [[
    'steady', caseName,
    ...temp(data.steady?.[activeCase], snapshotProbes.length),
    ...temp(data.aux_steady?.[activeCase], (data.aux_names ?? []).length),
  ]] : (data.t || []).map((time, i) => [
    time,
    caseName,
    ...temp(data.z?.[i]?.[activeCase], snapshotProbes.length),
    ...temp(data.aux?.[i]?.[activeCase], (data.aux_names ?? []).length),
  ]);
  return '\uFEFF' + [head, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n');
}

const MESH_LABELS = new Map([
  ['mixed', '整板混合网格（三角形与四边形）'],
  ['global_coarse+submodel_fine', '整板粗网格 + 局部细网格'],
  ['quadtree', '整板四叉树网格'],
  ['full_fine', '整板均匀细网格'],
  ['board', '整板规则网格'],
  ['regular', '整板规则网格'],
  ['global_coarse', '整板基础网格'],
]);

export function solvedMesh(data) {
  const p3 = data.independent_thermal;
  if (p3?.active) return {meshSource: 'independent', meshFallback: null,
    meshLabel: `P3 实验 · 独立分层 ${p3.pitch_mm} mm · CPU 分块 CG · ${p3.backend.join('/')} · 云图逐层插值`};
  const mixed = data.mixed_mesh ?? data.electrical?.mixed_mesh;
  const adaptive = data.adaptive_mesh ?? data.electrical?.adaptive_mesh;
  const actual = [adaptive?.mode, data.electrical?.thermal_mesh]
    .find(mode => mode && (mode !== 'mixed' || mixed?.active !== false));
  const meshSource = mixed?.active ? 'mixed' : data.submodel ? 'global_coarse+submodel_fine'
    : actual || 'global_coarse';
  return { mixed, adaptive, meshSource, meshLabel: MESH_LABELS.get(meshSource) ?? meshSource,
    meshFallback: mixed?.active === false ? mixed.reason || '求解器未提供具体原因' : null };
}

// Archive the exact topology in the project, but keep reports lightweight.
function independentReport(stats) {
  const display = stats?.display_mesh;
  if (!display) return stats;
  const layers = Array.isArray(display.layers) ? display.layers.map(row => ({
    layer:row?.layer, vertices:row?.vertices, controls:row?.controls,
    triangles:row?.triangles, quads:row?.quads, sha256:row?.sha256,
  })) : [];
  return {...stats, display_mesh:{...display, layers, summary_only:true}};
}

export function calculationReport(snapshot) {
  const { data } = snapshot;
  const steady = steadyOnly(snapshot);
  const verdict = solvedVerdict(snapshot);
  const { mixed, adaptive, meshSource, meshLabel, meshFallback } = solvedMesh(data);
  const hasCauerTj = Boolean(data.has_cauer_tj ?? (data.aux_names || []).some((nm) => nm.startsWith('Tj_')));
  const perf = data.submodel?.perf || data.perf || null;
  return {
    version: '1.0.0',
    solvedAt: snapshot.snapshotTime,
    projectChangedSinceSolve: snapshot.stale,
    ambient_C: snapshot.snapshotAmbient,
    tLimit_C: verdict.tLimitC,
    verdict: verdict.verdict,
    verdictLabel: verdict.label,
    designMargin_K: verdict.marginK,
    dropMargin_mV: verdict.dropMargin,
    peakRef_C: verdict.peakC,
    stopReason: data.stop_reason ?? data.submodel?.stop_reason ?? 'completed',
    refinementStatus: data.refinement_status ?? data.submodel?.refinement_status ?? 'not_enabled',
    windowStrategy: data.window_strategy ?? data.submodel?.window_strategy ?? null,
    hasCauerTj,
    tjConclusion: data.tj_conclusion ?? (hasCauerTj ? 'available' : '无结温结论'),
    meshSource,
    meshLabel,
    meshDetails: independentReport(data.independent_thermal) ?? (mixed?.active ? {
      pitch_mm: mixed.pitch_mm, thermal_nodes: mixed.thermal_nodes,
      thermal_xy_tri: mixed.thermal_xy_tri, thermal_xy_quad: mixed.thermal_xy_quad,
      ...(mixed.enclosure?.model === 'distributed' && mixed.enclosure.mode === 'ecu'
        ? { ecu_pitch_mm: mixed.enclosure.pitch_mm, ecu_nodes: mixed.enclosure.nodes } : {}),
    } : adaptive ? {
      fine_cell_mm: adaptive.fine_cell_mm, ecu_pitch_mm: adaptive.ecu_pitch_mm, ecu_nodes: adaptive.ecu_nodes,
    } : null),
    meshDecision: data.window_decision ?? null,
    meshFallback,
    enclosureModel: mixed?.active ? mixed.enclosure ?? null : null,
    heatsinkPaths: data.heatsink_paths ?? [],
    summary: { ...snapshot.snapshotSummary, totalP: snapshotHeatPower(snapshot) },
    inputs: snapshot.snapshotInputs,
    environment: snapshot.snapshotInputs?.environment || null,
    sourceAudit: (data.ports || []).filter((pt) => pt.role === 'source'),
    probes: snapshot.snapshotProbes,
    cases: snapshot.snapshotCases,
    time_kind: steady ? 'steady' : 'transient',
    time_s: steady ? [] : data.t,
    probeRise_K: steady ? [] : data.z,
    steadyRise_K: data.steady,
    auxiliaryNodes: data.aux_names,
    auxiliaryRise_K: steady ? [] : data.aux,
    auxiliarySteadyRise_K: data.aux_steady,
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
